# SPDX-FileCopyrightText: Copyright (c) 2026
# SPDX-License-Identifier: Apache-2.0
"""Implicit velocity projection (Kee et al., SIGGRAPH Asia 2026).

Equation (29), expressed in displacement d = dt*v:
    (M + omega*J.T*diag(active/D)*J) delta = omega*J.T*(max(c+J*d, 0)/D)
    d -= delta
J and its exact transpose are evaluated without assembling a sparse matrix.
See docs/ivpsph/README.md for discretization choices and reference attribution.
"""

from dataclasses import dataclass
import math

import newton
import numpy as np
import warp as wp
from warp.optim.linear import LinearOperator, cg
from newton import ParticleFlags
from newton.solvers import SolverBase

from .solver_dfsph import get_cubic, get_cubic_derivative


@wp.func
def dynamic(flags: int, mask: int, inv_mass: float):
    return (flags & ParticleFlags.ACTIVE) != 0 and mask == 0 and inv_mass > 0.0


@wp.func
def projection_gradient(r: wp.vec3, h: float):
    # The paper uses cubic density with a spiky projection gradient (Section 7).
    distance = wp.length(r)
    result = wp.vec3(0.0)
    if distance > 1.0e-12 and distance < h:
        t = h - distance
        result = (-45.0 / (wp.pi * h * h * h * h * h * h)) * t * t * r / distance
    return result


@wp.kernel
def precompute(
    x: wp.array(dtype=wp.vec3), mass: wp.array(dtype=float), inv_mass: wp.array(dtype=float),
    flags: wp.array(dtype=int), mask: wp.array(dtype=int),
    grid: wp.uint64, boundary_x: wp.array(dtype=wp.vec3), boundary_grid: wp.uint64,
    boundary_mass: float, h: float, epsilon: float, bound_lo: wp.vec3, bound_hi: wp.vec3,
    rho: wp.array(dtype=float), self_grad: wp.array(dtype=wp.vec3), d_inv: wp.array(dtype=float),
    capacity: int, neighbor_ids: wp.array2d(dtype=int), neighbor_gradients: wp.array2d(dtype=wp.vec3),
    neighbor_count: wp.array(dtype=int), overflow: wp.array(dtype=int),
):
    i = wp.tid()
    rho[i] = 0.0
    self_grad[i] = wp.vec3(0.0)
    d_inv[i] = 0.0
    neighbor_count[i] = 0
    if (flags[i] & ParticleFlags.ACTIVE) == 0:
        return
    density = float(0.0)
    grad = wp.vec3(0.0)
    diagonal = float(0.0)
    count = int(0)
    for j in wp.hash_grid_query(grid, x[i], h):
        if (flags[j] & ParticleFlags.ACTIVE) == 0:
            continue
        r = x[i] - x[j]
        density += mass[j] * get_cubic(wp.length(r), h)
        raw_gradient = projection_gradient(r, h)
        g = mass[j] * raw_gradient
        grad += g
        if dynamic(flags[j], mask[j], inv_mass[j]):
            diagonal += wp.dot(g, g) * inv_mass[j]
        if dynamic(flags[i], mask[i], inv_mass[i]) and wp.dot(raw_gradient, raw_gradient) > 0.0:
            if count < capacity:
                neighbor_ids[count, i] = j
                neighbor_gradients[count, i] = raw_gradient
            count += 1
    near_wall = (x[i][0] < bound_lo[0] + h or x[i][0] > bound_hi[0] - h
                 or x[i][1] < bound_lo[1] + h or x[i][1] > bound_hi[1] - h
                 or x[i][2] < bound_lo[2] + h or x[i][2] > bound_hi[2] - h)
    if boundary_x.shape[0] > 0 and near_wall:
        for b in wp.hash_grid_query(boundary_grid, x[i], h):
            r = x[i] - boundary_x[b]
            density += boundary_mass * get_cubic(wp.length(r), h)
            grad += boundary_mass * projection_gradient(r, h)
    rho[i] = density
    if dynamic(flags[i], mask[i], inv_mass[i]):
        self_grad[i] = grad
        diagonal += wp.dot(grad, grad) * inv_mass[i]
        d_inv[i] = 1.0 / (diagonal + epsilon)
        neighbor_count[i] = count
        if count > capacity:
            wp.atomic_max(overflow, 0, count)


@wp.kernel
def predict_displacement(
    x: wp.array(dtype=wp.vec3), velocity: wp.array(dtype=wp.vec3), force: wp.array(dtype=wp.vec3),
    mass: wp.array(dtype=float), inv_mass: wp.array(dtype=float), flags: wp.array(dtype=int),
    mask: wp.array(dtype=int), viscosity: wp.array(dtype=float), rho: wp.array(dtype=float),
    gravity: wp.array(dtype=wp.vec3), world: wp.array(dtype=int),
    neighbor_ids: wp.array2d(dtype=int), neighbor_count: wp.array(dtype=int),
    h: float, dt: float, d: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    d[i] = wp.vec3(0.0)
    if not dynamic(flags[i], mask[i], inv_mass[i]):
        return
    acceleration = gravity[wp.max(world[i], 0)] + force[i] * inv_mass[i]
    if viscosity[i] > 0.0:
        for k in range(neighbor_count[i]):
            j = neighbor_ids[k, i]
            r = x[i] - x[j]
            acceleration += (10.0 * viscosity[i] * mass[j] / wp.max(rho[j], 1.0e-6)
                             * wp.dot(velocity[i] - velocity[j], r)
                             / (wp.dot(r, r) + 0.01 * h * h) * get_cubic_derivative(r, h))
    d[i] = dt * (velocity[i] + dt * acceleration)


@wp.kernel
def apply_j(
    vector: wp.array(dtype=wp.vec3), mass: wp.array(dtype=float),
    inv_mass: wp.array(dtype=float), flags: wp.array(dtype=int), mask: wp.array(dtype=int),
    self_grad: wp.array(dtype=wp.vec3), neighbor_ids: wp.array2d(dtype=int),
    neighbor_gradients: wp.array2d(dtype=wp.vec3), neighbor_count: wp.array(dtype=int),
    d_inv: wp.array(dtype=float), active: wp.array(dtype=float), scale: int,
    running: wp.array(dtype=int), check_running: int,
    result: wp.array(dtype=float),
):
    i = wp.tid()
    result[i] = 0.0
    if check_running != 0 and running[0] == 0:
        return
    if not dynamic(flags[i], mask[i], inv_mass[i]):
        return
    if scale != 0 and active[i] == 0.0:
        return
    value = wp.dot(self_grad[i], vector[i])
    for k in range(neighbor_count[i]):
        j = neighbor_ids[k, i]
        if dynamic(flags[j], mask[j], inv_mass[j]):
            value -= mass[j] * wp.dot(neighbor_gradients[k, i], vector[j])
    if scale != 0:
        value *= d_inv[i] * active[i]
    result[i] = value


@wp.kernel
def apply_jt(
    scalar: wp.array(dtype=float), mass: wp.array(dtype=float),
    inv_mass: wp.array(dtype=float), flags: wp.array(dtype=int), mask: wp.array(dtype=int),
    self_grad: wp.array(dtype=wp.vec3), neighbor_ids: wp.array2d(dtype=int),
    neighbor_gradients: wp.array2d(dtype=wp.vec3), neighbor_count: wp.array(dtype=int), omega: float,
    running: wp.array(dtype=int), check_running: int,
    vector: wp.array(dtype=wp.vec3), mass_term: int, result: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    result[i] = wp.vec3(0.0)
    if check_running != 0 and running[0] == 0:
        return
    if not dynamic(flags[i], mask[i], inv_mass[i]):
        return
    value = scalar[i] * self_grad[i]
    for k in range(neighbor_count[i]):
        j = neighbor_ids[k, i]
        if dynamic(flags[j], mask[j], inv_mass[j]):
            value += mass[i] * scalar[j] * neighbor_gradients[k, i]
    result[i] = omega * value
    if mass_term != 0:
        result[i] += mass[i] * vector[i]


@wp.kernel
def pack_constraints(
    jd: wp.array(dtype=float), rho: wp.array(dtype=float), rest: wp.array(dtype=float),
    flags: wp.array(dtype=int), mask: wp.array(dtype=int), inv_mass: wp.array(dtype=float),
    d_inv: wp.array(dtype=float), active: wp.array(dtype=float), scaled: wp.array(dtype=float),
    predicted: wp.array(dtype=float), error: wp.array(dtype=wp.float64), count: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    active[i] = 0.0
    scaled[i] = 0.0
    predicted[i] = rho[i]
    error[i] = wp.float64(0.0)
    count[i] = wp.float64(0.0)
    if dynamic(flags[i], mask[i], inv_mass[i]):
        residual = rho[i] - rest[i] + jd[i]
        predicted[i] = rest[i] + residual
        active[i] = wp.where(residual > 1.0e-12, 1.0, 0.0)
        scaled[i] = wp.max(residual, 0.0) * d_inv[i]
        error[i] = wp.float64(wp.max(residual, 0.0) / rest[i])
        count[i] = wp.float64(1.0)


@wp.kernel
def cg_update(solution: wp.array(dtype=wp.vec3), residual: wp.array(dtype=wp.vec3),
              direction: wp.array(dtype=wp.vec3), product: wp.array(dtype=wp.vec3), alpha: float):
    i = wp.tid()
    solution[i] += alpha * direction[i]
    residual[i] -= alpha * product[i]


@wp.kernel
def add_scaled(a: wp.array(dtype=wp.vec3), b: wp.array(dtype=wp.vec3), scale: float,
               result: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    result[i] = a[i] + scale * b[i]


@wp.kernel
def combine_vectors(a: wp.array(dtype=wp.vec3), b: wp.array(dtype=wp.vec3),
                    alpha: float, beta: float, result: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    result[i] = alpha * a[i] + beta * b[i]


@wp.kernel
def pack_cg_result(iterations: wp.array(dtype=int), residual: wp.array(dtype=float),
                   tolerance: wp.array(dtype=float), status: wp.array(dtype=wp.float64)):
    status[0] = wp.float64(iterations[0])
    status[1] = wp.float64(residual[0])
    status[2] = wp.float64(tolerance[0])


@wp.kernel
def init_projection_stats(stats: wp.array(dtype=wp.float64)):
    for i in range(6):
        stats[i] = wp.float64(0.0)
    stats[4] = wp.float64(1.0)


@wp.kernel
def sum_projection_columns(values: wp.array2d(dtype=wp.float64), result: wp.array2d(dtype=wp.float64)):
    column, block, _lane = wp.tid()
    tile = wp.tile_load(values[column], shape=512, offset=block * 512)
    wp.tile_store(result[column], wp.tile_sum(tile), offset=block)


@wp.kernel
def cg_dot_tiles(a: wp.array(dtype=wp.vec3), b: wp.array(dtype=wp.vec3),
                 running: wp.array(dtype=int), check_running: int, partial: wp.array(dtype=float)):
    block, _lane = wp.tid()
    if check_running != 0 and running[0] == 0:
        return
    av = wp.tile_load(a, shape=256, offset=block * 256)
    bv = wp.tile_load(b, shape=256, offset=block * 256)
    products = wp.tile_map(wp.dot, av, bv)
    wp.tile_store(partial, wp.tile_sum(products), offset=block)


@wp.kernel
def cg_sum_tiles(values: wp.array(dtype=float), result: wp.array(dtype=float)):
    block, _lane = wp.tid()
    tile = wp.tile_load(values, shape=256, offset=block * 256)
    wp.tile_store(result, wp.tile_sum(tile), offset=block)


@wp.kernel
def init_cg_vectors(rhs: wp.array(dtype=wp.vec3), solution: wp.array(dtype=wp.vec3),
                    residual: wp.array(dtype=wp.vec3), direction: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    solution[i] = wp.vec3(0.0)
    residual[i] = rhs[i]
    direction[i] = rhs[i]


@wp.kernel
def init_cg_control(norm: wp.array(dtype=float), relative: float, absolute: float,
                    state: wp.array(dtype=float), count: wp.array(dtype=int), running: wp.array(dtype=int)):
    state[0] = norm[0]
    state[1] = wp.max(absolute * absolute, relative * relative * norm[0])
    count[0] = 0
    running[0] = int(norm[0] > state[1])


@wp.kernel
def cg_alpha(product: wp.array(dtype=float), state: wp.array(dtype=float),
             count: wp.array(dtype=int), running: wp.array(dtype=int)):
    state[2] = 0.0
    if running[0] != 0:
        if product[0] <= 0.0 or not wp.isfinite(product[0]):
            state[0] = wp.nan
            running[0] = 0
        else:
            state[2] = state[0] / product[0]
            count[0] += 1


@wp.kernel
def cg_update_device(solution: wp.array(dtype=wp.vec3), residual: wp.array(dtype=wp.vec3),
                      direction: wp.array(dtype=wp.vec3), product: wp.array(dtype=wp.vec3),
                      state: wp.array(dtype=float)):
    i = wp.tid()
    if state[2] != 0.0:
        solution[i] += state[2] * direction[i]
        residual[i] -= state[2] * product[i]


@wp.kernel
def cg_beta(norm: wp.array(dtype=float), state: wp.array(dtype=float),
            count: wp.array(dtype=int), running: wp.array(dtype=int), max_iterations: int):
    state[3] = 0.0
    if running[0] != 0:
        previous = state[0]
        state[0] = norm[0]
        if not wp.isfinite(norm[0]) or norm[0] < 0.0:
            state[0] = wp.nan
            running[0] = 0
        elif norm[0] <= state[1] or count[0] >= max_iterations:
            running[0] = 0
        else:
            state[3] = norm[0] / previous


@wp.kernel
def cg_direction_device(residual: wp.array(dtype=wp.vec3), direction: wp.array(dtype=wp.vec3),
                         state: wp.array(dtype=float), running: wp.array(dtype=int)):
    i = wp.tid()
    if running[0] != 0:
        direction[i] = residual[i] + state[3] * direction[i]


@wp.kernel
def update_projection_condition(error: wp.array(dtype=wp.float64), stats: wp.array(dtype=wp.float64),
                                history: wp.array2d(dtype=wp.float64), tolerance: wp.float64,
                                max_iterations: int, condition: wp.array(dtype=int)):
    value = error[0] / wp.max(error[1], wp.float64(1.0))
    stats[2] = value
    history[int(stats[0]), 0] = value
    if not wp.isfinite(value):
        stats[5] = wp.float64(1.0)
    condition[0] = int(stats[5] == wp.float64(0.0) and value > wp.float64(tolerance)
                       and stats[0] < wp.float64(max_iterations))


@wp.kernel
def accumulate_cg_stats(iterations: wp.array(dtype=int), rr: wp.array(dtype=float),
                        threshold: wp.array(dtype=float), stats: wp.array(dtype=wp.float64),
                        history: wp.array2d(dtype=wp.float64)):
    history[int(stats[0]), 1] = wp.float64(iterations[0])
    stats[0] += wp.float64(1.0)
    stats[1] += wp.float64(iterations[0])
    stats[3] = wp.sqrt(wp.float64(wp.max(rr[0], 0.0)))
    if rr[0] > threshold[0]:
        stats[4] = wp.float64(0.0)
    if not wp.isfinite(rr[0]) or rr[0] < 0.0:
        stats[4] = wp.float64(0.0)
        stats[5] = wp.float64(1.0)


@wp.kernel
def project_box_displacement(
    x: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3), radius: wp.array(dtype=float),
    flags: wp.array(dtype=int), mask: wp.array(dtype=int), inv_mass: wp.array(dtype=float),
    lo: wp.vec3, hi: wp.vec3,
):
    i = wp.tid()
    if dynamic(flags[i], mask[i], inv_mass[i]):
        value = d[i]
        for axis in range(3):
            value[axis] = wp.clamp(value[axis], lo[axis] + radius[i] - x[i][axis],
                                  hi[axis] - radius[i] - x[i][axis])
        d[i] = value


@wp.kernel
def integrate(
    x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3),
    flags: wp.array(dtype=int), mask: wp.array(dtype=int), inv_mass: wp.array(dtype=float),
    radius: wp.array(dtype=float), dt: float, use_bounds: int, lo: wp.vec3, hi: wp.vec3,
    restitution: float, x_out: wp.array(dtype=wp.vec3), v_out: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    x_out[i] = x[i]
    v_out[i] = v[i]
    if not dynamic(flags[i], mask[i], inv_mass[i]):
        return
    position = x[i] + d[i]
    velocity = d[i] / dt
    if use_bounds != 0:
        for axis in range(3):
            lower = lo[axis] + radius[i]
            upper = hi[axis] - radius[i]
            if position[axis] <= lower:
                position[axis] = lower
                velocity[axis] = wp.max(velocity[axis], -restitution * velocity[axis])
            elif position[axis] >= upper:
                position[axis] = upper
                velocity[axis] = wp.min(velocity[axis], -restitution * velocity[axis])
    x_out[i] = position
    v_out[i] = velocity


def sample_box_shell(lo, hi, spacing, support_radius):
    """Disjoint volume cells outside a box; no allocation of its filled interior."""
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    counts = np.maximum(1, np.ceil((hi - lo) / spacing).astype(int))
    pitch = (hi - lo) / counts
    layers = np.ceil(support_radius / pitch).astype(int)
    axes = [lo[a] + (np.arange(-layers[a], counts[a] + layers[a]) + 0.5) * pitch[a]
            for a in range(3)]
    inner = [axes[a][layers[a]:layers[a] + counts[a]] for a in range(3)]
    slabs = []
    for axis in range(3):
        outer = np.concatenate((axes[axis][:layers[axis]], axes[axis][-layers[axis]:]))
        coordinates = [inner[a] if a < axis else axes[a] for a in range(3)]
        coordinates[axis] = outer
        slabs.append(np.stack(np.meshgrid(*coordinates, indexing="ij"), axis=-1).reshape(-1, 3))
    return np.concatenate(slabs).astype(np.float32), float(np.prod(pitch))


class SolverIVPSPH(SolverBase):
    @dataclass
    class Config:
        particle_length: float = 0.02
        smoothing_length_coff: float = 2.0
        omega: float = 10.0
        density_tolerance: float = 1.0e-3
        max_outer_iterations: int = 50
        cg_relative_tolerance: float = 1.0e-4
        cg_absolute_tolerance: float = 1.0e-12
        max_cg_iterations: int = 100
        diagonal_epsilon: float = 1.0e-6
        neighbor_capacity: int = 64
        use_cuda_graph: bool = True
        cg_batch_size: int = 4
        bound_lo: tuple | None = None
        bound_hi: tuple | None = None
        boundary_particles: bool = True
        boundary_density: float = 1000.0
        boundary_restitution: float = 0.0
        fail_on_nonconvergence: bool = True

    @classmethod
    def register_custom_attributes(cls, builder):
        for name, dtype, default in (("particle_mask", int, 0), ("rest_density", float, 1000.0),
                                     ("viscosity", float, 1.0e-6)):
            builder.add_custom_attribute(newton.ModelBuilder.CustomAttribute(
                name=name, dtype=dtype, default=default, namespace="sph",
                frequency=newton.Model.AttributeFrequency.PARTICLE,
                assignment=newton.Model.AttributeAssignment.MODEL))
        for name in ("rho", "rho_star"):
            builder.add_custom_attribute(newton.ModelBuilder.CustomAttribute(
                name=name, dtype=float, default=0.0, namespace="sph",
                frequency=newton.Model.AttributeFrequency.PARTICLE,
                assignment=newton.Model.AttributeAssignment.STATE))

    def __init__(self, model, config=None):
        super().__init__(model=model)
        self.config = config or self.Config()
        c = self.config
        for name in ("particle_length", "smoothing_length_coff", "omega", "density_tolerance",
                     "cg_relative_tolerance", "diagonal_epsilon", "boundary_density"):
            if not math.isfinite(getattr(c, name)) or getattr(c, name) <= 0:
                raise ValueError(f"IVPSPH {name} must be finite and positive")
        if not math.isfinite(c.cg_absolute_tolerance) or c.cg_absolute_tolerance < 0:
            raise ValueError("IVPSPH cg_absolute_tolerance must be finite and non-negative")
        for name in ("max_outer_iterations", "max_cg_iterations", "neighbor_capacity", "cg_batch_size"):
            value = getattr(c, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"IVPSPH {name} must be a positive integer")
        if not math.isfinite(c.boundary_restitution) or not 0 <= c.boundary_restitution <= 1:
            raise ValueError("IVPSPH boundary_restitution must be in [0, 1]")
        if (c.bound_lo is None) != (c.bound_hi is None):
            raise ValueError("IVPSPH requires both bound_lo and bound_hi")
        self._use_bounds = c.bound_lo is not None
        if self._use_bounds:
            lo, hi = np.asarray(c.bound_lo), np.asarray(c.bound_hi)
            if (lo.shape != (3,) or hi.shape != (3,) or not np.isfinite([lo, hi]).all()
                    or np.any(hi - lo <= 2 * model.particle_max_radius)):
                raise ValueError("IVPSPH box must be finite and wider than particle diameters")
        self._lo = wp.vec3(c.bound_lo if self._use_bounds else (0.0, 0.0, 0.0))
        self._hi = wp.vec3(c.bound_hi if self._use_bounds else (0.0, 0.0, 0.0))
        particle_data = []
        if model.particle_count:
            particle_data = [("particle_mass", model.particle_mass.numpy(), True),
                             ("rest_density", model.sph.rest_density.numpy(), False),
                             ("viscosity", model.sph.viscosity.numpy(), True)]
        for name, values, allow_zero in particle_data:
            if not np.isfinite(values).all() or np.any(values < 0 if allow_zero else values <= 0):
                raise ValueError(f"IVPSPH invalid {name}")
        worlds = model.particle_world.numpy() if model.particle_count else []
        if len(np.unique(worlds)) > 1:
            raise ValueError("IVPSPH currently supports one particle world per solver")
        n, device = model.particle_count, model.device
        with wp.ScopedDevice(device):
            self.grid = wp.HashGrid(128, 128, 128)
            self.grid.reserve(max(n, 1))
            self.boundary_grid = wp.HashGrid(128, 128, 128)
            bx, volume = np.empty((0, 3), dtype=np.float32), 0.0
            if self._use_bounds and c.boundary_particles:
                bx, volume = sample_box_shell(c.bound_lo, c.bound_hi, c.particle_length, self.smoothing_length)
            self.boundary_positions = wp.array(bx, dtype=wp.vec3)
            self.boundary_mass = c.boundary_density * volume
            self.boundary_grid.build(self.boundary_positions, self.smoothing_length)
            for name in ("_self_grad", "_d", "_rhs", "_solution", "_residual", "_direction", "_product"):
                setattr(self, name, wp.zeros(n, dtype=wp.vec3))
            for name in ("_d_inv", "_active", "_scaled", "_j_work"):
                setattr(self, name, wp.zeros(n, dtype=float))
            self._dot_sum = wp.zeros(1, dtype=float)
            self._error_sum = wp.zeros(2, dtype=wp.float64)
            self._projection_values = wp.zeros((2, max(n, 1)), dtype=wp.float64)
            self._error_values = self._projection_values[0]
            self._dynamic_values = self._projection_values[1]
            self._error_total = self._error_sum[:1]
            self._count_total = self._error_sum[1:]
            blocks = max(1, (n + 511) // 512)
            self._error_reduce_a = wp.zeros((2, blocks), dtype=wp.float64)
            self._error_reduce_b = wp.zeros((2, blocks), dtype=wp.float64)
            self._error_reduce_output = self._error_sum.reshape((2, 1))
            self._neighbor_capacity = c.neighbor_capacity
            self._neighbor_ids = wp.empty((self._neighbor_capacity, n), dtype=int)
            self._neighbor_gradients = wp.empty((self._neighbor_capacity, n), dtype=wp.vec3)
            self._neighbor_count = wp.zeros(n, dtype=int)
            self._neighbor_overflow = wp.zeros(1, dtype=int)
            self._matvec_work = wp.zeros(n, dtype=wp.vec3)
            self._cg_status = wp.zeros(3, dtype=wp.float64)
            self._pressure_stats = wp.zeros(6, dtype=wp.float64)
            self._pressure_history = wp.zeros((c.max_outer_iterations + 1, 2), dtype=wp.float64)
            self._pressure_condition = wp.zeros(1, dtype=int)
            self._batch_cg_state = wp.zeros(4, dtype=float)
            self._batch_cg_count = wp.zeros(1, dtype=int)
            self._batch_cg_running = wp.zeros(1, dtype=int)
            self._batch_cg_rr = self._batch_cg_state[:1]
            self._batch_cg_threshold = self._batch_cg_state[1:2]
            self._batch_dot_a = wp.zeros(max(1, (n + 255) // 256), dtype=float)
            self._batch_dot_b = wp.zeros_like(self._batch_dot_a)
            self._batch_dot_result = wp.zeros(1, dtype=float)
        self._cg_graph = None
        self._cg_graph_key = None
        self._cuda_cg = None
        self._pressure_key = None
        self._pressure_graphs = {}
        self.cuda_graph_enabled = bool(c.use_cuda_graph and device.is_cuda and wp.is_conditional_graph_supported())
        self.last_outer_iterations = 0
        self.last_cg_iterations = 0
        self.last_cg_residual = 0.0
        self.last_cg_converged = True
        self.last_density_error = 0.0
        self.last_converged = True
        self.density_error_history = []
        self.cg_iteration_history = []

    @property
    def smoothing_length(self):
        return self.config.particle_length * self.config.smoothing_length_coff

    def _launch(self, kernel, inputs):
        wp.launch(kernel, dim=self.model.particle_count, inputs=inputs, device=self.model.device)

    def _j(self, vector, result, scale=False, check_running=False):
        m = self.model
        self._launch(apply_j, [vector, m.particle_mass, m.particle_inv_mass,
                              m.particle_flags, m.sph.particle_mask, self._self_grad,
                              self._neighbor_ids, self._neighbor_gradients, self._neighbor_count,
                              self._d_inv, self._active, int(scale),
                              self._batch_cg_running, int(check_running), result])

    def _jt(self, scalar, result, vector=None, check_running=False):
        m = self.model
        self._launch(apply_jt, [scalar, m.particle_mass, m.particle_inv_mass,
                               m.particle_flags, m.sph.particle_mask, self._self_grad,
                               self._neighbor_ids, self._neighbor_gradients, self._neighbor_count, self.config.omega,
                               self._batch_cg_running, int(check_running),
                               vector if vector is not None else self._d, int(vector is not None), result])

    def _precompute(self, rho):
        m, c = self.model, self.config
        while True:
            self._neighbor_overflow.zero_()
            self._launch(precompute, [self._x, m.particle_mass, m.particle_inv_mass, m.particle_flags,
                         m.sph.particle_mask, self.grid.id, self.boundary_positions, self.boundary_grid.id,
                         self.boundary_mass, self.smoothing_length, c.diagonal_epsilon, self._lo, self._hi, rho,
                         self._self_grad, self._d_inv, self._neighbor_capacity, self._neighbor_ids,
                         self._neighbor_gradients, self._neighbor_count, self._neighbor_overflow])
            required = int(self._neighbor_overflow.numpy()[0])
            if required == 0:
                return
            # Rebuild every row after growth: no truncated row enters J or J^T.
            self._neighbor_capacity = max(required, 2 * self._neighbor_capacity)
            shape = (self._neighbor_capacity, m.particle_count)
            self._neighbor_ids = wp.empty(shape, dtype=int, device=m.device)
            self._neighbor_gradients = wp.empty(shape, dtype=wp.vec3, device=m.device)

    def _apply_matrix(self, vector, result):
        self._j(vector, self._j_work, scale=True)
        self._jt(self._j_work, result, vector)

    def _matvec(self, vector, y, result, alpha, beta):
        if alpha == 1.0 and beta == 0.0:
            self._apply_matrix(vector, result)
        else:
            self._apply_matrix(vector, self._matvec_work)
            self._launch(combine_vectors, [self._matvec_work, y, alpha, beta, result])

    def _dot(self, a, b):
        with wp.ScopedDevice(self.model.device):
            wp.utils.array_inner(a, b, out=self._dot_sum)
        value = float(self._dot_sum.numpy()[0])
        if not math.isfinite(value):
            raise RuntimeError("IVPSPH non-finite CG dot product")
        return value

    def _cg(self):
        if self.cuda_graph_enabled:
            return self._cg_cuda()
        self._solution.zero_()
        wp.copy(self._residual, self._rhs)
        wp.copy(self._direction, self._rhs)
        rr = self._dot(self._residual, self._residual)
        threshold = max(self.config.cg_absolute_tolerance**2, self.config.cg_relative_tolerance**2 * rr)
        count = 0
        while rr > threshold and count < self.config.max_cg_iterations:
            self._apply_matrix(self._direction, self._product)
            pap = self._dot(self._direction, self._product)
            if pap <= 0.0:
                raise RuntimeError(f"IVPSPH CG lost positive definiteness: pAp={pap}")
            self._launch(cg_update, [self._solution, self._residual, self._direction, self._product, rr / pap])
            next_rr = self._dot(self._residual, self._residual)
            self._launch(add_scaled, [self._residual, self._direction, next_rr / rr, self._direction])
            rr = next_rr
            count += 1
        self.last_cg_residual = math.sqrt(rr)
        self.last_cg_converged = self.last_cg_converged and rr <= threshold
        return count

    def _cg_cuda(self):
        m, c = self.model, self.config
        key = (self._neighbor_ids.ptr, self._neighbor_gradients.ptr,
               m.particle_mass.ptr, m.particle_inv_mass.ptr, m.particle_flags.ptr, m.sph.particle_mask.ptr, c.omega,
               c.cg_relative_tolerance, c.cg_absolute_tolerance, c.max_cg_iterations)
        if self._cg_graph is None or self._cg_graph_key != key:
            operator = LinearOperator((m.particle_count, m.particle_count), wp.mat33, m.device, self._matvec)
            with wp.ScopedDevice(m.device):
                self._cuda_cg = cg(operator, self._rhs, self._solution,
                                   tol=c.cg_relative_tolerance, atol=c.cg_absolute_tolerance,
                                   maxiter=c.max_cg_iterations, check_every=0, run=False)
                with wp.ScopedCapture(device=m.device) as capture:
                    self._solution.zero_()
                    iterations, rr, threshold = self._cuda_cg()
                    wp.launch(pack_cg_result, dim=1, inputs=[iterations, rr, threshold, self._cg_status], device=m.device)
            self._cg_graph = capture.graph
            self._cg_graph_key = key
        wp.capture_launch(self._cg_graph)
        status = self._cg_status.numpy()
        count, rr, threshold = int(status[0]), float(status[1]), float(status[2])
        if not math.isfinite(rr) or rr < 0.0:
            raise RuntimeError("IVPSPH non-finite CUDA CG residual")
        self.last_cg_residual = math.sqrt(rr)
        self.last_cg_converged = self.last_cg_converged and rr <= threshold
        return int(count)

    def _pack_constraints(self, rho, predicted):
        m = self.model
        if self._use_bounds:
            self._launch(project_box_displacement, [self._x, self._d, m.particle_radius,
                         m.particle_flags, m.sph.particle_mask, m.particle_inv_mass, self._lo, self._hi])
        self._j(self._d, self._j_work)
        self._launch(pack_constraints, [self._j_work, rho, m.sph.rest_density,
                     m.particle_flags, m.sph.particle_mask, m.particle_inv_mass, self._d_inv,
                     self._active, self._scaled, predicted, self._error_values, self._dynamic_values])
        if m.device.is_cuda:
            values = self._projection_values
            scratch = self._error_reduce_a
            count = m.particle_count
            while True:
                blocks = (count + 511) // 512
                result = self._error_reduce_output if blocks == 1 else scratch
                wp.launch(sum_projection_columns, dim=(2, blocks, 512), block_dim=512,
                          inputs=[values, result], device=m.device)
                if blocks == 1:
                    break
                values = result[:, :blocks]
                scratch = self._error_reduce_b if result is self._error_reduce_a else self._error_reduce_a
                count = blocks
        else:
            with wp.ScopedDevice(m.device):
                wp.utils.array_sum(self._error_values, out=self._error_total)
                wp.utils.array_sum(self._dynamic_values, out=self._count_total)

    def _solve_pressure_host(self, rho, predicted):
        c = self.config
        while True:
            self._pack_constraints(rho, predicted)
            error, count = self._error_sum.numpy()
            self.last_density_error = float(error / max(count, 1))
            if not math.isfinite(self.last_density_error):
                raise RuntimeError("IVPSPH non-finite density residual")
            self.density_error_history.append(self.last_density_error)
            self.last_converged = self.last_density_error <= c.density_tolerance
            if self.last_converged or self.last_outer_iterations >= c.max_outer_iterations:
                break
            self._jt(self._scaled, self._rhs)
            iterations = self._cg()
            self.cg_iteration_history.append(iterations)
            self.last_cg_iterations += iterations
            self._launch(add_scaled, [self._d, self._solution, -1.0, self._d])
            self.last_outer_iterations += 1

    def _batch_dot(self, a, b, check_running=True):
        count = self.model.particle_count
        blocks = (count + 255) // 256
        result = self._batch_dot_result if blocks == 1 else self._batch_dot_a
        wp.launch(cg_dot_tiles, dim=(blocks, 256), block_dim=256,
                  inputs=[a, b, self._batch_cg_running, int(check_running), result], device=self.model.device)
        values = result
        scratch = self._batch_dot_b
        while blocks > 1:
            count = blocks
            blocks = (count + 255) // 256
            result = self._batch_dot_result if blocks == 1 else scratch
            wp.launch(cg_sum_tiles, dim=(blocks, 256), block_dim=256,
                      inputs=[values[:count], result], device=self.model.device)
            values = result
            scratch = self._batch_dot_a if scratch is self._batch_dot_b else self._batch_dot_b

    def _record_batched_cg(self):
        c, device = self.config, self.model.device
        self._launch(init_cg_vectors, [self._rhs, self._solution, self._residual, self._direction])
        self._batch_dot(self._residual, self._residual, check_running=False)
        wp.launch(init_cg_control, dim=1,
                  inputs=[self._batch_dot_result, c.cg_relative_tolerance, c.cg_absolute_tolerance,
                          self._batch_cg_state, self._batch_cg_count, self._batch_cg_running], device=device)

        def batch():
            for _ in range(c.cg_batch_size):
                self._j(self._direction, self._j_work, scale=True, check_running=True)
                self._jt(self._j_work, self._product, self._direction, check_running=True)
                self._batch_dot(self._direction, self._product)
                wp.launch(cg_alpha, dim=1,
                          inputs=[self._batch_dot_result, self._batch_cg_state,
                                  self._batch_cg_count, self._batch_cg_running], device=device)
                self._launch(cg_update_device, [self._solution, self._residual, self._direction,
                                               self._product, self._batch_cg_state])
                self._batch_dot(self._residual, self._residual)
                wp.launch(cg_beta, dim=1,
                          inputs=[self._batch_dot_result, self._batch_cg_state, self._batch_cg_count,
                                  self._batch_cg_running, c.max_cg_iterations], device=device)
                self._launch(cg_direction_device, [self._residual, self._direction,
                                                  self._batch_cg_state, self._batch_cg_running])

        wp.capture_while(self._batch_cg_running, batch)
        return self._batch_cg_count, self._batch_cg_rr, self._batch_cg_threshold

    def _solve_pressure_cuda(self, rho, predicted):
        m, c = self.model, self.config
        if self._pressure_history.shape[0] <= c.max_outer_iterations:
            self._pressure_history = wp.zeros((c.max_outer_iterations + 1, 2), dtype=wp.float64, device=m.device)
        key = (self._neighbor_ids.ptr, self._neighbor_gradients.ptr, m.particle_mass.ptr,
               m.particle_inv_mass.ptr, m.particle_flags.ptr, m.sph.particle_mask.ptr, m.particle_radius.ptr,
               c.omega, c.density_tolerance, c.max_outer_iterations, c.cg_relative_tolerance,
               c.cg_absolute_tolerance, c.max_cg_iterations, c.cg_batch_size, self._pressure_history.ptr)
        if self._pressure_key != key:
            self._pressure_graphs.clear()
            self._pressure_key = key
        buffers = (self._x.ptr, rho.ptr, predicted.ptr)
        graph = self._pressure_graphs.get(buffers)
        if graph is None:
            def evaluate():
                self._pack_constraints(rho, predicted)
                wp.launch(update_projection_condition, dim=1,
                          inputs=[self._error_sum, self._pressure_stats, self._pressure_history,
                                  wp.float64(c.density_tolerance), c.max_outer_iterations, self._pressure_condition], device=m.device)

            def update():
                self._jt(self._scaled, self._rhs)
                iterations, rr, threshold = self._record_batched_cg()
                wp.launch(accumulate_cg_stats, dim=1,
                          inputs=[iterations, rr, threshold, self._pressure_stats, self._pressure_history], device=m.device)
                self._launch(add_scaled, [self._d, self._solution, -1.0, self._d])
                evaluate()

            # Initialize native reductions before graph capture. This clamp is idempotent.
            self._pack_constraints(rho, predicted)
            with wp.ScopedCapture(device=m.device) as capture:
                wp.launch(init_projection_stats, dim=1, inputs=[self._pressure_stats], device=m.device)
                evaluate()
                wp.capture_while(self._pressure_condition, update)
            graph = capture.graph
            self._pressure_graphs[buffers] = graph
        wp.capture_launch(graph)
        stats = self._pressure_stats.numpy()
        if stats[5] != 0:
            raise RuntimeError("IVPSPH non-finite CUDA projection residual")
        self.last_outer_iterations = int(stats[0])
        self.last_cg_iterations = int(stats[1])
        self.last_density_error = float(stats[2])
        self.last_cg_residual = float(stats[3])
        self.last_cg_converged = bool(stats[4])
        self.last_converged = self.last_density_error <= c.density_tolerance
        history = self._pressure_history.numpy()
        self.density_error_history = history[:self.last_outer_iterations + 1, 0].tolist()
        self.cg_iteration_history = history[:self.last_outer_iterations, 1].astype(int).tolist()

    def step(self, state_in, state_out, control=None, contacts=None, dt=0.0):
        del control, contacts
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("IVPSPH dt must be finite and non-negative")
        for name in ("body_q", "body_qd", "body_f", "joint_q", "joint_qd", "particle_f"):
            source, target = getattr(state_in, name, None), getattr(state_out, name, None)
            if source is not None and target is not None:
                wp.copy(target, source)
        if self.model.particle_count == 0:
            return
        if dt == 0:
            for name in ("particle_q", "particle_qd"):
                wp.copy(getattr(state_out, name), getattr(state_in, name))
            wp.copy(state_out.sph.rho, state_in.sph.rho)
            wp.copy(state_out.sph.rho_star, state_in.sph.rho_star)
            return
        m, c = self.model, self.config
        self._x = state_in.particle_q
        self.grid.build(self._x, self.smoothing_length)
        self._precompute(state_out.sph.rho)
        self._launch(predict_displacement, [self._x, state_in.particle_qd, state_in.particle_f,
                     m.particle_mass, m.particle_inv_mass, m.particle_flags, m.sph.particle_mask,
                     m.sph.viscosity, state_out.sph.rho, m.gravity, m.particle_world,
                     self._neighbor_ids, self._neighbor_count, self.smoothing_length, dt, self._d])
        self.last_outer_iterations = 0
        self.last_cg_iterations = 0
        self.last_cg_converged = True
        self.last_cg_residual = 0.0
        self.density_error_history = []
        self.cg_iteration_history = []
        if self.cuda_graph_enabled:
            self._solve_pressure_cuda(state_out.sph.rho, state_out.sph.rho_star)
        else:
            self._solve_pressure_host(state_out.sph.rho, state_out.sph.rho_star)
        if not self.last_converged and c.fail_on_nonconvergence:
            raise RuntimeError(f"IVPSPH density solve did not converge after {self.last_outer_iterations} "
                               f"iterations: error={self.last_density_error:.6g}, tolerance={c.density_tolerance:g}")
        self._launch(integrate, [self._x, state_in.particle_qd, self._d, m.particle_flags,
                     m.sph.particle_mask, m.particle_inv_mass, m.particle_radius, dt,
                     int(self._use_bounds), self._lo, self._hi, c.boundary_restitution,
                     state_out.particle_q, state_out.particle_qd])
