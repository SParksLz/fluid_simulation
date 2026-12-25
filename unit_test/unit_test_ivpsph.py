"""IVPSPH operator, convergence, boundary, and example regression checks."""

import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import newton
import numpy as np
import warp as wp

from examples.dam_break.run import main, parse_args
from examples.dam_break.scene import make_scene
from examples.dam_break.simulation import DamBreakSimulation
from solver.sph.solver_ivpsph import SolverIVPSPH, sample_box_shell


def make_solver(positions, masses=None, masks=None, flags=None, config=None, device="cpu"):
    positions = np.asarray(positions, dtype=np.float32)
    n = len(positions)
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    SolverIVPSPH.register_custom_attributes(builder)
    builder.add_particles(pos=positions.tolist(), vel=np.zeros_like(positions).tolist(),
                          mass=list(masses) if masses is not None else [0.001] * n,
                          radius=[0.005] * n,
                          custom_attributes={"sph:particle_mask": masks or [0] * n,
                                             "sph:viscosity": [0.0] * n})
    model = builder.finalize(device=device)
    model.set_gravity((0.0, 0.0, 0.0))
    if flags is not None:
        model.particle_flags.assign(np.asarray(flags, dtype=np.int32))
    solver = SolverIVPSPH(model, config or SolverIVPSPH.Config(particle_length=0.01))
    state_in, state_out = model.state(), model.state()
    return model, solver, state_in, state_out


def prepare(model, solver, state, out):
    solver._x = state.particle_q
    solver.grid.build(solver._x, solver.smoothing_length)
    solver._precompute(out.sph.rho)


class TestIVPSPH(unittest.TestCase):
    def test_matrix_free_operator_matches_dense_system_and_cg(self):
        x = np.asarray([[0, 0, 0], [.008, 0, 0], [0, .009, 0], [0, 0, .007], [.006, .007, .008]],
                       dtype=np.float32)
        masses = np.asarray([.001, .0013, .0008, .0011, .0015], dtype=np.float32)
        model, solver, state, out = make_solver(x, masses, masks=[0, 0, 0, 1, 0], flags=[1, 1, 1, 1, 0])
        prepare(model, solver, state, out)
        dynamic_ids = [0, 1, 2]
        j_matrix = np.zeros((5, 15))
        h = solver.smoothing_length
        for i in dynamic_ids:
            for j in (0, 1, 2, 3):
                r = (x[i] - x[j]).astype(float)
                distance = np.linalg.norm(r)
                if distance == 0 or distance >= h:
                    continue
                grad = -45 / (np.pi * h**6) * (h - distance)**2 * r / distance
                j_matrix[i, 3*i:3*i+3] += masses[j] * grad
                if j in dynamic_ids:
                    j_matrix[i, 3*j:3*j+3] -= masses[j] * grad
        rng = np.random.default_rng(71)
        vector = rng.normal(size=(5, 3)).astype(np.float32)
        scalar = rng.normal(size=5).astype(np.float32)
        vector_wp = wp.array(vector, dtype=wp.vec3, device="cpu")
        scalar_wp = wp.array(scalar, dtype=float, device="cpu")
        solver._j(vector_wp, solver._j_work)
        np.testing.assert_allclose(solver._j_work.numpy(), j_matrix @ vector.ravel(), rtol=3e-6, atol=.01)
        solver._jt(scalar_wp, solver._product)
        np.testing.assert_allclose(solver._product.numpy().ravel(), solver.config.omega * j_matrix.T @ scalar,
                                   rtol=3e-6, atol=.03)
        inverse = np.repeat([1/masses[i] if i in dynamic_ids else 0 for i in range(5)], 3)
        expected_d = np.diag((j_matrix * inverse) @ j_matrix.T)
        np.testing.assert_allclose(solver._d_inv.numpy()[:3],
                                   1/(expected_d[:3] + solver.config.diagonal_epsilon), rtol=3e-6)
        active = np.asarray([1, 0, 1, 0, 0], dtype=np.float32)
        solver._active.assign(active)
        mass_diag = np.repeat([masses[i] if i in dynamic_ids else 0 for i in range(5)], 3)
        matrix = np.diag(mass_diag) + solver.config.omega * j_matrix.T @ np.diag(active * solver._d_inv.numpy()) @ j_matrix
        solver._apply_matrix(vector_wp, solver._product)
        np.testing.assert_allclose(solver._product.numpy().ravel(), matrix @ vector.ravel(), rtol=5e-6, atol=1e-8)
        indices = np.arange(9)
        self.assertGreater(np.linalg.eigvalsh(matrix[np.ix_(indices, indices)]).min(), 0)
        rhs = rng.normal(size=(5, 3)).astype(np.float32) * 1e-3
        rhs[3:] = 0
        solver._rhs.assign(rhs)
        solver._cg()
        expected = np.linalg.solve(matrix[np.ix_(indices, indices)], rhs.ravel()[indices])
        np.testing.assert_allclose(solver._solution.numpy().ravel()[indices], expected, rtol=5e-4, atol=2e-5)
        self.assertTrue(solver.last_cg_converged)

    def test_compression_converges_and_preserves_momentum(self):
        offsets = np.asarray([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]],
                             dtype=np.float32) * .002
        masses = np.asarray([.002, .0026, .0016, .0022], dtype=np.float32)
        config = SolverIVPSPH.Config(particle_length=.01, density_tolerance=1e-5,
                                    cg_relative_tolerance=1e-6)
        model, solver, state, out = make_solver(offsets, masses, config=config)
        solver.step(state, out, dt=.001)
        self.assertGreater(solver.density_error_history[0], .1)
        self.assertGreater(solver.last_outer_iterations, 0)
        self.assertLessEqual(solver.last_density_error, config.density_tolerance)
        self.assertLess(solver.last_density_error, solver.density_error_history[0] / 1000)
        velocity = out.particle_qd.numpy()
        np.testing.assert_allclose(np.sum(masses[:, None] * velocity, axis=0), 0.0, atol=3e-8)
        self.assertGreater(np.sum(velocity * offsets), 0)
        np.testing.assert_allclose(out.particle_q.numpy(), offsets + .001 * velocity, atol=1e-8)

    def test_neighbor_cache_grows_without_truncation(self):
        positions = np.asarray([[0, 0, 0], [.005, 0, 0], [0, .005, 0], [0, 0, .005]])
        config = SolverIVPSPH.Config(particle_length=.01, neighbor_capacity=1)
        model, solver, state, out = make_solver(positions, config=config)
        prepare(model, solver, state, out)
        self.assertGreaterEqual(solver._neighbor_capacity, 3)
        np.testing.assert_array_equal(solver._neighbor_count.numpy(), 3)
        for i, row in enumerate(solver._neighbor_ids.numpy().T):
            self.assertEqual(set(row[:3]), set(range(4)) - {i})
        vector = wp.array(np.random.default_rng(16).normal(size=(4, 3)), dtype=wp.vec3, device="cpu")
        solver._j(vector, solver._j_work)
        expected = solver._j_work.numpy().copy()
        other_model, other_solver, other_state, other_out = make_solver(positions)
        prepare(other_model, other_solver, other_state, other_out)
        other_solver._j(vector, other_solver._j_work)
        np.testing.assert_allclose(other_solver._j_work.numpy(), expected, rtol=3e-6, atol=.01)

    def test_free_fall_force_and_passthrough(self):
        model, solver, state, out = make_solver([[0, 0, .5], [.05, 0, .5]], masks=[0, 1])
        model.set_gravity((0, 0, -10))
        state.particle_f.assign(np.asarray([[.001, 0, 0], [0, 0, 0]], dtype=np.float32))
        solver.step(state, out, dt=.01)
        np.testing.assert_allclose(out.particle_qd.numpy(), [[.01, 0, -.1], [0, 0, 0]], atol=1e-7)
        np.testing.assert_array_equal(out.particle_q.numpy()[1], state.particle_q.numpy()[1])
        np.testing.assert_array_equal(out.particle_f.numpy(), state.particle_f.numpy())
        solver.step(out, state, dt=0)
        np.testing.assert_array_equal(state.particle_q.numpy(), out.particle_q.numpy())
        np.testing.assert_array_equal(state.sph.rho.numpy(), out.sph.rho.numpy())

    def test_empty_model_and_invalid_timestep(self):
        builder = newton.ModelBuilder()
        SolverIVPSPH.register_custom_attributes(builder)
        model = builder.finalize(device="cpu")
        solver = SolverIVPSPH(model)
        state_in, state_out = model.state(), model.state()
        solver.step(state_in, state_out, dt=.001)
        for dt in (-.001, float("nan"), float("inf")):
            with self.subTest(dt=dt), self.assertRaises(ValueError):
                solver.step(state_in, state_out, dt=dt)

    def test_boundary_density_and_gradient(self):
        config = SolverIVPSPH.Config(particle_length=.01, bound_lo=(0, 0, 0), bound_hi=(.1, .1, .1))
        model, solver, state, out = make_solver([[.005, .005, .005], [.015, .005, .005]], config=config)
        prepare(model, solver, state, out)
        density_with_walls = out.sph.rho.numpy().copy()
        gradient_with_walls = solver._self_grad.numpy().copy()
        vector = wp.array([[1, 2, 3], [-2, 1, 4]], dtype=wp.vec3, device="cpu")
        scalar = wp.array([.3, -.7], dtype=float, device="cpu")
        solver._j(vector, solver._j_work)
        solver._jt(scalar, solver._product)
        np.testing.assert_allclose(np.dot(solver._j_work.numpy(), scalar.numpy()),
                                   np.sum(vector.numpy()*solver._product.numpy())/config.omega, rtol=3e-6)
        boundary_x = solver.boundary_positions.numpy().astype(float)
        radii = np.linalg.norm(state.particle_q.numpy()[:, None, :] - boundary_x[None, :, :], axis=2)
        q = radii / solver.smoothing_length
        cubic = np.where(q <= .5, 6*q**3 - 6*q**2 + 1, 2*np.maximum(1-q, 0)**3)
        expected_density = solver.boundary_mass * 8/(np.pi * solver.smoothing_length**3) * cubic.sum(axis=1)
        solver.boundary_mass = 0
        prepare(model, solver, state, out)
        np.testing.assert_allclose(density_with_walls - out.sph.rho.numpy(), expected_density, rtol=3e-6)
        self.assertGreater(np.linalg.norm(gradient_with_walls - solver._self_grad.numpy()), 1000)
        shell, volume = sample_box_shell((0, 0, 0), (.1, .1, .1), .01, .02)
        self.assertEqual(len(np.unique(shell, axis=0)), len(shell))
        self.assertTrue(np.all(np.any((shell < 0) | (shell > .1), axis=1)))
        self.assertAlmostEqual(volume, 1e-6)

    def test_limits_report_nonconvergence(self):
        offsets = np.asarray([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) * .002
        config = SolverIVPSPH.Config(particle_length=.01, max_outer_iterations=1, density_tolerance=1e-8)
        _, solver, state, out = make_solver(offsets, masses=[.003]*4, config=config)
        with self.assertRaisesRegex(RuntimeError, "did not converge"):
            solver.step(state, out, dt=.001)
        self.assertFalse(solver.last_converged)

    def test_three_scenes_and_complete_frame(self):
        for preset in ("standard", "double", "tall"):
            with self.subTest(preset=preset):
                scene = make_scene(512, preset)
                sim = DamBreakSimulation(scene, "ivpsph", device="cpu")
                sim.step()
                sim.check_finite()
                self.assertEqual(sim.sim_time, 1/60)
                self.assertTrue(sim.metrics()["projection_converged"])
                positions = sim.state_0.particle_q.numpy()
                self.assertTrue(np.all(positions >= np.asarray(scene.spec.bound_lo)))
                self.assertTrue(np.all(positions <= np.asarray(scene.spec.bound_hi)))
                if preset == "double":
                    self.assertAlmostEqual(float(scene.positions[:, 0].mean()), 0, places=6)

    def test_options_reject_invalid_inputs(self):
        for preset in ("standard", "double", "tall"):
            with self.subTest(preset=preset), self.assertRaises(ValueError):
                make_scene(0, preset)
        for kwargs in ({"omega": 0}, {"density_tolerance": float("nan")},
                       {"max_cg_iterations": 0}, {"cg_relative_tolerance": -1},
                       {"bound_lo": (0, 0, 0)}, {"boundary_restitution": 2}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                make_solver([[0, 0, 0]], config=SolverIVPSPH.Config(**kwargs))
        with patch.object(sys, "argv", ["ivpsph.py", "--scene", "double", "--ivpsph-omega", "100"]):
            args = parse_args("ivpsph")
        self.assertEqual(args.ivpsph_omega, 100)
        self.assertEqual(args.scene, "double")
        for method, args in (("pbf", ["--ivpsph-omega", "10"]),
                             ("ivpsph", ["--ivpsph-density-tolerance", "nan"]),
                             ("ivpsph", ["--ivpsph-max-cg-iterations", "0"])):
            with patch.object(sys, "argv", ["run.py", *args]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args(method)

    def test_shared_cli_writes_the_selected_scene_and_projection_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            argv = ["run.py", "--solver", "ivpsph", "--scene", "double", "--particles", "512",
                    "--frames", "2", "--metrics-every", "1", "--device", "cpu", "--no-viewer",
                    "--no-surface", "--output-dir", directory, "--ivpsph-omega", "15",
                    "--ivpsph-no-cuda-graph", "--ivpsph-cg-relative-tolerance", "0.01"]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                main()
            report = json.loads((Path(directory) / "run.json").read_text())
            with (Path(directory) / "metrics.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(report["scene"]["name"], "double")
        self.assertEqual(report["simulation"]["method"], "ivpsph")
        config = report["simulation"]["config"]
        self.assertEqual(config["omega"], 15)
        self.assertEqual(config["cg_relative_tolerance"], .01)
        self.assertFalse(config["use_cuda_graph"])
        self.assertEqual(report["simulation_seconds"], 2/60)
        self.assertEqual([row["frame"] for row in rows], ["0", "1", "2"])
        for row in rows[1:]:
            self.assertEqual(row["projection_converged"], "True")
            self.assertEqual(row["projection_cg_converged"], "True")
            self.assertLessEqual(float(row["predicted_density_error"]), config["density_tolerance"])
        self.assertEqual(float(rows[-1]["predicted_density_error"]),
                         report["final_metrics"]["predicted_density_error"])

    def test_cfl_substeps_share_time_without_a_short_tail(self):
        sim = DamBreakSimulation(make_scene(512), "ivpsph", device="cpu")
        limit = .003
        sim._cfl_maxima = lambda: (.4 * sim.solver.smoothing_length / limit, 0)
        steps = []
        sim._substep = steps.append
        sim.step()
        self.assertAlmostEqual(sum(steps), sim.frame_dt)
        self.assertLessEqual(max(steps), limit)
        self.assertLessEqual(max(steps)/min(steps), 2)

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA device unavailable")
    def test_cuda_matches_cpu_on_compressed_fluid(self):
        offsets = np.asarray([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) * .002
        results = []
        for device in ("cpu", "cuda:0"):
            _, solver, state, out = make_solver(offsets, masses=[.002]*4, device=device)
            solver.step(state, out, dt=.001)
            self.assertTrue(solver.last_converged)
            self.assertIs(type(solver.last_cg_converged), bool)
            json.dumps({"cg_converged": solver.last_cg_converged, "residual": solver.last_cg_residual})
            results.append((out.particle_q.numpy(), out.particle_qd.numpy()))
        for cpu, cuda in zip(*results):
            np.testing.assert_allclose(cpu, cuda, rtol=5e-4, atol=1e-6)

    @unittest.skipUnless(wp.is_cuda_available() and wp.is_conditional_graph_supported(),
                         "CUDA conditional graphs unavailable")
    def test_cuda_graph_tracks_constraints_cache_growth_and_stiffness(self):
        positions = np.asarray([[0, 0, .5], [.005, 0, .5], [.08, 0, .5], [.085, 0, .5], [.16, 0, .5]])
        solvers = [make_solver(positions, config=SolverIVPSPH.Config(
            particle_length=.01, neighbor_capacity=1, cg_relative_tolerance=1e-5), device=device)
            for device in ("cpu", "cuda:0")]
        rhs = np.random.default_rng(51).normal(size=(5, 3)).astype(np.float32) * .001
        previous_graph = None
        for phase in range(4):
            solutions = []
            for model, solver, state, out in solvers:
                if phase == 3:
                    state.particle_q.assign(np.asarray([[0, 0, .5], [.005, 0, .5], [0, .005, .5],
                                                        [0, 0, .505], [.005, .005, .505]], dtype=np.float32))
                solver.config.omega = 30. if phase >= 2 else 10.
                prepare(model, solver, state, out)
                solver._active.assign(np.asarray([1, 0, 1, 0, 1] if phase == 0 else [0, 1, 0, 1, 0],
                                                dtype=np.float32))
                solver._rhs.assign(rhs)
                solver._cg()
                self.assertTrue(solver.last_cg_converged)
                solutions.append(solver._solution.numpy())
            np.testing.assert_allclose(*solutions, rtol=5e-4, atol=2e-5)
            graph = solvers[1][1]._cg_graph
            if phase == 1:
                self.assertIs(graph, previous_graph)
            elif phase > 1:
                self.assertIsNot(graph, previous_graph)
            previous_graph = graph

    def test_cfl_uses_support_radius_and_remains_bounded(self):
        sim = DamBreakSimulation(make_scene(512), "ivpsph", device="cpu", ivpsph_cfl_factor=.3)
        speed = 30.
        limit = .3 * sim.solver.smoothing_length / speed
        sim._cfl_maxima = lambda: (speed, 0.)
        steps = []
        sim._substep = steps.append
        sim.step()
        self.assertLessEqual(max(steps), limit)
        self.assertAlmostEqual(sum(steps), sim.frame_dt)
        for factor in (0., 1.1, float("nan")):
            with self.subTest(factor=factor), self.assertRaises(ValueError):
                DamBreakSimulation(make_scene(16), "ivpsph", device="cpu", ivpsph_cfl_factor=factor)

    def test_cfl_roundoff_does_not_add_an_extra_base_substep(self):
        sim = DamBreakSimulation(make_scene(16), "ivpsph", device="cpu")
        sim._cfl_maxima = lambda: (0., 0.)
        for count in (1, 2, 3, 4, 5, 7, 8, 16):
            with self.subTest(count=count):
                sim.substeps = count
                steps = []
                sim._substep = steps.append
                sim.step()
                self.assertEqual(len(steps), count)
                self.assertAlmostEqual(sum(steps), sim.frame_dt)
                self.assertAlmostEqual(max(steps), sim.frame_dt / count)

    @unittest.skipUnless(wp.is_cuda_available() and wp.is_conditional_graph_supported(), "CUDA graphs unavailable")
    def test_batched_cg_matches_native_and_respects_iteration_cap(self):
        positions = [[0, 0, 0], [.008, 0, 0], [0, .009, 0], [0, 0, .007], [.006, .007, .008]]
        model, solver, state, out = make_solver(positions, device="cuda:0")
        prepare(model, solver, state, out)
        solver._active.assign(np.asarray([1, 0, 1, 1, 0], dtype=np.float32))
        rhs = np.random.default_rng(60).normal(size=(5, 3)).astype(np.float32) * .001
        solver._rhs.assign(rhs)
        solver._cg_cuda()
        expected = solver._solution.numpy().copy()
        with wp.ScopedCapture(device=model.device) as capture:
            count, rr, threshold = solver._record_batched_cg()
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(solver._solution.numpy(), expected, rtol=5e-4, atol=2e-5)
        self.assertLessEqual(float(rr.numpy()[0]), float(threshold.numpy()[0]))
        solver._apply_matrix(solver._solution, solver._product)
        true_residual = np.linalg.norm(solver._product.numpy() - rhs) / np.linalg.norm(rhs)
        self.assertLess(true_residual, 2e-4)
        for limit in (1, 2, 3, 7):
            solver.config.max_cg_iterations = limit
            with wp.ScopedCapture(device=model.device) as limited:
                count, _, _ = solver._record_batched_cg()
            wp.capture_launch(limited.graph)
            self.assertLessEqual(int(count.numpy()[0]), limit)
            self.assertTrue(np.isfinite(solver._solution.numpy()).all())
        solver._rhs.zero_()
        wp.capture_launch(limited.graph)
        self.assertEqual(int(count.numpy()[0]), 0)
        np.testing.assert_array_equal(solver._solution.numpy(), 0.)

    @unittest.skipUnless(wp.is_cuda_available() and wp.is_conditional_graph_supported(), "CUDA graphs unavailable")
    def test_projection_graph_tracks_state_buffers_and_parameters(self):
        positions = np.asarray([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) * .002
        cases = [make_solver(positions, masses=[.002]*4, device="cuda:0",
                             config=SolverIVPSPH.Config(particle_length=.01, use_cuda_graph=enabled,
                                                        density_tolerance=1e-5, cg_relative_tolerance=1e-5))
                 for enabled in (False, True)]
        for phase in range(5):
            results = []
            for model, solver, state_in, state_out in cases:
                state_in.particle_q.assign(positions * (1. + .01*phase))
                state_in.particle_qd.zero_()
                solver.config.omega = 10. if phase < 2 else 30.
                solver.config.cg_batch_size = 2 if phase < 3 else 4
                solver.config.max_outer_iterations = 80 if phase == 4 else 50
                solver.step(state_in, state_out, dt=.001)
                self.assertTrue(solver.last_converged)
                self.assertTrue(solver.last_cg_converged)
                self.assertEqual(len(solver.density_error_history), solver.last_outer_iterations + 1)
                self.assertEqual(sum(solver.cg_iteration_history), solver.last_cg_iterations)
                json.dumps(dict(converged=solver.last_converged, cg=solver.last_cg_converged))
                results.append(state_out.particle_qd.numpy())
            np.testing.assert_allclose(*results, rtol=8e-4, atol=2e-4)
            cases = [(m, s, b, a) for m, s, a, b in cases]

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA device unavailable")
    def test_surface_graph_matches_uncaptured_and_keeps_updating(self):
        try:
            from newton.geometry import ParticleSurface  # noqa: F401
        except ImportError:
            self.skipTest("ParticleSurface requires Newton 1.6+")
        from examples.dam_break.surface import SurfaceOutput
        sim = DamBreakSimulation(make_scene(512), "ivpsph", device="cuda:0")
        options = dict(no_surface=False, usd=None, surface_voxel_size=.04,
                       surface_max_grid_cells=250000, no_anisotropic=False, water_opacity=.35)
        captured = SurfaceOutput(sim, SimpleNamespace(**options, surface_cuda_graph=True))
        reference = SurfaceOutput(sim, SimpleNamespace(**options, surface_cuda_graph=False))
        for _ in range(3):
            for output in (captured, reference):
                arrays = output.extract()
                self.assertIsNotNone(arrays[0])
                self.assertTrue(np.isfinite(arrays[0].numpy()).all())
            a, ia, na = captured.last_arrays
            b, ib, nb = reference.last_arrays
            self.assertEqual(a.shape, b.shape)
            self.assertEqual(ia.shape, ib.shape)
            np.testing.assert_allclose(np.sort(a.numpy(), axis=0), np.sort(b.numpy(), axis=0), atol=3e-5)
            self.assertTrue(np.isfinite(na.numpy()).all() and np.isfinite(nb.numpy()).all())
            positions = sim.state_0.particle_q.numpy()
            positions[:, 0] += .04
            sim.state_1.particle_q.assign(positions)
            sim.state_0, sim.state_1 = sim.state_1, sim.state_0
            sim.frame += 1
        self.assertEqual(captured.extraction_count, 3)
        self.assertEqual(len(captured._cuda_graphs), 2)


if __name__ == "__main__":
    unittest.main()
