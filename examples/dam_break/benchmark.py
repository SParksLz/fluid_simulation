"""Synchronized solver/display timings; run each comparison in a fresh process."""

import argparse
from dataclasses import asdict, fields
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import newton
import numpy as np
import warp as wp

from examples.dam_break.guides import height_guides
from examples.dam_break.run import positive_float, positive_int
from examples.dam_break.scene import SCENE_PRESETS, make_scene
from examples.dam_break.simulation import DamBreakSimulation, SOLVERS
from examples.dam_break.surface import SurfaceOutput, tank_edges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=SOLVERS, default="pbf")
    parser.add_argument("--particles", type=positive_int, default=400000)
    parser.add_argument("--substeps", type=positive_int, default=4)
    parser.add_argument("--scene", choices=SCENE_PRESETS, default="standard")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--with-ui", action="store_true", help="Include the actual ViewerGL ImGui interface")
    parser.add_argument("--baseline", action="store_true", help="Original CPU uploads and every-frame statistics")
    parser.add_argument("--reference-pbf", type=Path, help="Optional original solver source for PBF comparison")
    parser.add_argument("--reference-ivpsph", type=Path, help="Optional IVPSPH source for a before/after comparison")
    parser.add_argument("--surface", action="store_true", help="Measure the shared surface reconstruction and mesh display")
    parser.add_argument("--surface-voxel-size", type=positive_float, default=.007)
    parser.add_argument("--surface-max-grid-cells", type=positive_int, default=None)
    parser.add_argument("--no-surface-cuda-graph", action="store_true")
    parser.add_argument("--synchronized-phases", action="store_true",
                        help="Insert GPU fences around each phase for attribution; total FPS always times the complete frame")
    parser.add_argument("--ivpsph-cfl-factor", type=float, default=.4)
    parser.add_argument("--ivpsph-cg-relative-tolerance", type=float, default=1e-4)
    parser.add_argument("--ivpsph-cg-batch-size", type=int, default=4)
    parser.add_argument("--ivpsph-omega", type=float, default=10.)
    parser.add_argument("--ivpsph-no-cuda-graph", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output/performance/benchmark.json")
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--target-fps", type=positive_float, default=None,
                        help="Fail after writing the report if complete-frame average FPS is below this target")
    args = parser.parse_args()
    if args.frames <= args.warmup or args.warmup < 0:
        parser.error("--frames must exceed a nonnegative --warmup")
    scene = make_scene(args.particles, args.scene)
    sim = DamBreakSimulation(scene, args.solver, substeps=args.substeps, ivpsph_cfl_factor=args.ivpsph_cfl_factor,
                             ivpsph_cg_relative_tolerance=args.ivpsph_cg_relative_tolerance,
                             ivpsph_cg_batch_size=args.ivpsph_cg_batch_size,
                             ivpsph_omega=args.ivpsph_omega,
                             ivpsph_use_cuda_graph=not args.ivpsph_no_cuda_graph)
    if args.reference_pbf:
        if args.solver != "pbf":
            parser.error("--reference-pbf only applies to PBF")
        spec = importlib.util.spec_from_file_location("dam_break_pbf_reference", args.reference_pbf.resolve())
        reference = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = reference
        spec.loader.exec_module(reference)
        sim.solver = reference.SolverPBF(sim.model, reference.SolverPBF.PbfConfig(**asdict(sim.solver.config)))
    if args.reference_ivpsph:
        if args.solver != "ivpsph":
            parser.error("--reference-ivpsph only applies to IVPSPH")
        name = "solver.sph.ivpsph_benchmark_reference"
        spec = importlib.util.spec_from_file_location(name, args.reference_ivpsph.resolve())
        reference = importlib.util.module_from_spec(spec)
        sys.modules[name] = reference
        spec.loader.exec_module(reference)
        keys = {field.name for field in fields(reference.SolverIVPSPH.Config)}
        config = {key: value for key, value in asdict(sim.solver.config).items() if key in keys}
        sim.solver = reference.SolverIVPSPH(sim.model, reference.SolverIVPSPH.Config(**config))
    surface = SurfaceOutput(sim, SimpleNamespace(
        no_surface=False, usd=None, surface_voxel_size=args.surface_voxel_size,
        surface_max_grid_cells=args.surface_max_grid_cells, no_anisotropic=False, water_opacity=.35,
        surface_cuda_graph=not args.no_surface_cuda_graph,
    )) if args.surface else None
    flags = newton.viewer.ViewerGL.CudaInterop.DYNAMIC_MESH
    if not args.baseline:
        flags |= newton.viewer.ViewerGL.CudaInterop.POINTS
    viewer = newton.viewer.ViewerGL(headless=not args.with_ui, width=args.width, height=args.height,
                                    paused=False, enable_cuda_interop=flags)
    viewer.set_model(sim.model)
    viewer.show_particles = False
    if args.with_ui:
        def height_panel(imgui):
            imgui.text(f"Rest-volume water height: {scene.ideal_height:.4f} m")
            imgui.text("100%: rest volume (orange)")
            imgui.text("90% / 80%: 10% / 20% volume reduction")
            imgui.text("Vertical ticks: 0.1 m")
            imgui.text("Compare settled water; waves change local height.")
        viewer.register_ui_callback(height_panel, position="panel")
    scale = max(1., (scene.spec.bound_hi[2] - scene.spec.bound_lo[2]) / 1.2)
    viewer.set_camera(wp.vec3(0.0, -2.6 * scale, .70 * scale), -.18, 90.)
    starts, ends = tank_edges(scene.spec)
    starts, ends = (wp.array(x, dtype=wp.vec3, device=sim.model.device) for x in (starts, ends))
    guides = [(g, wp.array(g.starts, dtype=wp.vec3, device=sim.model.device),
               wp.array(g.ends, dtype=wp.vec3, device=sim.model.device)) for g in height_guides(scene)]
    colors = wp.full(scene.count, wp.vec3(0.25, 0.55, 0.95), dtype=wp.vec3, device=sim.model.device)

    def sync():
        wp.synchronize_device(sim.model.device)
        viewer.renderer.gl.glFinish()

    def measure(fn):
        if args.synchronized_phases:
            sync()
        started = time.perf_counter()
        fn()
        if args.synchronized_phases:
            sync()
        return (time.perf_counter() - started) * 1000.0

    rows = []
    mesh = None
    guides_uploaded = False
    try:
        for frame in range(args.frames):
            sync()
            frame_started = time.perf_counter()
            row = {"solve_ms": measure(sim.step)}

            def stats():
                if args.baseline:
                    sim.metrics()
                else:
                    sim.check_finite()
                    if sim.frame % 10 == 0 or frame == args.frames - 1:
                        sim.metrics()

            row["diagnostics_ms"] = measure(stats)
            if surface is not None:
                def extract_surface():
                    nonlocal mesh
                    mesh = surface.extract()
                row["surface_ms"] = measure(extract_surface)
            viewer.begin_frame(sim.sim_time)

            def upload():
                nonlocal guides_uploaded
                if not guides_uploaded:
                    viewer.log_lines("/tank", starts, ends, colors=(0.55, 0.55, 0.60), width=0.004)
                    for guide, a, b in guides:
                        viewer.log_lines(f"/height/{guide.name}", a, b, colors=guide.color, width=guide.width)
                    guides_uploaded = True
                if surface is None:
                    viewer.log_points("/particles", sim.state_0.particle_q, sim.model.particle_radius,
                                      colors=colors if args.baseline or frame == 0 else None)
                elif mesh[0] is not None and mesh[0].shape[0] > 0:
                    viewer.log_mesh("/surface", *mesh, dynamic=True, color=(.12, .42, .65),
                                    roughness=.08, metallic=0., opacity=.35)

            row["upload_ms"] = measure(upload)
            row["draw_ms"] = measure(viewer.end_frame)
            sync()
            row["frame_ms"] = (time.perf_counter() - frame_started) * 1000.
            row["substeps"] = sim.last_substeps
            row["frame"] = sim.frame
            if args.solver == "ivpsph":
                row["last_substep_outer_iterations"] = sim.solver.last_outer_iterations
                row["last_substep_cg_iterations"] = sim.solver.last_cg_iterations
                row["last_substep_density_error"] = sim.solver.last_density_error
                row["last_substep_converged"] = sim.solver.last_converged
                row["last_substep_cg_converged"] = sim.solver.last_cg_converged
            if frame >= args.warmup:
                rows.append(row)
            print(f"frame {sim.frame}: solve={row['solve_ms']:.2f} ms, "
                  f"surface={row.get('surface_ms', 0):.2f} ms, substeps={sim.last_substeps}", flush=True)
        pixels = viewer.get_frame().numpy()
        rgb = pixels.astype(np.int16)
        blue_pixels = int(np.sum((rgb[:, :, 2] > rgb[:, :, 0] + 20) & (rgb[:, :, 2] > 50)))
        if blue_pixels < 1000:
            raise RuntimeError("Particle image missing; do not use these display timings")
        if args.screenshot:
            from PIL import Image
            args.screenshot.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels).save(args.screenshot)
        mean = {key: float(np.mean([row[key] for row in rows])) for key in rows[0] if key.endswith("_ms")}
        mean["total_ms"] = mean["frame_ms"]
        mean["fps"] = 1000.0 / mean["total_ms"]
        latency = np.asarray([row["frame_ms"] for row in rows])
        report = dict(method="Complete simulation + diagnostics + surface + upload + draw; GPU fence at frame end",
                      synchronized_phases=args.synchronized_phases,
                      ui=args.with_ui,
                      target_fps=args.target_fps,
                      target_met=args.target_fps is None or mean["fps"] >= args.target_fps,
                      phase_timings=("GPU-fenced" if args.synchronized_phases else "CPU wall times; GPU work may cross phase boundaries"),
                      particles=scene.count, scene=args.scene, resolution=[args.width, args.height], surface=args.surface,
                      framebuffer_resolution=list(viewer.renderer.window.get_framebuffer_size()),
                      offscreen=bool(os.environ.get("PYGLET_HEADLESS")),
                      completed_frames=sim.frame, simulation_seconds=sim.sim_time,
                      surface_reconstructions=surface.extraction_count if surface is not None else 0,
                      surface_settings=surface.report() if surface is not None else None,
                      frame_latency_ms=dict(p50=float(np.percentile(latency, 50)), p95=float(np.percentile(latency, 95)),
                                            p99=float(np.percentile(latency, 99)), maximum=float(latency.max())),
                      physics=sim.report(), measured_frames=len(rows), warmup_frames=args.warmup,
                      baseline=args.baseline, reference_pbf=str(args.reference_pbf),
                      reference_ivpsph=str(args.reference_ivpsph),
                      rendered_blue_pixels=blue_pixels, mean=mean, frame_timings=rows,
                      environment=dict(python=sys.version.split()[0], newton=newton.__version__,
                                       warp=wp.__version__, device=str(sim.model.device)))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(mean, indent=2), flush=True)
        if args.target_fps is not None and mean["fps"] < args.target_fps:
            raise SystemExit(f"Target missed: {mean['fps']:.2f} FPS < {args.target_fps:g} FPS")
    finally:
        if surface is not None:
            surface.close()
        viewer.close()


if __name__ == "__main__":
    main()
