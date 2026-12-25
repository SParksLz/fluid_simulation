"""IVPSPH preview: 50k particles, 720p surface, relaxed inner CG tolerance 0.1."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.dam_break.run import main

if __name__ == "__main__":
    main("ivpsph", defaults={
        "particles": 50000,
        "surface_voxel_size": .012,
        "ivpsph_omega": 20.,
        "ivpsph_cg_relative_tolerance": .1,
        "ivpsph_cg_batch_size": 2,
        "width": 1280,
        "height": 720,
        "output_dir": Path(__file__).parent / "output" / "ivpsph_preview",
    })
