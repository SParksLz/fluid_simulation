"""A tall narrow IVPSPH column collapses into a taller tank."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.dam_break.run import main

if __name__ == "__main__":
    main("ivpsph", "tall")
