"""Read NumPy scalar metadata in a verified historical Square optimizer snapshot."""

import runpy
import sys
from pathlib import Path

import numpy as np
import torch
from numpy.core.multiarray import scalar


def main():
    # Older contracts serialized scalar learning rates through pickle. Keep the
    # restricted weights-only reader and allow only the needed NumPy types.
    types = [scalar, np.dtype, *(type(np.dtype(dtype)) for dtype in (np.float64, np.float32, np.int64))]
    entry = Path(__file__).with_name("square_continue_matched.py")
    sys.argv[0] = str(entry)
    with torch.serialization.safe_globals(types):
        runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
