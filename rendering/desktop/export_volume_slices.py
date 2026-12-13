"""Export every slice of a 3D .npy volume along a chosen axis.

Output layout:
    <out_dir>/images/slice_<i>.png   grayscale images
    <out_dir>/numpy/slice_<i>.npy    raw 2D arrays
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

DEFAULT_VOLUME = r"D:\Mphil\Dataset\P250\data.npy"
DEFAULT_OUT_DIR = r"D:\Mphil\Dataset\P250_slices"


def export_slices(volume_path, out_dir, axis=1):
    volume = np.load(volume_path)
    print(f"Loaded {volume_path} with shape {volume.shape}")

    out_dir = Path(out_dir)
    images_dir = out_dir / "images"
    arrays_dir = out_dir / "numpy"
    images_dir.mkdir(parents=True, exist_ok=True)
    arrays_dir.mkdir(parents=True, exist_ok=True)

    for i in range(volume.shape[axis]):
        slice_2d = np.take(volume, i, axis=axis)
        plt.imsave(images_dir / f"slice_{i}.png", slice_2d, cmap="gray")
        np.save(arrays_dir / f"slice_{i}.npy", slice_2d)

    print(f"Saved {volume.shape[axis]} slices to {images_dir} (PNG) and {arrays_dir} (NPY)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume", default=DEFAULT_VOLUME, help="Path to input .npy volume")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Directory for output PNGs")
    parser.add_argument("--axis", type=int, default=1, help="Axis to slice along (default: 1)")
    args = parser.parse_args()
    export_slices(args.volume, args.out_dir, args.axis)


if __name__ == "__main__":
    main()
