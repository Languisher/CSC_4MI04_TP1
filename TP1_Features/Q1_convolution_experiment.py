import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def direct_convolution_replicate(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Compute a 3x3 convolution with explicit Python loops and replicated borders."""
    h, w = image.shape
    padded = cv2.copyMakeBorder(image, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    output = np.empty_like(image, dtype=np.float64)

    for y in range(h):
        for x in range(w):
            patch = padded[y : y + 3, x : x + 3]
            output[y, x] = float(np.sum(patch * kernel))

    return np.clip(output, 0.0, 255.0)


def run_q1() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    image_path = root_dir / "Image_Pairs" / "FlowerGarden2.png"
    output_dir = root_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = image.astype(np.float64)
    h, w = image.shape

    kernel = np.array(
        [
            [0.0, -1.0, 0.0],
            [-1.0, 5.0, -1.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )

    t0 = time.perf_counter()
    direct = direct_convolution_replicate(image, kernel)
    t1 = time.perf_counter()

    opencv = cv2.filter2D(
        image,
        ddepth=-1,
        kernel=kernel,
        borderType=cv2.BORDER_REPLICATE,
    )
    opencv = np.clip(opencv, 0.0, 255.0)
    t2 = time.perf_counter()

    diff = np.abs(direct - opencv)

    print("Q1 - Convolution experiment")
    print(f"Image size: {h} rows x {w} columns")
    print(f"Direct 2D scan time: {t1 - t0:.6f} s")
    print(f"OpenCV filter2D time: {t2 - t1:.6f} s")
    print(f"Speedup (direct/filter2D): {(t1 - t0) / (t2 - t1):.2f}x")
    print(f"Max absolute difference: {diff.max():.6f}")
    print(f"Mean absolute difference: {diff.mean():.6f}")

    print("\nFunction notes:")
    print("- cv2.imread(path, cv2.IMREAD_GRAYSCALE): loads an image as a single-channel grayscale array.")
    print("- cv2.copyMakeBorder(..., cv2.BORDER_REPLICATE): creates padding by repeating edge pixels.")
    print("- cv2.filter2D(src, ddepth, kernel): applies convolution in optimized C/C++ code.")
    print("- plt.imshow(...): displays an array as an image; for grayscale, use cmap='gray'.")

    figure_path = output_dir / "q1_convolution_comparison.png"
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Input")
    axes[0].axis("off")

    axes[1].imshow(direct, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Direct 2D scan")
    axes[1].axis("off")

    im = axes[2].imshow(diff, cmap="inferno")
    axes[2].set_title("|Direct - filter2D|")
    axes[2].axis("off")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)
    print(f"Saved figure: {figure_path}")


if __name__ == "__main__":
    run_q1()
