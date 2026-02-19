from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def run_q2() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    image_path = root_dir / "Image_Pairs" / "FlowerGarden2.png"
    output_dir = root_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    image_f = image.astype(np.float64)

    sharpen_kernel = np.array(
        [
            [0.0, -1.0, 0.0],
            [-1.0, 5.0, -1.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )

    laplacian_kernel = np.array(
        [
            [0.0, -1.0, 0.0],
            [-1.0, 4.0, -1.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )

    sharpened = cv2.filter2D(image_f, -1, sharpen_kernel, borderType=cv2.BORDER_REPLICATE)
    sharpened = np.clip(sharpened, 0.0, 255.0)

    original_grad_x = cv2.Sobel(image_f, cv2.CV_64F, 1, 0, ksize=3)
    original_grad_y = cv2.Sobel(image_f, cv2.CV_64F, 0, 1, ksize=3)
    sharpened_grad_x = cv2.Sobel(sharpened, cv2.CV_64F, 1, 0, ksize=3)
    sharpened_grad_y = cv2.Sobel(sharpened, cv2.CV_64F, 0, 1, ksize=3)

    original_grad_mag = np.sqrt(original_grad_x**2 + original_grad_y**2)
    sharpened_grad_mag = np.sqrt(sharpened_grad_x**2 + sharpened_grad_y**2)

    flat_patch = np.full((3, 3), 100.0)
    edge_patch = np.array(
        [
            [100.0, 100.0, 100.0],
            [100.0, 150.0, 150.0],
            [100.0, 150.0, 150.0],
        ]
    )

    flat_center_after = float(np.sum(flat_patch * sharpen_kernel))
    edge_center_after = float(np.sum(edge_patch * sharpen_kernel))

    print("Q2 - Why this convolution kernel enhances contrast")
    print("Sharpen kernel:")
    print(sharpen_kernel)
    print()

    print("Key decomposition:")
    print("sharpen_kernel = identity + Laplacian")
    print("identity keeps the base image; Laplacian boosts local intensity changes.")
    print()

    print(f"Kernel sum = {sharpen_kernel.sum():.1f} (equal to 1)")
    print("This preserves constant-intensity regions globally.")
    print()

    print("Patch-level evidence:")
    print(f"Flat patch center (input 100) -> output {flat_center_after:.1f}")
    print(f"Edge patch center (input 150) -> output {edge_center_after:.1f}")
    print("At edges, the center can become larger than neighbors: contrast increases.")
    print()

    print("Image-level evidence:")
    print(f"Mean gradient magnitude (original):  {original_grad_mag.mean():.3f}")
    print(f"Mean gradient magnitude (sharpened): {sharpened_grad_mag.mean():.3f}")
    print(
        f"Gradient ratio (sharpened/original): {sharpened_grad_mag.mean() / original_grad_mag.mean():.3f}"
    )

    figure_path = output_dir / "q2_sharpening_explanation.png"
    diff = np.clip(sharpened - image_f + 127.0, 0.0, 255.0)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].imshow(image_f, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(sharpened, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("After Sharpen Kernel")
    axes[1].axis("off")

    axes[2].imshow(diff, cmap="gray", vmin=0, vmax=255)
    axes[2].set_title("(Sharpened - Original) + 127")
    axes[2].axis("off")

    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)

    print(f"Saved figure: {figure_path}")


if __name__ == "__main__":
    run_q2()
