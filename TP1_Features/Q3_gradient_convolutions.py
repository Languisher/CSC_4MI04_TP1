from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def run_q3() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    image_path = root_dir / "Image_Pairs" / "FlowerGarden2.png"
    output_dir = root_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    image_f = image.astype(np.float64)
    h, w = image_f.shape

    # Central-difference kernels that approximate first derivatives.
    kx = np.array([[-0.5, 0.0, 0.5]], dtype=np.float64)
    ky = np.array([[-0.5], [0.0], [0.5]], dtype=np.float64)

    ix = cv2.filter2D(image_f, ddepth=-1, kernel=kx, borderType=cv2.BORDER_REPLICATE)
    iy = cv2.filter2D(image_f, ddepth=-1, kernel=ky, borderType=cv2.BORDER_REPLICATE)
    grad_norm = np.sqrt(ix**2 + iy**2)

    print("Q3 - Gradient components by convolution")
    print(f"Image size: {h} rows x {w} columns")
    print("Derivative kernels:")
    print("kx =", kx)
    print("ky =")
    print(ky)
    print(f"Ix stats -> min: {ix.min():.3f}, max: {ix.max():.3f}, mean: {ix.mean():.3f}")
    print(f"Iy stats -> min: {iy.min():.3f}, max: {iy.max():.3f}, mean: {iy.mean():.3f}")
    print(
        f"||grad|| stats -> min: {grad_norm.min():.3f}, max: {grad_norm.max():.3f}, mean: {grad_norm.mean():.3f}"
    )

    print("\nDisplay precautions (important):")
    print("1. Keep gradients in float (float64/float32). Do not cast Ix/Iy to uint8.")
    print("2. Ix and Iy contain negative and positive values, so use a diverging colormap.")
    print("3. Use symmetric limits around 0 (vmin=-M, vmax=M) to show both signs fairly.")
    print("4. If displaying with OpenCV, normalize/shift first (for example add 128 after scaling).")

    m = max(np.abs(ix).max(), np.abs(iy).max())

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes[0, 0].imshow(image_f, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("Original")
    axes[0, 0].axis("off")

    im_ix = axes[0, 1].imshow(ix, cmap="seismic", vmin=-m, vmax=m)
    axes[0, 1].set_title("Ix (signed)")
    axes[0, 1].axis("off")
    fig.colorbar(im_ix, ax=axes[0, 1], fraction=0.046, pad=0.04)

    im_iy = axes[1, 0].imshow(iy, cmap="seismic", vmin=-m, vmax=m)
    axes[1, 0].set_title("Iy (signed)")
    axes[1, 0].axis("off")
    fig.colorbar(im_iy, ax=axes[1, 0], fraction=0.046, pad=0.04)

    im_g = axes[1, 1].imshow(grad_norm, cmap="magma")
    axes[1, 1].set_title("||grad|| = sqrt(Ix^2 + Iy^2)")
    axes[1, 1].axis("off")
    fig.colorbar(im_g, ax=axes[1, 1], fraction=0.046, pad=0.04)

    fig.tight_layout()
    figure_path = output_dir / "q3_gradient_components.png"
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)

    print(f"Saved figure: {figure_path}")


if __name__ == "__main__":
    run_q3()
