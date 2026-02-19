from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def run_harris_q4() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    gray_path = root_dir / "Image_Pairs" / "Graffiti0.png"
    color_path = root_dir / "Image_Pairs" / "Graffiti0.png"
    output_dir = root_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(gray_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Image not found: {gray_path}")
    img = np.float64(img)

    h, w = img.shape
    print(f"Image size: {h} rows x {w} columns")
    print(f"Image dtype: {img.dtype}")

    # Fixed-size window W and Harris parameters (single scale).
    window_size = 5
    harris_k = 0.04

    t1 = cv2.getTickCount()

    # First-order derivatives Ix and Iy.
    ix = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    iy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)

    # Entries of the second-moment matrix M, averaged over W.
    ixx = cv2.boxFilter(ix * ix, ddepth=-1, ksize=(window_size, window_size), normalize=True)
    iyy = cv2.boxFilter(iy * iy, ddepth=-1, ksize=(window_size, window_size), normalize=True)
    ixy = cv2.boxFilter(ix * iy, ddepth=-1, ksize=(window_size, window_size), normalize=True)

    # Harris response: Theta = det(M) - k * trace(M)^2.
    theta = (ixx * iyy - ixy * ixy) - harris_k * (ixx + iyy) ** 2

    # Compute local maxima + threshold (given code logic).
    theta_maxloc = theta.copy()
    d_maxloc = 3
    relative_threshold = 0.01
    se = np.ones((d_maxloc, d_maxloc), np.uint8)
    theta_dil = cv2.dilate(theta, se)

    # Keep pixels equal to neighborhood maximum (ties are kept).
    theta_maxloc[theta < theta_dil] = 0.0
    theta_maxloc[theta < relative_threshold * theta.max()] = 0.0

    t2 = cv2.getTickCount()
    elapsed = (t2 - t1) / cv2.getTickFrequency()
    print(f"Harris computation time: {elapsed:.6f} s")
    print(f"Cycles per pixel: {(t2 - t1) / (h * w):.3f} cpp")
    print(f"Detected points: {int(np.count_nonzero(theta_maxloc))}")

    print("\nWhy dilation gives local maxima:")
    print("- cv2.dilate(theta, se) replaces each pixel by the maximum of theta in its neighborhood.")
    print("- If theta(y,x) is strictly smaller than that local maximum, it cannot be a local maximum.")
    print("- The test theta < theta_dil removes those non-maxima; surviving pixels are local maxima candidates.")
    print("- A relative threshold then removes weak responses.")

    # Visualization
    se_cross = np.uint8(
        [
            [1, 0, 0, 0, 1],
            [0, 1, 0, 1, 0],
            [0, 0, 1, 0, 0],
            [0, 1, 0, 1, 0],
            [1, 0, 0, 0, 1],
        ]
    )
    theta_ml_dil = cv2.dilate(theta_maxloc, se_cross)

    img_color_bgr = cv2.imread(str(color_path), cv2.IMREAD_COLOR)
    if img_color_bgr is None:
        raise FileNotFoundError(f"Image not found: {color_path}")
    img_points_bgr = img_color_bgr.copy()
    img_points_bgr[theta_ml_dil > 0] = [0, 0, 255]
    img_points_rgb = cv2.cvtColor(img_points_bgr, cv2.COLOR_BGR2RGB)

    theta_vis = np.log1p(np.maximum(theta, 0.0))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(theta_vis, cmap="gray")
    axes[1].set_title("Harris Response (log scale)")
    axes[1].axis("off")

    axes[2].imshow(img_points_rgb)
    axes[2].set_title("Detected Harris Points")
    axes[2].axis("off")

    fig.tight_layout()
    fig_path = output_dir / "q4_harris_points.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    print(f"Saved figure: {fig_path}")


if __name__ == "__main__":
    run_harris_q4()
