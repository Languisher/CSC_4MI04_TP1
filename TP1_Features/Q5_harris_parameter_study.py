from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def harris_response(image: np.ndarray, window_size: int, alpha: float) -> np.ndarray:
    ix = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    iy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)

    ixx = cv2.boxFilter(ix * ix, ddepth=-1, ksize=(window_size, window_size), normalize=True)
    iyy = cv2.boxFilter(iy * iy, ddepth=-1, ksize=(window_size, window_size), normalize=True)
    ixy = cv2.boxFilter(ix * iy, ddepth=-1, ksize=(window_size, window_size), normalize=True)

    return (ixx * iyy - ixy * ixy) - alpha * (ixx + iyy) ** 2


def local_maxima(theta: np.ndarray, nms_size: int = 3, relative_threshold: float = 0.01) -> np.ndarray:
    maxima = theta.copy()
    se = np.ones((nms_size, nms_size), np.uint8)
    dil = cv2.dilate(theta, se)
    maxima[theta < dil] = 0.0
    maxima[theta < relative_threshold * theta.max()] = 0.0
    return maxima


def radius_suppression(theta_max: np.ndarray, min_distance: int) -> np.ndarray:
    ys, xs = np.where(theta_max > 0)
    if len(xs) == 0:
        return theta_max * 0

    scores = theta_max[ys, xs]
    order = np.argsort(-scores)

    selected_y = []
    selected_x = []
    r2 = float(min_distance * min_distance)

    for idx in order:
        y = int(ys[idx])
        x = int(xs[idx])
        keep = True
        for py, px in zip(selected_y, selected_x):
            dy = y - py
            dx = x - px
            if dy * dy + dx * dx < r2:
                keep = False
                break
        if keep:
            selected_y.append(y)
            selected_x.append(x)

    out = np.zeros_like(theta_max)
    out[selected_y, selected_x] = theta_max[selected_y, selected_x]
    return out


def draw_points(color_bgr: np.ndarray, points_mask: np.ndarray, color=(0, 0, 255)) -> np.ndarray:
    canvas = color_bgr.copy()
    cross = np.uint8(
        [
            [1, 0, 0, 0, 1],
            [0, 1, 0, 1, 0],
            [0, 0, 1, 0, 0],
            [0, 1, 0, 1, 0],
            [1, 0, 0, 0, 1],
        ]
    )
    dil = cv2.dilate((points_mask > 0).astype(np.uint8), cross)
    canvas[dil > 0] = color
    return canvas


def run_q5() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    gray_path = root_dir / "Image_Pairs" / "Graffiti0.png"
    color_path = root_dir / "Image_Pairs" / "Graffiti0.png"
    output_dir = root_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    gray = cv2.imread(str(gray_path), cv2.IMREAD_GRAYSCALE)
    color_bgr = cv2.imread(str(color_path), cv2.IMREAD_COLOR)
    if gray is None or color_bgr is None:
        raise FileNotFoundError("Input image not found.")

    image = gray.astype(np.float64)

    window_sizes = [3, 5, 9]
    alphas = [0.04, 0.06, 0.10]
    rel_th = 0.01

    print("Q5 - Harris detector analysis")
    print("Parameter study on window size and alpha")

    table = []
    for w in window_sizes:
        for a in alphas:
            theta = harris_response(image, window_size=w, alpha=a)
            pts = local_maxima(theta, nms_size=3, relative_threshold=rel_th)
            count = int(np.count_nonzero(pts))
            table.append((w, a, count, float(theta.max()), float(theta.mean())))

    for w, a, count, tmax, tmean in table:
        print(
            f"window={w:2d}, alpha={a:.2f} -> points={count:4d}, theta_max={tmax:.2e}, theta_mean={tmean:.2e}"
        )

    print("\nObserved trends (this image):")
    print("- Larger summation windows usually reduce noisy detections and favor stronger, more stable corners.")
    print("- Very small windows are more sensitive to texture/noise and often produce denser point sets.")
    print("- Increasing alpha penalizes edge-like structures more; too large alpha can remove valid corners.")
    print("- Typical alpha range is around 0.04 to 0.06.")

    # Reference configuration for distance-constraint experiment.
    ref_w = 5
    ref_alpha = 0.04
    theta_ref = harris_response(image, window_size=ref_w, alpha=ref_alpha)
    points_ref = local_maxima(theta_ref, nms_size=3, relative_threshold=rel_th)

    for r in [0, 6, 12]:
        if r == 0:
            pts_r = points_ref
        else:
            pts_r = radius_suppression(points_ref, min_distance=r)
        print(f"min-distance r={r:2d} -> kept points={int(np.count_nonzero(pts_r))}")

    print("\nHow to compute Harris on multiple scales:")
    print("1. Build a Gaussian scale space (or image pyramid) with sigma levels.")
    print("2. Compute Ix, Iy and Harris response at each scale (use scale-normalized derivatives if needed).")
    print("3. Perform non-maximum suppression in 3D (x, y, scale), not only in 2D.")
    print("4. Keep points that are maxima in space and across neighboring scales.")

    print("\nHow to enforce a minimum distance r between interest points:")
    print("- Sort candidates by response value (strongest first).")
    print("- Greedily keep a point only if it is at least r pixels away from all selected points.")
    print("- This is radius-based non-maximum suppression.")

    img_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
    pts_r0 = points_ref
    pts_r6 = radius_suppression(points_ref, min_distance=6)
    pts_r12 = radius_suppression(points_ref, min_distance=12)

    vis0 = cv2.cvtColor(draw_points(color_bgr, pts_r0), cv2.COLOR_BGR2RGB)
    vis6 = cv2.cvtColor(draw_points(color_bgr, pts_r6), cv2.COLOR_BGR2RGB)
    vis12 = cv2.cvtColor(draw_points(color_bgr, pts_r12), cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title("Original")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(vis0)
    axes[0, 1].set_title(f"Harris points (r=0): {int(np.count_nonzero(pts_r0))}")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(vis6)
    axes[1, 0].set_title(f"Radius suppression (r=6): {int(np.count_nonzero(pts_r6))}")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(vis12)
    axes[1, 1].set_title(f"Radius suppression (r=12): {int(np.count_nonzero(pts_r12))}")
    axes[1, 1].axis("off")

    fig.tight_layout()
    out_path = output_dir / "q5_harris_parameter_study.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"Saved figure: {out_path}")


if __name__ == "__main__":
    run_q5()
