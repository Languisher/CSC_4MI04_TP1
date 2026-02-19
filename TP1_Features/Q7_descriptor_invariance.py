from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def make_transformed_image(gray: np.ndarray, angle_deg: float, scale: float) -> np.ndarray:
    h, w = gray.shape
    center = (w / 2.0, h / 2.0)
    m = cv2.getRotationMatrix2D(center, angle_deg, scale)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def detect_and_describe(detector, gray: np.ndarray):
    t1 = cv2.getTickCount()
    kp, desc = detector.detectAndCompute(gray, None)
    t2 = cv2.getTickCount()
    dt = (t2 - t1) / cv2.getTickFrequency()
    return kp, desc, dt


def ratio_matches(desc1, desc2, norm_type, ratio=0.75):
    if desc1 is None or desc2 is None:
        return []
    bf = cv2.BFMatcher(norm_type, crossCheck=False)
    pairs = bf.knnMatch(desc1, desc2, k=2)
    good = []
    for pair in pairs:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            good.append(m)
    return good


def ransac_inliers(kp1, kp2, matches):
    if len(matches) < 4:
        return 0, 0.0
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 3.0)
    if mask is None:
        return 0, 0.0
    inliers = int(mask.sum())
    return inliers, inliers / len(matches)


def run_q7() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    image_path = root_dir / "Image_Pairs" / "torb_small1.png"
    output_dir = root_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    transformed = make_transformed_image(gray, angle_deg=35.0, scale=0.70)

    orb = cv2.ORB_create(nfeatures=700, scaleFactor=1.2, nlevels=8)
    kaze = cv2.KAZE_create(
        upright=False,
        threshold=0.001,
        nOctaves=4,
        nOctaveLayers=4,
        diffusivity=cv2.KAZE_DIFF_PM_G2,
    )

    orb_kp1, orb_desc1, orb_t1 = detect_and_describe(orb, gray)
    orb_kp2, orb_desc2, orb_t2 = detect_and_describe(orb, transformed)
    kaze_kp1, kaze_desc1, kaze_t1 = detect_and_describe(kaze, gray)
    kaze_kp2, kaze_desc2, kaze_t2 = detect_and_describe(kaze, transformed)

    orb_matches = ratio_matches(orb_desc1, orb_desc2, cv2.NORM_HAMMING, ratio=0.75)
    kaze_matches = ratio_matches(kaze_desc1, kaze_desc2, cv2.NORM_L2, ratio=0.75)

    orb_inliers, orb_ratio = ransac_inliers(orb_kp1, orb_kp2, orb_matches)
    kaze_inliers, kaze_ratio = ransac_inliers(kaze_kp1, kaze_kp2, kaze_matches)

    print("Q7 - ORB and KAZE descriptors + invariance analysis")

    print("\nDescriptor principles:")
    print("- ORB descriptor: oriented BRIEF binary tests around each keypoint.")
    print("  The descriptor is a binary string (fast Hamming distance).")
    print("- KAZE descriptor: M-SURF-like floating descriptor from gradient distributions.")
    print("  The descriptor is real-valued (typically matched with L2 distance).")

    print("\nDetector vs descriptor roles:")
    print("- Detector decides where to place keypoints and at what scale/orientation.")
    print("- Descriptor encodes the local appearance around each detected keypoint.")

    print("\nWhat gives rotation and scale invariance (distinguishing both aspects):")
    print("Detector side:")
    print("- ORB detector uses an image pyramid for multi-scale keypoint detection.")
    print("- KAZE detector works in a nonlinear scale space, which naturally handles scale changes.")
    print("- Both estimate keypoint orientation (ORB via intensity centroid; KAZE via local gradients).")
    print("Descriptor side:")
    print("- ORB rotates BRIEF sampling pattern using keypoint orientation (rotation invariance).")
    print("- KAZE descriptor is computed in a normalized keypoint frame with orientation/scale support.")
    print("- Matching remains robust when keypoint scale/orientation are consistently assigned.")

    print("\nEmpirical test: image vs rotated+scaled image (35 deg, scale 0.70)")
    print(
        f"ORB  -> keypoints=({len(orb_kp1)}, {len(orb_kp2)}), detect_time={orb_t1 + orb_t2:.4f}s, "
        f"good_matches={len(orb_matches)}, inliers={orb_inliers} ({orb_ratio:.3f})"
    )
    print(
        f"KAZE -> keypoints=({len(kaze_kp1)}, {len(kaze_kp2)}), detect_time={kaze_t1 + kaze_t2:.4f}s, "
        f"good_matches={len(kaze_matches)}, inliers={kaze_inliers} ({kaze_ratio:.3f})"
    )

    print("\nInterpretation:")
    print("- If inliers stay high after rotation/scale changes, invariance is effective.")
    print("- ORB is usually faster; KAZE is often more stable but descriptors are heavier.")

    orb_vis = cv2.drawMatches(
        gray,
        orb_kp1,
        transformed,
        orb_kp2,
        sorted(orb_matches, key=lambda m: m.distance)[:120],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    kaze_vis = cv2.drawMatches(
        gray,
        kaze_kp1,
        transformed,
        kaze_kp2,
        sorted(kaze_matches, key=lambda m: m.distance)[:120],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes[0, 0].imshow(gray, cmap="gray")
    axes[0, 0].set_title("Original")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(transformed, cmap="gray")
    axes[0, 1].set_title("Transformed (rotation + scale)")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(cv2.cvtColor(orb_vis, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title(f"ORB matches (good={len(orb_matches)}, inliers={orb_inliers})")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(cv2.cvtColor(kaze_vis, cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title(f"KAZE matches (good={len(kaze_matches)}, inliers={kaze_inliers})")
    axes[1, 1].axis("off")

    fig.tight_layout()
    out_path = output_dir / "q7_descriptor_invariance.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"Saved figure: {out_path}")


if __name__ == "__main__":
    run_q7()
