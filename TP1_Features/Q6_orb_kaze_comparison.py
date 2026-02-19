from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def create_orb(nfeatures: int, scale_factor: float, nlevels: int) -> cv2.ORB:
    return cv2.ORB_create(
        nfeatures=nfeatures,
        scaleFactor=scale_factor,
        nlevels=nlevels,
    )


def create_kaze(threshold: float, n_octaves: int, n_octave_layers: int) -> cv2.KAZE:
    return cv2.KAZE_create(
        upright=False,
        threshold=threshold,
        nOctaves=n_octaves,
        nOctaveLayers=n_octave_layers,
        diffusivity=cv2.KAZE_DIFF_PM_G2,
    )


def detect_and_describe(detector, gray: np.ndarray):
    t1 = cv2.getTickCount()
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    t2 = cv2.getTickCount()
    dt = (t2 - t1) / cv2.getTickFrequency()
    return keypoints, descriptors, dt


def match_ratio_test(desc1, desc2, norm_type, ratio=0.75):
    bf = cv2.BFMatcher(norm_type, crossCheck=False)
    knn = bf.knnMatch(desc1, desc2, k=2)
    good = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            good.append(m)
    return good


def homography_inliers(kp1, kp2, matches):
    if len(matches) < 4:
        return 0, 0.0
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 3.0)
    if mask is None:
        return 0, 0.0
    inliers = int(mask.sum())
    return inliers, inliers / len(matches)


def run_q6() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    image1_path = root_dir / "Image_Pairs" / "torb_small1.png"
    image2_path = root_dir / "Image_Pairs" / "torb_small2.png"
    output_dir = root_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    img1_bgr = cv2.imread(str(image1_path), cv2.IMREAD_COLOR)
    img2_bgr = cv2.imread(str(image2_path), cv2.IMREAD_COLOR)
    if img1_bgr is None or img2_bgr is None:
        raise FileNotFoundError("Input pair not found.")

    gray1 = cv2.cvtColor(img1_bgr, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2_bgr, cv2.COLOR_BGR2GRAY)

    print("Q6 - ORB vs KAZE detector comparison")
    print(f"Image 1 size: {img1_bgr.shape[0]} x {img1_bgr.shape[1]}")
    print(f"Image 2 size: {img2_bgr.shape[0]} x {img2_bgr.shape[1]}")

    orb = create_orb(nfeatures=500, scale_factor=1.2, nlevels=8)
    kaze = create_kaze(threshold=0.001, n_octaves=4, n_octave_layers=4)

    orb_kp1, orb_desc1, orb_t1 = detect_and_describe(orb, gray1)
    orb_kp2, orb_desc2, orb_t2 = detect_and_describe(orb, gray2)
    kaze_kp1, kaze_desc1, kaze_t1 = detect_and_describe(kaze, gray1)
    kaze_kp2, kaze_desc2, kaze_t2 = detect_and_describe(kaze, gray2)

    orb_matches = match_ratio_test(orb_desc1, orb_desc2, cv2.NORM_HAMMING, ratio=0.75)
    kaze_matches = match_ratio_test(kaze_desc1, kaze_desc2, cv2.NORM_L2, ratio=0.75)

    orb_inliers, orb_inlier_ratio = homography_inliers(orb_kp1, orb_kp2, orb_matches)
    kaze_inliers, kaze_inlier_ratio = homography_inliers(kaze_kp1, kaze_kp2, kaze_matches)

    print("\nDetector principles:")
    print("- ORB: FAST keypoint detector + oriented BRIEF binary descriptor; optimized for speed.")
    print("- KAZE: nonlinear scale-space detector/descriptor; slower but often more stable under scale/blur changes.")

    print("\nMain detector parameters and effects:")
    print("ORB parameters:")
    print("- nfeatures: maximum number of kept keypoints; larger value gives denser detections.")
    print("- scaleFactor: pyramid step between levels; larger value is faster but coarser in scale.")
    print("- nlevels: number of pyramid levels; larger value improves scale coverage but increases cost.")
    print("KAZE parameters:")
    print("- threshold: detection sensitivity; lower threshold yields more points (including weaker ones).")
    print("- nOctaves: number of scale octaves; larger value extends detectable scale range.")
    print("- nOctaveLayers: layers per octave; larger value samples scale more densely but is slower.")

    print("\nMeasured results on this pair:")
    print(
        f"ORB -> keypoints: ({len(orb_kp1)}, {len(orb_kp2)}), detect time: {orb_t1 + orb_t2:.4f}s, "
        f"ratio-test matches: {len(orb_matches)}, RANSAC inliers: {orb_inliers} ({orb_inlier_ratio:.3f})"
    )
    print(
        f"KAZE -> keypoints: ({len(kaze_kp1)}, {len(kaze_kp2)}), detect time: {kaze_t1 + kaze_t2:.4f}s, "
        f"ratio-test matches: {len(kaze_matches)}, RANSAC inliers: {kaze_inliers} ({kaze_inlier_ratio:.3f})"
    )

    print("\nVisual repeatability evaluation:")
    print("- Draw detected keypoints on both images for each detector and compare whether similar structures are detected.")
    print("- Draw tentative matches and check if most lines connect consistent physical structures.")
    print("- A detector with higher repeatability shows many consistent correspondences with fewer outliers.")

    orb_img1 = cv2.drawKeypoints(gray1, orb_kp1, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    orb_img2 = cv2.drawKeypoints(gray2, orb_kp2, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    kaze_img1 = cv2.drawKeypoints(gray1, kaze_kp1, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    kaze_img2 = cv2.drawKeypoints(gray2, kaze_kp2, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    orb_match_vis = cv2.drawMatches(
        gray1,
        orb_kp1,
        gray2,
        orb_kp2,
        sorted(orb_matches, key=lambda m: m.distance)[:120],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    kaze_match_vis = cv2.drawMatches(
        gray1,
        kaze_kp1,
        gray2,
        kaze_kp2,
        sorted(kaze_matches, key=lambda m: m.distance)[:120],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    fig, axes = plt.subplots(3, 2, figsize=(14, 13))
    axes[0, 0].imshow(cv2.cvtColor(orb_img1, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title(f"ORB keypoints - image 1 ({len(orb_kp1)})")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cv2.cvtColor(orb_img2, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title(f"ORB keypoints - image 2 ({len(orb_kp2)})")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(cv2.cvtColor(kaze_img1, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title(f"KAZE keypoints - image 1 ({len(kaze_kp1)})")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(cv2.cvtColor(kaze_img2, cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title(f"KAZE keypoints - image 2 ({len(kaze_kp2)})")
    axes[1, 1].axis("off")

    axes[2, 0].imshow(cv2.cvtColor(orb_match_vis, cv2.COLOR_BGR2RGB))
    axes[2, 0].set_title(f"ORB matches (top 120 / good={len(orb_matches)})")
    axes[2, 0].axis("off")

    axes[2, 1].imshow(cv2.cvtColor(kaze_match_vis, cv2.COLOR_BGR2RGB))
    axes[2, 1].set_title(f"KAZE matches (top 120 / good={len(kaze_matches)})")
    axes[2, 1].axis("off")

    fig.tight_layout()
    out_path = output_dir / "q6_orb_kaze_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"Saved figure: {out_path}")


if __name__ == "__main__":
    run_q6()
