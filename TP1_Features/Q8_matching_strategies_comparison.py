from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def detect_features(gray1: np.ndarray, gray2: np.ndarray, detector_name: str):
    if detector_name == "orb":
        detector1 = cv2.ORB_create(nfeatures=500, scaleFactor=1.2, nlevels=8)
        detector2 = cv2.ORB_create(nfeatures=500, scaleFactor=1.2, nlevels=8)
    elif detector_name == "kaze":
        detector1 = cv2.KAZE_create(
            upright=False,
            threshold=0.001,
            nOctaves=4,
            nOctaveLayers=4,
            diffusivity=cv2.KAZE_DIFF_PM_G2,
        )
        detector2 = cv2.KAZE_create(
            upright=False,
            threshold=0.001,
            nOctaves=4,
            nOctaveLayers=4,
            diffusivity=cv2.KAZE_DIFF_PM_G2,
        )
    else:
        raise ValueError("detector_name must be 'orb' or 'kaze'")

    t1 = cv2.getTickCount()
    kp1, desc1 = detector1.detectAndCompute(gray1, None)
    kp2, desc2 = detector2.detectAndCompute(gray2, None)
    t2 = cv2.getTickCount()
    detect_time = (t2 - t1) / cv2.getTickFrequency()
    return kp1, desc1, kp2, desc2, detect_time


def match_crosscheck(desc1, desc2, norm_type):
    bf = cv2.BFMatcher(norm_type, crossCheck=True)
    t1 = cv2.getTickCount()
    matches = bf.match(desc1, desc2)
    t2 = cv2.getTickCount()
    dt = (t2 - t1) / cv2.getTickFrequency()
    return sorted(matches, key=lambda m: m.distance), dt


def match_ratio_test(desc1, desc2, norm_type, ratio=0.7):
    bf = cv2.BFMatcher(norm_type, crossCheck=False)
    t1 = cv2.getTickCount()
    knn = bf.knnMatch(desc1, desc2, k=2)
    good = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            good.append(m)
    t2 = cv2.getTickCount()
    dt = (t2 - t1) / cv2.getTickFrequency()
    return sorted(good, key=lambda m: m.distance), dt


def match_flann(desc1, desc2, detector_name, ratio=0.7):
    if detector_name == "orb":
        index_params = dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1)
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        d1 = desc1.astype(np.uint8)
        d2 = desc2.astype(np.uint8)
    else:
        index_params = dict(algorithm=1, trees=5)
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        d1 = desc1.astype(np.float32)
        d2 = desc2.astype(np.float32)

    t1 = cv2.getTickCount()
    knn = flann.knnMatch(d1, d2, k=2)
    good = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            good.append(m)
    t2 = cv2.getTickCount()
    dt = (t2 - t1) / cv2.getTickFrequency()
    return sorted(good, key=lambda m: m.distance), dt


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


def run_detector_comparison(gray1, gray2, detector_name):
    kp1, desc1, kp2, desc2, detect_time = detect_features(gray1, gray2, detector_name)
    if desc1 is None or desc2 is None:
        raise RuntimeError(f"No descriptors found for detector={detector_name}")

    norm_type = cv2.NORM_HAMMING if detector_name == "orb" else cv2.NORM_L2

    cross_matches, t_cross = match_crosscheck(desc1, desc2, norm_type)
    ratio_matches, t_ratio = match_ratio_test(desc1, desc2, norm_type, ratio=0.7)
    flann_matches, t_flann = match_flann(desc1, desc2, detector_name, ratio=0.7)

    cross_inl, cross_ratio = homography_inliers(kp1, kp2, cross_matches)
    ratio_inl, ratio_ratio = homography_inliers(kp1, kp2, ratio_matches)
    flann_inl, flann_ratio = homography_inliers(kp1, kp2, flann_matches)

    results = {
        "detector": detector_name,
        "kp1": len(kp1),
        "kp2": len(kp2),
        "detect_time": detect_time,
        "crosscheck": (cross_matches, t_cross, cross_inl, cross_ratio),
        "ratio_test": (ratio_matches, t_ratio, ratio_inl, ratio_ratio),
        "flann": (flann_matches, t_flann, flann_inl, flann_ratio),
        "kp1_list": kp1,
        "kp2_list": kp2,
    }
    return results


def render_match(gray1, gray2, kp1, kp2, matches, limit=120):
    return cv2.drawMatches(
        gray1,
        kp1,
        gray2,
        kp2,
        matches[:limit],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )


def print_summary(results):
    name = results["detector"].upper()
    print(f"\n{name} detector")
    print(
        f"- keypoints: ({results['kp1']}, {results['kp2']}), "
        f"detection time: {results['detect_time']:.4f}s"
    )

    for method in ["crosscheck", "ratio_test", "flann"]:
        matches, t_match, inliers, inlier_ratio = results[method]
        print(
            f"- {method:10s}: matches={len(matches):4d}, match_time={t_match:.4f}s, "
            f"inliers={inliers:4d}, inlier_ratio={inlier_ratio:.3f}"
        )


def run_q8() -> None:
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

    orb_res = run_detector_comparison(gray1, gray2, "orb")
    kaze_res = run_detector_comparison(gray1, gray2, "kaze")

    print("Q8 - Qualitative comparison of matching strategies")
    print("Strategies: CrossCheck, Ratio Test, FLANN")

    print_summary(orb_res)
    print_summary(kaze_res)

    print("\nQualitative comparison of the three strategies:")
    print("- CrossCheck: strict mutual nearest-neighbor rule. Usually fewer matches, often cleaner but can miss valid pairs.")
    print("- Ratio Test: compares best vs second-best neighbor. Good compromise; removes many ambiguous matches.")
    print("- FLANN + Ratio: approximate nearest-neighbor search, faster on large descriptor sets, quality depends on index parameters.")

    print("\nWhy distances differ between ORB and KAZE descriptors:")
    print("- ORB descriptors are binary bit strings (oriented BRIEF), so Hamming distance is the natural metric.")
    print("- KAZE descriptors are floating-point vectors (M-SURF-like), so Euclidean (L2) distance is appropriate.")
    print("- Using the wrong distance breaks descriptor geometry and degrades matching quality.")

    orb_kp1 = orb_res["kp1_list"]
    orb_kp2 = orb_res["kp2_list"]
    kaze_kp1 = kaze_res["kp1_list"]
    kaze_kp2 = kaze_res["kp2_list"]

    orb_cross = render_match(gray1, gray2, orb_kp1, orb_kp2, orb_res["crosscheck"][0])
    orb_ratio = render_match(gray1, gray2, orb_kp1, orb_kp2, orb_res["ratio_test"][0])
    orb_flann = render_match(gray1, gray2, orb_kp1, orb_kp2, orb_res["flann"][0])

    kaze_cross = render_match(gray1, gray2, kaze_kp1, kaze_kp2, kaze_res["crosscheck"][0])
    kaze_ratio = render_match(gray1, gray2, kaze_kp1, kaze_kp2, kaze_res["ratio_test"][0])
    kaze_flann = render_match(gray1, gray2, kaze_kp1, kaze_kp2, kaze_res["flann"][0])

    fig, axes = plt.subplots(2, 3, figsize=(18, 9))

    axes[0, 0].imshow(cv2.cvtColor(orb_cross, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title(f"ORB - CrossCheck ({len(orb_res['crosscheck'][0])} matches)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cv2.cvtColor(orb_ratio, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title(f"ORB - Ratio Test ({len(orb_res['ratio_test'][0])} matches)")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(cv2.cvtColor(orb_flann, cv2.COLOR_BGR2RGB))
    axes[0, 2].set_title(f"ORB - FLANN ({len(orb_res['flann'][0])} matches)")
    axes[0, 2].axis("off")

    axes[1, 0].imshow(cv2.cvtColor(kaze_cross, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title(f"KAZE - CrossCheck ({len(kaze_res['crosscheck'][0])} matches)")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(cv2.cvtColor(kaze_ratio, cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title(f"KAZE - Ratio Test ({len(kaze_res['ratio_test'][0])} matches)")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(cv2.cvtColor(kaze_flann, cv2.COLOR_BGR2RGB))
    axes[1, 2].set_title(f"KAZE - FLANN ({len(kaze_res['flann'][0])} matches)")
    axes[1, 2].axis("off")

    fig.tight_layout()
    out_path = output_dir / "q8_matching_strategies_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"Saved figure: {out_path}")


if __name__ == "__main__":
    run_q8()
