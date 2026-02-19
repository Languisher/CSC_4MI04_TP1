from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def build_affine_transform(width: int, height: int):
    center = (width / 2.0, height / 2.0)
    m = cv2.getRotationMatrix2D(center, angle=25.0, scale=0.82)
    m[0, 2] += 18.0
    m[1, 2] += -12.0
    return m


def detect_and_describe(gray1: np.ndarray, gray2: np.ndarray, detector_name: str):
    if detector_name == "orb":
        det1 = cv2.ORB_create(nfeatures=800, scaleFactor=1.2, nlevels=8)
        det2 = cv2.ORB_create(nfeatures=800, scaleFactor=1.2, nlevels=8)
    elif detector_name == "kaze":
        det1 = cv2.KAZE_create(upright=False, threshold=0.001, nOctaves=4, nOctaveLayers=4)
        det2 = cv2.KAZE_create(upright=False, threshold=0.001, nOctaves=4, nOctaveLayers=4)
    else:
        raise ValueError("detector_name must be 'orb' or 'kaze'")

    kp1, desc1 = det1.detectAndCompute(gray1, None)
    kp2, desc2 = det2.detectAndCompute(gray2, None)
    return kp1, desc1, kp2, desc2


def match_crosscheck(desc1, desc2, norm_type):
    bf = cv2.BFMatcher(norm_type, crossCheck=True)
    return sorted(bf.match(desc1, desc2), key=lambda m: m.distance)


def match_ratio(desc1, desc2, norm_type, ratio=0.75):
    bf = cv2.BFMatcher(norm_type, crossCheck=False)
    knn = bf.knnMatch(desc1, desc2, k=2)
    out = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            out.append(m)
    return sorted(out, key=lambda m: m.distance)


def match_flann(desc1, desc2, detector_name, ratio=0.75):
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

    knn = flann.knnMatch(d1, d2, k=2)
    out = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            out.append(m)
    return sorted(out, key=lambda m: m.distance)


def project_points(pts: np.ndarray, affine_2x3: np.ndarray) -> np.ndarray:
    pts_h = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float32)])
    return (affine_2x3 @ pts_h.T).T


def evaluate_matches(kp1, kp2, matches, affine, image_shape, epsilon=3.0):
    if len(matches) == 0:
        return {"matches": 0, "correct": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "potential": 0}

    h, w = image_shape
    pts1 = np.float32([kp.pt for kp in kp1])
    pts2 = np.float32([kp.pt for kp in kp2])
    proj1 = project_points(pts1, affine)

    inside = (
        (proj1[:, 0] >= 0)
        & (proj1[:, 0] < w)
        & (proj1[:, 1] >= 0)
        & (proj1[:, 1] < h)
    )

    # Potential correspondences: projected kp1 with at least one detected kp2 nearby.
    potential = 0
    for i in np.where(inside)[0]:
        d2 = np.sum((pts2 - proj1[i]) ** 2, axis=1)
        if np.min(d2) <= epsilon * epsilon:
            potential += 1

    correct = 0
    for m in matches:
        q = m.queryIdx
        t = m.trainIdx
        if not inside[q]:
            continue
        err = np.linalg.norm(proj1[q] - pts2[t])
        if err <= epsilon:
            correct += 1

    precision = correct / len(matches)
    recall = correct / potential if potential > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "matches": len(matches),
        "correct": correct,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "potential": potential,
    }


def run_q9() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    image_path = root_dir / "Image_Pairs" / "torb_small1.png"
    output_dir = root_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    gray1 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray1.shape

    affine = build_affine_transform(w, h)
    gray2 = cv2.warpAffine(gray1, affine, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    print("Q9 - Quantitative matching evaluation with known geometric transform")
    print("Strategy:")
    print("1. Create a transformed image with a known affine matrix (rotation + scale + translation).")
    print("2. Detect/match points between original and transformed images.")
    print("3. Project each keypoint from image1 using the known affine matrix.")
    print("4. A match is correct if projected point and matched point differ by <= epsilon pixels.")
    print("5. Report precision, recall (against potential correspondences), and F1 score.")

    print("\nAffine matrix used:")
    print(affine)

    epsilon = 3.0
    print(f"Tolerance epsilon: {epsilon:.1f} pixels")

    all_rows = []

    for detector_name in ["orb", "kaze"]:
        kp1, desc1, kp2, desc2 = detect_and_describe(gray1, gray2, detector_name)
        if desc1 is None or desc2 is None:
            continue

        norm = cv2.NORM_HAMMING if detector_name == "orb" else cv2.NORM_L2

        matches_cross = match_crosscheck(desc1, desc2, norm)
        matches_ratio = match_ratio(desc1, desc2, norm, ratio=0.75)
        matches_flann = match_flann(desc1, desc2, detector_name, ratio=0.75)

        eval_cross = evaluate_matches(kp1, kp2, matches_cross, affine, (h, w), epsilon=epsilon)
        eval_ratio = evaluate_matches(kp1, kp2, matches_ratio, affine, (h, w), epsilon=epsilon)
        eval_flann = evaluate_matches(kp1, kp2, matches_flann, affine, (h, w), epsilon=epsilon)

        rows = [
            (detector_name.upper(), "CrossCheck", eval_cross),
            (detector_name.upper(), "RatioTest", eval_ratio),
            (detector_name.upper(), "FLANN+Ratio", eval_flann),
        ]
        all_rows.extend(rows)

        print(f"\n{detector_name.upper()} -> keypoints: image1={len(kp1)}, image2={len(kp2)}")
        for _, method, ev in rows:
            print(
                f"- {method:11s} matches={ev['matches']:4d}, correct={ev['correct']:4d}, "
                f"precision={ev['precision']:.3f}, recall={ev['recall']:.3f}, F1={ev['f1']:.3f}"
            )

    print("\nInterpretation guideline:")
    print("- Higher precision means fewer false matches.")
    print("- Higher recall means more true correspondences are recovered.")
    print("- F1 balances the two and is convenient for comparing strategies.")

    # Bar plot (F1 by method/detector)
    labels = [f"{d}-{m}" for d, m, _ in all_rows]
    f1_values = [ev["f1"] for _, _, ev in all_rows]
    prec_values = [ev["precision"] for _, _, ev in all_rows]
    rec_values = [ev["recall"] for _, _, ev in all_rows]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(x - width, prec_values, width, label="Precision")
    ax.bar(x, rec_values, width, label="Recall")
    ax.bar(x + width, f1_values, width, label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Q9 Quantitative matching evaluation under known affine transform")
    ax.legend()
    fig.tight_layout()

    out_path = output_dir / "q9_quantitative_evaluation.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


if __name__ == "__main__":
    run_q9()
