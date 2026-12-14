import argparse
import glob
import json
import os
import subprocess
import sys
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from features import extract_features, match_descriptors
from geometry import (
    apply_homography,
    blend_panorama,
    chain_homographies,
    compute_canvas_bounds,
    ransac_homography,
    warp_frame,
)
from test_pairs import ANGLES, FACTORS, correct_matches, downscaled_copy, rotated_copy


def load_frames(folder):
    paths = sorted(glob.glob(os.path.join(folder, "frame_*.jpg"))) + sorted(
        glob.glob(os.path.join(folder, "frame_*.png"))
    )
    if not paths:
        sys.exit(f"오류: '{folder}' 폴더에 프레임 이미지가 없습니다. extract_frames.py를 먼저 실행하세요.")
    imgs_bgr = [cv2.imread(p) for p in paths]
    imgs_gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in imgs_bgr]
    return paths, imgs_bgr, imgs_gray


def checkpoint_reproj_error(H, pairs_list):
    """체크포인트 [[x, y, x', y'], ...]에 대한 평균 픽셀 재투영 오차"""
    arr = np.asarray(pairs_list, dtype=np.float64)
    pred = apply_homography(H, arr[:, :2])
    return float(np.mean(np.linalg.norm(pred - arr[:, 2:], axis=1)))


def stitch_sequence(imgs_bgr, imgs_gray, ref_mode="middle", warp_mode="inverse", interp="bilinear", band_width=50):
    feats = [extract_features(g, detector="sift") for g in imgs_gray]
    pairwise_H = []
    pair_stats = []

    for i in range(len(imgs_gray) - 1):
        xy1, d1 = feats[i]
        xy2, d2 = feats[i + 1]
        matches = match_descriptors(d1, d2, ratio=0.75)
        if len(matches) >= 4:
            H, _, info = ransac_homography(xy1[matches[:, 0]], xy2[matches[:, 1]], num_iters=500, thresh=3.0)
        else:
            H = np.eye(3, dtype=np.float64)
            info = {"inliers": 0, "total_matches": len(matches), "inlier_ratio": 0.0, "iters_to_best": 0}
        pairwise_H.append(H)
        pair_stats.append(info)

    H_to_ref, _ = chain_homographies(pairwise_H, ref_mode=ref_mode)
    shapes = [im.shape[:2] for im in imgs_bgr]
    T_off, cw, ch = compute_canvas_bounds(shapes, H_to_ref)

    warped_imgs, warped_masks, total_holes = [], [], 0
    for im, H in zip(imgs_bgr, H_to_ref):
        w_im, w_mask, holes = warp_frame(im, T_off @ H, cw, ch, mode=warp_mode, interp=interp)
        warped_imgs.append(w_im)
        warped_masks.append(w_mask)
        total_holes += holes

    pano = blend_panorama(warped_imgs, warped_masks, band_width=band_width)
    return pano, pairwise_H, H_to_ref, pair_stats, total_holes, feats


def run_e1a(imgs_gray, out_dir):
    print("\n=== Running E1a: Harris vs SIFT Detector ===")
    res = {"downscale": {}, "adjacent": {}}

    g0 = imgs_gray[0]
    for det in ["harris", "sift"]:
        xy_a, desc_a = extract_features(g0, detector=det)
        res["downscale"][det] = {}
        for f in FACTORS:
            small, T = downscaled_copy(g0, f)
            xy_b, desc_b = extract_features(small, detector=det)
            matches = match_descriptors(desc_a, desc_b, ratio=0.75)
            ok = correct_matches(xy_a, xy_b, matches, T)
            res["downscale"][det][str(f)] = {
                "total_matches": int(len(matches)),
                "correct_matches": int(ok.sum()),
                "precision": float(ok.mean()) if len(ok) > 0 else 0.0,
            }

    for det in ["harris", "sift"]:
        adj_correct, adj_total = [], []
        for i in range(min(5, len(imgs_gray) - 1)):
            xy1, d1 = extract_features(imgs_gray[i], detector=det)
            xy2, d2 = extract_features(imgs_gray[i + 1], detector=det)
            m = match_descriptors(d1, d2, ratio=0.75)
            if len(m) >= 4:
                _, inl, _ = ransac_homography(xy1[m[:, 0]], xy2[m[:, 1]])
                adj_correct.append(int(np.sum(inl)))
            else:
                adj_correct.append(0)
            adj_total.append(int(len(m)))
        res["adjacent"][det] = {
            "mean_correct_inliers": float(np.mean(adj_correct)),
            "mean_total_matches": float(np.mean(adj_total)),
        }

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(FACTORS))
    w = 0.35
    h_vals = [res["downscale"]["harris"][str(f)]["correct_matches"] for f in FACTORS]
    s_vals = [res["downscale"]["sift"][str(f)]["correct_matches"] for f in FACTORS]
    ax.bar(x - w / 2, h_vals, w, label="Harris (Fixed Scale)")
    ax.bar(x + w / 2, s_vals, w, label="SIFT (Multi-Scale)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{f}x Downscale" for f in FACTORS])
    ax.set_ylabel("Correct Matches")
    ax.set_title("E1a: Correct Matches across Scale Changes (Harris vs. SIFT)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_E1a.png"), dpi=200)
    plt.close()
    return res


def run_e1b(imgs_gray, out_dir):
    print("\n=== Running E1b: SIFT Improvements & Ablation ===")
    g0 = imgs_gray[0]
    test_cases = [(f"scale_{f}x", downscaled_copy(g0, f)) for f in FACTORS] + [
        (f"rot_{a}deg", rotated_copy(g0, a)) for a in ANGLES
    ]

    configs = [
        ("0_Lecture_Baseline", dict(use_subpixel=False, use_edge_filter=False, multi_orientation=False, clip_and_renorm=False, use_rootsift=False, uniform_window=False)),
        ("1_+Subpixel_Taylor", dict(use_subpixel=True, use_edge_filter=False, multi_orientation=False, clip_and_renorm=False, use_rootsift=False, uniform_window=False)),
        ("2_+Edge_Filter", dict(use_subpixel=True, use_edge_filter=True, multi_orientation=False, clip_and_renorm=False, use_rootsift=False, uniform_window=False)),
        ("3_+Multi_Orientation", dict(use_subpixel=True, use_edge_filter=True, multi_orientation=True, clip_and_renorm=False, use_rootsift=False, uniform_window=False)),
        ("4_+Clip_Renorm", dict(use_subpixel=True, use_edge_filter=True, multi_orientation=True, clip_and_renorm=True, use_rootsift=False, uniform_window=False)),
        ("5_Full_+RootSIFT", dict(use_subpixel=True, use_edge_filter=True, multi_orientation=True, clip_and_renorm=True, use_rootsift=True, uniform_window=False)),
        ("6_NoHelp_UniformWindow", dict(use_subpixel=True, use_edge_filter=True, multi_orientation=True, clip_and_renorm=True, use_rootsift=True, uniform_window=True)),
        ("Ablation_-Subpixel", dict(use_subpixel=False, use_edge_filter=True, multi_orientation=True, clip_and_renorm=True, use_rootsift=True, uniform_window=False)),
        ("Ablation_-EdgeFilter", dict(use_subpixel=True, use_edge_filter=False, multi_orientation=True, clip_and_renorm=True, use_rootsift=True, uniform_window=False)),
        ("Ablation_-MultiOri", dict(use_subpixel=True, use_edge_filter=True, multi_orientation=False, clip_and_renorm=True, use_rootsift=True, uniform_window=False)),
        ("Ablation_-ClipRenorm", dict(use_subpixel=True, use_edge_filter=True, multi_orientation=True, clip_and_renorm=False, use_rootsift=True, uniform_window=False)),
        ("Ablation_-RootSIFT", dict(use_subpixel=True, use_edge_filter=True, multi_orientation=True, clip_and_renorm=True, use_rootsift=False, uniform_window=False)),
    ]

    res = {}
    for name, cfg in configs:
        xy_a, desc_a = extract_features(g0, detector="sift", **cfg)
        case_metrics = {}
        tot_corr, tot_prec = [], []
        for cname, (copy_img, T) in test_cases:
            xy_b, desc_b = extract_features(copy_img, detector="sift", **cfg)
            m = match_descriptors(desc_a, desc_b, ratio=0.75)
            ok = correct_matches(xy_a, xy_b, m, T)
            corr = int(ok.sum())
            prec = float(ok.mean()) if len(ok) > 0 else 0.0
            case_metrics[cname] = {"correct": corr, "total": int(len(m)), "precision": prec}
            tot_corr.append(corr)
            tot_prec.append(prec)
        res[name] = {
            "mean_correct": float(np.mean(tot_corr)),
            "mean_precision": float(np.mean(tot_prec)),
            "details": case_metrics,
        }
        print(f"  {name:24s}: mean_correct={np.mean(tot_corr):.1f}, mean_precision={np.mean(tot_prec):.1%}")

    inc_names = [c[0] for c in configs[:7]]
    means_c = [res[n]["mean_correct"] for n in inc_names]
    means_p = [res[n]["mean_precision"] * 100 for n in inc_names]

    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    ax2 = ax1.twinx()
    x = np.arange(len(inc_names))
    ax1.bar(x - 0.18, means_c, 0.35, color="steelblue", label="Mean Correct Matches")
    ax2.plot(x + 0.18, means_p, "o-", color="darkorange", linewidth=2, label="Mean Precision (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(inc_names, rotation=20, ha="right")
    ax1.set_ylabel("Mean Correct Matches", color="steelblue")
    ax2.set_ylabel("Mean Precision (%)", color="darkorange")
    ax1.set_title("E1b: Incremental SIFT Improvements & Negative Candidate")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_E1b.png"), dpi=200)
    plt.close()
    return res


def run_e2(imgs_gray, out_dir):
    print("\n=== Running E2: Ratio Test Thresholds ===")
    ratios = [None, 0.6, 0.75, 0.9]
    labels = ["Off (1-NN)", "0.60", "0.75", "0.90"]
    xy1, d1 = extract_features(imgs_gray[0], detector="sift")
    xy2, d2 = extract_features(imgs_gray[1], detector="sift")

    res = {}
    for lbl, r in zip(labels, ratios):
        m = match_descriptors(d1, d2, ratio=r)
        _, _, info = ransac_homography(xy1[m[:, 0]], xy2[m[:, 1]], num_iters=1000, thresh=3.0)
        res[lbl] = info
        print(f"  Ratio {lbl:10s}: matches={info['total_matches']}, inlier_ratio={info['inlier_ratio']:.1%}, iters_needed={info['iters_to_best']}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
    ax1.bar(labels, [res[l]["inlier_ratio"] * 100 for l in labels], color="teal")
    ax1.set_ylabel("Inlier Ratio (%)")
    ax1.set_title("E2: Inlier Ratio by Ratio Threshold")

    ax2.bar(labels, [res[l]["theoretical_iters_99"] for l in labels], color="coral")
    ax2.set_yscale("log")
    ax2.set_ylabel("Theoretical RANSAC Iters (p=0.99, log)")
    ax2.set_title("E2: RANSAC Iterations Needed")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_E2.png"), dpi=200)
    plt.close()
    return res


def run_e3(imgs_gray, checkpoints, out_dir):
    print("\n=== Running E3: Homography Estimation & Normalization ===")
    combos = [
        ("4pt_Unnormalized", dict(refit=False, normalize=False)),
        ("4pt_Normalized", dict(refit=False, normalize=True)),
        ("AllInliers_Unnormalized", dict(refit=True, normalize=False)),
        ("AllInliers_Normalized", dict(refit=True, normalize=True)),
    ]
    feats = [extract_features(g, detector="sift") for g in imgs_gray]
    res = {name: [] for name, _ in combos}

    for i in range(len(imgs_gray) - 1):
        key = f"{i}-{i+1}"
        if key not in checkpoints:
            continue
        xy1, d1 = feats[i]
        xy2, d2 = feats[i + 1]
        m = match_descriptors(d1, d2, ratio=0.75)
        for name, cfg in combos:
            H, _, _ = ransac_homography(xy1[m[:, 0]], xy2[m[:, 1]], num_iters=500, thresh=3.0, **cfg)
            err = checkpoint_reproj_error(H, checkpoints[key])
            res[name].append(err)

    summary = {
        name: {"mean_error_px": float(np.mean(errs)), "std_error_px": float(np.std(errs)), "per_pair": errs}
        for name, errs in res.items()
    }
    for name, s in summary.items():
        print(f"  {name:24s}: mean checkpoint error = {s['mean_error_px']:.3f} px")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    names = list(summary.keys())
    vals = [summary[n]["mean_error_px"] for n in names]
    ax.bar(names, vals, color=["#d9534f", "#f0ad4e", "#5bc0de", "#5cb85c"])
    ax.set_ylabel("Mean Checkpoint Reprojection Error (px)")
    ax.set_title("E3: Effect of Coordinate Normalization & All-Inlier Refitting")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_E3.png"), dpi=200)
    plt.close()
    return summary


def run_e4(imgs_gray, checkpoints, out_dir):
    print("\n=== Running E4: RANSAC Iterations & Threshold (10 runs) ===")
    iters_list = [20, 100, 500]
    taus = [1.0, 3.0, 10.0]
    xy1, d1 = extract_features(imgs_gray[0], detector="sift")
    xy2, d2 = extract_features(imgs_gray[1], detector="sift")
    m = match_descriptors(d1, d2, ratio=0.75)
    pts1, pts2 = xy1[m[:, 0]], xy2[m[:, 1]]
    cp = checkpoints.get("0-1", None)

    res = {}
    for it in iters_list:
        for tau in taus:
            inlier_counts, cp_errs = [], []
            for run in range(10):
                H, inl, _ = ransac_homography(pts1, pts2, num_iters=it, thresh=tau, seed=100 + run)
                inlier_counts.append(int(np.sum(inl)))
                if cp:
                    cp_errs.append(checkpoint_reproj_error(H, cp))
            key = f"iter{it}_tau{int(tau)}"
            res[key] = {
                "iters": it,
                "tau": tau,
                "inliers_mean": float(np.mean(inlier_counts)),
                "inliers_var": float(np.var(inlier_counts)),
                "cp_err_mean": float(np.mean(cp_errs)) if cp_errs else None,
                "cp_err_var": float(np.var(cp_errs)) if cp_errs else None,
            }

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(iters_list))
    w = 0.25
    for idx, tau in enumerate(taus):
        means = [res[f"iter{it}_tau{int(tau)}"]["inliers_mean"] for it in iters_list]
        stds = [np.sqrt(res[f"iter{it}_tau{int(tau)}"]["inliers_var"]) for it in iters_list]
        ax.bar(x + (idx - 1) * w, means, w, yerr=stds, capsize=4, label=f"tau = {int(tau)} px")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{it} iters" for it in iters_list])
    ax.set_ylabel("Inliers Count (Mean ± SD over 10 runs)")
    ax.set_title("E4: RANSAC Sensitivity & Variance across 10 Runs")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_E4.png"), dpi=200)
    plt.close()
    return res


def run_e5(imgs_bgr, imgs_gray, out_dir):
    print("\n=== Running E5: Warping & Interpolation (Holes Count) ===")
    xy1, d1 = extract_features(imgs_gray[0], detector="sift")
    xy2, d2 = extract_features(imgs_gray[1], detector="sift")
    m = match_descriptors(d1, d2, ratio=0.75)
    H_01, _, _ = ransac_homography(xy1[m[:, 0]], xy2[m[:, 1]])
    H_to_ref, _ = chain_homographies([H_01], ref_mode="middle")
    T_off, cw, ch = compute_canvas_bounds([imgs_bgr[0].shape[:2], imgs_bgr[1].shape[:2]], H_to_ref)

    modes = [("forward", "nearest"), ("forward", "bilinear"), ("inverse", "nearest"), ("inverse", "bilinear")]
    res = {}
    crops = {}

    for wm, interp in modes:
        w_im, _, holes = warp_frame(imgs_bgr[0], T_off @ H_to_ref[0], cw, ch, mode=wm, interp=interp)
        key = f"{wm}_{interp}"
        res[key] = {"holes": holes}
        print(f"  {key:20s}: holes = {holes}")
        cy, cx = ch // 2, cw // 3
        crops[key] = cv2.cvtColor(w_im[max(0, cy - 100) : cy + 100, max(0, cx - 100) : cx + 100], cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(2, 2, figsize=(8, 7))
    for ax, (wm, interp) in zip(axes.ravel(), modes):
        key = f"{wm}_{interp}"
        ax.imshow(crops[key])
        ax.set_title(f"{wm.capitalize()} + {interp.capitalize()} (Holes: {res[key]['holes']})")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_E5.png"), dpi=200)
    plt.close()
    return res


def run_e6(imgs_bgr, imgs_gray, out_dir):
    print("\n=== Running E6: Blending Band Widths ===")
    widths = [0, 10, 50, 200, "full"]
    feats = [extract_features(g, detector="sift") for g in imgs_gray[:3]]
    pH = []
    for i in range(2):
        m = match_descriptors(feats[i][1], feats[i + 1][1], ratio=0.75)
        H, _, _ = ransac_homography(feats[i][0][m[:, 0]], feats[i + 1][0][m[:, 1]])
        pH.append(H)
    H_ref, _ = chain_homographies(pH, ref_mode="middle")
    T_off, cw, ch = compute_canvas_bounds([im.shape[:2] for im in imgs_bgr[:3]], H_ref)

    w_imgs, w_masks = [], []
    for im, H in zip(imgs_bgr[:3], H_ref):
        wi, wm, _ = warp_frame(im, T_off @ H, cw, ch, mode="inverse", interp="bilinear")
        w_imgs.append(wi)
        w_masks.append(wm)

    fig, axes = plt.subplots(len(widths), 1, figsize=(10, 12))
    res = {}
    for ax, bw in zip(axes, widths):
        blended = blend_panorama(w_imgs, w_masks, band_width=bw)
        cv2.imwrite(os.path.join(out_dir, f"pano_E6_band_{bw}.jpg"), blended)
        gray_b = cv2.cvtColor(blended, cv2.COLOR_BGR2GRAY).astype(np.float32)
        seam_grad = float(np.mean(np.abs(np.diff(gray_b, axis=1))))
        res[str(bw)] = {"mean_horiz_gradient": seam_grad}
        ax.imshow(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))
        ax.set_title(f"Band Width = {bw} (Mean Horiz Gradient: {seam_grad:.2f})")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_E6.png"), dpi=200)
    plt.close()
    return res


def run_e7(video_path, out_dir):
    print("\n=== Running E7: Frame Interval (5 / 15 / 30 / 60) ===")
    intervals = [5, 15, 30, 60]
    res = {}
    fig, axes = plt.subplots(len(intervals), 1, figsize=(10, 11))

    for ax, step in zip(axes, intervals):
        tmp_dir = f"data/set1_every{step}"
        if not os.path.exists(tmp_dir) or len(glob.glob(os.path.join(tmp_dir, "frame_*.jpg"))) < 2:
            if os.path.exists(video_path):
                subprocess.run([sys.executable, "extract_frames.py", video_path, "--every", str(step), "-o", tmp_dir], check=True)
            else:
                print(f"  [경고] {video_path}가 없어 {tmp_dir} 생성을 건너뜁니다.")
                continue

        _, bgrs, grays = load_frames(tmp_dir)
        pano, _, H_ref, p_stats, _, feats = stitch_sequence(bgrs, grays, ref_mode="first")
        cv2.imwrite(os.path.join(out_dir, f"pano_E7_every{step}.jpg"), pano)

        mean_inliers = float(np.mean([s["inliers"] for s in p_stats])) if p_stats else 0.0
        h, w = grays[-1].shape
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
        proj = apply_homography(H_ref[-1], corners)
        area_orig = float(w * h)
        area_proj = 0.5 * abs(
            np.dot(proj[:, 0], np.roll(proj[:, 1], 1)) - np.dot(proj[:, 1], np.roll(proj[:, 0], 1))
        )
        area_ratio = area_proj / area_orig

        # 첫 프레임과 마지막 프레임이 겹칠 경우 직접 추정 H 대비 체이닝 누적 오차 계산
        m_direct = match_descriptors(feats[-1][1], feats[0][1], ratio=0.75)
        drift_px = None
        if len(m_direct) >= 10:
            H_dir, inl_d, _ = ransac_homography(feats[-1][0][m_direct[:, 0]], feats[0][0][m_direct[:, 1]])
            if np.sum(inl_d) >= 10:
                proj_dir = apply_homography(H_dir, corners)
                drift_px = float(np.mean(np.linalg.norm(proj - proj_dir, axis=1)))

        res[str(step)] = {
            "num_frames": len(grays),
            "mean_inliers_per_pair": mean_inliers,
            "last_frame_area_stretch_ratio": float(area_ratio),
            "accumulated_corner_drift_px": drift_px,
        }
        ax.imshow(cv2.cvtColor(pano, cv2.COLOR_BGR2RGB))
        ax.set_title(f"Every {step} frames (N={len(grays)}, Mean Inliers={mean_inliers:.1f}, End Stretch={area_ratio:.2f}x)")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_E7.png"), dpi=200)
    plt.close()
    return res


def run_e8(imgs_bgr, imgs_gray, out_dir):
    print("\n=== Running E8: Reference Frame (First vs Middle) ===")
    res = {}
    fig, axes = plt.subplots(2, 1, figsize=(10, 7))

    for ax, rmode in zip(axes, ["first", "middle"]):
        pano, _, H_ref, _, _, _ = stitch_sequence(imgs_bgr, imgs_gray, ref_mode=rmode)
        cv2.imwrite(os.path.join(out_dir, f"pano_E8_{rmode}.jpg"), pano)

        stretches = []
        for idx in [0, -1]:
            h, w = imgs_gray[idx].shape
            c = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
            p = apply_homography(H_ref[idx], c)
            area_p = 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))
            stretches.append(float(area_p / (w * h)))

        res[rmode] = {
            "canvas_width": int(pano.shape[1]),
            "canvas_height": int(pano.shape[0]),
            "start_frame_area_stretch": stretches[0],
            "end_frame_area_stretch": stretches[1],
            "max_end_stretch": max(stretches),
        }
        ax.imshow(cv2.cvtColor(pano, cv2.COLOR_BGR2RGB))
        ax.set_title(f"Ref='{rmode}' | Canvas: {pano.shape[1]}x{pano.shape[0]} | Max End Stretch: {max(stretches):.2f}x")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_E8.png"), dpi=200)
    plt.close()
    return res


def run_e9(set2_dir, out_dir):
    print("\n=== Running E9: Parallax Test on Set 2 ===")
    if not os.path.exists(set2_dir):
        print(f"  [경고] {set2_dir} 폴더가 없습니다. extract_frames.py set2.mp4 --set 2 -o data/set2 를 먼저 실행하세요.")
        return {}
    _, bgrs, grays = load_frames(set2_dir)
    pano, _, _, p_stats, _, _ = stitch_sequence(bgrs, grays, ref_mode="middle")
    cv2.imwrite(os.path.join(out_dir, "pano_E9_set2_parallax.jpg"), pano)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(cv2.cvtColor(pano, cv2.COLOR_BGR2RGB))
    ax.set_title("E9: Set 2 (Sideways Translation + Near Foreground) Stitching Failure")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_E9.png"), dpi=200)
    plt.close()

    return {
        "num_frames": len(grays),
        "pair_inlier_ratios": [s["inlier_ratio"] for s in p_stats],
        "mean_inlier_ratio": float(np.mean([s["inlier_ratio"] for s in p_stats])) if p_stats else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description="Run CV Term Project Experiments")
    parser.add_argument(
        "--exp",
        choices=["all", "E1a", "E1b", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"],
        default="all",
        help="Experiment to run (default: all)",
    )
    parser.add_argument("--set1", default="data/set1", help="Path to Set 1 frames folder")
    parser.add_argument("--set2", default="data/set2", help="Path to Set 2 frames folder")
    parser.add_argument("--video1", default="set1.mp4", help="Original Set 1 video for E7")
    parser.add_argument("--out", default="results", help="Output directory for figures and stats")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    _, imgs_bgr, imgs_gray = load_frames(args.set1)

    cp_path = os.path.join(args.set1, "checkpoints.json")
    checkpoints = json.load(open(cp_path)) if os.path.exists(cp_path) else {}

    stats_file = os.path.join(args.out, "experiment_stats.json")
    all_stats = json.load(open(stats_file)) if os.path.exists(stats_file) else {}

    if args.exp in ("all", "E1a"):
        all_stats["E1a"] = run_e1a(imgs_gray, args.out)
    if args.exp in ("all", "E1b"):
        all_stats["E1b"] = run_e1b(imgs_gray, args.out)
    if args.exp in ("all", "E2"):
        all_stats["E2"] = run_e2(imgs_gray, args.out)
    if args.exp in ("all", "E3"):
        all_stats["E3"] = run_e3(imgs_gray, checkpoints, args.out)
    if args.exp in ("all", "E4"):
        all_stats["E4"] = run_e4(imgs_gray, checkpoints, args.out)
    if args.exp in ("all", "E5"):
        all_stats["E5"] = run_e5(imgs_bgr, imgs_gray, args.out)
    if args.exp in ("all", "E6"):
        all_stats["E6"] = run_e6(imgs_bgr, imgs_gray, args.out)
    if args.exp in ("all", "E7"):
        all_stats["E7"] = run_e7(args.video1, args.out)
    if args.exp in ("all", "E8"):
        all_stats["E8"] = run_e8(imgs_bgr, imgs_gray, args.out)
    if args.exp in ("all", "E9"):
        all_stats["E9"] = run_e9(args.set2, args.out)

    with open(stats_file, "w") as f:
        json.dump(all_stats, f, indent=2)
    print(f"\n모든 실험 통계가 '{stats_file}'에 저장되었습니다.")


if __name__ == "__main__":
    main()