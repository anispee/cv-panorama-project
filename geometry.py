import numpy as np


def normalize_points(pts):
    """Hartley 좌표 정규화: 중심(0,0), 원점으로부터 평균 거리 sqrt(2)로 스케일링"""
    pts = np.asarray(pts, dtype=np.float64)
    mean = np.mean(pts, axis=0)
    shifted = pts - mean
    mean_dist = np.mean(np.sqrt(np.sum(shifted ** 2, axis=1)))
    scale = np.sqrt(2.0) / max(mean_dist, 1e-8)

    T = np.array([
        [scale, 0.0, -scale * mean[0]],
        [0.0, scale, -scale * mean[1]],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    pts_norm = shifted * scale
    return pts_norm, T


def compute_homography_dlt(pts1, pts2, normalize=True):
    """Direct Linear Transform (Ah = 0) 기반 호모그래피 추정"""
    pts1 = np.asarray(pts1, dtype=np.float64)
    pts2 = np.asarray(pts2, dtype=np.float64)
    N = len(pts1)
    if N < 4:
        return np.eye(3, dtype=np.float64)

    if normalize:
        p1, T1 = normalize_points(pts1)
        p2, T2 = normalize_points(pts2)
    else:
        p1, p2 = pts1, pts2
        T1 = T2 = np.eye(3, dtype=np.float64)

    x, y = p1[:, 0], p1[:, 1]
    xp, yp = p2[:, 0], p2[:, 1]
    zeros = np.zeros(N, dtype=np.float64)
    ones = np.ones(N, dtype=np.float64)

    A1 = np.column_stack([-x, -y, -ones, zeros, zeros, zeros, xp * x, xp * y, xp])
    A2 = np.column_stack([zeros, zeros, zeros, -x, -y, -ones, yp * x, yp * y, yp])
    A = np.vstack([A1, A2])

    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)

    if normalize:
        H = np.linalg.inv(T2) @ H @ T1

    if abs(H[2, 2]) > 1e-12:
        H /= H[2, 2]
    return H


def apply_homography(H, pts):
    """2D 점 집합 (N, 2)에 호모그래피 H 적용"""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    hom = np.column_stack([pts, np.ones(len(pts), dtype=np.float64)]) @ H.T
    w = np.where(np.abs(hom[:, 2:3]) < 1e-12, 1e-12, hom[:, 2:3])
    return hom[:, :2] / w


def ransac_homography(
    pts1,
    pts2,
    num_iters=500,
    thresh=3.0,
    normalize=True,
    refit=True,
    seed=42,
):
    """RANSAC 호모그래피 추정 (4점 샘플링 -> 인라이어 판별 -> 선택적 전체 인라이어 재피팅)"""
    pts1 = np.asarray(pts1, dtype=np.float64)
    pts2 = np.asarray(pts2, dtype=np.float64)
    N = len(pts1)
    if N < 4:
        return np.eye(3, dtype=np.float64), np.zeros(N, dtype=bool), {"iters_to_best": 0, "inlier_ratio": 0.0}

    rng = np.random.default_rng(seed)
    best_inliers = np.zeros(N, dtype=bool)
    best_count = -1
    best_H_4pt = np.eye(3, dtype=np.float64)
    iters_to_best = 0

    for it in range(1, num_iters + 1):
        idx = rng.choice(N, size=4, replace=False)
        H_cand = compute_homography_dlt(pts1[idx], pts2[idx], normalize=normalize)
        proj = apply_homography(H_cand, pts1)
        err = np.linalg.norm(proj - pts2, axis=1)
        inliers = err < thresh
        cnt = int(np.sum(inliers))

        if cnt > best_count:
            best_count = cnt
            best_inliers = inliers
            best_H_4pt = H_cand
            iters_to_best = it

    if refit and best_count >= 4:
        H_final = compute_homography_dlt(pts1[best_inliers], pts2[best_inliers], normalize=normalize)
    else:
        H_final = best_H_4pt

    inlier_ratio = float(best_count) / max(N, 1)
    w_clamped = np.clip(inlier_ratio, 0.05, 0.999)
    theo_iters = float(np.log(0.01) / np.log(1.0 - (w_clamped ** 4)))

    info = {
        "inliers": best_count,
        "total_matches": N,
        "inlier_ratio": inlier_ratio,
        "iters_to_best": iters_to_best,
        "theoretical_iters_99": theo_iters,
    }
    return H_final, best_inliers, info


def chain_homographies(pairwise_H, ref_mode="middle"):
    """인접 프레임 호모그래피 리스트를 기준 프레임('first' 또는 'middle') 좌표계로 체이닝"""
    num_frames = len(pairwise_H) + 1
    ref_idx = 0 if ref_mode == "first" else num_frames // 2

    H_to_ref = [None] * num_frames
    H_to_ref[ref_idx] = np.eye(3, dtype=np.float64)

    for i in range(ref_idx - 1, -1, -1):
        H = H_to_ref[i + 1] @ pairwise_H[i]
        H_to_ref[i] = H / (H[2, 2] if abs(H[2, 2]) > 1e-12 else 1.0)

    for i in range(ref_idx + 1, num_frames):
        H = H_to_ref[i - 1] @ np.linalg.inv(pairwise_H[i - 1])
        H_to_ref[i] = H / (H[2, 2] if abs(H[2, 2]) > 1e-12 else 1.0)

    return H_to_ref, ref_idx


def polygon_mask(H_box, W_box, quad_pts):
    """사각형 꼭짓점(4, 2) 내부 픽셀 마스크 생성"""
    yy, xx = np.mgrid[0:H_box, 0:W_box]
    signs = []
    for i in range(4):
        p1 = quad_pts[i]
        p2 = quad_pts[(i + 1) % 4]
        cross = (xx - p1[0]) * (p2[1] - p1[1]) - (yy - p1[1]) * (p2[0] - p1[0])
        signs.append(cross)
    pos = np.all([s >= -1e-6 for s in signs], axis=0)
    neg = np.all([s <= 1e-6 for s in signs], axis=0)
    return pos | neg


def compute_canvas_bounds(shapes, H_to_ref, max_dim=7000):
    """전체 파노라마 캔버스 크기와 오프셋 행렬 계산"""
    all_corners = []
    for (h, w), H in zip(shapes, H_to_ref):
        corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
        warped = apply_homography(H, corners)
        all_corners.append(warped)
    pts = np.vstack(all_corners)

    min_x, min_y = np.floor(np.min(pts, axis=0)).astype(int)
    max_x, max_y = np.ceil(np.max(pts, axis=0)).astype(int)

    if (max_x - min_x) > max_dim or (max_y - min_y) > max_dim:
        cx, cy = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)
        min_x = int(cx - max_dim // 2)
        max_x = int(cx + max_dim // 2)
        min_y = int(cy - max_dim // 2)
        max_y = int(cy + max_dim // 2)

    canvas_w = max(1, max_x - min_x + 1)
    canvas_h = max(1, max_y - min_y + 1)
    T_offset = np.array([
        [1.0, 0.0, -float(min_x)],
        [0.0, 1.0, -float(min_y)],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return T_offset, canvas_w, canvas_h


def warp_frame(img, H_canvas, canvas_w, canvas_h, mode="inverse", interp="bilinear"):
    """Forward / Inverse Warping + Nearest / Bilinear 보간 (E5 비교 지원)"""
    h, w = img.shape[:2]
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
    w_corners = apply_homography(H_canvas, corners)

    x0 = max(0, int(np.floor(np.min(w_corners[:, 0]))))
    x1 = min(canvas_w - 1, int(np.ceil(np.max(w_corners[:, 0]))))
    y0 = max(0, int(np.floor(np.min(w_corners[:, 1]))))
    y1 = min(canvas_h - 1, int(np.ceil(np.max(w_corners[:, 1]))))

    out = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    valid_mask = np.zeros((canvas_h, canvas_w), dtype=bool)

    if x1 <= x0 or y1 <= y0:
        return out, valid_mask, 0

    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    local_corners = w_corners - np.array([x0, y0])
    expected_poly = polygon_mask(bh, bw, local_corners)

    if mode == "inverse":
        H_inv = np.linalg.inv(H_canvas)
        yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
        grid_pts = np.column_stack([xx.ravel(), yy.ravel()])
        src_pts = apply_homography(H_inv, grid_pts)
        u = src_pts[:, 0].reshape(bh, bw)
        v = src_pts[:, 1].reshape(bh, bw)

        in_bounds = (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
        patch = np.zeros((bh, bw, 3), dtype=np.uint8)

        if np.any(in_bounds):
            ub = u[in_bounds]
            vb = v[in_bounds]
            if interp == "nearest":
                ui = np.clip(np.round(ub).astype(int), 0, w - 1)
                vi = np.clip(np.round(vb).astype(int), 0, h - 1)
                patch[in_bounds] = img[vi, ui]
            else:
                u0 = np.floor(ub).astype(int)
                v0 = np.floor(vb).astype(int)
                u1 = np.minimum(u0 + 1, w - 1)
                v1 = np.minimum(v0 + 1, h - 1)
                fu = (ub - u0)[:, None]
                fv = (vb - v0)[:, None]

                val = (
                    (1 - fu) * (1 - fv) * img[v0, u0]
                    + fu * (1 - fv) * img[v0, u1]
                    + (1 - fu) * fv * img[v1, u0]
                    + fu * fv * img[v1, u1]
                )
                patch[in_bounds] = np.clip(np.round(val), 0, 255).astype(np.uint8)

        out[y0 : y1 + 1, x0 : x1 + 1] = patch
        valid_mask[y0 : y1 + 1, x0 : x1 + 1] = in_bounds
        holes = int(np.sum(expected_poly & (~in_bounds)))
        return out, valid_mask, holes

    else:
        vv, uu = np.mgrid[0:h, 0:w]
        src_pts = np.column_stack([uu.ravel(), vv.ravel()])
        dst_pts = apply_homography(H_canvas, src_pts)
        xd = dst_pts[:, 0] - x0
        yd = dst_pts[:, 1] - y0
        colors = img.reshape(-1, 3).astype(np.float64)

        if interp == "nearest":
            xi = np.round(xd).astype(int)
            yi = np.round(yd).astype(int)
            ok = (xi >= 0) & (xi < bw) & (yi >= 0) & (yi < bh)
            patch = np.zeros((bh, bw, 3), dtype=np.uint8)
            filled = np.zeros((bh, bw), dtype=bool)
            patch[yi[ok], xi[ok]] = colors[ok].astype(np.uint8)
            filled[yi[ok], xi[ok]] = True
        else:
            xf = np.floor(xd).astype(int)
            yf = np.floor(yd).astype(int)
            fx = xd - xf
            fy = yd - yf
            acc_rgb = np.zeros((bh, bw, 3), dtype=np.float64)
            acc_w = np.zeros((bh, bw), dtype=np.float64)

            for dy_i, wy in ((0, 1.0 - fy), (1, fy)):
                yn = yf + dy_i
                for dx_i, wx in ((0, 1.0 - fx), (1, fx)):
                    xn = xf + dx_i
                    w_tot = wy * wx
                    ok = (xn >= 0) & (xn < bw) & (yn >= 0) & (yn < bh) & (w_tot > 0)
                    np.add.at(acc_rgb, (yn[ok], xn[ok]), colors[ok] * w_tot[ok, None])
                    np.add.at(acc_w, (yn[ok], xn[ok]), w_tot[ok])

            filled = acc_w > 1e-6
            patch = np.zeros((bh, bw, 3), dtype=np.uint8)
            patch[filled] = np.clip(np.round(acc_rgb[filled] / acc_w[filled, None]), 0, 255).astype(np.uint8)

        out[y0 : y1 + 1, x0 : x1 + 1] = patch
        valid_mask[y0 : y1 + 1, x0 : x1 + 1] = filled
        holes = int(np.sum(expected_poly & (~filled)))
        return out, valid_mask, holes


def blend_panorama(warped_imgs, warped_masks, band_width=50):
    """겹치는 영역 중앙 기준 선형 alpha 램프 블렌딩 (E6 비교 지원)"""
    canvas = warped_imgs[0].astype(np.float32)
    c_mask = warped_masks[0].copy()

    for img2, mask2 in zip(warped_imgs[1:], warped_masks[1:]):
        img2_f = img2.astype(np.float32)
        overlap = c_mask & mask2
        only2 = mask2 & (~c_mask)

        canvas[only2] = img2_f[only2]

        if np.any(overlap):
            y1, x1 = np.where(c_mask)
            y2, x2 = np.where(mask2)
            vec = np.array([np.mean(x2) - np.mean(x1), np.mean(y2) - np.mean(y1)], dtype=np.float64)
            norm = np.linalg.norm(vec)
            u_vec = vec / norm if norm > 1e-6 else np.array([1.0, 0.0])

            oy, ox = np.where(overlap)
            proj = ox * u_vec[0] + oy * u_vec[1]
            p_min, p_max = np.min(proj), np.max(proj)
            p_mid = 0.5 * (p_min + p_max)
            d = proj - p_mid

            if band_width == 0:
                alpha = (d < 0).astype(np.float32)
            elif band_width == "full":
                span = max(p_max - p_min, 1.0)
                alpha = np.clip(0.5 - d / span, 0.0, 1.0).astype(np.float32)
            else:
                bw = float(band_width)
                alpha = np.clip(0.5 - d / bw, 0.0, 1.0).astype(np.float32)

            alpha_3 = alpha[:, None]
            canvas[oy, ox] = alpha_3 * canvas[oy, ox] + (1.0 - alpha_3) * img2_f[oy, ox]

        c_mask |= mask2

    return np.clip(np.round(canvas), 0, 255).astype(np.uint8)