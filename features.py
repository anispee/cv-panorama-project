import numpy as np


def gaussian_kernel1d(sigma):
    if sigma <= 0:
        return np.array([1.0], dtype=np.float32)
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / np.sum(k)


def gaussian_blur(img, sigma):
    """순수 NumPy 분리형(Separable) 2D 가우시안 블러"""
    if sigma < 0.1:
        return img.astype(np.float32, copy=True)
    k = gaussian_kernel1d(sigma)
    r = len(k) // 2
    out = img.astype(np.float32)

    padded = np.pad(out, ((0, 0), (r, r)), mode="reflect")
    temp = np.zeros_like(out)
    for i, w in enumerate(k):
        temp += w * padded[:, i : i + out.shape[1]]

    padded = np.pad(temp, ((r, r), (0, 0)), mode="reflect")
    res = np.zeros_like(out)
    for i, w in enumerate(k):
        res += w * padded[i : i + out.shape[0], :]
    return res


def compute_gradients(img):
    """중앙 차분(Central difference) 기반 X, Y 그래디언트"""
    f = img.astype(np.float32)
    gx = np.zeros_like(f)
    gy = np.zeros_like(f)
    gx[:, 1:-1] = 0.5 * (f[:, 2:] - f[:, :-2])
    gy[1:-1, :] = 0.5 * (f[2:, :] - f[:-2, :])
    return gx, gy


def harris_detect(gray, sigma_d=1.0, sigma_i=2.0, k=0.04, thresh_rel=0.01, nms_radius=4, max_kpts=1500):
    """고정 스케일 Harris 코너 검출기 -> (N, 4) [x, y, octave(0), sigma(2.0)]"""
    smooth = gaussian_blur(gray, sigma_d)
    ix, iy = compute_gradients(smooth)

    ixx = gaussian_blur(ix * ix, sigma_i)
    iyy = gaussian_blur(iy * iy, sigma_i)
    ixy = gaussian_blur(ix * iy, sigma_i)

    det = ixx * iyy - ixy * ixy
    trace = ixx + iyy
    R = det - k * (trace ** 2)

    thresh = thresh_rel * R.max()
    if thresh <= 0:
        return np.zeros((0, 4), dtype=np.float32)

    H, W = R.shape
    pad = nms_radius
    R_pad = np.pad(R, pad, mode="constant", constant_values=-np.inf)
    is_max = R > thresh
    for dy in range(-pad, pad + 1):
        for dx in range(-pad, pad + 1):
            if dy == 0 and dx == 0:
                continue
            is_max &= R >= R_pad[pad + dy : pad + dy + H, pad + dx : pad + dx + W]

    border = 16
    is_max[:border, :] = False
    is_max[-border:, :] = False
    is_max[:, :border] = False
    is_max[:, -border:] = False

    ys, xs = np.where(is_max)
    scores = R[ys, xs]
    if len(scores) > max_kpts:
        top_idx = np.argsort(scores)[::-1][:max_kpts]
        ys, xs = ys[top_idx], xs[top_idx]

    return np.column_stack([
        xs.astype(np.float32),
        ys.astype(np.float32),
        np.zeros(len(xs), dtype=np.float32),
        np.full(len(xs), 2.0, dtype=np.float32),
    ])


def build_gaussian_pyramid(gray, num_octaves=4, s=3, sigma0=1.6):
    """가우시안 스케일 공간 및 DoG 피라미드 생성"""
    k = 2.0 ** (1.0 / s)
    base = gaussian_blur(gray.astype(np.float32), np.sqrt(max(sigma0 ** 2 - 0.5 ** 2, 0.01)))

    gauss_pyr = []
    dog_pyr = []
    sigmas_per_oct = [sigma0 * (k ** i) for i in range(s + 3)]

    cur = base
    for o in range(num_octaves):
        oct_imgs = [cur]
        for i in range(1, s + 3):
            sig_prev = sigmas_per_oct[i - 1]
            sig_curr = sigmas_per_oct[i]
            sig_diff = np.sqrt(max(sig_curr ** 2 - sig_prev ** 2, 1e-6))
            oct_imgs.append(gaussian_blur(oct_imgs[-1], sig_diff))
        gauss_pyr.append(oct_imgs)
        dog_pyr.append([oct_imgs[i + 1] - oct_imgs[i] for i in range(s + 2)])

        if o < num_octaves - 1:
            cur = oct_imgs[s][::2, ::2]

    return gauss_pyr, dog_pyr, sigmas_per_oct


def sift_detect(
    gray,
    num_octaves=4,
    s=3,
    sigma0=1.6,
    contrast_thresh=0.03,
    use_subpixel=True,
    use_edge_filter=True,
    edge_r=10.0,
):
    """SIFT 키포인트 검출기 (26-이웃 DoG 극값 탐색 + E1b 개선 토글)"""
    img_norm = gray.astype(np.float32) / 255.0
    gauss_pyr, dog_pyr, sigmas = build_gaussian_pyramid(img_norm, num_octaves, s, sigma0)
    k_step = 2.0 ** (1.0 / s)
    prelim_thresh = 0.5 * contrast_thresh / s if use_subpixel else contrast_thresh / s

    keypoints = []
    edge_thresh = ((edge_r + 1.0) ** 2) / edge_r

    for o, dogs in enumerate(dog_pyr):
        dog_stack = np.stack(dogs, axis=0)
        H, W = dog_stack.shape[1:]
        scale_factor = 2 ** o

        for scale_idx in range(1, s + 1):
            center = dog_stack[scale_idx, 1:-1, 1:-1]
            mask = np.abs(center) > prelim_thresh
            if not np.any(mask):
                continue

            is_max = mask.copy()
            is_min = mask.copy()
            for ds in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if ds == 0 and dy == 0 and dx == 0:
                            continue
                        nb = dog_stack[scale_idx + ds, 1 + dy : H - 1 + dy, 1 + dx : W - 1 + dx]
                        is_max &= center >= nb
                        is_min &= center <= nb

            ys, xs = np.where(is_max | is_min)
            ys += 1
            xs += 1

            for y, x in zip(ys, xs):
                si, yi, xi = scale_idx, int(y), int(x)
                val = dog_stack[si, yi, xi]
                offset = np.zeros(3, dtype=np.float32)

                # [E1b 개선 1] 3D Taylor 전개를 이용한 서브픽셀/서브스케일 보간 (Lowe 2004)
                if use_subpixel:
                    converged = False
                    for _ in range(5):
                        if yi < 1 or yi >= H - 1 or xi < 1 or xi >= W - 1 or si < 1 or si >= s + 1:
                            break
                        dx_g = 0.5 * (dog_stack[si, yi, xi + 1] - dog_stack[si, yi, xi - 1])
                        dy_g = 0.5 * (dog_stack[si, yi + 1, xi] - dog_stack[si, yi - 1, xi])
                        ds_g = 0.5 * (dog_stack[si + 1, yi, xi] - dog_stack[si - 1, yi, xi])
                        grad = np.array([dx_g, dy_g, ds_g], dtype=np.float64)

                        c0 = dog_stack[si, yi, xi]
                        dxx = dog_stack[si, yi, xi + 1] + dog_stack[si, yi, xi - 1] - 2.0 * c0
                        dyy = dog_stack[si, yi + 1, xi] + dog_stack[si, yi - 1, xi] - 2.0 * c0
                        dss = dog_stack[si + 1, yi, xi] + dog_stack[si - 1, yi, xi] - 2.0 * c0
                        dxy = 0.25 * (
                            dog_stack[si, yi + 1, xi + 1] - dog_stack[si, yi + 1, xi - 1]
                            - dog_stack[si, yi - 1, xi + 1] + dog_stack[si, yi - 1, xi - 1]
                        )
                        dxs = 0.25 * (
                            dog_stack[si + 1, yi, xi + 1] - dog_stack[si + 1, yi, xi - 1]
                            - dog_stack[si - 1, yi, xi + 1] + dog_stack[si - 1, yi, xi - 1]
                        )
                        dys = 0.25 * (
                            dog_stack[si + 1, yi + 1, xi] - dog_stack[si + 1, yi - 1, xi]
                            - dog_stack[si - 1, yi + 1, xi] + dog_stack[si - 1, yi - 1, xi]
                        )
                        Hess = np.array([
                            [dxx, dxy, dxs],
                            [dxy, dyy, dys],
                            [dxs, dys, dss],
                        ], dtype=np.float64)

                        try:
                            off = -np.linalg.solve(Hess, grad)
                        except np.linalg.LinAlgError:
                            break

                        if np.max(np.abs(off)) < 0.5:
                            val = c0 + 0.5 * np.dot(grad, off)
                            offset = off.astype(np.float32)
                            converged = True
                            break
                        xi += int(round(off[0]))
                        yi += int(round(off[1]))
                        si += int(round(off[2]))

                    if not converged or abs(val) < (contrast_thresh / s):
                        continue
                else:
                    if abs(val) < (contrast_thresh / s):
                        continue

                # [E1b 개선 2] 2x2 헤시안 행렬 주곡률 비율 기반 엣지 응답 제거 (Lowe 2004)
                if use_edge_filter:
                    if yi < 1 or yi >= H - 1 or xi < 1 or xi >= W - 1:
                        continue
                    c0 = dog_stack[si, yi, xi]
                    dxx = dog_stack[si, yi, xi + 1] + dog_stack[si, yi, xi - 1] - 2.0 * c0
                    dyy = dog_stack[si, yi + 1, xi] + dog_stack[si, yi - 1, xi] - 2.0 * c0
                    dxy = 0.25 * (
                        dog_stack[si, yi + 1, xi + 1] - dog_stack[si, yi + 1, xi - 1]
                        - dog_stack[si, yi - 1, xi + 1] + dog_stack[si, yi - 1, xi - 1]
                    )
                    tr = dxx + dyy
                    det = dxx * dyy - dxy * dxy
                    if det <= 0 or (tr * tr) / det >= edge_thresh:
                        continue

                sig_oct = sigmas[si] * (k_step ** offset[2])
                orig_x = (xi + offset[0]) * scale_factor
                orig_y = (yi + offset[1]) * scale_factor
                keypoints.append([orig_x, orig_y, float(o), sig_oct])

    if not keypoints:
        return np.zeros((0, 4), dtype=np.float32), gauss_pyr
    return np.array(keypoints, dtype=np.float32), gauss_pyr


def sift_describe(
    gray,
    kpts,
    gauss_pyr=None,
    s=3,
    sigma0=1.6,
    multi_orientation=True,
    clip_and_renorm=True,
    use_rootsift=True,
    uniform_window=False,
):
    """SIFT 기술자 (36-bin 주 방향 -> 16x16 윈도우 회전 -> 4x4x8 히스토그램)"""
    if len(kpts) == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 128), dtype=np.float32)

    if gauss_pyr is None:
        num_oct = int(np.max(kpts[:, 2])) + 1
        gauss_pyr, _, _ = build_gaussian_pyramid(gray.astype(np.float32) / 255.0, num_oct, s, sigma0)

    grad_cache = {}
    for o, oct_imgs in enumerate(gauss_pyr):
        grad_cache[o] = []
        for img in oct_imgs:
            gx, gy = compute_gradients(img)
            mag = np.hypot(gx, gy)
            ori = np.arctan2(gy, gx) % (2.0 * np.pi)
            grad_cache[o].append((mag, ori))

    k_step = 2.0 ** (1.0 / s)
    out_xy, out_descs = [], []

    grid_1d = np.arange(-7.5, 8.0, 1.0, dtype=np.float32)
    gu, gv = np.meshgrid(grid_1d, grid_1d)
    if uniform_window:
        # [E1b 효과가 없거나 역효과가 나는 후보 실험용] 가우시안 거리 가중치 제거
        gauss_win = np.ones_like(gu, dtype=np.float32)
    else:
        gauss_win = np.exp(-(gu ** 2 + gv ** 2) / (2.0 * (8.0 ** 2)))

    for kp in kpts:
        orig_x, orig_y, o_f, sig_oct = kp
        o = int(round(o_f))
        scale_factor = 2 ** o
        x_oct = orig_x / scale_factor
        y_oct = orig_y / scale_factor

        s_idx = int(np.clip(round(np.log(sig_oct / sigma0) / np.log(k_step)), 0, len(grad_cache[o]) - 1))
        mag, ori = grad_cache[o][s_idx]
        H, W = mag.shape

        win_sig = 1.5 * sig_oct
        rad = int(round(3.0 * win_sig))
        ix, iy = int(round(x_oct)), int(round(y_oct))
        if ix - rad < 1 or ix + rad >= W - 1 or iy - rad < 1 or iy + rad >= H - 1:
            continue

        yy, xx = np.mgrid[iy - rad : iy + rad + 1, ix - rad : ix + rad + 1]
        dx = xx - x_oct
        dy = yy - y_oct
        w = mag[yy, xx] * np.exp(-(dx ** 2 + dy ** 2) / (2.0 * (win_sig ** 2)))
        bins = (np.floor(ori[yy, xx] * (36.0 / (2.0 * np.pi))).astype(int)) % 36
        hist36 = np.bincount(bins.ravel(), weights=w.ravel(), minlength=36).astype(np.float32)

        h_pad = np.concatenate([hist36[-2:], hist36, hist36[:2]])
        hist36 = (h_pad[:-4] + 4 * h_pad[1:-3] + 6 * h_pad[2:-2] + 4 * h_pad[3:-1] + h_pad[4:]) / 16.0

        max_val = np.max(hist36)
        if max_val <= 0:
            continue

        # [E1b 개선 3] 주 방향 및 최대값 80% 이상 보조 방향 할당 (Lowe 2004)
        angles = []
        for b in range(36):
            prev_v = hist36[(b - 1) % 36]
            curr_v = hist36[b]
            next_v = hist36[(b + 1) % 36]
            if curr_v > prev_v and curr_v >= next_v:
                if curr_v == max_val or (multi_orientation and curr_v >= 0.8 * max_val):
                    denom = prev_v - 2.0 * curr_v + next_v
                    peak_b = b + (0.5 * (prev_v - next_v) / denom if abs(denom) > 1e-6 else 0.0)
                    angles.append((peak_b % 36.0) * (2.0 * np.pi / 36.0))

        step = (1.5 * sig_oct) / 4.0
        for theta in angles:
            cos_t, sin_t = np.cos(theta), np.sin(theta)
            sx = x_oct + (gu * cos_t - gv * sin_t) * step
            sy = y_oct + (gu * sin_t + gv * cos_t) * step

            if np.min(sx) < 1 or np.max(sx) >= W - 2 or np.min(sy) < 1 or np.max(sy) >= H - 2:
                continue

            x0 = np.floor(sx).astype(int)
            y0 = np.floor(sy).astype(int)
            fx = sx - x0
            fy = sy - y0

            m_sample = (
                (1 - fx) * (1 - fy) * mag[y0, x0]
                + fx * (1 - fy) * mag[y0, x0 + 1]
                + (1 - fx) * fy * mag[y0 + 1, x0]
                + fx * fy * mag[y0 + 1, x0 + 1]
            ) * gauss_win

            gx_i = (
                (1 - fx) * (1 - fy) * (mag[y0, x0] * np.cos(ori[y0, x0]))
                + fx * (1 - fy) * (mag[y0, x0 + 1] * np.cos(ori[y0, x0 + 1]))
                + (1 - fx) * fy * (mag[y0 + 1, x0] * np.cos(ori[y0 + 1, x0]))
                + fx * fy * (mag[y0 + 1, x0 + 1] * np.cos(ori[y0 + 1, x0 + 1]))
            )
            gy_i = (
                (1 - fx) * (1 - fy) * (mag[y0, x0] * np.sin(ori[y0, x0]))
                + fx * (1 - fy) * (mag[y0, x0 + 1] * np.sin(ori[y0, x0 + 1]))
                + (1 - fx) * fy * (mag[y0 + 1, x0] * np.sin(ori[y0 + 1, x0]))
                + fx * fy * (mag[y0 + 1, x0 + 1] * np.sin(ori[y0 + 1, x0 + 1]))
            )
            rel_ori = (np.arctan2(gy_i, gx_i) - theta) % (2.0 * np.pi)

            desc = np.zeros((4, 4, 8), dtype=np.float32)
            cy = (gv + 7.5) / 4.0 - 0.5
            cx = (gu + 7.5) / 4.0 - 0.5
            cb = rel_ori * (8.0 / (2.0 * np.pi))

            iy0 = np.floor(cy).astype(int)
            ix0 = np.floor(cx).astype(int)
            ib0 = np.floor(cb).astype(int)
            wy = cy - iy0
            wx = cx - ix0
            wb = cb - ib0

            for dy_i, w_y in ((0, 1.0 - wy), (1, wy)):
                yy_c = iy0 + dy_i
                valid_y = (yy_c >= 0) & (yy_c < 4)
                for dx_i, w_x in ((0, 1.0 - wx), (1, wx)):
                    xx_c = ix0 + dx_i
                    valid_xy = valid_y & (xx_c >= 0) & (xx_c < 4)
                    for db_i, w_b in ((0, 1.0 - wb), (1, wb)):
                        bb_c = (ib0 + db_i) % 8
                        weight = m_sample * w_y * w_x * w_b
                        np.add.at(desc, (yy_c[valid_xy], xx_c[valid_xy], bb_c[valid_xy]), weight[valid_xy])

            vec = desc.ravel()
            norm = np.linalg.norm(vec)
            if norm < 1e-6:
                continue
            vec /= norm

            # [E1b 개선 4] 0.2 클리핑 및 L2 재정규화 (비선형 조명 변화 억제, Lowe 2004)
            if clip_and_renorm:
                vec = np.minimum(vec, 0.2)
                norm2 = np.linalg.norm(vec)
                if norm2 < 1e-6:
                    continue
                vec /= norm2

            # [E1b 개선 5] RootSIFT (Arandjelovic & Zisserman 2012)
            if use_rootsift:
                vec = np.sqrt(vec / (np.sum(vec) + 1e-8))
                vec /= (np.linalg.norm(vec) + 1e-8)

            out_xy.append([orig_x, orig_y])
            out_descs.append(vec)

    if not out_xy:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 128), dtype=np.float32)
    return np.array(out_xy, dtype=np.float32), np.array(out_descs, dtype=np.float32)


def extract_features(gray, detector="sift", **kwargs):
    """Harris 또는 SIFT 통합 호출 인터페이스"""
    desc_keys = {"s", "sigma0", "multi_orientation", "clip_and_renorm", "use_rootsift", "uniform_window"}
    desc_args = {k: v for k, v in kwargs.items() if k in desc_keys}

    if detector == "harris":
        kpts = harris_detect(gray)
        return sift_describe(gray, kpts, gauss_pyr=None, **desc_args)
    else:
        det_keys = {"num_octaves", "s", "sigma0", "contrast_thresh", "use_subpixel", "use_edge_filter", "edge_r"}
        det_args = {k: v for k, v in kwargs.items() if k in det_keys}
        kpts, gpyr = sift_detect(gray, **det_args)
        return sift_describe(gray, kpts, gauss_pyr=gpyr, **desc_args)


def match_descriptors(desc_a, desc_b, ratio=0.75):
    """L2 거리 기반 최근접 이웃 탐색 + Ratio Test (ratio=None이면 Ratio Test 미적용)"""
    if len(desc_a) == 0 or len(desc_b) < 2:
        return np.zeros((0, 2), dtype=int)

    sq_a = np.sum(desc_a ** 2, axis=1, keepdims=True)
    sq_b = np.sum(desc_b ** 2, axis=1, keepdims=True).T
    dist = np.sqrt(np.maximum(sq_a + sq_b - 2.0 * (desc_a @ desc_b.T), 0.0))

    if ratio is None:
        best_idx = np.argmin(dist, axis=1)
        return np.column_stack([np.arange(len(desc_a)), best_idx])

    part = np.argpartition(dist, 1, axis=1)[:, :2]
    row_idx = np.arange(len(desc_a))
    d0 = dist[row_idx, part[:, 0]]
    d1 = dist[row_idx, part[:, 1]]

    swap = d0 > d1
    best_idx = np.where(swap, part[:, 1], part[:, 0])
    d_nearest = np.where(swap, d1, d0)
    d_second = np.where(swap, d0, d1)

    keep = d_nearest < ratio * d_second
    return np.column_stack([row_idx[keep], best_idx[keep]])