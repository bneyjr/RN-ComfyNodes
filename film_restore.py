"""Film restoration nodes for ComfyUI (dirt + scratch removal for film scans).

Nodes:
  FilmDirtRemove    - removes temporally-inconsistent defects (dust, dirt,
                      hair, sparkle) by pulling pixels from motion-compensated
                      adjacent frames (temporal median).
  FilmScratchRemove  - removes persistent thin scratch lines (vertical or
                      horizontal) via directional morphological detection and
                      row interpolation from flanking pixels.
  FilmDecimate      - drops duplicate captured frames from a projector/
                      camera capture (one kept frame per film frame) so the
                      output plays smoothly at the film's true fps.

Both nodes take an IMAGE batch (B, H, W, C), return the repaired IMAGE batch
(same B, H, W, C) plus a defect-mask IMAGE batch for QC. They can be placed
anywhere a frame batch flows (e.g. between a crop node and a save node).

Core logic is ComfyUI-import-free (torch only) so it can be unit tested by
direct import.
© 2026 Raspberry Productions.
"""

import math

import torch
import torch.nn.functional as F

_CATEGORY = "film_restore"

print("[film_restore] pack v2.9 (2026-11-19, CUDA device fix in FilmBandRemove) loaded: FilmIlluminationFix "
      "(reference/corner_vignette/full_field), FilmBlobRemove, "
      "FilmStabilize, FilmDirtRemove, FilmScratchRemove "
      "(chroma+verticality+full-extent gates), FilmDecimate (drop "
      "duplicate projector-capture frames), FilmBandRemove (electrical "
      "noise band)")


# ------------------------------------------------------------------ helpers

def _luma(frames):
    """(B,H,W,C) or (H,W,C) -> (...,H,W) luma."""
    if frames.shape[-1] >= 3:
        r, g, b = frames[..., 0:1], frames[..., 1:2], frames[..., 2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b
    else:
        y = frames[..., 0:1]
    return y.squeeze(-1)


def _odd(k):
    k = int(max(k, 1))
    return k if k % 2 == 1 else k + 1


def _maxpool(x, kh, kw):
    """x: (1,1,H,W) float -> max pool, same size."""
    return F.max_pool2d(x, kernel_size=(kh, kw), stride=1,
                        padding=(kh // 2, kw // 2))


def _minpool(x, kh, kw):
    return -_maxpool(-x, kh, kw)


def _dilate(mask, kh=3, kw=3, iters=1):
    """bool (H,W) dilated by a (kh,kw) box."""
    m = mask
    for _ in range(iters):
        m = _maxpool(m[None, None].float(), kh, kw)[0, 0] > 0.5
    return m


def _erode(mask, kh=3, kw=3):
    m = mask[None, None].float()
    return _minpool(m, kh, kw)[0, 0] > 0.5


def _shift_img(img, dy, dx):
    """(...,H,W) shifted so aligned[y,x] = img[y-dy, x-dx], replicate edges."""
    squeeze = img.dim() == 2
    if squeeze:
        img = img[None]
    h, w = img.shape[-2], img.shape[-1]
    out = F.pad(img, (max(dx, 0), max(-dx, 0), max(dy, 0), max(-dy, 0)),
                mode="replicate")
    y0 = max(-dy, 0)
    x0 = max(-dx, 0)
    out = out[..., y0:y0 + h, x0:x0 + w]
    return out[0] if squeeze else out


_HANN_CACHE = {}


def _hann2(h, w, device):
    key = (h, w, str(device))
    if key not in _HANN_CACHE:
        a = torch.hann_window(h, device=device)
        b = torch.hann_window(w, device=device)
        _HANN_CACHE[key] = (a[:, None] * b[None, :])
    return _HANN_CACHE[key]


def _estimate_shift(ref, mov, max_shift=96):
    """Global integer shift (dy, dx) aligning mov onto ref. Thin wrapper
    around the robust correlation estimator (_xcorr_peak)."""
    dy, dx, _conf = _xcorr_peak(ref, mov, max_shift)
    if abs(dy) > max_shift or abs(dx) > max_shift:
        return 0, 0
    return int(round(dy)), int(round(dx))


# ---------------------------------------------------------------- temporal

def _feather(mask_bool, feather):
    """bool (H,W) -> soft float (H,W): box-blurred, 0..1."""
    f = int(max(feather, 0))
    m = mask_bool[None, None].float()
    if f == 0:
        return m[0, 0]
    k = _odd(2 * f + 1)
    return F.avg_pool2d(m, k, stride=1, padding=k // 2)[0, 0]


def _dirt_frame(center_c, neigh_list_c, center_g, neigh_g_list,
                dev_thr, cons_thr, max_size, grow, feather):
    """center_c: (C,H,W); neigh_list_c: [(C,H,W), ...]; *_g: (H,W) luma."""
    if not neigh_list_c:
        return center_c, None
    stack_g = torch.stack(neigh_g_list, dim=0)       # (K,H,W)
    med_g = stack_g.median(dim=0).values             # (H,W)
    cons = (stack_g - med_g[None]).abs().amax(dim=0) # neighbor agreement
    dev = (center_g - med_g).abs()                   # center deviation
    cand = (dev > dev_thr) & (cons < cons_thr)       # temporally-inconsistent
    if cand.sum() == 0:
        return center_c, torch.zeros_like(cand)
    m = _dilate(cand, 3, 3, iters=1 + int(max(grow, 0)))
    if max_size >= 3:
        s = _odd(max_size)
        big = _dilate(_erode(m, s, s), s, s)
        m = m & ~big
    soft = _feather(m, feather).clamp(0.0, 1.0)      # (H,W)
    if soft.sum() == 0:
        return center_c, torch.zeros_like(cand)
    stack_c = torch.stack(neigh_list_c, dim=0)       # (K,C,H,W)
    med_c = stack_c.median(dim=0).values             # (C,H,W)
    s3 = soft[None]                                   # (1,H,W)
    out = center_c * (1.0 - s3) + med_c * s3
    return out, m


class FilmDirtRemove:
    """Remove dust/dirt/hair/sparkle by pulling pixels from motion-compensated
    adjacent frames (temporal median). IMAGE in -> repaired IMAGE + defect
    mask IMAGE out."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
            },
            "optional": {
                "temporal_radius": ("INT",
                    {"default": 2, "min": 1, "max": 4, "step": 1}),
                "deviation_threshold": ("FLOAT",
                    {"default": 0.10, "min": 0.01, "max": 0.50, "step": 0.005}),
                "consistency_threshold": ("FLOAT",
                    {"default": 0.05, "min": 0.005, "max": 0.50, "step": 0.005}),
                "max_defect_size": ("INT",
                    {"default": 32, "min": 1, "max": 512, "step": 1}),
                "mask_grow": ("INT",
                    {"default": 2, "min": 0, "max": 8, "step": 1}),
                "feather": ("INT",
                    {"default": 1, "min": 0, "max": 4, "step": 1}),
                "motion_compensation": (["global_phase", "none"],),
                "strength": ("FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "use_gpu": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("images", "defect_mask")
    FUNCTION = "run"
    CATEGORY = _CATEGORY

    def run(self, images, temporal_radius=2, deviation_threshold=0.10,
            consistency_threshold=0.05, max_defect_size=32, mask_grow=2,
            feather=1, motion_compensation="global_phase", strength=1.0,
            use_gpu=True):
        B = images.shape[0]
        if B < 2:
            print("[FilmDirtRemove] single frame, nothing to compare - passthrough")
            return (images, images * 0.0)
        dev_name = images.device
        if (use_gpu and dev_name.type == "cpu" and torch.cuda.is_available()):
            work = "cuda"
        else:
            work = dev_name
        r = int(max(1, temporal_radius))
        frames = images.permute(0, 3, 1, 2).contiguous()  # (B,C,H,W)
        grays = _luma(images)                              # (B,H,W)
        out = torch.empty_like(frames)
        masks = torch.zeros(B, frames.shape[2], frames.shape[3],
                            dtype=torch.float32, device=frames.device)
        mc = (motion_compensation == "global_phase")
        for t in range(B):
            lo = max(0, t - r)
            hi = min(B, t + r + 1)
            idxs = [i for i in range(lo, hi) if i != t]
            if not idxs:
                out[t] = frames[t]
                continue
            if work != dev_name:
                c = frames[t].to(work, non_blocking=False)
                cg = grays[t].to(work, non_blocking=False)
                neigh = [frames[i].to(work, non_blocking=False) for i in idxs]
                ng = [grays[i].to(work, non_blocking=False) for i in idxs]
            else:
                c, cg = frames[t], grays[t]
                neigh = [frames[i] for i in idxs]
                ng = [grays[i] for i in idxs]
            if mc:
                for j in range(len(neigh)):
                    dy, dx = _estimate_shift(cg, ng[j])
                    if dy or dx:
                        neigh[j] = _shift_img(neigh[j], dy, dx)
                        ng[j] = _shift_img(ng[j], dy, dx)
            rep, m = _dirt_frame(c, neigh, cg, ng,
                                 deviation_threshold,
                                 consistency_threshold,
                                 max_defect_size, mask_grow, feather)
            out[t] = rep.to(dev_name, non_blocking=False)
            if m is not None:
                masks[t] = m.to(dev_name, non_blocking=False)
            if (t + 1) % 50 == 0:
                print("[FilmDirtRemove] frame %d / %d" % (t + 1, B))
        out = out.permute(0, 2, 3, 1).contiguous().clamp(0.0, 1.0)
        if strength < 1.0:
            out = images * (1.0 - strength) + out * strength
        mask_out = masks[..., None].expand(-1, -1, -1, 3).contiguous()
        return (out, mask_out)


# ---------------------------------------------------------------- scratches

def _fill_rows(img, mask):
    """img: (C,H,W); mask: (H,W) bool. Linear interpolation across masked
    runs from nearest unmasked pixels left/right. Whole-row fallback keeps
    the original pixel."""
    C, H, W = img.shape
    dev = img.device
    valid = ~mask
    idx = torch.arange(W, device=dev)
    neg = torch.full_like(idx, -1)
    left = torch.cummax(torch.where(valid, idx, neg), dim=1).values
    ridx = (W - 1) - idx
    rleft = torch.cummax(torch.where(valid.flip(1), ridx, neg), dim=1).values
    right = torch.where(rleft < 0, W + 1, (W - 1) - rleft)
    ls = left.clamp(min=0)
    rs = right.clamp(max=W - 1)
    vimg = img.permute(1, 2, 0)                          # (H,W,C)
    gather_idx = lambda i: i[..., None].expand(H, W, C)
    vl = vimg.gather(1, gather_idx(ls))
    vr = vimg.gather(1, gather_idx(rs))
    denom = (right - left).float().clamp(min=1)
    tt = ((idx[None, :].float() - left.float()) / denom).clamp(0, 1)
    fill = vl * (1.0 - tt[..., None]) + vr * tt[..., None]
    has_l = (left >= 0)[..., None]
    has_r = (right < W)[..., None]
    fill = torch.where(has_l & has_r, fill,
                       torch.where(has_l, vl,
                                   torch.where(has_r, vr, vimg)))
    out = torch.where(mask[..., None], fill, vimg)
    return out.permute(2, 0, 1).contiguous()


class FilmScratchRemove:
    """Remove persistent thin scratch lines (usually vertical) by detecting
    thin bright/dark lines and interpolating across them. Works per frame.

    Full-extent gate: real emulsion scratches are dragged along the film
    travel direction and cross the ENTIRE frame top-to-bottom (or
    left-right in horizontal mode). Vertical content objects (poles,
    posts, building edges) usually start/stop mid-frame, so lines whose
    candidates do not reach both frame edges within edge_tolerance are
    rejected. Set edge_tolerance >= 0.45 to disable (old behavior)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
            },
            "optional": {
                "direction": (["vertical", "horizontal"],),
                "contrast": ("FLOAT",
                    {"default": 0.055, "min": 0.005, "max": 0.5, "step": 0.005}),
                "max_line_width": ("INT",
                    {"default": 3, "min": 1, "max": 16, "step": 1}),
                "min_length": ("INT",
                    {"default": 32, "min": 4, "max": 2000, "step": 1}),
                "pad": ("INT",
                    {"default": 1, "min": 0, "max": 8, "step": 1}),
                "smooth": ("INT",
                    {"default": 2, "min": 0, "max": 10, "step": 1}),
                "detect": (["both", "bright", "dark"],),
                "strength": ("FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "protect_mask": ("IMAGE",),
                "max_chroma": ("FLOAT",
                    {"default": 0.06, "min": 0.0, "max": 0.5, "step": 0.01}),
                "max_tilt": ("FLOAT",
                    {"default": 0.06, "min": 0.0, "max": 0.5, "step": 0.01}),
                "edge_tolerance": ("FLOAT",
                    {"default": 0.03, "min": 0.0, "max": 0.45,
                     "step": 0.01}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("images", "scratch_mask")
    FUNCTION = "run"
    CATEGORY = _CATEGORY

    def run(self, images, direction="vertical", contrast=0.055,
            max_line_width=3, min_length=32, pad=1, smooth=2,
            detect="both", strength=1.0, protect_mask=None,
            max_chroma=0.06, max_tilt=0.06, edge_tolerance=0.03):
        B, H, W, C = images.shape
        frames = images.permute(0, 3, 1, 2).contiguous()   # (B,C,H,W)
        out = frames.clone()
        masks = torch.zeros(B, H, W, dtype=torch.float32,
                            device=frames.device)
        lw = _odd(2 * int(max(max_line_width, 1)) + 1)
        ml = _odd(int(min_length))
        border = 8
        for t in range(B):
            img = frames[t]
            if direction == "horizontal":
                img = img.transpose(-1, -2)
            g = _luma(img.permute(1, 2, 0))[None, None]     # (1,1,h,w)
            opened = _maxpool(_minpool(g, 1, lw), 1, lw)
            resid = g - opened
            cand = torch.zeros_like(g[0, 0], dtype=torch.bool)
            if detect in ("both", "bright"):
                cand = cand | (resid[0, 0] > contrast)
            if detect in ("both", "dark"):
                cand = cand | (resid[0, 0] < -contrast)
            if cand.sum() == 0:
                continue
            # chroma gate: an emulsion scratch is a brightness-only defect -
            # it modulates the SAME content underneath, so its CHROMA
            # EXCESS vs the local background stays ~0 even over colored
            # content. A genuinely colored thin object (pole with blue
            # markings) has chroma excess far above its flanks somewhere
            # along its length. Window-max the excess over min_length rows
            # and reject if it exceeds max_chroma. (>= 0.5 disables.)
            if C >= 3 and float(max_chroma) < 0.5:
                rgb = frames[t] if direction != "horizontal" else \
                    frames[t].transpose(-1, -2)
                chroma = rgb.max(0).values - rgb.min(0).values
                bg_chroma = F.avg_pool2d(chroma[None, None], 15, stride=1,
                                         padding=7)[0, 0]
                excess = (chroma - bg_chroma).clamp(min=0)
                cmax = _maxpool(excess[None, None], ml, 1)[0, 0]
                cand = cand & (cmax <= float(max_chroma))
                if cand.sum() == 0:
                    continue
            # protect_mask: painted exclusion zones (frame orientation)
            if protect_mask is not None:
                pmt = protect_mask
                if pmt.shape[0] == 1:
                    pm = pmt[0]
                elif t < pmt.shape[0]:
                    pm = pmt[t]
                else:
                    pm = pmt[-1]
                pm = pm.mean(-1) > 0.5
                if pm.shape != (H, W):
                    pm = F.interpolate(
                        pm[None, None].float(), size=(H, W),
                        mode="nearest")[0, 0] > 0.5
                if direction == "horizontal":
                    pm = pm.transpose(0, 1)
                cand = cand & ~pm
                if cand.sum() == 0:
                    continue
            extent = _erode(cand, ml, 1)                     # length gate
            cand = cand & extent
            if cand.sum() == 0:
                continue
            if max_tilt < 0.5:
                cand = _verticality_gate(cand, max_tilt)     # dead-vertical
                if cand.sum() == 0:
                    continue
            cand = _full_extent_gate(cand, edge_tolerance)   # edge-to-edge
            if cand.sum() == 0:
                continue
            m = _dilate(cand, 1, _odd(2 * int(pad) + 3))
            m = _dilate(m, 3, 1, iters=1)
            if border > 0 and (H > 2 * border and W > 2 * border):
                m[:border, :] = False
                m[-border:, :] = False
                m[:, :border] = False
                m[:, -border:] = False
            if m.sum() == 0:
                continue
            rep = _fill_rows(img, m)
            if smooth > 0:
                msoft = _feather(m, 1)[None]                 # (1,h,w)
                for _ in range(int(smooth)):
                    sm = F.avg_pool2d(rep[None], (3, 1), stride=1,
                                       padding=(1, 0))[0]
                    rep = rep * (1 - msoft[0][None]) + sm * msoft[0][None]
            if direction == "horizontal":
                rep = rep.transpose(-1, -2)
                m = m.transpose(0, 1)
            out[t] = rep
            masks[t] = m.float()
            if (t + 1) % 50 == 0:
                print("[FilmScratchRemove] frame %d / %d" % (t + 1, B))
        out = out.permute(0, 2, 3, 1).contiguous().clamp(0.0, 1.0)
        if strength < 1.0:
            out = images * (1.0 - strength) + out * strength
        mask_out = masks[..., None].expand(-1, -1, -1, 3).contiguous()
        return (out, mask_out)


# -------------------------------------------------------------- stabilization

def _verticality_gate(cand, max_tilt=0.06):
    """Keep only candidate lines that run dead-vertical (|dx/dy| <=
    max_tilt px per row). Emulsion scratches run along the film travel
    direction - perfectly vertical in the frame - while angled content
    edges (leaning poles, cables, building edges) only LOOK vertical
    locally and drift over their length."""
    h, w = cand.shape
    col_any = cand.any(dim=0)
    xs = torch.nonzero(col_any).flatten().tolist()
    if not xs:
        return cand
    keep = torch.zeros_like(cand)
    clusters = []
    start = prev = xs[0]
    for x in xs[1:]:
        if x > prev + 3:
            clusters.append((start, prev))
            start = x
        prev = x
    clusters.append((start, prev))
    for x0, x1 in clusters:
        sub = cand[:, x0:x1 + 1]
        rowsel = sub.any(dim=1)
        ys = torch.nonzero(rowsel).flatten().float()
        if ys.numel() < 8:
            keep[:, x0:x1 + 1] |= sub   # too short to judge tilt
            continue
        wcol = sub.float()
        col_idx = torch.arange(x0, x1 + 1, device=cand.device).float()
        sums = wcol.sum(dim=1)
        cx = (wcol * col_idx).sum(dim=1) / sums.clamp(min=1e-6)
        cx = cx[rowsel]
        ym = ys.mean()
        xm = cx.mean()
        den = float(((ys - ym) ** 2).sum())
        slope = (float(((ys - ym) * (cx - xm)).sum()) / den
                 if den > 1e-6 else 0.0)
        if abs(slope) <= float(max_tilt):
            keep[:, x0:x1 + 1] |= sub
    return cand & keep


def _full_extent_gate(cand, edge_tolerance=0.03):
    """Keep only line clusters whose candidate pixels reach BOTH the top
    and the bottom of the frame (within edge_tolerance of the frame
    height). Real emulsion scratches are dragged along the film travel
    and cross the ENTIRE frame; vertical content objects (poles, posts,
    sign edges) start/stop mid-frame. edge_tolerance >= 0.45 disables
    the gate (legacy behavior)."""
    h, w = cand.shape
    tol = float(edge_tolerance)
    if tol >= 0.45:
        return cand
    margin = int(max(1, round(tol * h)))
    col_any = cand.any(dim=0)
    xs = torch.nonzero(col_any).flatten().tolist()
    if not xs:
        return cand
    keep = torch.zeros_like(cand)
    start = prev = xs[0]

    def _flush(x0, x1):
        sub = cand[:, x0:x1 + 1]
        ys = torch.nonzero(sub.any(dim=1)).flatten()
        if ys.numel() == 0:
            return
        if int(ys.min()) <= margin and int(ys.max()) >= h - 1 - margin:
            keep[:, x0:x1 + 1] |= sub

    for x in xs[1:]:
        if x > prev + 3:
            _flush(start, prev)
            start = x
        prev = x
    _flush(start, prev)
    return cand & keep


def _corr_single(a, b, win):
    """Single windowed-correlation estimate on prepared (blurred, mean-
    subtracted) grayscale crops. Returns (dy, dx, conf)."""
    aw = a * win
    bw = b * win
    na = float(aw.norm())
    nb = float(bw.norm())
    if na < 1e-8 or nb < 1e-8:
        return 0.0, 0.0, 0.0
    ch, cw = a.shape[-2], a.shape[-1]
    cc = torch.fft.irfft2(torch.fft.rfft2(aw)
                          * torch.conj(torch.fft.rfft2(bw)), s=(ch, cw))
    if not torch.isfinite(cc).all():
        return 0.0, 0.0, 0.0
    conf = float(min(max(cc.max().item() / (na * nb), 0.0), 1.0))
    flat = int(torch.argmax(cc.reshape(-1)).item())
    di, dj = flat // cw, flat % cw

    def _refine(v0, v1, v2):
        den = (v0 - 2.0 * v1 + v2)
        if abs(den) < 1e-12:
            return 0.0
        return float(min(max(0.5 * (v0 - v2) / den, -0.5), 0.5))

    ccv = cc.detach()
    di_f = di + _refine(ccv[(di - 1) % ch, dj].item(),
                        ccv[di, dj].item(),
                        ccv[(di + 1) % ch, dj].item())
    dj_f = dj + _refine(ccv[di, (dj - 1) % cw].item(),
                        ccv[di, dj].item(),
                        ccv[di, (dj + 1) % cw].item())
    if di_f > ch / 2:
        di_f -= ch
    if dj_f > cw / 2:
        dj_f -= cw
    return float(di_f), float(dj_f), conf


def _xcorr_peak(ref, mov, max_shift=96):
    """Subpixel global shift via multi-crop median estimation. The frame is
    estimated on a center crop plus 4 sub-crops; the per-axis MEDIAN of the
    estimates wins. A localized foreground (a person, a moving object) can
    hijack one or two crops, but never the median - and a splice produces
    uniformly low confidence, which the caller treats as a cut. Returns
    (dy, dx, confidence): (dy, dx) aligns mov onto ref
    (aligned[y,x] = mov[y-dy, x-dx]); confidence is the normalized
    correlation peak (near 1 = strong match, near 0 = no match)."""
    h, w = ref.shape[-2], ref.shape[-1]
    if h < 32 or w < 32:
        return 0.0, 0.0, 0.0
    ch = max(32, h // 2)
    cw = max(32, w // 2)
    y0 = (h - ch) // 2
    x0 = (w - cw) // 2
    a = ref[y0:y0 + ch, x0:x0 + cw][None, None].float()
    b = mov[y0:y0 + ch, x0:x0 + cw][None, None].float()
    a = F.avg_pool2d(a, 3, stride=1, padding=1)[0, 0]
    b = F.avg_pool2d(b, 3, stride=1, padding=1)[0, 0]
    a = a - a.mean()
    b = b - b.mean()
    hh = max(32, int(ch * 0.6))
    ww = max(32, int(cw * 0.6))
    regions = [(0, 0, ch, cw),
               (0, 0, hh, ww),
               (0, cw - ww, hh, ww),
               (ch - hh, 0, hh, ww),
               (ch - hh, cw - ww, hh, ww)]
    ys, xs, cs = [], [], []
    for (ry, rx, rh, rw) in regions:
        if rh < 32 or rw < 32:
            continue
        win = _hann2(rh, rw, a.device)
        dy, dx, cf = _corr_single(a[ry:ry + rh, rx:rx + rw],
                                  b[ry:ry + rh, rx:rx + rw], win)
        if cf >= 0.05:
            ys.append(dy)
            xs.append(dx)
            cs.append(cf)
    if not ys:
        return 0.0, 0.0, 0.0
    ys.sort()
    xs.sort()
    cs.sort()

    def _med(v):
        n = len(v)
        return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])

    # median for outlier rejection, then average the agreeing crops for
    # sub-pixel precision (a plain median keeps ~2x the noise of a mean).
    my, mx = _med(ys), _med(xs)
    iyi = [i for i, (y, x) in enumerate(zip(ys, xs))
           if abs(y - my) <= 1.0 and abs(x - mx) <= 1.0]
    if not iyi:
        return my, mx, _med(cs)
    fy = sum(ys[i] for i in iyi) / len(iyi)
    fx = sum(xs[i] for i in iyi) / len(iyi)
    return fy, fx, _med(cs)


def _median_filter_1d(vals, win=3):
    """Median filter a short 1-D list (kills single-frame spikes)."""
    n = len(vals)
    if n < 3 or win < 2:
        return list(vals)
    half = 1  # fixed window 3: enough for single-frame spikes
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(sorted(vals[lo:hi])[len(vals[lo:hi]) // 2])
    return out


def _moving_avg(vals, win):
    """Same-length moving average of a 1-D list, with ODD edge padding
    (f(-k) = 2*f(0) - f(k)): continues a linear trend through the edges
    instead of flattening it, so pans near clip start/end are preserved
    rather than fought."""
    n = len(vals)
    if n == 0:
        return []
    w = int(min(max(win, 1), n))
    if w % 2 == 0:
        w += 1
    t = torch.tensor(vals, dtype=torch.float32)
    if w == 1 or n == 1:
        return list(vals)
    pad = w // 2
    n_t = t.numel()
    left = 2.0 * t[0] - t[1:pad + 1].flip(0)
    right = 2.0 * t[-1] - t[n_t - 1 - pad:n_t - 1].flip(0)
    tp = torch.cat([left, t, right])
    ker = torch.full((w,), 1.0 / w)
    sm = F.conv1d(tp[None, None], ker[None, None], stride=1)[0, 0]
    return list(sm[:n])


class FilmStabilize:
    """Remove projector gate drift/jitter (8mm weave) by estimating the
    frame-to-frame global motion, smoothing the trajectory, and correcting
    each frame by the residual. Translation only - no rotation or
    per-frame scaling, so the image never flexes. Splices are detected and
    never treated as drift."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
            },
            "optional": {
                "smoothing_frames": ("INT",
                    {"default": 15, "min": 3, "max": 101, "step": 1}),
                "max_correction": ("INT",
                    {"default": 32, "min": 1, "max": 64, "step": 1}),
                "cut_threshold": ("INT",
                    {"default": 64, "min": 8, "max": 512, "step": 1}),
                "resample": (["bilinear", "bicubic"],),
                "border": (["zoom", "crop", "replicate"],),
                "margin": ("INT",
                    {"default": 2, "min": 0, "max": 64, "step": 1}),
                "correction_smooth": ("INT",
                    {"default": 3, "min": 1, "max": 15, "step": 1}),
                "min_drift": ("FLOAT",
                    {"default": 1.5, "min": 0.0, "max": 32.0, "step": 0.1}),
                "strength": ("FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "use_gpu": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "run"
    CATEGORY = _CATEGORY

    def run(self, images, smoothing_frames=15, max_correction=32,
            cut_threshold=64, resample="bilinear", border="zoom",
            margin=2, correction_smooth=3, min_drift=1.5, strength=1.0,
            use_gpu=True):
        B, H, W, C = images.shape
        if B < 3:
            return (images,)
        dev_name = images.device
        if (use_gpu and dev_name.type == "cpu" and torch.cuda.is_available()):
            work = "cuda"
        else:
            work = dev_name
        grays = _luma(images)  # (B,H,W)
        gwork = grays.to(work) if work != dev_name else grays

        # 1. pairwise motion p[t] = content motion from frame t-1 to t.
        #    _xcorr_peak(prev, cur) returns the ALIGNMENT shift = -p.
        #    A weak correlation peak = frames do not match = splice/cut.
        py = [0.0] * B
        px = [0.0] * B
        is_cut = [False] * B
        for t in range(1, B):
            ay, ax, cf = _xcorr_peak(gwork[t - 1], gwork[t])
            py[t] = -ay
            px[t] = -ax
            if (cf < 0.10 or abs(py[t]) > cut_threshold
                    or abs(px[t]) > cut_threshold):
                is_cut[t] = True
        py = _median_filter_1d(py)
        px = _median_filter_1d(px)

        # 2. split into segments at splices/cuts.
        seg_start = [0]
        for t in range(1, B):
            if is_cut[t]:
                seg_start.append(t)
        seg_start.append(B)

        # 3. integrate each segment, smooth, residual = correction.
        vy = [0.0] * B
        vx = [0.0] * B
        for s in range(len(seg_start) - 1):
            lo, hi = seg_start[s], seg_start[s + 1]
            if hi - lo < 2:
                continue
            ty, tx = [0.0], [0.0]
            for t in range(lo + 1, hi):
                ty.append(ty[-1] + py[t])
                tx.append(tx[-1] + px[t])
            sy = _moving_avg(ty, smoothing_frames)
            sx = _moving_avg(tx, smoothing_frames)
            seg_vy = []
            seg_vx = []
            for i, t in enumerate(range(lo, hi)):
                # correction = content deviation from its own smoothed
                # path (T - smooth); applying it as a sampling offset
                # cancels the deviation (see grid_sample math).
                seg_vy.append(ty[i] - sy[i])
                seg_vx.append(tx[i] - sx[i])
            # light smoothing of the correction path itself: kills the
            # per-frame estimate noise so the node never injects jitter.
            seg_vy = _moving_avg(seg_vy, correction_smooth)
            seg_vx = _moving_avg(seg_vx, correction_smooth)
            # amplitude gate: real gate weave is coherent and reaches
            # several px; estimator noise random-walks to ~1px. If this
            # segment never drifts past min_drift, correcting it would
            # only inject noise - leave it alone.
            seg_max = 0.0
            for i in range(len(seg_vy)):
                seg_max = max(seg_max, abs(seg_vy[i]), abs(seg_vx[i]))
            if seg_max < min_drift:
                print("[FilmStabilize] segment %d..%d: max drift %.2f px "
                      "< min_drift %.2f - left untouched"
                      % (lo, hi - 1, seg_max, min_drift))
                continue
            for i, t in enumerate(range(lo, hi)):
                vy[t] = seg_vy[i]
                vx[t] = seg_vx[i]

        mc = float(max_correction)
        vy = [float(min(max(v, -mc), mc)) * strength for v in vy]
        vx = [float(min(max(v, -mc), mc)) * strength for v in vx]
        vamax = max(max(abs(v) for v in vy), 1e-6)
        hamax = max(max(abs(v) for v in vx), 1e-6)

        if all(v == 0.0 for v in vy) and all(v == 0.0 for v in vx):
            print("[FilmStabilize] no measurable drift - passthrough")
            return (images,)
        print("[FilmStabilize] correction max=%.2f,%0.2f mean=%.2f,%0.2f px"
              % (max(abs(v) for v in vy), max(abs(v) for v in vx),
                 sum(abs(v) for v in vy) / B, sum(abs(v) for v in vx) / B))

        # 4. resample: uniform zoom covers borders; crop trims margins.
        frames = images.permute(0, 3, 1, 2).contiguous()  # (B,C,H,W)
        scale = 1.0
        crop_m = 0
        if border == "crop":
            crop_m = int(min(min(H, W) // 4,
                             max(1, int(math.ceil(max(vamax, hamax))) + int(margin))))
        else:
            need_y = int(math.ceil(vamax)) + int(margin)
            need_x = int(math.ceil(hamax)) + int(margin)
            den_y = H - 2 * need_y
            den_x = W - 2 * need_x
            if den_y < 4 or den_x < 4:
                print("[FilmStabilize] correction too large for frame "
                      "- clamping border mode to replicate")
                border = "replicate"
            else:
                if border == "zoom":
                    scale = max(H / den_y, W / den_x)

        out = torch.empty_like(frames)
        chunk = 16
        mode = resample if resample in ("bilinear", "bicubic") else "bilinear"
        pad_mode = "zeros" if border == "replicate" else "border"
        if border == "replicate":
            pad_mode = "border"  # replicate edges, same output size
        for t0 in range(0, B, chunk):
            t1 = min(B, t0 + chunk)
            fw = frames[t0:t1].to(work)
            n = t1 - t0
            theta = torch.zeros(n, 2, 3, device=work, dtype=fw.dtype)
            for i in range(n):
                # sampling: u = c + scale*(x - c) + v  (v = correction offset)
                theta[i, 0, 0] = scale
                theta[i, 1, 1] = scale
                theta[i, 0, 2] = 2.0 * vx[t0 + i] / W
                theta[i, 1, 2] = 2.0 * vy[t0 + i] / H
            grid = F.affine_grid(theta, fw.shape, align_corners=False)
            res = F.grid_sample(fw, grid, mode=mode,
                                padding_mode=pad_mode, align_corners=False)
            out[t0:t1] = res.to(dev_name)
        if crop_m > 0 and border == "crop":
            m = crop_m
            out = out[:, :, m:H - m, m:W - m]
        out = out.permute(0, 2, 3, 1).contiguous().clamp(0.0, 1.0)
        print("[FilmStabilize] output %dx%d (from %dx%d)"
              % (out.shape[2], out.shape[1], H, W))
        return (out,)


# --------------------------------------------------------- persistent blobs

def _median_resid(gray, k):
    """gray - median(gray, k x k), computed with banded unfold-median.
    Median filtering is edge-safe (no rim artifacts near strong edges, unlike
    morphological opening) and a blob smaller than half the window cannot
    influence the median, so the residual isolates it cleanly."""
    k = _odd(int(k))
    pad = k // 2
    H, W = gray.shape[-2], gray.shape[-1]
    if H < 3 * k or W < 3 * k:
        return gray * 0.0
    out = torch.empty_like(gray)
    band = 64
    for y0 in range(0, H, band):
        y1 = min(H, y0 + band)
        yy0 = max(0, y0 - pad)
        yy1 = min(H, y1 + pad)
        sub = gray[yy0:yy1]
        u = F.unfold(sub[None, None], (k, k), padding=pad)
        med = u[0].median(dim=0).values.reshape(-1, W)
        out[y0:y1] = med[y0 - yy0:y1 - yy0]
    return gray - out


def _blob_candidate(gray, max_size, contrast, detect):
    """Small bright/dark blob candidates vs a median-filtered local
    background. gray (H,W) -> bool (H,W)."""
    k = 2 * int(max(max_size, 1)) + 1
    resid = _median_resid(gray, k)
    cand = torch.zeros_like(resid, dtype=torch.bool)
    if detect in ("both", "bright"):
        cand = cand | (resid > contrast)
    if detect in ("both", "dark"):
        cand = cand | (resid < -contrast)
    return cand


def _spatial_inpaint(img, mask, iters=80):
    """img (C,H,W); fill masked (H,W) region by pyramid coarse-to-fine
    diffusion from unmasked pixels (plain diffusion converges too slowly
    into blob centers), then transplant bounded film grain from an
    adjacent clean patch so the fill does not read as a plastic patch."""
    if mask.sum() == 0:
        return img
    H, W = mask.shape
    ys, xs = torch.where(mask)
    pad = 16
    y0 = max(int(ys.min()) - pad, 0)
    y1 = min(int(ys.max()) + pad + 1, H)
    x0 = max(int(xs.min()) - pad, 0)
    x1 = min(int(xs.max()) + pad + 1, W)
    mc = mask[y0:y1, x0:x1][None].float()
    sub = img[:, y0:y1, x0:x1].clone()
    # --- pyramid coarse-to-fine diffusion
    levels = []                      # fine -> coarse
    cs, cm = sub[None], mc[None]
    while cs.shape[-1] > 24 and cs.shape[-2] > 24 and len(levels) < 4:
        levels.append((cs, cm))
        cs = F.avg_pool2d(cs, 2)
        cm = F.max_pool2d(cm, 2)
    for _ in range(240):             # converge at coarse scale
        sm = F.avg_pool2d(cs, 3, stride=1, padding=1)
        cs = cs * (1.0 - cm) + sm * cm
    for (fs, fm) in reversed(levels):
        up = F.interpolate(cs, size=fs.shape[-2:], mode="bilinear",
                           align_corners=False)
        cs = fs * (1.0 - fm) + up * fm     # seed fine level
        for _ in range(max(24, int(iters) // 4)):
            sm = F.avg_pool2d(cs, 3, stride=1, padding=1)
            cs = cs * (1.0 - fm) + sm * fm
    sub = cs[0]
    # grain transfer: high-frequency detail from a clean patch next to the
    # mask (right, left, above, below - first one that fits in frame and is
    # mostly unmasked)
    bh = y1 - y0
    bw = x1 - x0
    src = None
    for (sy, sx) in ((y0, x1), (y0, x0 - bw), (y0 - bh, x0), (y1, x0)):
        sy2, sx2 = sy + bh, sx + bw
        if sy >= 0 and sx >= 0 and sy2 <= H and sx2 <= W:
            region = mask[sy:sy2, sx:sx2]
            if region.float().mean().item() < 0.05:
                src = (sy, sx)
                break
    if src is not None:
        sy, sx = src
        patch = img[:, sy:sy + bh, sx:sx + bw]
        grain = patch - F.avg_pool2d(patch, 5, stride=1, padding=2)
        # bound the transplant to film-grain scale: structure (edges) in
        # the source patch must NOT be pasted into the fill
        grain = grain.clamp(-0.08, 0.08)
        sub = sub + grain * mc
    out = img.clone()
    out[:, y0:y1, x0:x1] = sub
    return out


class FilmBlobRemove:
    """Remove PERSISTENT screen-fixed blobs: lens/gate dust and grime that
    sits at the same position in EVERY frame (the class the temporal dirt
    node cannot remove - the defect is inside the temporal median). A blob
    is confirmed only if it is small, bright/dark against its local
    background, present in the same position across the whole batch, and
    temporally steady (an opaque speck hides the weaving content, so its
    pixel value barely flickers; real content does). Fill pulls
    motion-compensated pixels from adjacent frames where possible and
    spatially diffuses where the neighbors cannot escape the defect.

    NOTE: detection is per BATCH - run the whole reel through in chunks
    (each chunk detects the static defects independently)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
            },
            "optional": {
                "max_blob_size": ("INT",
                    {"default": 8, "min": 2, "max": 64, "step": 1}),
                "contrast": ("FLOAT",
                    {"default": 0.06, "min": 0.005, "max": 0.5,
                     "step": 0.005}),
                "min_persistence": ("FLOAT",
                    {"default": 0.85, "min": 0.1, "max": 1.0, "step": 0.01}),
                "max_flicker": ("FLOAT",
                    {"default": 0.06, "min": 0.005, "max": 0.5,
                     "step": 0.005}),
                "detect": (["both", "bright", "dark"],),
                "temporal_radius": ("INT",
                    {"default": 2, "min": 1, "max": 4, "step": 1}),
                "fill": (["auto", "temporal", "spatial"],),
                "mask_grow": ("INT",
                    {"default": 2, "min": 0, "max": 8, "step": 1}),
                "feather": ("INT",
                    {"default": 1, "min": 0, "max": 4, "step": 1}),
                "strength": ("FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "use_gpu": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("images", "blob_mask")
    FUNCTION = "run"
    CATEGORY = _CATEGORY

    def run(self, images, max_blob_size=8, contrast=0.06,
            min_persistence=0.85, max_flicker=0.06, detect="both",
            temporal_radius=2, fill="auto", mask_grow=2, feather=1,
            strength=1.0, use_gpu=True):
        B, H, W, C = images.shape
        zero_mask = images * 0.0
        if B < 2:
            print("[FilmBlobRemove] need a batch (persistence is measured "
                  "across frames) - passthrough")
            return (images, zero_mask)
        dev_name = images.device
        if (use_gpu and dev_name.type == "cpu" and torch.cuda.is_available()):
            work = "cuda"
        else:
            work = dev_name
        grays = _luma(images)
        frames = images.permute(0, 3, 1, 2).contiguous()

        # ---- phase A: persistent-static detection over a frame subsample
        step = max(1, B // 200)
        idxs = list(range(0, B, step))
        n = len(idxs)
        acc = torch.zeros(H, W, device=work)
        s1 = torch.zeros(H, W, device=work)
        s2 = torch.zeros(H, W, device=work)
        for i in idxs:
            g = grays[i].to(work) if work != dev_name else grays[i]
            cand = _blob_candidate(g, max_blob_size, contrast, detect)
            acc += cand.float()
            gv = g - g.mean()  # remove global exposure flicker common mode
            s1 += gv
            s2 += gv * gv
        pers = acc / float(n)
        mean = s1 / float(n)
        var = (s2 / float(n) - mean * mean).clamp(min=0.0)
        std = var.sqrt()
        static = (pers >= min_persistence) & (std <= max_flicker)
        # size gate in EITHER dimension: structures wider or taller than
        # 2*max_blob_size are content (isotropic erosion misses bars and
        # thin tall lines like scratches)
        s = _odd(2 * int(max(max_blob_size, 1)) + 1)
        big_h = _dilate(_erode(static, 1, s), 1, s)
        big_v = _dilate(_erode(static, s, 1), s, 1)
        static = static & ~(big_h | big_v)
        border = 8
        if H > 2 * border and W > 2 * border:
            static[:border, :] = False
            static[-border:, :] = False
            static[:, :border] = False
            static[:, -border:] = False
        if static.sum() == 0:
            print("[FilmBlobRemove] no persistent blobs found - passthrough")
            return (images, zero_mask)
        print("[FilmBlobRemove] %d static defect px (max persistence %.2f)"
              % (int(static.sum().item()), float(pers.max().item())))

        # ---- phase B: per-frame fill
        out = torch.empty_like(frames)
        masks = torch.zeros(B, H, W, dtype=torch.float32,
                            device=frames.device)
        r = int(max(1, temporal_radius))
        for t in range(B):
            c = frames[t].to(work) if work != dev_name else frames[t]
            g = grays[t].to(work) if work != dev_name else grays[t]
            cand = _blob_candidate(g, max_blob_size, contrast, detect)
            m = static & cand
            if m.sum() == 0:
                out[t] = frames[t]
                continue
            m = _dilate(m, 3, 3, iters=1 + int(mask_grow))
            rep = c
            use_spatial = m
            if fill in ("auto", "temporal"):
                lo = max(0, t - r)
                hi = min(B, t + r + 1)
                neigh = []
                for j in range(lo, hi):
                    if j == t:
                        continue
                    nj = frames[j].to(work) if work != dev_name else frames[j]
                    gj = grays[j].to(work) if work != dev_name else grays[j]
                    dy, dx = _estimate_shift(g, gj)
                    if dy or dx:
                        nj = _shift_img(nj, dy, dx)
                    neigh.append(nj)
                if neigh:
                    med = torch.stack(neigh, dim=0).median(dim=0).values
                    med_l = _luma(med.permute(1, 2, 0))
                    # pixels where the median still carries the defect
                    # (|med - current| small at a defect pixel) cannot be
                    # filled temporally - route them to spatial diffusion
                    good = ((med_l - g).abs() >= contrast * 0.5) & m
                    rep = torch.where(good[None], med, c)
                    use_spatial = m & ~good
                else:
                    use_spatial = m
            if fill == "spatial":
                use_spatial = m
            if use_spatial.sum() > 0:
                rep = _spatial_inpaint(rep, use_spatial)
            soft = _feather(m, feather).clamp(0.0, 1.0)[None]
            blended = c * (1.0 - soft) + rep * soft
            out[t] = blended.to(dev_name) if work != dev_name else blended
            masks[t] = m.to(dev_name) if work != dev_name else m.float()
            if (t + 1) % 100 == 0:
                print("[FilmBlobRemove] frame %d / %d" % (t + 1, B))
        out = out.permute(0, 2, 3, 1).contiguous().clamp(0.0, 1.0)
        if strength < 1.0:
            out = images * (1.0 - strength) + out * strength
        mask_out = masks[..., None].expand(-1, -1, -1, 3).contiguous()
        return (out, mask_out)


# --------------------------------------------------------- illumination

def _corner_vignette_field(r, min_depth=0.08):
    """Fit an ANALYTIC corner-falloff model to the estimated field ratio r
    (small grid, MEDIAN-normalized so the normal brightness level is 1.0).
    Returns a field F <= 1 built ONLY from radial decays anchored at the
    frame corners. A corner falloff is separable from content shading only
    by SHAPE (radial corner decay) - on static footage temporal statistics
    cannot separate them, but this model structurally cannot flatten
    mid-frame content: everything beyond the fitted corner decay stays
    exactly 1.0. The reference for corner depth is 1.0 (the frame's normal
    level), NOT the center patch - a dark-content center would otherwise
    mask the falloff (measured on a real captured frame: center-ref depth 0.16 vs
    median-ref depth 0.36)."""
    gh, gw = r.shape
    bh = max(1, gh // 8)
    bw = max(1, gw // 8)
    # everything on r's device - torch.arange defaults to CPU and a CPU
    # coordinate grid mixed with a CUDA field crashes GPU rigs
    # (RuntimeError: expected all tensors on the same device)
    dev = r.device
    Y, X = torch.meshgrid(torch.arange(gh, device=dev).float(),
                          torch.arange(gw, device=dev).float(),
                          indexing="ij")
    F = torch.ones_like(r)
    used = []
    cy_c, cx_c = (gh - 1) / 2.0, (gw - 1) / 2.0
    for name, cy, cx in (("TL", 0.0, 0.0), ("TR", 0.0, float(gw - 1)),
                         ("BL", float(gh - 1), 0.0),
                         ("BR", float(gh - 1), float(gw - 1))):
        dcenter = math.sqrt((cy_c - cy) ** 2 + (cx_c - cx) ** 2) or 1.0
        fdist = torch.sqrt((X - cx) ** 2 + (Y - cy) ** 2) / dcenter
        # LOCAL reference: the ring of cells just beyond the falloff =
        # the corner's own surroundings ("falls off dark into the upper
        # corner" is a statement about the corner vs its neighborhood,
        # not vs the global median - a bright-sky corner referenced to
        # the median reads as a shallow falloff and under-corrects).
        ring_mask = (fdist >= 0.4) & (fdist <= 1.1)
        ring_val = float(r[ring_mask].mean()) if bool(ring_mask.any()) \
            else 1.0
        ring_val = max(ring_val, 0.2)
        y0 = 0 if cy == 0 else gh - bh
        x0 = 0 if cx == 0 else gw - bw
        patch = float(r[y0:y0 + bh, x0:x0 + bw].mean())
        m = patch / ring_val  # corner depth vs its local surroundings
        if 1.0 - m <= float(min_depth):
            continue  # no meaningful falloff at this corner
        m = max(m, 0.30)
        # sigma: find where the real diagonal profile crosses halfway
        half = 0.5 * (patch + ring_val)
        d50 = 0.25
        pts = []
        for i in range(49):
            f = i / 48.0
            iy = min(gh - 1, max(0, int(round(cy + f * (cy_c - cy)))))
            ix = min(gw - 1, max(0, int(round(cx + f * (cx_c - cx)))))
            pts.append((f, float(r[iy, ix])))
        for (fa, va), (fb, vb) in zip(pts, pts[1:]):
            if (va - half) * (vb - half) <= 0 and vb != va:
                t = (half - va) / (vb - va)
                d50 = fa + t * (fb - fa)
                break
        sigma = max(d50, 0.05) / math.sqrt(2 * math.log(2))
        Fc = m + (1.0 - m) * (1.0 - torch.exp(-(fdist ** 2)
                                              / (2 * sigma ** 2)))
        F = F * Fc
        used.append("%s(m=%.2f,d50=%.2f,ring=%.2f)"
                    % (name, m, d50, ring_val))
    return F, used


class FilmIlluminationFix:
    """Fix uneven illumination: the screen-fixed spatial field (projector/
    capture hotspot, vignetting) plus per-frame exposure flicker (lamp
    wobble, capture auto-exposure). The field is estimated from a heavily
    downsampled TEMPORAL MEAN over the batch - capture illumination is
    screen-fixed, so it survives the average while content moves out from
    under it. Flicker is a global per-frame gain tracked against its own
    slow moving average. Correction is multiplicative on all channels
    equally (luminance only - color is preserved) unless per_channel.

    Run this FIRST in the chain: exposure flicker breaks the blob node's
    temporal-flatness gate and inflates the dirt node's deviation gate."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
            },
            "optional": {
                "mode": (["reference", "corner_vignette", "full_field"],
                         {"default": "corner_vignette"}),
                "reference": ("IMAGE",),
                "min_corner_depth": ("FLOAT",
                    {"default": 0.08, "min": 0.02, "max": 0.5,
                     "step": 0.01}),
                "strength": ("FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "field_scale": ("FLOAT",
                    {"default": 0.30, "min": 0.05, "max": 0.8,
                     "step": 0.01}),
                "temporal_smooth": ("INT",
                    {"default": 15, "min": 1, "max": 101, "step": 1}),
                "flicker_fix": ("BOOLEAN", {"default": True}),
                "flicker_strength": ("FLOAT",
                    {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.01}),
                "per_channel": ("BOOLEAN", {"default": False}),
                "use_gpu": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("images", "illum_field")
    FUNCTION = "run"
    CATEGORY = _CATEGORY

    def run(self, images, mode="corner_vignette", reference=None,
            min_corner_depth=0.08, strength=1.0, field_scale=0.30,
            temporal_smooth=15, flicker_fix=True, flicker_strength=0.8,
            per_channel=False, use_gpu=True):
        B, H, W, C = images.shape
        dev_name = images.device
        if (use_gpu and dev_name.type == "cpu" and torch.cuda.is_available()):
            work = "cuda"
        else:
            work = dev_name
        frames = images.permute(0, 3, 1, 2).contiguous()  # (B,C,H,W)
        step = max(1, B // 64)
        idxs = list(range(0, B, step))
        ds = max(8, int(min(H, W) * float(field_scale) / 4.0))
        gh = max(2, H // ds)
        gw = max(2, W // ds)

        # ---- phase A: screen-fixed illumination field (temporal mean)
        if per_channel:
            chans = list(range(min(3, C)))
        else:
            chans = [None]  # luma field
        fields = []
        small_grid = None
        ref_ratio = None
        if mode == "reference" and reference is not None:
            # ---- REFERENCE (leader) calibration: the blank frames ARE the
            # illumination field - measure it directly, no estimation.
            # Pool each leader frame's luma to the small grid, take the
            # temporal MEDIAN across leader frames (kills dust/sparkle that
            # was on the leader during capture), upsample, divide.
            with torch.no_grad():
                rf = reference.to(work) if reference.device != work \
                    else reference
                rl = torch.stack([
                    F.adaptive_avg_pool2d(_luma(f)[None], (gh, gw))[0]
                    for f in rf])
                if rl.shape[0] > 1:
                    ref_small = rl.median(dim=0).values
                else:
                    ref_small = rl[0]
            ref_big = F.interpolate(ref_small[None, None], size=(H, W),
                                     mode="bicubic",
                                     align_corners=False)[0, 0]
            ref_big = ref_big.clamp(min=0.05)
            ref_ratio = (ref_big.median() / ref_big).clamp(0.4, 2.5)
            print("[FilmIlluminationFix] reference field from %d leader "
                  "frame(s), ratio range %.2f-%.2f"
                  % (int(reference.shape[0]), float(ref_ratio.min()),
                     float(ref_ratio.max())))
        for ch in chans:
            acc = torch.zeros(gh, gw, device=work)
            for i in idxs:
                f = frames[i].to(work) if work != dev_name else frames[i]
                if ch is None:
                    g = _luma(f.permute(1, 2, 0))
                else:
                    g = f[ch]
                small = F.adaptive_avg_pool2d(g[None, None], (gh, gw))[0, 0]
                acc += small
            f_small = acc / float(len(idxs))
            if ch is None:
                small_grid = f_small
            fld = F.interpolate(f_small[None, None], size=(H, W),
                                mode="bicubic", align_corners=False)[0, 0]
            fld = fld.clamp(min=0.05)
            fields.append(fld)

        # ---- flicker track: per-frame median luma vs its slow average
        means = []
        for t in range(B):
            f = frames[t].to(work) if work != dev_name else frames[t]
            g = _luma(f.permute(1, 2, 0))
            means.append(float(g.median()))
        if flicker_fix and B > 2:
            sm = _moving_avg(means, max(3, int(temporal_smooth)))
        else:
            sm = list(means)
        gains = []
        for t in range(B):
            m = max(means[t], 1e-6)
            gains.append(float(min(max(sm[t] / m, 0.5), 2.0)))

        # ---- phase B: apply (vectorized over the batch)
        if mode == "reference" and reference is None:
            print("[FilmIlluminationFix] reference mode selected but no "
                  "reference wired - falling back to corner_vignette")
            mode = "corner_vignette"
        out = frames.to(work) if work != dev_name else frames.clone()
        fbig = None
        if ref_ratio is not None:
            # reference calibration: divide by the measured leader field
            ratio = ref_ratio
            s3 = (1.0 + strength * (ratio - 1.0))[None]  # (1,H,W)
            out = out * s3
        elif per_channel and C >= 3:
            # per-channel is inherently full-field (color cast unevenness)
            for ci, fld in enumerate(fields):
                target = fld.median()
                ratio = (target / fld).clamp(0.4, 2.5)
                s3 = (1.0 + strength * (ratio - 1.0))[None]  # (1,H,W)
                out[:, ci] = out[:, ci] * s3
        elif mode == "corner_vignette" and small_grid is not None:
            r_small = small_grid / small_grid.median().clamp(min=1e-6)
            f_small2, used = _corner_vignette_field(r_small,
                                                    min_corner_depth)
            fbig = F.interpolate(f_small2[None, None], size=(H, W),
                                 mode="bicubic",
                                 align_corners=False)[0, 0]
            fbig = fbig.clamp(0.35, 1.0)
            # lift-only: correction >= 1 everywhere, untouched body = 1.0
            ratio = (1.0 / fbig).clamp(1.0, 2.5)
            s3 = (1.0 + strength * (ratio - 1.0))[None]
            out = out * s3
            print("[FilmIlluminationFix] corner_vignette corners: %s"
                  % (", ".join(used) if used else "none detected"))
        elif fields:
            # full_field: classic flat-field - flattens content shading on
            # static scenes (use only for true mid-frame hotspots)
            fld = fields[0]
            target = fld.median()
            ratio = (target / fld).clamp(0.4, 2.5)
            s3 = (1.0 + strength * (ratio - 1.0))[None]  # (1,H,W)
            out = out * s3
        gvec = torch.tensor([1.0 + flicker_strength * (g - 1.0)
                             for g in gains], device=out.device)
        gvec = gvec[:, None, None, None]
        out = out * gvec
        out = out.clamp(0.0, 1.0)
        out = out.to(dev_name) if work != dev_name else out
        out = out.permute(0, 2, 3, 1).contiguous()

        # QC field image:
        # - reference: the measured leader field (what was divided out)
        # - corner_vignette: the LIFT MAP (how much each pixel is lifted,
        #   normalized to the max lift) - black = untouched, bright corner
        #   = lifted. Showing the modeled field itself reads as solid
        #   white because it is 1.0 (= white) over most of the frame.
        # - full_field: what was divided out (field / target).
        if ref_ratio is not None:
            fimg = (1.0 / ref_ratio).clamp(0.0, 1.0)  # leader field shape
        elif fbig is not None:
            lift = (1.0 / fbig.clamp(0.35, 1.0)) - 1.0
            fmax = float(lift.max())
            fimg = (lift / fmax) if fmax > 1e-6 else torch.zeros_like(lift)
        else:
            fld = fields[0]
            tgt = fld.median().clamp(min=1e-6)
            fimg = (fld / tgt).clamp(0.0, 1.0)
        field_out = fimg[None, :, :, None].expand(1, H, W, 3).repeat(B, 1, 1, 1)
        field_out = field_out.contiguous().to(dev_name)
        print("[FilmIlluminationFix] %s mode, correction range %.2f-%.2f, "
              "flicker gain %.2f-%.2f"
              % (mode, float(s3.min()), float(s3.max()),
                 min(gains), max(gains)))
        return (out, field_out)


class FilmDecimate:
    """Drop duplicate captured frames from a projector/camera capture.

    A camera filming a 16-18 fps projector at 30-60 fps records each
    film frame several times, in irregular runs, plus shutter-blend
    frames between film frames. Playing every captured frame at a
    fixed rate looks jerky, and the duplicate frames blind the
    temporal restore nodes (the dirt node's deviation gate and the
    blob node's persistence gate both see identical neighbors).

    Keeps the first stable frame of every run of near-identical
    frames: a frame is NEW when it differs from the last KEPT frame
    by more than new_frame_threshold; a new-frame candidate is only
    committed once its successor is near-identical (settled), so
    shutter-blend frames are skipped. Output frames are EXACT copies
    of input frames - pixels are never modified, only selected.

    After this node, set the video-combine frame rate to the film's
    true projection rate (16 fps standard-8, 18 fps Super-8)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
            },
            "optional": {
                "new_frame_threshold": ("FLOAT",
                    {"default": 0.04, "min": 0.001, "max": 1.0,
                     "step": 0.005}),
                "settle_threshold": ("FLOAT",
                    {"default": 0.008, "min": 0.0, "max": 1.0,
                     "step": 0.002}),
                "settle_lookahead": ("INT",
                    {"default": 4, "min": 1, "max": 16, "step": 1}),
                "analysis_scale": ("INT",
                    {"default": 480, "min": 64, "max": 2048, "step": 16}),
                "use_gpu": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "run"
    CATEGORY = _CATEGORY

    def run(self, images, new_frame_threshold=0.04, settle_threshold=0.008,
            settle_lookahead=4, analysis_scale=480, use_gpu=True):
        B, H, W, C = images.shape
        if B < 2:
            print("[FilmDecimate] single frame - passthrough")
            return (images,)
        dev_name = images.device
        if (use_gpu and dev_name.type == "cpu" and torch.cuda.is_available()):
            work = "cuda"
        else:
            work = dev_name
        g = _luma(images).to(work)  # (B,H,W)
        # gate decisions on a downscaled copy - output frames are never
        # modified, so analysis resolution only affects the gates' noise
        if max(H, W) > int(analysis_scale):
            s = float(analysis_scale) / max(H, W)
            gh, gw = max(8, int(H * s)), max(8, int(W * s))
            g = F.interpolate(g[:, None], size=(gh, gw),
                              mode="area")[:, 0]

        def diff(a, b):
            return float((g[a] - g[b]).abs().mean())

        kept = [0]
        i = 1
        while i < B:
            if diff(i, kept[-1]) > new_frame_threshold:
                # new film-frame candidate - wait for the exposure to
                # settle so a shutter-blend frame is not committed
                j = i
                limit = min(i + int(settle_lookahead), B - 2)
                while j < limit and diff(j, j + 1) >= settle_threshold:
                    j += 1
                if j < B - 1 and diff(j, j + 1) >= settle_threshold:
                    # nothing settles within the window = continuous
                    # motion (every frame differs) - commit the FIRST
                    # crossing frame, never skip ahead on live motion
                    j = i
                kept.append(j)
                i = j + 1
            else:
                i += 1

        if len(kept) == B:
            print("[FilmDecimate] no duplicates found - passthrough")
            return (images,)
        idx = torch.tensor(kept, device=images.device, dtype=torch.long)
        out = images.index_select(0, idx).contiguous()
        gaps = [kept[k + 1] - kept[k] for k in range(len(kept) - 1)]
        print("[FilmDecimate] kept %d of %d frames (dropped %d duplicate/"
              "blend frames); captured-frames-per-film-frame min/mean/max "
              "%d/%.2f/%d - combine the output at the film's true fps"
              % (len(kept), B, B - len(kept),
                 min(gaps), sum(gaps) / len(gaps), max(gaps)))
        return (out,)


class FilmBandRemove:
    """Remove a marching band of electrical/signal noise (camera-side
    interference riding the capture chain) by measuring each row's
    brightness error against its temporal median and SUBTRACTING it,
    gated to detected band rows only - film grain outside the band is
    never touched.

    Detection discriminator: electrical noise flickers WITH ITS WHOLE
    ROW; film grain flickers alone. Row noise energy = per-row median
    (over x) of the pixel temporal deviation - the median over x
    cancels localized content motion, so only row-coherent flicker
    survives. The band may drift/march over time; detection is per
    frame.

    The repair subtracts each pixel's temporal deviation (vs the
    windowed temporal median) inside band rows - the deviation IS the
    noise for static content, so this works even when the band covers
    the same rows in EVERY frame of the window (a plain temporal
    median would be noisy in all its samples there). Measured on the
    real capture, the band noise is FINE-STRUCTURED (x-autocorrelation
    collapses within ~10px, anti-correlated at ~25px), so a row-median
    alone captures only the DC component. Content safety: pixels whose
    deviation PERSISTS in the same direction in both temporal
    neighbors are treated as real content change and left alone
    (electrical noise decorrelates frame-to-frame; content motion
    does not). Corrections are clamped to max_correction per pixel."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
            },
            "optional": {
                "temporal_radius": ("INT",
                    {"default": 2, "min": 1, "max": 8, "step": 1}),
                "band_factor": ("FLOAT",
                    {"default": 2.2, "min": 1.1, "max": 10.0,
                     "step": 0.1}),
                "noise_threshold": ("FLOAT",
                    {"default": 0.008, "min": 0.001, "max": 0.5,
                     "step": 0.001}),
                "max_correction": ("FLOAT",
                    {"default": 0.08, "min": 0.005, "max": 0.5,
                     "step": 0.005}),
                "band_smooth": ("INT",
                    {"default": 5, "min": 1, "max": 33, "step": 2}),
                "min_band_rows": ("INT",
                    {"default": 16, "min": 0, "max": 200, "step": 1}),
                "feather": ("INT",
                    {"default": 1, "min": 0, "max": 8, "step": 1}),
                "strength": ("FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0,
                     "step": 0.01}),
                "use_gpu": ("BOOLEAN", {"default": True}),
                "analysis_scale": ("INT",
                    {"default": 480, "min": 64, "max": 2048,
                     "step": 16}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("images", "band_mask")
    FUNCTION = "run"
    CATEGORY = _CATEGORY

    def run(self, images, temporal_radius=2, band_factor=2.2,
            noise_threshold=0.008, max_correction=0.08, band_smooth=5,
            min_band_rows=16, feather=1, strength=1.0, use_gpu=True,
            analysis_scale=480):
        B, H, W, C = images.shape
        masks = torch.zeros(B, H, W, dtype=torch.float32,
                            device=images.device)
        if B < 3:
            print("[FilmBandRemove] < 3 frames - passthrough")
            return (images, masks[..., None].expand(
                -1, -1, -1, 3).contiguous())
        dev_name = images.device
        if (use_gpu and dev_name.type == "cpu"
                and torch.cuda.is_available()):
            work = "cuda"
        else:
            work = dev_name
        g = _luma(images).to(work)                     # (B,H,W)
        s = float(analysis_scale) / max(H, W)
        if s < 1.0:
            gd = F.interpolate(
                g[:, None], size=(max(8, int(H * s)), max(8, int(W * s))),
                mode="area")[:, 0]                      # (B,h,w)
        else:
            gd = g
        hb = gd.shape[1]
        r = int(max(1, min(temporal_radius, (B - 1) // 2)))

        # --- detection: row noise energy = per-row median over x of the
        # pixel temporal deviation vs the windowed temporal median
        E = torch.empty(B, hb, device=gd.device)
        for t in range(B):
            lo, hi = max(0, t - r), min(B, t + r + 1)
            med = gd[lo:hi].median(dim=0).values
            dev = (gd[t] - med).abs()
            E[t] = dev.median(dim=1).values
        floors = E.median(dim=1).values                 # grain floor/frame
        ks = _odd(int(band_smooth))
        Es = F.avg_pool1d(E[:, None], ks, stride=1, padding=ks // 2)[:, 0]
        raw = (Es > float(band_factor) * floors[:, None])

        # per-frame run filter: merge gaps <= 2 rows, keep runs
        # >= min_band_rows
        bandb = torch.zeros(B, hb, dtype=torch.bool, device=gd.device)
        for t in range(B):
            ys = torch.nonzero(raw[t]).flatten().tolist()
            if not ys:
                continue
            start = prev = ys[0]
            runs = []

            def _flush(a, b):
                if b - a + 1 >= int(min_band_rows):
                    runs.append((a, b))

            for y in ys[1:]:
                if y > prev + 2:
                    _flush(start, prev)
                    start = y
                prev = y
            _flush(start, prev)
            for a, b in runs:
                bandb[t, a:b + 1] = True

        nb = int(bandb.any(dim=1).sum())
        if nb == 0:
            print("[FilmBandRemove] no noise band detected - passthrough")
            return (images, masks[..., None].expand(
                -1, -1, -1, 3).contiguous())
        print("[FilmBandRemove] band detected in %d/%d frames "
              "(mean %.0f rows, factor %.1f, grain floor %.4f)"
              % (nb, B, float(bandb.float().sum(1).mean()),
                 float(band_factor), float(floors.median())))

        # --- repair: subtract each pixel's temporal deviation inside
        # band rows, skipping deviations that PERSIST (content motion)
        frames = images.permute(0, 3, 1, 2).contiguous()  # (B,C,H,W)
        if work != dev_name:
            frames = frames.to(work, non_blocking=False)
        devs = torch.empty(B, H, W, device=g.device)
        for t in range(B):
            lo, hi = max(0, t - r), min(B, t + r + 1)
            devs[t] = g[t] - g[lo:hi].median(dim=0).values
        kf = _odd(2 * int(max(feather, 0)) + 1)
        out = torch.empty_like(frames)
        fixed = 0
        for t in range(B):
            if not bandb[t].any():
                out[t] = frames[t]
                continue
            gate = F.interpolate(
                bandb[t][None, None, :, None].float(), size=(H, 1),
                mode="nearest")[0, 0, :, 0]              # (H,)
            soft = F.avg_pool1d(gate.float()[None, None], kf,
                                stride=1, padding=kf // 2)[0, 0]
            soft = soft * gate.float()                   # re-gate feather
            dev = devs[t]
            flagged = dev.abs() > float(noise_threshold)
            # persistence gate: same-sign deviation in BOTH temporal
            # neighbors = content change, not noise
            persist = torch.zeros_like(flagged)
            if t > 0:
                ap = (devs[t - 1] * dev > 0) & \
                     (devs[t - 1].abs() > 0.5 * dev.abs())
                persist = persist | ap
            if t < B - 1:
                an = (devs[t + 1] * dev > 0) & \
                     (devs[t + 1].abs() > 0.5 * dev.abs())
                persist = persist | an
            corr = dev * (flagged & ~persist).float() * soft[:, None]
            corr = corr.clamp(-float(max_correction),
                              float(max_correction)) * float(strength)
            if float(corr.abs().sum()) == 0.0:
                out[t] = frames[t]
                continue
            out[t] = frames[t] - corr[None]
            fixed += int((corr.abs() > 0).sum())
            masks[t] = (corr.abs() / max(float(max_correction), 1e-6)) \
                .clamp(0.0, 1.0).to(images.device, non_blocking=False)
            if (t + 1) % 50 == 0:
                print("[FilmBandRemove] frame %d / %d" % (t + 1, B))
        out = out.to(dev_name).permute(0, 2, 3, 1).contiguous() \
            .clamp(0.0, 1.0)
        print("[FilmBandRemove] corrected %d px total" % fixed)
        return (out, masks[..., None].expand(
            -1, -1, -1, 3).contiguous())


NODE_CLASS_MAPPINGS = {
    "FilmDirtRemove": FilmDirtRemove,
    "FilmScratchRemove": FilmScratchRemove,
    "FilmStabilize": FilmStabilize,
    "FilmBlobRemove": FilmBlobRemove,
    "FilmIlluminationFix": FilmIlluminationFix,
    "FilmDecimate": FilmDecimate,
    "FilmBandRemove": FilmBandRemove,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FilmDirtRemove": "Film Dirt Remove (temporal)",
    "FilmScratchRemove": "Film Scratch Remove (lines)",
    "FilmStabilize": "Film Gate Drift Stabilize",
    "FilmBlobRemove": "Film Blob Remove (persistent)",
    "FilmIlluminationFix": "Film Illumination Fix (field+flicker)",
    "FilmDecimate": "Film Decimate (drop duplicate captures)",
    "FilmBandRemove": "Film Band Remove (electrical noise)",
}
