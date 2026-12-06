"""TEST-ONLY nodes for verifying film_restore.py end to end inside a
ComfyUI instance. Never install on the production rig.

SynthFilmTest: deterministic synthetic film - smooth moving background,
a moving object, gate weave, per-frame dirt specks, and a persistent
vertical scratch. Outputs clean / dirty / dirt_mask / scratch_mask.
RestoreMetrics: OUTPUT_NODE comparing repaired vs clean ground truth.
"""

import math
import os
import sys

import numpy
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import film_restore as fr


def _shift_frame(img, dy, dx):
    """Subpixel translation of (C,H,W) float content by (dy, dx) px."""
    C, H, W = img.shape
    theta = torch.zeros(1, 2, 3, dtype=img.dtype)
    theta[0, 0, 0] = 1.0
    theta[0, 1, 1] = 1.0
    # row0 = x: translation t moves content by -t*(W/2) px
    theta[0, 0, 2] = -2.0 * float(dx) / W
    theta[0, 1, 2] = -2.0 * float(dy) / H
    grid = F.affine_grid(theta, (1, C, H, W), align_corners=False)
    return F.grid_sample(img[None], grid, mode="bilinear",
                         padding_mode="border", align_corners=False)[0]


# True when the real captured-frame background (test_background.png) sits next
# to this module; the synthetic random-field fallback is used otherwise.
HAS_PHOTO = os.path.exists(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "test_background.png"))


class SynthFilmTest:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("INT", {"default": 24, "min": 3, "max": 200}),
                "width": ("INT", {"default": 320, "min": 64, "max": 1280}),
                "height": ("INT", {"default": 180, "min": 64, "max": 1280}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 10**9}),
                "weave_amp": ("INT", {"default": 2, "min": 0, "max": 32}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("clean", "dirty", "dirt_mask", "scratch_mask",
                    "optics_mask")
    FUNCTION = "run"
    CATEGORY = "film_restore_test"

    def run(self, frames=24, width=320, height=180, seed=42, weave_amp=2):
        dev = torch.device("cpu")
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        B, H, W = int(frames), int(height), int(width)
        bg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "test_background.png")
        if os.path.exists(bg_path):
            # real captured film frame (a Flying Carpet Motor Inn
            # restore) - realistic texture/content for false-positive tests
            from PIL import Image
            im = Image.open(bg_path).convert("RGB")
            bg = torch.from_numpy(numpy.asarray(im).copy())
            bg = bg.permute(2, 0, 1).float() / 255.0
            bg = F.interpolate(bg[None], size=(H, W), mode="bilinear",
                              align_corners=False)[0]
        else:
            base = torch.randn(1, 1, H // 8, W // 8, generator=g)
            base = F.interpolate(base, size=(H, W), mode="bilinear",
                                 align_corners=False)[0, 0] * 0.05 + 0.45
            # static content detail (a "sign"): large bright bar, weaves with
            # the content - must be PROTECTED by the blob node's size gate
            base[H // 16 * 10:H // 16 * 10 + 10,
                 W // 16 * 8:W // 16 * 8 + 40] = 0.85
            bg = base[None].repeat(3, 1, 1) * torch.tensor(
                [0.9, 1.0, 1.1])[:, None, None]
        clean = torch.zeros(B, H, W, 3)
        dirt_mask = torch.zeros(B, H, W, 1)
        scratch_mask = torch.zeros(B, H, W, 1)
        optics_mask = torch.zeros(B, H, W, 1)
        scratch_x = W // 2
        half_w = 1
        scratch_pos = []
        for t in range(B):
            # gate weave + content pan (continuous, subpixel)
            dy = weave_amp * math.sin(t * 0.7)
            dx = weave_amp * math.cos(t * 0.55) + t * 0.4
            img = bg.clone()
            # moving bright object
            oy = H // 3 + int(t * 1.5)
            ox = W // 4 + int(t * 2)
            img[:, oy:oy + 18, ox:ox + 18] = 0.85
            img = _shift_frame(img, dy, dx)
            clean[t] = img.permute(1, 2, 0).clamp(0, 1)
            # persistent scratch (bright, width ~3), wanders with weave
            sx = scratch_x + (dx // max(weave_amp, 1) if weave_amp else 0)
            sx = int(min(max(round(sx), 4), W - 4))
            scratch_pos.append(sx)
            scratch_mask[t, :, sx - half_w - 1:sx + half_w + 2, 0] = 1.0
        dirty = clean.clone()
        # OPTICS DIRT: screen-fixed blobs, present in EVERY frame
        # (lens/gate grime class - temporal median cannot remove them)
        blobs = [(int(H * 0.15), int(W * 0.15), 4, 0.97),
                 (int(H * 0.75), int(W * 0.8), 6, 0.04),
                 (int(H * 0.3), int(W * 0.6), 3, 0.95),
                 (int(H * 0.6), int(W * 0.3), 5, 0.05)]
        byy = torch.arange(H).float()
        bxx = torch.arange(W).float()
        for (cy, cx, rad, val) in blobs:
            if cy < 10 or cx < 10 or cy > H - 10 or cx > W - 10:
                continue
            disk = ((byy[:, None] - cy) ** 2 +
                     (bxx[None, :] - cx) ** 2) <= rad * rad
            for t in range(B):
                dirty[t][disk] = val
                optics_mask[t, :, :, 0][disk] = 1.0
        for t in range(B):
            sx = scratch_pos[t]
            l, r = int(sx) - 2, int(sx) + 2
            l = max(l, 0)
            r = min(r, W - 1)
            dirty[t, :, l:r + 1, :] = 0.9
            if t % 3 == 0:                       # dirt on 1/3 of frames
                n = 1 + (t // 3) % 3
                for k in range(n):
                    cy = int(torch.randint(8, H - 8, (1,), generator=g))
                    cx = int(torch.randint(8, W - 8, (1,), generator=g))
                    rad = 2 + (k % 3)
                    val = 0.05 if k % 2 == 0 else 0.95
                    yy0, yy1 = max(cy - rad, 0), min(cy + rad + 1, H)
                    xx0, xx1 = max(cx - rad, 0), min(cx + rad + 1, W)
                    ys = torch.arange(yy0, yy1).float()
                    xs = torch.arange(xx0, xx1).float()
                    disk = ((ys[:, None] - cy) ** 2 +
                            (xs[None, :] - cx) ** 2) <= rad * rad
                    dirty[t, yy0:yy1, xx0:xx1][disk] = val
                    dirt_mask[t, yy0:yy1, xx0:xx1, 0][disk] = 1.0
        return (clean, dirty, dirt_mask, scratch_mask, optics_mask)


class RestoreMetrics:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "repaired": ("IMAGE",),
                "clean": ("IMAGE",),
                "dirty": ("IMAGE",),
                "truth": ("IMAGE",),
            },
            "optional": {
                "label": ("STRING", {"default": "metrics"}),
                "min_reduction": ("FLOAT", {"default": 0.60}),
                "max_outside": ("FLOAT", {"default": 0.020}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("repaired",)
    FUNCTION = "run"
    CATEGORY = "film_restore_test"
    OUTPUT_NODE = True

    def run(self, repaired, clean, dirty, truth, label="metrics",
            min_reduction=0.60, max_outside=0.020):
        inside = truth[..., 0:1] > 0.5
        if inside.sum() == 0:
            text = ["%s|NO TRUTH PIXELS" % label]
        else:
            d_in_dirty = (dirty - clean).abs()[inside.expand_as(dirty)]
            d_in_rep = (repaired - clean).abs()[inside.expand_as(repaired)]
            d_out = (repaired - clean).abs()[~inside.expand_as(repaired)]
            m_dirty = d_in_dirty.mean().item()
            m_rep = d_in_rep.mean().item()
            m_out = d_out.mean().item()
            red = 1.0 - (m_rep / max(m_dirty, 1e-9))
            ok = (red >= min_reduction) and (m_out <= max_outside)
            text = [
                "%s|inside_err dirty=%.4f repaired=%.4f" % (label, m_dirty, m_rep),
                "%s|reduction=%.1f%% outside_err=%.4f" % (label, red * 100, m_out),
                "%s|%s (need reduction>=%.0f%% outside<=%.3f)" % (
                    label, "PASS" if ok else "FAIL",
                    min_reduction * 100, max_outside),
            ]
        print("[RestoreMetrics] " + " ; ".join(text))
        return {"ui": {"text": text}, "result": (repaired,)}


class StabilizeMetrics:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "original": ("IMAGE",),
                "stabilized": ("IMAGE",),
            },
            "optional": {
                "label": ("STRING", {"default": "stabilize"}),
                "min_reduction": ("FLOAT", {"default": 0.50}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("stabilized",)
    FUNCTION = "run"
    CATEGORY = "film_restore_test"
    OUTPUT_NODE = True

    def run(self, original, stabilized, label="stabilize",
            min_reduction=0.50):
        def _jitter(seq):
            g = fr._luma(seq)
            ty = [0.0]
            tx = [0.0]
            for t in range(1, seq.shape[0]):
                dy, dx, _cf = fr._xcorr_peak(g[t - 1], g[t])
                ty.append(ty[-1] - dy)
                tx.append(tx[-1] - dx)
            tot, n = 0.0, 0
            for t in range(2, seq.shape[0]):
                d2y = ty[t] - 2 * ty[t - 1] + ty[t - 2]
                d2x = tx[t] - 2 * tx[t - 1] + tx[t - 2]
                tot += d2y * d2y + d2x * d2x
                n += 1
            return (tot / max(n, 1)) ** 0.5

        before = _jitter(original)
        after = _jitter(stabilized)
        red = 1.0 - after / max(before, 1e-9)
        ok = red >= min_reduction
        text = [
            "%s|jitter_rms before=%.3f after=%.3f" % (label, before, after),
            "%s|reduction=%.1f%% (need >=%.0f%%)" % (
                label, red * 100, min_reduction * 100),
            "%s|%s" % (label, "PASS" if ok else "FAIL"),
        ]
        print("[StabilizeMetrics] " + " ; ".join(text))
        return {"ui": {"text": text}, "result": (stabilized,)}


class SynthIllumTest:
    """Clean content (a real captured frame, or flat gray fallback) lit by a
    KNOWN screen-fixed hotspot field + per-frame exposure flicker.
    Outputs: clean (no field, no flicker), lit (field+flicker applied),
    field_img (the illumination field, normalized to its own median)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("INT", {"default": 24, "min": 3, "max": 200}),
                "width": ("INT", {"default": 320, "min": 64, "max": 1280}),
                "height": ("INT", {"default": 180, "min": 64, "max": 1280}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 10**9}),
                "mode": (["hotspot", "corner", "broad"],
                         {"default": "corner"}),
                "use_photo": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("clean", "lit", "field_img")
    FUNCTION = "run"
    CATEGORY = "film_restore_test"

    def run(self, frames=24, width=320, height=180, seed=42, mode="corner",
            use_photo=True):
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        B, H, W = int(frames), int(height), int(width)
        bg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "test_background.png")
        if use_photo and os.path.exists(bg_path):
            from PIL import Image
            im = Image.open(bg_path).convert("RGB")
            bg = torch.from_numpy(numpy.asarray(im).copy())
            bg = bg.permute(2, 0, 1).float() / 255.0
            bg = F.interpolate(bg[None], size=(H, W), mode="bilinear",
                              align_corners=False)[0]
        else:
            bg = torch.full((3, H, W), 0.5) + torch.randn(
                3, H, W, generator=g) * 0.02
        # screen-fixed field, normalized so the field's median is 1.0.
        # "corner": normal brightness with a dark falloff into the upper
        #   right corner, bottoming at ~0.42x (a real capture:
        #   "brightness looks normal, but falls off dark into the upper
        #   corner" - TR corner 0.37 luma vs 0.87 in the bright mass).
        # "hotspot": bright blob upper-right + vignette.
        yy, xx = torch.meshgrid(torch.arange(H).float(),
                                torch.arange(W).float(), indexing="ij")
        if mode == "corner":
            field = 1.0 - 0.60 * torch.exp(
                -((xx - 0.98 * W) ** 2 + (yy - 0.02 * H) ** 2)
                / (2 * (0.22 * W) ** 2))
        elif mode == "broad":
            # real footage shape: a SMOOTH BROAD gradient covering
            # the right half, peaking at the upper-right corner
            field = (1.0 - 0.30 * (xx / W) - 0.18 * (yy / H)
                     - 0.25 * torch.exp(
                         -((xx - 0.95 * W) ** 2 + (yy - 0.05 * H) ** 2)
                         / (2 * (0.25 * W) ** 2)))
        else:
            field = 0.55 + 0.95 * torch.exp(
                -((xx - 0.75 * W) ** 2 + (yy - 0.30 * H) ** 2)
                / (2 * (0.18 * W) ** 2))
        field = field / field.median()
        clean = torch.zeros(B, H, W, 3)
        lit = torch.zeros(B, H, W, 3)
        for t in range(B):
            clean[t] = bg.permute(1, 2, 0).clamp(0, 1)
            flick = 1.0 + 0.08 * math.sin(t * 0.9)
            lit[t] = (clean[t] * field[..., None] * flick).clamp(0, 1)
        field_img = field[None, :, :, None].expand(1, H, W, 3)
        field_img = field_img.repeat(B, 1, 1, 1).clamp(0, 2).contiguous()
        return (clean, lit, field_img)


NODE_CLASS_MAPPINGS = {
    "SynthFilmTest": SynthFilmTest,
    "RestoreMetrics": RestoreMetrics,
    "StabilizeMetrics": StabilizeMetrics,
    "SynthIllumTest": SynthIllumTest,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SynthFilmTest": "Synth Film Test (test-only)",
    "RestoreMetrics": "Restore Metrics (test-only)",
    "StabilizeMetrics": "Stabilize Metrics (test-only)",
}
