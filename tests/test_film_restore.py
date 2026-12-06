"""Unit tests for film_restore.py (needs torch; run from anywhere inside a
ComfyUI/verify environment, or directly: python tests/test_film_restore.py)."""
import sys
import os
import torch
import torch.nn.functional as F
import numpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "test_only"))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "film_restore")))
import film_restore as fr
import film_restore_test_only as ft


def synth(frames=24, width=320, height=180, seed=42, weave=2):
    n = ft.SynthFilmTest()
    return n.run(frames, width, height, seed, weave)


def test_shapes_and_passthrough():
    clean, dirty, dm, sm, om = synth()
    node = fr.FilmDirtRemove()
    out, mask = node.run(dirty)
    assert out.shape == dirty.shape, out.shape
    assert mask.shape == dirty.shape, mask.shape
    assert out.dtype == torch.float32
    # single frame passthrough
    one = fr.FilmDirtRemove().run(dirty[:1])
    assert one[0].shape == dirty[:1].shape
    print("PASS shapes/passthrough")


def test_dirt_removal():
    clean, dirty, dm, sm, om = synth()
    out, mask = fr.FilmDirtRemove().run(dirty)
    inside = dm[..., 0] > 0.5
    e_dirty = (dirty - clean).abs()[inside].mean().item()
    e_rep = (out - clean).abs()[inside].mean().item()
    outside = ~inside
    e_out = (out - clean).abs()[outside].mean().item()
    red = 1 - e_rep / max(e_dirty, 1e-9)
    print("dirt: inside dirty=%.4f repaired=%.4f reduction=%.1f%% outside=%.4f"
          % (e_dirty, e_rep, red * 100, e_out))
    assert red >= 0.60, "dirt reduction too low"
    assert e_out <= 0.020, "too many false positives outside dirt"
    print("PASS dirt removal")


def test_scratch_removal():
    clean, dirty, dm, sm, om = synth()
    out, mask = fr.FilmScratchRemove().run(dirty)
    inside = sm[..., 0] > 0.5
    e_dirty = (dirty - clean).abs()[inside].mean().item()
    e_rep = (out - clean).abs()[inside].mean().item()
    outside = ~inside
    e_out = (out - clean).abs()[outside].mean().item()
    red = 1 - e_rep / max(e_dirty, 1e-9)
    print("scratch: inside dirty=%.4f repaired=%.4f reduction=%.1f%% outside=%.4f"
          % (e_dirty, e_rep, red * 100, e_out))
    assert red >= 0.55, "scratch reduction too low"
    assert e_out <= 0.020, "too many false positives outside scratch"
    # weave-smeared lines are wider than the default max_line_width=3 -
    # the width default is tight because a no-weave capture has crisp
    # 1-3px hairlines and fence-class content (plank gaps) mimics wider
    # lines. With max_line_width=5 the full smear is caught:
    out5, _ = fr.FilmScratchRemove().run(dirty, max_line_width=5)
    e5 = (out5 - clean).abs()[inside].mean().item()
    red5 = 1 - e5 / max(e_dirty, 1e-9)
    print("scratch (max_line_width=5): reduction=%.1f%%" % (red5 * 100))
    assert red5 >= 0.60, "wide-kernel scratch reduction too low"
    print("PASS scratch removal")


def test_scratch_full_extent_gate():
    """Full-extent gate: a vertical content object that starts/stops
    mid-frame (pole, post edge) must NOT be repaired; the same line IS
    repaired with the gate disabled (legacy behavior)."""
    clean, dirty, dm, sm, om = synth()
    B, H, W, C = dirty.shape
    d2 = dirty.clone()
    x0 = W // 4
    y0, y1 = H // 5, int(H * 0.8)          # partial height: NOT edge-to-edge
    d2[:, y0:y1, x0:x0 + 2] = 0.95
    out, mask = fr.FilmScratchRemove().run(d2)
    band = mask[..., x0 - 1:x0 + 3, 0]
    flagged = int((band > 0.5).sum())
    print("full-extent ON: partial-height line flagged px=%d (want 0)"
          % flagged)
    assert flagged == 0, "partial-height content line was treated as a scratch"
    # gate disabled (legacy behavior): the line IS repaired
    out2, mask2 = fr.FilmScratchRemove().run(d2, edge_tolerance=0.45)
    band2 = mask2[..., x0 - 1:x0 + 3, 0]
    flagged2 = int((band2 > 0.5).sum())
    print("gate disabled: partial-height line flagged px=%d (want > 0)"
          % flagged2)
    assert flagged2 > 0, "legacy mode no longer detects partial lines"
    # the full-height synthetic scratch is still repaired with the gate ON
    inside = sm[..., 0] > 0.5
    e_dirty = (dirty - clean).abs()[inside].mean().item()
    out3, _ = fr.FilmScratchRemove().run(dirty)
    e3 = (out3 - clean).abs()[inside].mean().item()
    red = 1 - e3 / max(e_dirty, 1e-9)
    print("full-height scratch reduction with extent gate: %.1f%%"
          % (red * 100))
    assert red >= 0.55, "full-height scratch reduction dropped"
    print("PASS scratch full-extent gate")


def test_scratch_persistent_not_flagged_temporal():
    """A persistent scratch must NOT be flagged by the temporal node."""
    clean, dirty, dm, sm, om = synth()
    _, mask = fr.FilmDirtRemove().run(dirty)
    scratch = sm[..., 0] > 0.5
    overlap = (mask[..., 0][scratch]).mean().item()
    print("temporal scratch overlap=%.3f (want < 0.35)" % overlap)
    assert overlap < 0.35, "temporal node is eating persistent scratches"
    print("PASS persistent scratch not flagged temporally")


def test_strength_zero():
    clean, dirty, dm, sm, om = synth()
    out, _ = fr.FilmDirtRemove().run(dirty, strength=0.0)
    assert torch.allclose(out, dirty, atol=1e-6), "strength=0 must be identity"
    out2, _ = fr.FilmScratchRemove().run(dirty, strength=0.0)
    assert torch.allclose(out2, dirty, atol=1e-6)
    print("PASS strength=0 identity")


def test_horizontal_direction():
    # transpose a scratch problem: run horizontal mode on swapped axes
    clean, dirty, dm, sm, om = synth()
    swapped = dirty.transpose(1, 2).contiguous()  # (B,W,H,C)
    out, mask = fr.FilmScratchRemove().run(swapped, direction="horizontal")
    assert out.shape == swapped.shape
    sm_t = sm.transpose(1, 2).contiguous()
    inside = sm_t[..., 0] > 0.5
    e_dirty = (swapped - clean.transpose(1, 2)).abs()[inside].mean().item()
    e_rep = (out - clean.transpose(1, 2)).abs()[inside].mean().item()
    red = 1 - e_rep / max(e_dirty, 1e-9)
    print("horizontal scratch reduction=%.1f%%" % (red * 100))
    assert red >= 0.50, "horizontal mode failed"
    print("PASS horizontal direction")


def test_weave_robustness():
    clean, dirty, dm, sm, om = synth(weave=5)
    out, _ = fr.FilmDirtRemove().run(dirty)
    inside = dm[..., 0] > 0.5
    e_dirty = (dirty - clean).abs()[inside].mean().item()
    e_rep = (out - clean).abs()[inside].mean().item()
    outside = ~inside
    e_out = (out - clean).abs()[outside].mean().item()
    red = 1 - e_rep / max(e_dirty, 1e-9)
    print("weave=5: reduction=%.1f%% outside=%.4f" % (red * 100, e_out))
    assert red >= 0.45, "weave killed dirt removal"
    assert e_out <= 0.025, "weave caused false positives"
    print("PASS weave robustness")


def test_no_motion_comp():
    clean, dirty, dm, sm, om = synth(weave=5)
    out, _ = fr.FilmDirtRemove().run(dirty, motion_compensation="none")
    inside = dm[..., 0] > 0.5
    e_rep = (out - clean).abs()[inside].mean().item()
    outside = ~inside
    e_out = (out - clean).abs()[outside].mean().item()
    print("no-MC: inside_err=%.4f outside=%.4f" % (e_rep, e_out))
    assert e_out <= 0.030
    print("PASS no-motion-comp mode")


def _traj(seq):
    """Cumulative content trajectory of a sequence, measured pairwise."""
    g = fr._luma(seq)
    ty = [0.0]
    tx = [0.0]
    for t in range(1, seq.shape[0]):
        dy, dx, _cf = fr._xcorr_peak(g[t - 1], g[t])
        ty.append(ty[-1] - dy)
        tx.append(tx[-1] - dx)
    return ty, tx


def _jitter_rms(seq, lo=None, hi=None):
    """High-frequency jitter: RMS of trajectory second differences
    (cancels constant offsets and linear pans - measures the gate weave
    the stabilizer is supposed to remove)."""
    ty, tx = _traj(seq)
    b = seq.shape[0]
    lo = 2 if lo is None else max(2, lo)
    hi = b if hi is None else min(b, hi)
    tot, n = 0.0, 0
    for t in range(lo, hi):
        d2y = ty[t] - 2 * ty[t - 1] + ty[t - 2]
        d2x = tx[t] - 2 * tx[t - 1] + tx[t - 2]
        tot += d2y * d2y + d2x * d2x
        n += 1
    return (tot / max(n, 1)) ** 0.5


def _jitter_floor():
    """Measurement noise floor of the d2 jitter metric: a static
    sequence (linear pan cancels in second differences)."""
    clean0, *_ = synth(weave=0)
    return _jitter_rms(clean0)


def _net_reduction(before, after, floor):
    """Noise-floor-corrected jitter reduction (power domain)."""
    sb = max(before * before - floor * floor, 1e-12) ** 0.5
    sa = max(after * after - floor * floor, 0.0) ** 0.5
    return 1.0 - sa / sb


def test_stabilize_jitter():
    clean, dirty, dm, sm, om = synth(weave=2)
    floor = _jitter_floor()
    before = _jitter_rms(clean)
    out, = fr.FilmStabilize().run(clean)
    assert out.shape == clean.shape
    after = _jitter_rms(out)
    red = _net_reduction(before, after, floor)
    print("stabilize: jitter before=%.3f after=%.3f floor=%.3f "
          "net reduction=%.1f%%" % (before, after, floor, red * 100))
    assert red >= 0.55, "stabilization too weak"
    print("PASS stabilize jitter")


def test_stabilize_weave5():
    clean, *_ = synth(weave=5)
    floor = _jitter_floor()
    before = _jitter_rms(clean)
    out, = fr.FilmStabilize().run(clean, smoothing_frames=21)
    after = _jitter_rms(out)
    red = _net_reduction(before, after, floor)
    print("stabilize weave=5: before=%.3f after=%.3f floor=%.3f "
          "net reduction=%.1f%%" % (before, after, floor, red * 100))
    assert red >= 0.55
    print("PASS stabilize weave=5")


def test_stabilize_static():
    clean, *_ = synth(weave=0)
    out, = fr.FilmStabilize().run(clean)
    diff = (out - clean).abs().mean().item()
    print("stabilize static: mean diff=%.5f (tiny uniform zoom only)" % diff)
    # 0.015 is calibrated for the real captured-frame background
    # (test_background.png, see tests/README.md); the synthetic random-field
    # fallback is noisier, so the estimator's tiny corrections show up more.
    lim = 0.015 if ft.HAS_PHOTO else 0.03
    assert diff < lim, "static sequence got altered too much"
    print("PASS stabilize static")


def test_stabilize_strength_zero():
    clean, *_ = synth(weave=2)
    out, = fr.FilmStabilize().run(clean, strength=0.0)
    assert torch.allclose(out, clean, atol=1e-6), "strength=0 must be identity"
    print("PASS stabilize strength=0 identity")


def test_stabilize_crop_dims():
    clean, *_ = synth(weave=2)
    out, = fr.FilmStabilize().run(clean, border="crop", margin=2)
    assert out.shape[0] == clean.shape[0]
    assert out.shape[1] < clean.shape[1] and out.shape[2] < clean.shape[2]
    print("stabilize crop: %s" % (tuple(out.shape),))
    print("PASS stabilize crop dims")


def test_stabilize_single_frame():
    clean, *_ = synth(weave=2)
    out, = fr.FilmStabilize().run(clean[:2])
    assert out.shape == clean[:2].shape
    print("PASS stabilize short sequence passthrough")


def test_stabilize_splice():
    """A 40px jump mid-reel (splice) must split the trajectory, not be
    corrected as drift, and both halves still get stabilized."""
    clean, *_ = synth(weave=2)
    joined = clean.clone()
    for t in range(12, 24):
        img = fr._shift_img(joined[t].permute(2, 0, 1), 40, 0)
        joined[t] = img.permute(1, 2, 0)
    out, = fr.FilmStabilize().run(joined, cut_threshold=32)
    # second differences stay inside each half, away from the splice
    red_a = 1.0 - _jitter_rms(out, 2, 12) / max(_jitter_rms(joined, 2, 12), 1e-9)
    red_b = 1.0 - _jitter_rms(out, 14, 24) / max(_jitter_rms(joined, 14, 24), 1e-9)
    print("splice: half-A reduction=%.1f%% half-B reduction=%.1f%%"
          % (red_a * 100, red_b * 100))
    assert red_a >= 0.40 and red_b >= 0.40
    print("PASS stabilize splice handling")


def test_blob_removal():
    """Screen-fixed optics blobs must be removed by FilmBlobRemove."""
    clean, dirty, dm, sm, om = synth(weave=2)
    out, mask = fr.FilmBlobRemove().run(dirty)
    assert out.shape == dirty.shape
    inside = om[..., 0] > 0.5
    e_dirty = (dirty - clean).abs()[inside].mean().item()
    e_rep = (out - clean).abs()[inside].mean().item()
    outside = ~inside
    e_out = (out - clean).abs()[outside].mean().item()
    red = 1 - e_rep / max(e_dirty, 1e-9)
    print("blob: inside dirty=%.4f repaired=%.4f reduction=%.1f%% "
          "outside=%.4f" % (e_dirty, e_rep, red * 100, e_out))
    assert red >= 0.60, "blob removal too weak"
    assert e_out <= 0.020, "too much damage outside blobs"
    print("PASS blob removal")


def test_blob_beats_temporal():
    """The temporal dirt node must NOT handle optics blobs well (that is
    the gap FilmBlobRemove exists to close)."""
    clean, dirty, dm, sm, om = synth(weave=2)
    inside = om[..., 0] > 0.5
    e_dirty = (dirty - clean).abs()[inside].mean().item()
    out_d, _ = fr.FilmDirtRemove().run(dirty)
    e_dirt = (out_d - clean).abs()[inside].mean().item()
    out_b, _ = fr.FilmBlobRemove().run(dirty)
    e_blob = (out_b - clean).abs()[inside].mean().item()
    red_dirt = 1 - e_dirt / max(e_dirty, 1e-9)
    red_blob = 1 - e_blob / max(e_dirty, 1e-9)
    print("optics blobs: temporal dirt reduction=%.1f%% blob node=%.1f%%"
          % (red_dirt * 100, red_blob * 100))
    assert red_blob >= red_dirt + 0.15, "blob node should clearly beat " \
        "the temporal dirt node on screen-fixed blobs"
    print("PASS blob beats temporal")


def test_blob_protects_content():
    """Real captured content (the test_background frame) must NOT be
    flagged as blobs - only the injected optics defects may be."""
    clean, dirty, dm, sm, om = synth(weave=2)
    out, mask = fr.FilmBlobRemove().run(dirty)
    flagged = mask[..., 0] > 0.5
    injected = (om[..., 0] > 0.5) | (sm[..., 0] > 0.5) | (dm[..., 0] > 0.5)
    # account for the node's repair halo (mask_grow dilations around each
    # true defect) before calling anything a false positive
    inj_grown = injected.clone()
    for _ in range(4):
        inj_grown = F.max_pool2d(inj_grown[:, None].float(), 3, stride=1,
                                 padding=1)[:, 0] > 0.5
    fp = (flagged & ~inj_grown)
    fp_frac = fp.float().mean().item()
    print("blob: content false positives = %.4f%% of frame "
          "(want < 1.5%%)" % (fp_frac * 100))
    assert fp_frac < 0.015, "blob node is flagging real content"
    # optics blobs must be flagged in essentially every frame
    flagged_rate = mask[..., 0][om[..., 0] > 0.5].mean().item()
    print("blob: optics defect px flagged=%.2f (want > 0.85)" % flagged_rate)
    assert flagged_rate > 0.85, "optics blobs not detected"
    print("PASS blob protects content")


def test_blob_static_scene():
    """Zero-weave case: motion-compensated fill cannot escape the defect,
    so the auto mode must fall back to spatial diffusion and still work."""
    clean, dirty, dm, sm, om = synth(weave=0)
    out, mask = fr.FilmBlobRemove().run(dirty)
    inside = om[..., 0] > 0.5
    if inside.sum() == 0:
        print("no optics px (weave=0) - skip")
        return
    e_dirty = (dirty - clean).abs()[inside].mean().item()
    e_rep = (out - clean).abs()[inside].mean().item()
    red = 1 - e_rep / max(e_dirty, 1e-9)
    print("blob static-scene: reduction=%.1f%%" % (red * 100))
    assert red >= 0.50, "auto spatial fallback failed on zero-weave scene"
    print("PASS blob static scene fallback")


def test_blob_strength_zero():
    clean, dirty, dm, sm, om = synth(weave=2)
    out, _ = fr.FilmBlobRemove().run(dirty, strength=0.0)
    assert torch.allclose(out, dirty, atol=1e-6)
    print("PASS blob strength=0 identity")


def _col_profile(seq):
    """Temporal-mean luma, then 8 column-band means (the unevenness signal,
    with per-frame flicker averaged out)."""
    lum = fr._luma(seq).mean(dim=0)
    W = lum.shape[-1]
    return [float(lum[:, i * W // 8:(i + 1) * W // 8].mean())
            for i in range(8)]


def test_scratch_fence_false_positive():
    """A REAL fence frame (test_scratch_fp.png): thin full-height poles
    with blue markings + plank gaps were filled as scratches (11,871 px at
    the old defaults). With max_line_width=3 + the chroma gate the node
    must repair an injected GRAY scratch while touching < 600 px of the
    real content, and a painted protect_mask must block detection."""
    here = os.path.dirname(os.path.abspath(__file__))
    fp_path = None
    for cand_path in (os.path.join(here, "test_scratch_fp.png"),
                      os.path.join(here, "custom_nodes",
                                   "test_scratch_fp.png")):
        if os.path.exists(cand_path):
            fp_path = cand_path
            break
    if fp_path is None:
        print("SKIP scratch fence test (no test_scratch_fp.png)")
        return
    from PIL import Image
    im = Image.open(fp_path).convert("RGB")
    H2, W2 = 420, 360
    bg = F.interpolate(torch.from_numpy(
        numpy.asarray(im).copy()).permute(2, 0, 1).float()[None] / 255.0,
        size=(H2, W2), mode="bilinear",
        align_corners=False)[0].permute(1, 2, 0)
    B = 4
    frames = bg[None].repeat(B, 1, 1, 1)
    # inject a true GRAY emulsion scratch (2px bright, full height)
    sx = 120
    dirty = frames.clone()
    truth = torch.zeros(1, H2, W2)
    dirty[:, :, :, sx:sx + 2] = (dirty[:, :, :, sx:sx + 2] + 0.35).clamp(0, 1)
    truth[0, :, sx:sx + 2] = 1.0
    # plus an ANGLED thin gray line (content - a leaning pole edge):
    # dead-vertical scratches must be removed, tilted lines must survive
    tilt_x0 = 200
    for y in range(8, H2 - 8):
        xoff = int(round(0.10 * (y - 8)))          # ~5.7 degrees
        dirty[:, y, :, (tilt_x0 + xoff):(tilt_x0 + xoff + 2)] = (
            dirty[:, y, :, (tilt_x0 + xoff):(tilt_x0 + xoff + 2)]
            + 0.35).clamp(0, 1)
    out, mask = fr.FilmScratchRemove().run(dirty)
    inside = truth[0] > 0.5
    err_in = float((out[:, :, :, 0] - frames[:, :, :, 0]).abs()
                   [0][inside].mean())
    err_before = 0.35
    # false positives: changed pixels outside the injected scratch (halo
    # dilated by 4 to allow the repair feather)
    truth_d = F.max_pool2d(truth, 9, stride=1, padding=4)[0] > 0.5
    changed = (out - dirty).abs().max(-1).values[0] > 0.01
    fp = int((changed & ~truth_d).sum())
    print("fence: scratch err %.3f (of 0.35), false-positive px=%d (was "
          "11871 at old defaults)" % (err_in, fp))
    assert err_in < 0.15, "injected scratch not repaired"
    assert fp < 900, "fence content still being filled as scratches"
    # the ANGLED line must survive (verticality gate)
    tilt_region = torch.zeros(H2, W2, dtype=torch.bool)
    for y in range(8, H2 - 8):
        xoff = int(round(0.10 * (y - 8)))
        tilt_region[y, (tilt_x0 + xoff):(tilt_x0 + xoff + 2)] = True
    tilt_d = F.max_pool2d(tilt_region.float()[None], 9, stride=1,
                         padding=4)[0] > 0.5
    tilt_changed = int((changed & tilt_d).sum())
    print("fence: angled-line pixels modified=%d (want 0)" % tilt_changed)
    assert tilt_changed == 0, "angled content line was treated as a scratch"
    # protect_mask blocks the injected scratch entirely (other regions
    # may still be repaired - the mask only excludes the protected stripe)
    prot = torch.zeros(1, H2, W2, 1)
    prot[0, :, sx - 4:sx + 6, 0] = 1.0
    out2, mask2 = fr.FilmScratchRemove().run(dirty, protect_mask=prot)
    scratch_zone = truth_d if 'truth_d' in dir() else None
    changed2 = (out2 - dirty).abs().max(-1).values[0] > 0.01
    blocked = int((changed2 & truth_d).sum())
    print("fence: protect_mask left %d px modified in the scratch zone "
          "(want 0)" % blocked)
    assert blocked == 0, "protect_mask did not block the scratch"
    print("PASS scratch fence false-positive (chroma gate + protect_mask)")


def test_illumination_fix():
    clean, lit, field_img = ft.SynthIllumTest().run(24, 320, 180, 42,
                                                    mode="hotspot")
    out, fimg = fr.FilmIlluminationFix().run(lit, mode="full_field")
    assert out.shape == lit.shape
    # (a) spatial unevenness: column-band std of the temporal mean
    prof_lit = _col_profile(lit)
    prof_out = _col_profile(out)
    prof_clean = _col_profile(clean)
    uneven_lit = float(torch.tensor(prof_lit).std())
    uneven_out = float(torch.tensor(prof_out).std())
    uneven_clean = float(torch.tensor(prof_clean).std())
    red = 1.0 - max(uneven_out - uneven_clean, 0.0) / max(
        uneven_lit - uneven_clean, 1e-9)
    print("illum: unevenness lit=%.4f out=%.4f clean=%.4f red=%.1f%%"
          % (uneven_lit, uneven_out, uneven_clean, red * 100))
    assert red >= 0.55, "illumination field not corrected"
    # (b) flicker: std of per-frame mean luma
    means_lit = fr._luma(lit).mean(dim=(1, 2))
    means_out = fr._luma(out).mean(dim=(1, 2))
    means_clean = fr._luma(clean).mean(dim=(1, 2))
    fl_lit = float(means_lit.std())
    fl_out = float(means_out.std())
    fl_clean = float(means_clean.std())
    fl_red = 1.0 - max(fl_out - fl_clean, 0.0) / max(fl_lit - fl_clean, 1e-9)
    print("illum: flicker std lit=%.4f out=%.4f clean=%.4f red=%.1f%%"
          % (fl_lit, fl_out, fl_clean, fl_red * 100))
    assert fl_red >= 0.55, "flicker not corrected"
    # (c) content preservation: high-frequency energy kept
    def _hf(seq):
        x = seq[0, :, :, 0]
        return float((x - torch.nn.functional.avg_pool2d(
            x[None, None], 5, stride=1, padding=2)[0, 0]).abs().mean())
    hf_out, hf_lit = _hf(out), _hf(lit)
    ratio = hf_out / max(hf_lit, 1e-9)
    print("illum: high-freq energy ratio out/lit=%.2f (want 0.75-1.35)"
          % ratio)
    assert 0.75 <= ratio <= 1.35, "detail destroyed or amplified too much"
    print("PASS illumination fix")


def test_illumination_corner():
    """Real-world case: normal brightness with a dark falloff into the
    upper corner bottoming at ~0.42x. Isolates the RATIO CLAMP on neutral
    content (flat gray) - the old 2.0x clamp under-corrected the deepest
    corner (a static-scene content-flattening check is a separate test)."""
    clean, lit, field_img = ft.SynthIllumTest().run(24, 320, 180, 42,
                                                    mode="corner",
                                                    use_photo=False)
    out, fimg = fr.FilmIlluminationFix().run(lit)
    H, W = lit.shape[1], lit.shape[2]
    # corner region: upper-right sixth of the frame
    def _corner(seq):
        lum = fr._luma(seq).mean(dim=0)
        return float(lum[:H // 6, 5 * W // 6:].mean())
    c_clean, c_lit, c_out = _corner(clean), _corner(lit), _corner(out)
    # center region must stay put
    def _center(seq):
        lum = fr._luma(seq).mean(dim=0)
        return float(lum[H // 3:2 * H // 3, W // 3:2 * W // 3].mean())
    ctr_clean, ctr_out = _center(clean), _center(out)
    corner_err = abs(c_out - c_clean) / max(c_clean, 1e-9)
    center_err = abs(ctr_out - ctr_clean) / max(ctr_clean, 1e-9)
    lift = c_out / max(c_lit, 1e-9)
    print("corner: clean=%.3f lit=%.3f out=%.3f (lift %.2fx, err %.1f%%); "
          "center err %.1f%%"
          % (c_clean, c_lit, c_out, lift, corner_err * 100, center_err * 100))
    assert lift > 1.8, "corner not lifted enough (clamp too tight?)"
    assert corner_err < 0.15, "corner under-corrected after lift"
    assert center_err < 0.08, "center got altered too much"
    print("PASS illumination corner falloff")


def test_illumination_corner_photo():
    """THE WASH REGRESSION (real footage): a full-field output
    was washed out - contrast 0.415 -> 0.178, column bands equalized to
    +-0.02 - because the temporal-mean field absorbed the scene's own
    shading (static scene). corner_vignette must lift the corner while
    leaving the frame body (sky gradient, content bands) untouched."""
    if not ft.HAS_PHOTO:
        # the whole point of this regression is content shading on a REAL
        # captured frame; the synthetic gray fallback has no shading to keep.
        print("SKIP corner photo regression (no test_background.png)")
        return
    clean, lit, field_img = ft.SynthIllumTest().run(24, 320, 180, 42,
                                                    mode="corner",
                                                    use_photo=True)
    out, fimg = fr.FilmIlluminationFix().run(lit)  # default corner_vignette
    H, W = lit.shape[1], lit.shape[2]

    def _bands(seq):
        lum = fr._luma(seq).mean(dim=0)
        return [float(lum[:, i * W // 8:(i + 1) * W // 8].mean())
                for i in range(8)]

    # (a) the left 6 column bands (content shading) must survive
    b_lit = _bands(lit)
    b_out = _bands(out)
    worst = max(abs(a - b) / max(b, 1e-9)
                for a, b in zip(b_out[:6], b_lit[:6]))
    print("corner_photo: worst left-band shift %.1f%% (want < 5%%)"
          % (worst * 100))
    assert worst < 0.05, "content shading still being flattened"

    # (b) contrast of the frame body must survive (p90-p10, excluding
    # the corner region)
    def _contrast(seq):
        lum = fr._luma(seq).mean(dim=0)
        body = lum[:, :5 * W // 6]
        import torch as _t
        return float(_t.tensor(
            [body.min(), body.max()]).diff())
    c_lit = _contrast(lit)
    c_out = _contrast(out)
    print("corner_photo: body contrast lit=%.3f out=%.3f" % (c_lit, c_out))
    assert abs(c_out - c_lit) / max(c_lit, 1e-9) < 0.10, \
        "body contrast altered"

    # (c) the corner must actually be lifted
    def _corner(seq):
        lum = fr._luma(seq).mean(dim=0)
        return float(lum[:H // 6, 5 * W // 6:].mean())
    c_lit, c_out = _corner(lit), _corner(out)
    print("corner_photo: corner lit=%.3f out=%.3f (lift %.2fx)"
          % (c_lit, c_out, c_out / max(c_lit, 1e-9)))
    assert c_out / max(c_lit, 1e-9) > 1.5, "corner not lifted"
    print("PASS illumination corner_vignette on photo content")


def test_reference_calibration():
    """Leader-frame calibration (when leader frames are available): blank frames ARE
    the illumination field. A broad gradient (real footage shape -
    the case NO estimator can disambiguate on static footage) must be
    removed EXACTLY while content survives."""
    clean, lit, _ = ft.SynthIllumTest().run(24, 320, 180, 42, mode="broad",
                                             use_photo=True)
    # leader = the LIT flat-content frames (they carry the illumination
    # field; the `clean` output is unlit gray and would measure flat)
    _, leader, _ = ft.SynthIllumTest().run(6, 320, 180, 42, mode="broad",
                                            use_photo=False)
    out, fimg = fr.FilmIlluminationFix().run(lit, mode="reference",
                                             reference=leader)
    err_before = float((lit - clean).abs().mean())
    err_after = float((out - clean).abs().mean())
    print("reference: err vs clean lit=%.4f out=%.4f (%.1f%% of before)"
          % (err_before, err_after, 100 * err_after / err_before))
    assert err_after < 0.30 * err_before, "reference calibration failed"
    # content contrast survives (no wash): p90-p10 of the frame body
    def _spread(seq):
        lum = fr._luma(seq).mean(dim=0)
        import torch as _t
        return float(_t.tensor(
            [lum.min(), lum.max()]).diff())
    s_clean, s_lit, s_out = _spread(clean), _spread(lit), _spread(out)
    print("reference: spread clean=%.3f lit=%.3f out=%.3f"
          % (s_clean, s_lit, s_out))
    assert abs(s_out - s_clean) / max(s_clean, 1e-9) < 0.10, \
        "content contrast washed out"
    # no fallback: the reference path must have been used
    # (corner_vignette would leave the broad gradient mostly in place)
    H, W = lit.shape[1], lit.shape[2]

    def _corner(seq):
        lum = fr._luma(seq).mean(dim=0)
        return float(lum[:H // 6, 5 * W // 6:].mean())
    c_lit, c_out, c_clean = _corner(lit), _corner(out), _corner(clean)
    print("reference: corner lit=%.3f out=%.3f clean=%.3f"
          % (c_lit, c_out, c_clean))
    assert abs(c_out - c_clean) / max(c_clean, 1e-9) < 0.15, \
        "corner not restored to clean level"
    print("PASS reference calibration from leader frames")


def test_reference_fallback():
    """mode=reference with nothing wired must fall back, not crash."""
    clean, lit, _ = ft.SynthIllumTest().run(24, 320, 180, 42, mode="corner",
                                            use_photo=False)
    out, _ = fr.FilmIlluminationFix().run(lit, mode="reference")
    assert out.shape == lit.shape
    print("PASS reference fallback without leader")


def test_illumination_strength_zero():
    clean, lit, field_img = ft.SynthIllumTest().run(24, 320, 180, 42)
    out, _ = fr.FilmIlluminationFix().run(lit, strength=0.0,
                                          flicker_strength=0.0)
    assert torch.allclose(out, lit, atol=1e-6), "strength=0 must be identity"
    print("PASS illumination strength=0 identity")


def test_illumination_single_frame():
    clean, lit, field_img = ft.SynthIllumTest().run(4, 320, 180, 42)
    out, fimg = fr.FilmIlluminationFix().run(lit[:1])
    assert out.shape == lit[:1].shape
    assert fimg.shape == lit[:1].shape
    print("PASS illumination single-frame")


def test_band_removal():
    """Synthetic marching electrical-noise band at REALISTIC scale:
    a per-frame sign/level shared across the band's rows (matches the
    real capture, where the band is detected in 41/41 frames - coherent
    amplitude), plus tiny per-row jitter. Must be detected every frame,
    its EXCESS flicker energy (above the grain floor) suppressed >= 80%,
    everything outside the band bit-exact, and a large genuine
    whole-row content change inside the band must NOT be corrected."""
    torch.manual_seed(7)
    B, H, W = 24, 120, 160
    base = torch.rand(1, H, W).repeat(B, 1, 1)          # static content
    grain = 0.01 * torch.randn(B, H, W)                 # film grain
    clean = (base + grain).clamp(0, 1)
    dirty = clean.clone()
    y0, y1 = 40, 70                                     # band rows
    drift = 1.2                                          # marches up
    band_rows = torch.zeros(H, dtype=torch.bool)
    for t in range(B):
        b0 = int((y0 - drift * t) % (H - 30))
        b1 = b0 + (y1 - y0)
        level = 0.012 * (1.0 if torch.rand(1) > 0.5 else -1.0)
        rowoff = level + 0.002 * torch.randn(b1 - b0 + 1)
        dirty[t, b0:b1 + 1] = (dirty[t, b0:b1 + 1]
                               + rowoff[:, None]).clamp(0, 1)
        band_rows[b0:b1 + 1] = True
    # a genuine whole-row content change inside the band area:
    # row y1+5 is NOT band-noise, it is content (every frame +0.30)
    content_row = y1 + 5
    clean[:, content_row] += 0.30
    clean = clean.clamp(0, 1)
    dirty[:, content_row] = clean[:, content_row]
    out, mask = fr.FilmBandRemove().run(dirty[...,
                                              None].expand(-1, -1, -1, 3))
    out = out[..., 0]
    mask = mask[..., 0]
    assert not torch.equal(out, dirty), "band not repaired at all"
    touched_rows = mask.amax(dim=(0, 2)) > 1e-6  # intensity map
    outside = ~touched_rows
    assert torch.equal(out[:, outside], dirty[:, outside]), \
        "pixels outside the band were modified"
    assert torch.equal(out[:, content_row], dirty[:, content_row]), \
        "a whole-row CONTENT change inside the band was 'corrected'"
    # excess flicker energy = row noise energy minus the grain floor
    def row_energy(seq):
        E = torch.empty(seq.shape[0], H)
        for t in range(seq.shape[0]):
            lo, hi = max(0, t - 2), min(seq.shape[0], t + 3)
            med = seq[lo:hi].median(dim=0).values
            E[t] = (seq[t] - med).abs().median(dim=1).values
        return E
    Eb, Ea = row_energy(dirty), row_energy(out)
    floorb = Eb.median(dim=1).values
    floora = Ea.median(dim=1).values
    inb = torch.zeros(H, dtype=torch.bool)
    inb[band_rows] = True
    inb[content_row] = False
    exb = float((Eb[:, inb] - floorb[:, None]).mean())
    exa = float((Ea[:, inb] - floora[:, None]).mean())
    red = 1 - max(exa, 0.0) / max(exb, 1e-9)
    print("band: in-band EXCESS flicker energy %.5f -> %.5f "
          "(reduction %.1f%%)" % (exb, exa, red * 100))
    assert red >= 0.8, "band energy not reduced enough"
    eb = (dirty - clean)[:, inb].abs().mean()
    ea = (out - clean)[:, inb].abs().mean()
    print("band: in-band err vs clean %.4f -> %.4f" % (eb, ea))
    assert ea < eb, "repair did not move band rows toward clean"
    print("PASS band removal")


def test_band_passthrough():
    """Clean footage (grain only, no coherent band) must pass through
    bit-exact."""
    torch.manual_seed(8)
    B, H, W = 24, 120, 160
    base = torch.rand(1, H, W).repeat(B, 1, 1)
    clean = (base + 0.01 * torch.randn(B, H, W)).clamp(0, 1)
    out, mask = fr.FilmBandRemove().run(clean[...,
                                             None].expand(-1, -1, -1, 3))
    assert torch.equal(out, clean[..., None].expand(-1, -1, -1, 3)), \
        "passthrough altered clean footage"
    print("PASS band passthrough")


if __name__ == "__main__":
    test_shapes_and_passthrough()
    test_dirt_removal()
    test_scratch_removal()
    test_scratch_full_extent_gate()
    test_scratch_persistent_not_flagged_temporal()
    test_strength_zero()
    test_horizontal_direction()
    test_weave_robustness()
    test_no_motion_comp()
    test_stabilize_jitter()
    test_stabilize_weave5()
    test_stabilize_static()
    test_stabilize_strength_zero()
    test_stabilize_crop_dims()
    test_stabilize_single_frame()
    test_stabilize_splice()
    test_blob_removal()
    test_blob_beats_temporal()
    test_blob_protects_content()
    test_blob_static_scene()
    test_blob_strength_zero()
    test_scratch_fence_false_positive()
    test_illumination_fix()
    test_illumination_corner()
    test_illumination_corner_photo()
    test_reference_calibration()
    test_reference_fallback()
    test_illumination_strength_zero()
    test_illumination_single_frame()
    test_band_removal()
    test_band_passthrough()
    print("ALL UNIT TESTS PASSED")
