"""Tests for FilmDecimate (pack v2.6).

Synthetic patterns assert EXACT kept indices; the real-footage test
runs against captured reel frames (pre-restore source crop)
if a directory of frames is passed as argv[1].

Run: python test_film_decimate.py [frames_dir]
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "test_only"))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "film_restore")))
import film_restore as fr  # noqa: E402

NODE = fr.FilmDecimate()
PASS = 0


def ok(cond, msg):
    global PASS
    assert cond, "FAIL: " + msg
    PASS += 1
    print("  ok -", msg)


def seq_from(frames):
    """list of (H,W,3) float arrays -> (B,H,W,3) tensor"""
    return torch.stack([torch.from_numpy(f).float() for f in frames])


def flat(h, w, c):
    return np.full((h, w, 3), c, dtype=np.float32)


H, W = 64, 64

# ---------------------------------------------------------------- synth 1
# classic capture pattern: A dup-run, shutter blend, B dup-run, blend
# of 2 frames, C run of 2, single D at the end
A, Bc, Cc, D = flat(H, W, 0.2), flat(H, W, 0.8), flat(H, W, 0.5), flat(H, W, 0.05)
blend_ab = (0.6 * A + 0.4 * Bc).astype(np.float32)
blend_bc1 = (0.5 * Bc + 0.5 * Cc).astype(np.float32)
blend_bc2 = (0.2 * Bc + 0.8 * Cc).astype(np.float32)
frames = [A, A, A, blend_ab, Bc, Bc, Bc, Bc, blend_bc1, blend_bc2,
          Cc, Cc, D]
x = seq_from(frames)
out = NODE.run(seq_from(frames))[0]
print("test 1: dup runs + blends decimated to unique film frames")
ok(out.shape[0] == 4, "keeps 4 of 13 (got %d)" % out.shape[0])
ok(torch.equal(out[0], x[0]), "kept frame 0 is an EXACT copy (film A)")
ok(torch.equal(out[1], x[4]), "blend skipped - kept the settled B frame (idx 4)")
ok(torch.equal(out[2], x[10]), "2-frame blend chain skipped - kept C (idx 10)")
ok(torch.equal(out[3], x[12]), "single trailing frame kept (idx 12)")

# ---------------------------------------------------------------- synth 2
# all-unique sequence (continuous motion) - must be a passthrough
fr2 = [flat(H, W, 0.1 + 0.07 * i) for i in range(10)]
x2 = seq_from(fr2)
out2 = NODE.run(x2.clone())[0]
print("test 2: all-unique sequence is passthrough")
ok(out2.shape[0] == 10, "no frames dropped (got %d)" % out2.shape[0])
ok(torch.equal(out2, x2), "output is bit-identical")

# ---------------------------------------------------------------- synth 3
# single frame / tiny batches
out3 = NODE.run(torch.rand(1, H, W, 3))[0]
print("test 3: single-frame passthrough")
ok(out3.shape[0] == 1, "single frame passes through")

# ---------------------------------------------------------------- synth 4
# thresholds: settle lookahead must not jump past a stable frame that
# directly follows the candidate
E, Ff = flat(H, W, 0.3), flat(H, W, 0.9)
fr4 = [E, E, E, Ff, Ff, Ff]
x4 = seq_from(fr4)
out4 = NODE.run(x4)[0]
print("test 4: settled frame directly after transition is kept first try")
ok(out4.shape[0] == 2, "keeps 2 of 6 (got %d)" % out4.shape[0])
ok(torch.equal(out4[1], x4[3]), "kept the FIRST settled F frame (idx 3)")

# ---------------------------------------------------------------- synth 5
# blend frame closer to the NEXT film frame than the last kept one:
# blend diff vs last-kept exceeds new_frame_threshold -> treated as
# candidate; settle scan must still land on the settled frame
G = flat(H, W, 0.1)
Hh = flat(H, W, 0.95)
blend_near_h = (0.25 * G + 0.75 * Hh).astype(np.float32)
fr5 = [G, G, blend_near_h, Hh, Hh]
x5 = seq_from(fr5)
out5 = NODE.run(x5)[0]
print("test 5: high-contrast blend still lands on the settled frame")
ok(out5.shape[0] == 2, "keeps 2 of 5 (got %d)" % out5.shape[0])
ok(torch.equal(out5[1], x5[3]), "kept settled H (idx 3), not the blend")

# ---------------------------------------------------------------- real
real_dir = sys.argv[1] if len(sys.argv) > 1 else None
if real_dir and os.path.isdir(real_dir):
    from PIL import Image
    files = sorted(f for f in os.listdir(real_dir) if f.endswith(".png"))
    frames = []
    for f in files:
        a = np.asarray(Image.open(os.path.join(real_dir, f)),
                       dtype=np.float32) / 255.0
        frames.append(a)
    xr = torch.from_numpy(np.stack(frames))  # (B,H,W,3)
    outr = NODE.run(xr.clone())[0]
    print("test 6: real footage (reel3 pre-restore crop, %d frames)" % xr.shape[0])
    ok(20 <= outr.shape[0] <= 40,
       "kept %d of %d - close to the 27 unique film frames measured "
       "offline" % (outr.shape[0], xr.shape[0]))
    # every output frame must be an EXACT copy of some input frame
    import hashlib
    def fh(t):
        return hashlib.sha1(t.numpy().tobytes()).hexdigest()
    src_h = set(fh(xr[i]) for i in range(xr.shape[0]))
    exact = all(fh(outr[k]) in src_h for k in range(outr.shape[0]))
    ok(exact, "every output frame is a bit-exact input frame (no pixel edits)")
    # no two consecutive kept frames may be near-duplicates
    luma = fr._luma(outr)
    dmax = float((luma[1:] - luma[:-1]).abs().mean(dim=(1, 2)).min())
    ok(dmax > 0.04, "min kept-pair diff %.4f > new_frame_threshold" % dmax)
else:
    print("test 6: skipped (no frames dir given)")

print("\nALL %d CHECKS PASSED" % PASS)
