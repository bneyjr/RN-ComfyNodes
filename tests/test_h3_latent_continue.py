"""Unit tests for the H3 latent continuation nodes (torch only, no
ComfyUI runtime needed - the pack uses its nested-tensor fallback outside
ComfyUI, and the real comfy.nested_tensor path is verified live on the
rig). Run from the repo root:

    python tests/test_h3_latent_continue.py

Covers the H3 temporal grid math, tail extraction, save/load roundtrip
(tensor + metadata), continuation pinning (values, noise mask, trim
counters, canvas guard, clamping), the per-step mask enforcement math
(the KSamplerX0Inpaint blend), and clip-head trimming.
"""
import importlib.util
import json
import os
import shutil
import sys
import tempfile

import torch

_NODE = None
for _cand in ("rn_h3_latent_continue.py", "nodes.py"):
    _p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "..", _cand)
    if os.path.exists(_p):  # RN-ComfyNames vs the standalone twin (nodes.py)
        _NODE = os.path.normpath(_p)
        break
assert _NODE, "module not found next to tests/"
spec = importlib.util.spec_from_file_location("rn_h3_latent_continue",
                                              _NODE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

failures = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name} {detail}")
    if not cond:
        failures.append(name)


def synth_latent(width=1344, height=768, frames=124):
    """A stand-in H3 AV latent with traceable content: token t of the
    video latent is filled with the constant t, the audio likewise."""
    T = None
    # derive token count for the frame count like nodes_minimax_h3 does
    n = 5
    while n < frames:
        n += 17
    T = 2 + ((n - 5) // 17) * 5
    A = round(n / mod.FPS * mod.AUDIO_LATENT_FPS)
    v = torch.arange(T, dtype=torch.float32).view(1, 1, T, 1, 1).expand(
        1, mod.LATENT_CHANNELS, T, height // 16, width // 16).contiguous()
    a = torch.arange(A, dtype=torch.float32).view(1, 1, 1, A).expand(
        1, mod.AUDIO_CHANNELS, 2, A).contiguous()
    return {"samples": mod.pack_av(v, a)}, T, A, n


# ---------------------------------------------------------------- grid math
check("T(5 frames)=2", mod.total_frames(2) == 5, str(mod.total_frames(2)))
check("T(7 tokens)=22 frames", mod.total_frames(7) == 22)
check("T(37 tokens)=124 frames", mod.total_frames(37) == 124, str(mod.total_frames(37)))
check("tail of last 1 token = 4 frames", mod.tail_pixel_frames(37, 1) == 4)
check("tail of last 3 tokens = 4+1+4 = 9 frames", mod.tail_pixel_frames(37, 3) == 9,
      str(mod.tail_pixel_frames(37, 3)))
check("tail of last 5 tokens = 17 frames", mod.tail_pixel_frames(37, 5) == 17)
check("last token of a T=2+5k clip always covers 4 frames",
      all(mod.tail_pixel_frames(2 + 5 * k, 1) == 4 for k in range(1, 10)))
check("tail of last 2 tokens of T=2 = 5 frames", mod.tail_pixel_frames(2, 2) == 5)
check("grid matches core video_latent_t", all(
    mod.total_frames(2 + 5 * k) == 5 + 17 * k for k in range(0, 30)))

# ------------------------------------------------------------- extraction
lat, T, A, frames = synth_latent()
check("synthetic clip: T=37 A=%d" % A, (T, A) == (37, 207), f"T={T} A={A}")

ex = mod.H3ExtractEndingLatent()
tail, px, info = ex.extract(lat, 1)
tv, ta = tail["samples"].unbind()
check("tail video T=1", tv.shape[2] == 1, str(tuple(tv.shape)))
check("tail keeps last token values", bool((tv == 36).all()))
check("single slice -> 4 pixel frames", px == 4, str(px))
ka1 = int(round(A * 4 / frames))
check("audio tail proportional (1 slice)", ta.shape[-1] == ka1, f"{ta.shape[-1]} vs {ka1}")
check("audio tail takes the END", bool((ta == torch.arange(A - ka1, A).float().view(1, 1, 1, -1).expand(ta.shape)).all()))
meta = tail[mod.META_KEY]
check("meta pixel_frames=4 (SOURCE-aligned, not standalone grid)",
      meta["pixel_frames"] == 4, str(meta.get("pixel_frames")))
check("meta token_frames=[4]", meta.get("token_frames") == [4], str(meta.get("token_frames")))
check("meta source_total_frames=124", meta.get("source_total_frames") == 124)
check("meta canvas", (meta["width"], meta["height"]) == (1344, 768))
check("meta video_slices=1", meta["video_slices"] == 1)

tail3, px3, _ = ex.extract(lat, 3)
tv3, ta3 = tail3["samples"].unbind()
check("3 slices -> 9 pixel frames", px3 == 9, str(px3))
check("3-slice tail keeps order", bool((tv3[:, :, 0] == 34).all() and (tv3[:, :, 2] == 36).all()))
ka3 = int(round(A * 9 / frames))
check("audio tail proportional (3 slices)", ta3.shape[-1] == ka3, f"{ta3.shape[-1]} vs {ka3}")

tail3meta = tail3[mod.META_KEY]
check("3-slice meta token_frames=[4,1,4]", tail3meta.get("token_frames") == [4, 1, 4],
      str(tail3meta.get("token_frames")))
check("3-slice meta pixel_frames=9", tail3meta.get("pixel_frames") == 9)

# slices larger than the clip clamp, not error
tailbig, pxb, _ = ex.extract(lat, 100)
tvb, _ = tailbig["samples"].unbind()
check("over-ask clamps to T-1? (clamps to T)", tvb.shape[2] == 37, str(tvb.shape[2]))

# plain (non-nested) latent rejected with readable message
try:
    ex.extract({"samples": torch.zeros(1, 4, 64, 64)}, 1)
    check("rejects plain latent", False)
except ValueError as e:
    check("rejects plain latent", "H3 AV latent" in str(e), str(e)[:60])

# ------------------------------------------------------- save/load roundtrip
tmp = tempfile.mkdtemp(prefix="h3_tail_")
mod._output_dir = lambda: tmp
sv = mod.H3SaveEndingLatent()
res_s1 = sv.save(tail, "unittest_tail_s1")
loaded_s1, _ = mod.H3LoadEndingLatent().load(os.path.basename(res_s1["result"][0]))
res = sv.save(tail3, "unittest_tail")
rel, passthrough = res["result"]
path = os.path.join(tmp, os.path.basename(rel))
check("file saved under H3_LATENTS", rel.startswith(mod.SAVE_DIRNAME + os.sep) and os.path.exists(path))
st = None
import safetensors.torch
stv, sta = (lambda d: (d["video"], d["audio"]))(safetensors.torch.load_file(path))
check("saved video dtype float32 cpu", stv.dtype == torch.float32 and not stv.is_cuda)
check("saved tensors bit-exact", bool((stv == tv3).all() and (sta == ta3).all()))
hdr_bytes = open(path, "rb")
n = int.from_bytes(hdr_bytes.read(8), "little")
header = json.loads(hdr_bytes.read(n).decode("utf-8"))
hdr_bytes.close()
flat = header.get("__metadata__") or header.get("_metadata__") or header
check("header carries grid meta", int(flat.get("pixel_frames", -1)) == 9
      and int(flat.get("video_slices", -1)) == 3, json.dumps(flat)[:150])

ld = mod.H3LoadEndingLatent()
files = mod._list_files()
check("Load lists the file", os.path.basename(rel) in files, str(files))
loaded, linfo = ld.load(os.path.basename(rel))
lv, la = loaded["samples"].unbind()
check("loaded tensors bit-exact", bool((lv == tv3).all() and (la == ta3).all()))
lmeta = loaded[mod.META_KEY]
check("loaded meta ints restored", lmeta["pixel_frames"] == 9
      and lmeta["video_slices"] == 3 and lmeta["width"] == 1344)
check("loaded canvas matches", (lmeta["latent_h"], lmeta["latent_w"]) == (48, 84))
check("IS_CHANGED is a fingerprint string",
      mod.H3LoadEndingLatent.IS_CHANGED(os.path.basename(rel)) is not None)
check("VALIDATE_INPUTS accepts", mod.H3LoadEndingLatent.VALIDATE_INPUTS(os.path.basename(rel)) is True)
check("VALIDATE_INPUTS defers unknown file to execution (wired-blind fix)",
      mod.H3LoadEndingLatent.VALIDATE_INPUTS("nope.safetensors") is True)

# ----------------------------------------------------------- continuation
cont = mod.H3ContinueFromLatent()
fresh, T2, A2, frames2 = synth_latent(frames=124)  # same canvas, same length
pinned, trim, cinfo = cont.apply(fresh, loaded, True)
pv, pa = pinned["samples"].unbind()
mv, ma = pinned["noise_mask"].unbind()
check("pinned head == tail video end", bool((pv[:, :, :3] == tv3).all()), str(trim))
check("noise mask zeros the head", bool((mv[:, :, :3] == 0).all()))
check("noise mask ones the rest", bool((mv[:, :, 3:] == 1).all()))
check("trim_frames = 9", trim == 9, str(trim))
check("audio head pinned", bool((pa[..., :lmeta["audio_slices"]] == la).all()))
check("audio mask zeros head", bool((ma[..., :lmeta["audio_slices"]] == 0).all()))

# pin_audio off: audio untouched, mask all ones
pinned2, trim2, _ = cont.apply(fresh, loaded, False)
pa2 = pinned2["samples"].unbind()[1]
ma2 = pinned2["noise_mask"].unbind()[1]
check("pin_audio off keeps fresh audio untouched",
      bool((pa2 == fresh["samples"].unbind()[1]).all()))
check("pin_audio off mask all ones", bool((ma2 == 1).all()))

# shorter continuation clip: clamp kv to fresh T-1
short, Ts, As, fs = synth_latent(frames=39)  # T = 2+5*2 = 12? 39 -> n=39, T=12
pinned3, trim3, _ = cont.apply(short, loaded, True)
pv3 = pinned3["samples"].unbind()[0]
check("short clip clamps head", pv3.shape[2] == Ts and bool((pv3[:, :, :3] == tv3).all()),
      f"T={Ts}")
check("trim still 9 (tokens fully fit)", trim3 == 9, str(trim3))

# single-slice continuation: trim must be 4 (source-aligned), not 1
pinned_s, trim_s, _ = cont.apply(fresh, loaded_s1, True)
mv_s = pinned_s["noise_mask"].unbind()[0]
check("single-slice trim_frames = 4 (source-aligned)", trim_s == 4, str(trim_s))
check("single-slice pins 1 token", bool((mv_s[:, :, :1] == 0).all()))

# canvas mismatch raises
wrong, _, _, _ = synth_latent(width=768, height=768)
try:
    cont.apply(wrong, loaded, True)
    check("canvas mismatch raises", False)
except ValueError as e:
    check("canvas mismatch raises", "canvas mismatch" in str(e), str(e)[:80])

# ------------------------------------------------- per-step enforcement math
# Simulate the stock KSamplerX0Inpaint merge at a few sigmas: the pinned
# region must stay bit-exact no matter what the "model" predicts.
x = torch.randn_like(pv)
mvv, _ = pinned["noise_mask"].unbind()
clean = pv.clone()
for sigma in (1.0, 0.6, 0.2, 0.0):
    x = x * mvv + clean * (1 - mvv)   # per-step merge (mask 0 -> clean)
    x = x + torch.randn_like(x) * 0.5 * mvv  # "sampling" in free region
check("pinned region bit-exact under per-step merge",
      bool((x[:, :, :3] == clean[:, :, :3]).all()))

# ---------------------------------------------------------------- trimming
tr = mod.H3TrimClipHead()
imgs = torch.arange(100, dtype=torch.float32).view(100, 1, 1, 1).expand(100, 4, 4, 3)
aud = {"waveform": torch.zeros(1, 2, 48000), "sample_rate": 48000}
out_i, out_a, oinfo = tr.trim(imgs, 12, 24.0, aud)
check("trim drops 12 frames", out_i.shape[0] == 88)
check("trim keeps order (frame 12 first)", bool((out_i[0] == imgs[12]).all()))
check("audio cut 24000 samples", out_a["waveform"].shape[-1] == 24000, str(out_a["waveform"].shape))
check("trim 0 passthrough", tr.trim(imgs, 0, 24.0, aud)[0].shape[0] == 100)

# ------------------------------------------------- chain mode (IDE folding)
# Save overwrite: fixed filename, previous tail kept as .bak
sv2 = mod.H3SaveEndingLatent()
r1 = sv2.save(tail3, "chain_tail", overwrite=True)
check("overwrite save 1 -> chain_tail.safetensors",
      os.path.basename(r1["result"][0]) == "chain_tail.safetensors")
r2 = sv2.save(tail, "chain_tail", overwrite=True)
check("overwrite save 2 keeps same filename",
      os.path.basename(r2["result"][0]) == "chain_tail.safetensors")
check("previous tail kept as .bak",
      os.path.exists(os.path.join(tmp, "chain_tail.safetensors.bak")),
      str(sorted(os.listdir(tmp))))
check("no auto-increment in overwrite mode",
      not any(f.startswith("chain_tail_") for f in os.listdir(tmp)))
r3 = sv2.save(tail, "chain_tail", overwrite=False)
check("overwrite=False still auto-increments",
      os.path.basename(r3["result"][0]) == "chain_tail_001.safetensors")

# Load allow_missing: empty-tail marker instead of failure
ld2 = mod.H3LoadEndingLatent()
empty_tail, einfo = ld2.load("never_saved.safetensors", allow_missing=True)
check("allow_missing returns empty marker",
      (empty_tail.get(mod.META_KEY) or {}).get("empty") is True, str(einfo)[:60])
check("allow_missing info says fresh run", "fresh run" in einfo)
check("VALIDATE_INPUTS accepts missing with allow_missing",
      mod.H3LoadEndingLatent.VALIDATE_INPUTS("never_saved.safetensors",
                                              allow_missing=True) is True)
check("VALIDATE_INPUTS defers missing by default (wired allow_missing "
      "is invisible to validation; load() raises the real error)",
      mod.H3LoadEndingLatent.VALIDATE_INPUTS("never_saved.safetensors") is True)
try:
    ld2.load("never_saved.safetensors", allow_missing=False)
    check("load without allow_missing raises on missing", False)
except Exception:
    check("load without allow_missing raises on missing", True)

# Continue passthrough on empty tail: first run of a chain
freshB, _, _, _ = synth_latent(frames=124)
outB, trimB, binfo = cont.apply(freshB, empty_tail, True)
check("empty tail -> trim 0", trimB == 0, str(trimB))
check("empty tail -> latent unchanged",
      outB is freshB or bool((outB["samples"].unbind()[0] ==
                              freshB["samples"].unbind()[0]).all()))
check("empty tail -> no noise_mask added", "noise_mask" not in outB, binfo[:60])

# and the same Continue still pins a real tail afterwards (chain resumes)
pinnedC, trimC, _ = cont.apply(freshB, loaded, True)
check("real tail after empty run still pins (trim 9)", trimC == 9, str(trimC))

# use_tail switch: off = fresh render, tail ignored
outS, trimS, sinfo = cont.apply(freshB, loaded, True, use_tail=False)
check("use_tail off -> trim 0", trimS == 0, str(trimS))
check("use_tail off -> latent unchanged",
      outS is freshB or bool((outS["samples"].unbind()[0] ==
                              freshB["samples"].unbind()[0]).all()))
check("use_tail off -> no noise_mask", "noise_mask" not in outS, sinfo[:50])
# back-compat: positional apply(fresh, loaded, True) still pins (use_tail default True)
outP, trimP, _ = cont.apply(freshB, loaded, True)
check("positional call back-compat still pins", trimP == 9, str(trimP))
# use_tail on with real tail: normal pin
outT, trimT, _ = cont.apply(freshB, loaded, True, use_tail=True)
check("use_tail on pins (trim 9)", trimT == 9, str(trimT))

# ------------------------------------- checkpoint chain (partial rerun support)
sv3 = mod.H3SaveEndingLatent()
ld3 = mod.H3LoadEndingLatent()
r1 = sv3.save(tail3, "ckp_tail", update_head=True)
check("ckpt save 1 -> ckp_tail_001",
      r1["result"][0].endswith("ckp_tail_001.safetensors"),
      r1["result"][0])
head1 = open(os.path.join(tmp, "ckp_tail.head")).read().strip()
check("head pointer -> 001", head1 == "ckp_tail_001.safetensors", head1)
r2 = sv3.save(tail, "ckp_tail", update_head=True)
check("ckpt save 2 -> ckp_tail_002",
      r2["result"][0].endswith("ckp_tail_002.safetensors"), r2["result"][0])
head2 = open(os.path.join(tmp, "ckp_tail.head")).read().strip()
check("head pointer rolls -> 002", head2 == "ckp_tail_002.safetensors", head2)
check("ckpt 001 still exists (nothing lost)",
      os.path.exists(os.path.join(tmp, "ckp_tail_001.safetensors")))
jr = open(os.path.join(tmp, "ckp_tail.journal")).read().splitlines()
check("journal has 2 SAVE lines", len(jr) == 2, str(jr))

# follow-head load: picks up 002 (the 1-slice tail)
l_head, linfo = ld3.load("whatever.safetensors", allow_missing=True,
                         chain_name="ckp_tail", start_at=0)
check("follow-head loads 002 (video_slices 1)",
      (l_head.get(mod.META_KEY) or {}).get("video_slices") == 1, linfo[:80])
tv1, ta1 = tail["samples"].unbind()
lv2, la2 = l_head["samples"].unbind()
check("follow-head is bit-exact vs saved tail",
      bool((lv2 == tv1).all() and (la2 == ta1).all()))

# explicit rerun: start_at 1 loads 001 (the 3-slice tail)
l_1, i1 = ld3.load("whatever.safetensors", allow_missing=True,
                   chain_name="ckp_tail", start_at=1)
check("start_at=1 loads 001 (video_slices 3)",
      (l_1.get(mod.META_KEY) or {}).get("video_slices") == 3, i1[:80])

# missing checkpoint: loud failure
try:
    ld3.load("whatever.safetensors", allow_missing=True,
             chain_name="ckp_tail", start_at=99)
    check("start_at missing raises", False)
except Exception:
    check("start_at missing raises", True)
check("VALIDATE_INPUTS start_at=99 errors",
      mod.H3LoadEndingLatent.VALIDATE_INPUTS(
          "x.safetensors", True, "ckp_tail", 99) is not True)
check("VALIDATE_INPUTS start_at=1 ok",
      mod.H3LoadEndingLatent.VALIDATE_INPUTS(
          "x.safetensors", True, "ckp_tail", 1) is True)

# first-run of a fresh chain: missing head pointer -> empty tail
l_fresh, finfo = ld3.load("x.safetensors", allow_missing=True,
                          chain_name="brand_new_chain", start_at=0)
check("fresh chain head-missing -> empty marker",
      (l_fresh.get(mod.META_KEY) or {}).get("empty") is True, finfo[:60])
fj = open(os.path.join(tmp, "brand_new_chain.journal")).read()
check("fresh run logged in journal (branch root)",
      "LOAD fresh" in fj, fj.strip()[-80:])
check("VALIDATE_INPUTS fresh chain allow_missing ok",
      mod.H3LoadEndingLatent.VALIDATE_INPUTS(
          "x.safetensors", True, "brand_new_chain", 0) is True)
check("VALIDATE_INPUTS defers fresh-chain strict (wired allow_missing "
      "is invisible to validation; load() raises the real error)",
      mod.H3LoadEndingLatent.VALIDATE_INPUTS(
          "x.safetensors", False, "brand_new_chain", 0) is True)

# IS_CHANGED is an UNCONDITIONAL nonce. The old follow-head .head
# fingerprint was a race: validation happens at QUEUE time, the head
# rolls at EXECUTION time, so a beat queued while the previous one
# renders cache-hits and silently pins the OLD tail (live incident
# 2026-12-15: no journal LOAD line + Save "no pin record").
c1 = mod.H3LoadEndingLatent.IS_CHANGED("x.safetensors", True, "ckp_tail", 0)
sv3.save(tail3, "ckp_tail", update_head=True)
c2 = mod.H3LoadEndingLatent.IS_CHANGED("x.safetensors", True, "ckp_tail", 0)
c3 = mod.H3LoadEndingLatent.IS_CHANGED("x.safetensors", True, "ckp_tail", 0, 3)
check("IS_CHANGED unconditional nonce (follow-head + pins)",
      c1 != c2 and c1 != c3 and str(c1).startswith("chain-")
      and str(c2).startswith("chain-") and str(c3).startswith("chain-"),
      "%s vs %s vs %s" % (c1, c2, c3))

# back-compat: positional/legacy paths untouched
check("legacy fixed-file load still works",
      ld3.load("unittest_tail.safetensors")[1].startswith("loaded unittest_tail"))

# ------------------------------------------------- control panel (one node
# to rule them all: outputs wire into the chain nodes' converted inputs)
cp = mod.H3ChainControls()
out = cp.panel("my_chain", 4, True, False, True, 3, "checkpoint chain")
check("panel checkpoint mode", out == ("my_chain", 4, True, False, True, 3,
                                      True, False, 0), str(out))
out = cp.panel("c", 0, True, True, True, 3, "fixed name (overwrite)")
check("panel fixed-name mode", out[6] is False and out[7] is True, str(out))
out = cp.panel("c", 0, True, True, True, 3, "archive only")
check("panel archive-only mode", out[6] is False and out[7] is False, str(out))
out = cp.panel("c", 0, True, True, True, 3, "checkpoint chain", 5)
check("panel passes start_after_clip through", out[8] == 5, str(out))
ti = mod.H3ChainControls.INPUT_TYPES()
check("panel registered", "H3ChainControls" in mod.NODE_CLASS_MAPPINGS)
check("panel output order matches docs",
      mod.H3ChainControls.RETURN_NAMES == ("chain_name", "start_at",
          "use_tail", "pin_audio", "allow_missing", "slices",
          "update_head", "overwrite", "start_after_clip"))
check("panel widget order append-only (saved workflows bind positionally)",
      list(mod.H3ChainControls.INPUT_TYPES()["required"]) == [
          "chain_name", "start_at", "use_tail", "pin_audio",
          "allow_missing", "slices", "save_mode", "start_after_clip"],
      str(list(mod.H3ChainControls.INPUT_TYPES()["required"])))

# ------------------------------------------------------------- registration
check("7 nodes registered", set(mod.NODE_CLASS_MAPPINGS) == {
    "H3ExtractEndingLatent", "H3SaveEndingLatent", "H3LoadEndingLatent",
    "H3ContinueFromLatent", "H3TrimClipHead", "H3ChainControls",
    "H3ChainStatus"},
      str(mod.NODE_CLASS_MAPPINGS))
check("Save is an OUTPUT_NODE (execution not pruned)",
      mod.H3SaveEndingLatent.OUTPUT_NODE is True)
it = mod.H3LoadEndingLatent.INPUT_TYPES()
check("Load combo lists files", isinstance(it["required"]["latent_file"][0], list))

# --------------------------------------------- v1.1 lineage + provenance
# bootstrap: replay a journal with a rerun and cache-skipped LOAD lines
open(os.path.join(tmp, "bt13.journal"), "w").write(
    "2026-12-12T10:00:22 LOAD fresh (no head yet) -> -\n"
    "2026-12-12T10:27:10 SAVE checkpoint 001 -> bt13_001.safetensors\n"
    "2026-12-12T10:27:36 LOAD follow head -> bt13_001.safetensors\n"
    "2026-12-12T10:42:56 SAVE checkpoint 002 -> bt13_002.safetensors\n"
    "2026-12-12T11:51:07 LOAD start_at 1 -> bt13_001.safetensors\n"
    "2026-12-12T12:04:32 SAVE checkpoint 003 -> bt13_003.safetensors\n"
    "2026-12-13T00:25:52 SAVE checkpoint 004 -> bt13_004.safetensors\n"
    "2026-12-13T00:53:58 SAVE checkpoint 005 -> bt13_005.safetensors\n")
rows = mod._ensure_lineage(tmp, "bt13")
check("bootstrap keeps the CURRENT branch (reruns truncate)",
      len(rows) == 2, str(rows))
check("bootstrap branch = clip 1 (001) then latest clip-2 take (005)",
      [r[1] for r in rows] == [1, 5], str(rows))
check("bootstrap ordinals restart after the rerun",
      [r[0] for r in rows] == [1, 2], str(rows))
check("bootstrap pins (cache-gap rows keep the last LOAD pin)",
      [r[2] for r in rows] == [0, 1], str(rows))

# chaining forward after a rerun keeps ordinal math correct
open(os.path.join(tmp, "bt13.journal"), "a").write(
    "2026-12-13T01:30:00 LOAD follow head -> bt13_005.safetensors\n"
    "2026-12-13T01:55:00 SAVE checkpoint 006 -> bt13_006.safetensors\n")
os.remove(os.path.join(tmp, "bt13.lineage"))
rows = mod._ensure_lineage(tmp, "bt13")
check("chain-after-rerun appends clip 3",
      [(r[0], r[1], r[2]) for r in rows] == [(1, 1, 0), (2, 5, 1), (3, 6, 5)],
      str(rows))

# fresh chain through the Load -> Save pin handshake
ldf = mod.H3LoadEndingLatent()
svf = mod.H3SaveEndingLatent()
lt, li = ldf.load("x.safetensors", allow_missing=True, chain_name="fch")
check("fresh load writes pin record",
      os.path.exists(os.path.join(tmp, "fch.pin")))
r1 = svf.save(tail3, "fch", update_head=True)
rows = mod._lineage_rows(tmp, "fch")
check("fresh save -> lineage clip 1, fresh",
      bool(rows) and rows[0][:3] == (1, 1, 0), str(rows))
jr = open(os.path.join(tmp, "fch.journal")).read()
check("journal SAVE line has fresh provenance", "(fresh run)" in jr, jr[-120:])
check("pin record consumed after save",
      not os.path.exists(os.path.join(tmp, "fch.pin")))

# follow head: appends clip 2 with the pin recorded
l2, _ = ldf.load("x.safetensors", allow_missing=True, chain_name="fch",
                 start_at=0)
svf.save(tail, "fch", update_head=True)
rows = mod._lineage_rows(tmp, "fch")
check("follow-head appends clip 2",
      [r[0] for r in rows] == [1, 2] and rows[1][2] == 1, str(rows))
jr = open(os.path.join(tmp, "fch.journal")).read()
check("journal SAVE line names the pin", "(pinned from 001)" in jr, jr[-160:])

# rerun by clip number: start_after_clip 1 -> new save re-takes clip 2
l3, i3 = ldf.load("x.safetensors", allow_missing=True, chain_name="fch",
                  start_after_clip=1)
check("start_after_clip 1 loads clip 1's checkpoint",
      (l3.get(mod.META_KEY) or {}).get("video_slices") == 3, i3[:80])
svf.save(tail3, "fch", update_head=True)
rows = mod._lineage_rows(tmp, "fch")
check("rerun truncates lineage at clip 1",
      [r[0] for r in rows] == [1, 2] and rows[1][1] == 3, str(rows))
check("rerun row pinned_from=001", rows[1][2] == 1, str(rows))

# start_after_clip beyond the lineage: loud failure
try:
    ldf.load("x.safetensors", allow_missing=True, chain_name="fch",
             start_after_clip=9)
    check("start_after_clip beyond lineage raises", False)
except Exception as e:
    check("start_after_clip beyond lineage raises",
          "not in the lineage" in str(e), str(e)[:60])
check("VALIDATE_INPUTS start_after_clip=9 errors",
      mod.H3LoadEndingLatent.VALIDATE_INPUTS(
          "x.safetensors", True, "fch", 0, 9) is not True)
check("VALIDATE_INPUTS start_after_clip=1 ok",
      mod.H3LoadEndingLatent.VALIDATE_INPUTS(
          "x.safetensors", True, "fch", 0, 1) is True)

# both knobs set: start_after_clip wins, with a warn
l4, i4 = ldf.load("x.safetensors", allow_missing=True, chain_name="fch",
                 start_at=2, start_after_clip=1)
check("start_after_clip beats start_at (loads ckpt 001)",
      (l4.get(mod.META_KEY) or {}).get("video_slices") == 3, i4[:100])
check("conflict warn surfaced", "start_after_clip wins" in i4, i4[:140])

# rerun tripwire: pinning behind the head warns in info + journal
l5, i5 = ldf.load("x.safetensors", allow_missing=True, chain_name="fch",
                 start_at=1)
check("rerun-behind-head warn in info", "RERUN" in i5, i5[-140:])
jr = open(os.path.join(tmp, "fch.journal")).read()
check("WARN line journaled", "WARN " in jr, jr[-200:])

# IS_CHANGED: ALL chain loads re-execute (unconditional nonce). The old
# follow-head "cacheable" property was the queue-vs-execution race that
# pinned stale tails (live incident 2026-12-15: beat queued while the
# previous one rendered -> ComfyUI served the cached Load -> no journal
# LOAD line, Save logged "no pin record").
c1 = mod.H3LoadEndingLatent.IS_CHANGED("x.safetensors", True, "fch", 1)
c2 = mod.H3LoadEndingLatent.IS_CHANGED("x.safetensors", True, "fch", 1)
check("pin IS_CHANGED busts cache (nonce)", c1 != c2, "%s vs %s" % (c1, c2))
c3 = mod.H3LoadEndingLatent.IS_CHANGED("x.safetensors", True, "fch", 0)
c4 = mod.H3LoadEndingLatent.IS_CHANGED("x.safetensors", True, "fch", 0)
check("follow-head IS_CHANGED also busts cache (race fix)",
      c3 != c4 and str(c3).startswith("chain-"), "%s vs %s" % (c3, c4))
c5 = mod.H3LoadEndingLatent.IS_CHANGED("x.safetensors", True, "fch", 0, 1)
check("start_after_clip also busts cache", c5 != c3, "%s vs %s" % (c5, c3))

# Save with no pin record (cached follow-head Load): append at tip, no
# truncate; provenance says so in the journal
os.remove(os.path.join(tmp, "fch.pin"))
svf.save(tail, "fch", update_head=True)
rows = mod._lineage_rows(tmp, "fch")
check("no-pin save appends at tip",
      rows[-1][0] == 3 and rows[-1][2] == -1, str(rows))
jr = open(os.path.join(tmp, "fch.journal")).read()
check("no-pin provenance journaled", "no pin record" in jr, jr[-160:])

# Continue warns when use_tail is off but a real tail is wired
_, _, cinfo_off = cont.apply(freshB, loaded, True, use_tail=False)
check("Continue warns on use_tail off + real tail",
      "WARNING" in cinfo_off, cinfo_off[:90])
_, _, cinfo_on = cont.apply(freshB, loaded, True, use_tail=True)
check("no warning when use_tail on", "WARNING" not in cinfo_on, cinfo_on[:60])

# v1.4.1 provenance guard: a follow-head Load writes a pin record naming
# its checkpoint, but a use_tail-off render pins NOTHING - Continue must
# void the record to fresh so the checkpoint Save journals "(fresh run)"
# instead of a false "(pinned from NNN)". (Live case: a use-tail-off
# plate test on a production chain journaled "pinned from" the tail it
# had merely loaded and ignored.)
l6, _ = ldf.load("x.safetensors", allow_missing=True, chain_name="fch",
                 start_at=0)
check("follow-head load wrote a pin record",
      os.path.exists(os.path.join(tmp, "fch.pin")))
_, _, voidinfo = cont.apply(freshB, l6, True, use_tail=False)
pin = json.load(open(os.path.join(tmp, "fch.pin")))
check("Continue voids the pin record to fresh",
      pin.get("mode") == "fresh" and int(pin.get("checkpoint", -1)) == 0,
      str(pin))
check("void surfaced in Continue info",
      "Pin record voided" in voidinfo, voidinfo[:120])
svf.save(tail, "fch", update_head=True)
jr = open(os.path.join(tmp, "fch.journal")).read()
check("use-tail-off save journals (fresh run)",
      "(fresh run)" in jr.splitlines()[-1]
      and "(pinned from" not in jr.splitlines()[-1], jr.splitlines()[-1][-80:])
rows = mod._lineage_rows(tmp, "fch")
check("use-tail-off lineage row pinned_from=0",
      rows[-1][2] == 0, str(rows))
check("voided pin record consumed after save",
      not os.path.exists(os.path.join(tmp, "fch.pin")))
# and the normal path is untouched: load + use_tail on still journals the pin
l7, _ = ldf.load("x.safetensors", allow_missing=True, chain_name="fch",
                 start_at=0)
cont.apply(freshB, l7, True, use_tail=True)
svf.save(tail, "fch", update_head=True)
jr = open(os.path.join(tmp, "fch.journal")).read()
check("use_tail on still journals the true pin",
      "(pinned from 0" in jr.splitlines()[-1], jr.splitlines()[-1][-80:])

# ------------------------------------------------------------- chain status
st = mod.H3ChainStatus()
svs = mod.H3SaveEndingLatent()
svs.save(tail, "stchain", update_head=True)
svs.save(tail3, "stchain", update_head=True)
res_st = st.status(saved_file="H3_LATENTS/stchain_002.safetensors")
rep = res_st["result"][0]
check("status parses chain from saved_file", "chain: stchain" in rep, rep[:60])
check("status shows rolled head",
      "head: stchain_002.safetensors" in rep, rep[:120])
check("status counts checkpoints",
      "2 checkpoints (next save -> stchain_003)" in rep, rep[:200])
check("status shows lineage rows",
      "clip 1 -> checkpoint 001 (fresh)" in rep
      and "clip 2 -> checkpoint 002" in rep, rep[:300])
check("status shows journal tail",
      "journal (last 2 of 2)" in rep and "SAVE checkpoint 002" in rep,
      rep[:400])
check("status ui.text matches report",
      "\n".join(res_st["ui"]["text"]) == rep, "ui/result mismatch")
check("status with no selection guides the user",
      "no chain selected" in st.status()["result"][0], "")
check("status via chain_name only",
      "chain: stchain" in st.status(chain_name="stchain")["result"][0], "")
rep1 = st.status(chain_name="stchain", tail_lines=1)["result"][0]
check("status tail_lines narrows journal",
      "journal (last 1 of 2)" in rep1, rep1[:400])
s1 = mod.H3ChainStatus.IS_CHANGED("stchain")
s2 = mod.H3ChainStatus.IS_CHANGED("stchain")
check("status IS_CHANGED unconditional nonce",
      s1 != s2 and str(s1).startswith("h3-chain-status-"), "%s vs %s" % (s1, s2))
svs.save(tail, "starch")  # archive-mode base file, no head/lineage
repa = st.status(chain_name="starch")["result"][0]
check("status flags archive-mode base file",
      "archive-mode base file present" in repa
      and "(none yet" in repa, repa[:200])
repn = st.status(chain_name="no_such_chain_xyz")["result"][0]
check("status on unknown chain does not crash",
      "tails on disk: none yet" in repn and "journal: (none" in repn, repn[:200])

shutil.rmtree(tmp, ignore_errors=True)
print()
if failures:
    print("FAILED: %d -> %s" % (len(failures), failures))
    sys.exit(1)
print("ALL PASS")
