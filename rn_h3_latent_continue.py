"""H3 latent continuation nodes: seamless sequential clips for MiniMax H3.

The problem this solves: H3's reference-image conditioning (ref2va
<Picture i> slots, minimax_refs) is a soft attention anchor, not a literal
frame constraint. Wiring the previous clip's last frame as a reference
makes H3 RECONSTRUCT the picture, so the continuation clip re-poses the
character / camera and the join jumps.

The fix (the JoyLTX 'continue' mechanism ported to the H3 AV latent):

  1. Render clip A. H3Sample returns the final AV latent:
        {"samples": NestedTensor((video [B,24,T,H/16,W/16],
                                  audio [B,32,2,A]))}
     never decoded. T follows the H3 frame grid: T = 2 + 5k latent tokens
     for 5 + 17k pixel frames at 24 fps, covered in the repeating pattern
     FRAME_PER_TOKEN = (1,4,4,4,4) - the LAST token of a full-length clip
     is always 4 frames, the last 3 tokens are 4+1+4 = 9 frames.
  2. H3ExtractEndingLatent slices the last N video tokens (and the
     matching audio tail) out of that latent, raw, with grid metadata.
  3. H3SaveEndingLatent persists the slice set to a safetensors file
     (output/H3_LATENTS/...), so it survives between independently
     queued renders.
  4. H3LoadEndingLatent brings it back in the continuation graph.
  5. H3ContinueFromLatent pins the tail at the HEAD of clip B's fresh
     empty AV latent with a zero noise mask. The stock KSampler's
     KSamplerX0Inpaint path re-merges the pinned region from the clean
     latent at EVERY denoise step, so those tokens are never denoised:
     clip B's opening latent is bit-identical to clip A's ending latent,
     and the H3 DiT renders the rest of clip B in that context.
  6. The pinned head replays the last (4*N) pixel frames of clip A, so
     H3TrimClipHead drops them from clip B's decoded output. What
     remains is a seamless continuation: same position, pose, lighting
     and composition ACROSS the join, by construction.

Chain bookkeeping (v1.1):
  Every checkpoint Save appends a row to <chain>.lineage (clip ordinal,
  checkpoint id, the checkpoint this clip continued from, timestamp) -
  the machine-readable answer to "which checkpoint do I rerun from".
  Load writes a per-run pin record; the checkpoint Save consumes it, so
  journal lines and lineage rows carry the TRUE pin even when ComfyUI
  cached the Load node. start_after_clip pins BY CLIP NUMBER: continue
  from the ending of clip N - no checkpoint-id bookkeeping for reruns.
  The lineage file can always be rebuilt from the journal by deleting
  it.

Nodes:
  H3ExtractEndingLatent  LATENT (sampler out) -> tail LATENT + info
  H3SaveEndingLatent     tail LATENT -> file (OUTPUT_NODE; file in ui)
  H3LoadEndingLatent    file -> tail LATENT + info (mtime-triggered)
  H3ContinueFromLatent  fresh empty LATENT + tail LATENT -> pinned LATENT
                         (with noise_mask) + trim_frames INT + info
  H3TrimClipHead         IMAGE (+AUDIO) -> IMAGE (+AUDIO) with the first
                         trim_frames frames removed

Core logic is ComfyUI-import-free (torch only) so it can be unit tested by
direct import. ASCII-clean on purpose (no em-dashes) so clipboard/chat
delivery cannot mangle the source.
© 2026 Raspberry Productions.
"""

import hashlib
import json
import os
import re
import time

import torch

try:
    import safetensors.torch
except ImportError:  # pragma: no cover - ComfyUI always ships safetensors
    safetensors = None

# The H3 temporal grid. Kept local so the module imports without the full
# ComfyUI runtime; cross-checked against comfy.ldm.minimax.model at the
# bottom of this file when that import is available.
FPS = 24
AUDIO_LATENT_FPS = 40
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
LATENT_CHANNELS = 24
SPATIAL = 16  # H/16, W/16
AUDIO_CHANNELS = 32

SAVE_DIRNAME = "H3_LATENTS"
META_KEY = "h3_tail_meta"   # rides inside the LATENT dict between nodes
FORMAT_ID = "rn_h3_ending_latent_v1"

def _setup_nested():
    global _nested_tensor_cls
    try:
        import comfy.nested_tensor
        _nested_tensor_cls = comfy.nested_tensor.NestedTensor
    except Exception:
        class _FallbackNested:
            def __init__(self, tensors):
                self.tensors = list(tensors)
                self.is_nested = True

            def unbind(self):
                return self.tensors

            def to(self, *args, **kwargs):
                return _FallbackNested([t.to(*args, **kwargs) for t in self.tensors])

            def cpu(self):
                return self.to(device="cpu")

            def __repr__(self):
                return "NestedTensor(%r)" % (self.tensors,)
        _nested_tensor_cls = _FallbackNested


def pack_av(video, audio):
    """Build the LATENT samples value: NestedTensor((video, audio))."""
    _setup_nested()
    return _nested_tensor_cls((video, audio))


def unbind_av(latent, where="H3Continue"):
    """Split a LATENT dict's samples into (video, audio) tensors.

    Raises ValueError with a readable message when the latent is not an
    H3 AV latent (wrong nesting, wrong channel counts, wrong dims)."""
    samples = latent.get("samples")
    if samples is None:
        raise ValueError("%s: the LATENT has no samples" % where)
    if not getattr(samples, "is_nested", False):
        raise ValueError(
            "%s: expected a MiniMax H3 AV latent (nested video+audio pair), "
            "got a plain latent. This node must sit AFTER an H3 conditioning "
            "node (MiniMaxH3ReferenceToVideo / ImageToVideo / "
            "EmptyMiniMaxH3LatentAV)." % where)
    tensors = samples.unbind()
    if len(tensors) != 2:
        raise ValueError("%s: expected 2 nested tensors (video, audio), got %d"
                         % (where, len(tensors)))
    video, audio = tensors[0], tensors[1]
    if video.ndim != 5 or video.shape[1] != LATENT_CHANNELS:
        raise ValueError(
            "%s: the video tensor is %s, expected [B, 24, T, H/16, W/16] "
            "(MiniMax H3 video latent)" % (where, tuple(video.shape)))
    if audio.ndim != 4 or audio.shape[1] != AUDIO_CHANNELS:
        raise ValueError(
            "%s: the audio tensor is %s, expected [B, 32, 2, T40] "
            "(MiniMax H3 audio latent)" % (where, tuple(audio.shape)))
    return video, audio


def token_frames(t_tokens):
    """Pixel frames covered by each of the first t_tokens latent tokens."""
    return [FRAME_PER_TOKEN[k % 5] for k in range(t_tokens)]


def total_frames(t_tokens):
    return sum(token_frames(t_tokens))


def tail_pixel_frames(t_tokens, k):
    """Pixel frames covered by the LAST k of t_tokens latent tokens."""
    per = token_frames(t_tokens)
    return sum(per[-k:]) if k else 0


def audio_tail_slices(a_total, t_total, covered_frames):
    """Audio latent slices that span the same time as the covered video
    tokens, proportional to the clip's own audio track length."""
    if t_total <= 0 or a_total <= 0:
        return 1
    return max(1, int(round(a_total * covered_frames / float(t_total))))


def _meta_from(video, audio, tail_token_frames, source_frames, source_audio_t):
    """Grid metadata describing an extracted tail.

    tail_token_frames: pixel frames covered by each tail token, in order,
    taken from the SOURCE clip's grid alignment (the tail's own token
    indexes would restart the (1,4,4,4,4) pattern and lie).
    """
    return {
        "format": FORMAT_ID,
        "video_slices": int(len(tail_token_frames)),
        "video_T": int(video.shape[2]),
        "token_frames": [int(f) for f in tail_token_frames],
        "pixel_frames": int(sum(tail_token_frames)),
        "source_total_frames": int(source_frames),
        "source_audio_T": int(source_audio_t),
        "audio_slices": int(audio.shape[-1]),
        "audio_T": int(audio.shape[-1]),
        "latent_h": int(video.shape[3]),
        "latent_w": int(video.shape[4]),
        "width": int(video.shape[4] * SPATIAL),
        "height": int(video.shape[3] * SPATIAL),
        "dtype": str(video.dtype).replace("torch.", ""),
        "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def _output_dir():
    try:
        import folder_paths
        return os.path.join(folder_paths.get_output_directory(), SAVE_DIRNAME)
    except Exception:
        return os.path.join(os.getcwd(), SAVE_DIRNAME)


def _list_files():
    d = _output_dir()
    if not os.path.isdir(d):
        return []
    return sorted(f for f in os.listdir(d) if f.endswith(".safetensors"))


def _file_fingerprint(path):
    try:
        st = os.stat(path)
        return "%d-%d" % (st.st_mtime_ns, st.st_size)
    except OSError:
        return str(time.time())


def _next_checkpoint(d, base):
    """Max existing name_NNN.safetensors id for this chain, +1 (starts at 1)."""
    pat = re.compile(r"^" + re.escape(base) + r"_(\d{3,})\.safetensors$")
    n = 0
    try:
        for f in os.listdir(d):
            m = pat.match(f)
            if m:
                n = max(n, int(m.group(1)))
    except OSError:
        pass
    return n + 1


# ------------------------------------------------------- chain bookkeeping
# v1.1: the .lineage file maps CLIP ORDINALS to checkpoint ids (the
# machine-readable answer to "which checkpoint do I rerun from"), and a
# per-run .pin record hands the true pin from Load to Save so journal
# lines and lineage rows stay correct even when ComfyUI caches the Load
# node (the exact hole that silently mis-pinned three chained clips).

LINEAGE_SUFFIX = ".lineage"
PIN_SUFFIX = ".pin"


def _ckpt_id_of(fname):
    """name_003.safetensors -> 3 (0 when the name does not match)."""
    m = re.search(r"_(\d{3,})\.safetensors$", os.path.basename(fname or ""))
    return int(m.group(1)) if m else 0


def _ordinal_of_checkpoint(rows, checkpoint):
    """Lineage row ordinal holding this checkpoint id (0 = not present)."""
    for r in rows:
        if r[1] == checkpoint:
            return r[0]
    return 0


def _lineage_rows(d, chain):
    """Parsed .lineage rows [(ordinal, checkpoint, pinned_from, ts)], or
    None when the file does not exist. pinned_from: 0 = fresh start,
    -1 = unknown (no Load pin record when the clip was saved)."""
    path = os.path.join(d, chain + LINEAGE_SUFFIX)
    if not os.path.exists(path):
        return None
    rows = []
    try:
        with open(path) as f:
            for line in f:
                parts = line.split()
                if not parts or parts[0].startswith("#"):
                    continue
                if len(parts) < 3:
                    continue
                try:
                    rows.append((int(parts[0]), int(parts[1]), int(parts[2]),
                                 parts[3] if len(parts) > 3 else ""))
                except ValueError:
                    continue
    except OSError:
        return None
    return rows


def _write_lineage(d, chain, rows, note=""):
    path = os.path.join(d, chain + LINEAGE_SUFFIX)
    tmp = path + ".tmp"
    os.makedirs(d, exist_ok=True)
    with open(tmp, "w") as f:
        f.write("# ordinal checkpoint pinned_from timestamp "
                "(pinned_from: 0 = fresh, -1 = unknown)\n")
        if note:
            f.write("# %s\n" % note)
        for r in rows:
            f.write("%d %d %d %s\n" % r)
    os.replace(tmp, path)


def _append_lineage_row(rows, checkpoint, pinned_from, ts):
    """Lineage update for one accepted clip. pinned_from = the checkpoint
    the clip continued from (0 = fresh start, -1 = unknown). The lineage
    is truncated at the pinned clip's row - that is the branch point -
    and the new clip appended as its next ordinal."""
    rows = list(rows)
    if pinned_from == 0:  # fresh run: the chain (re)starts here
        rows = []
        ordinal = 1
    elif pinned_from > 0:
        idx = [i for i, r in enumerate(rows) if r[1] == pinned_from]
        if idx:
            rows = rows[:idx[0] + 1]
            ordinal = rows[-1][0] + 1
        else:  # pinned checkpoint not in the lineage: append, no truncate
            ordinal = (rows[-1][0] + 1) if rows else 1
    else:
        ordinal = (rows[-1][0] + 1) if rows else 1
    rows.append((ordinal, int(checkpoint), int(pinned_from), ts))
    return rows


def _ensure_lineage(d, chain):
    """Lineage rows for a chain, bootstrapping the file from the journal
    when it does not exist yet. Pre-lineage journals bootstrap
    best-effort: every row still records what its clip actually
    continued from (per the journal's LOAD lines), but ordinals of
    legacy rerun branches are approximate where cached Loads skipped
    their LOAD line."""
    rows = _lineage_rows(d, chain)
    if rows is not None:
        return rows
    rows = []
    pending = -1
    jpath = os.path.join(d, chain + ".journal")
    if os.path.exists(jpath):
        with open(jpath) as f:
            for line in f:
                ts = line[:19] if "T" in line[:20] else ""
                if " LOAD " in line:
                    if "fresh" in line:
                        pending = 0
                    else:
                        m = re.search(r"->\s*(\S+)", line)
                        if m and _ckpt_id_of(m.group(1)):
                            pending = _ckpt_id_of(m.group(1))
                elif " SAVE checkpoint " in line:
                    m = re.search(r"SAVE checkpoint (\d+)", line)
                    if m:
                        rows = _append_lineage_row(
                            rows, int(m.group(1)),
                            pending if pending >= 0 else -1, ts)
    _write_lineage(d, chain, rows,
                   "bootstrapped from the journal" if rows else "")
    return rows


def _write_pin_record(d, chain, mode, checkpoint, ordinal, ts):
    """Load -> Save handshake for provenance. Load records what THIS run
    pinned; the checkpoint Save consumes the record to place the new
    clip in the lineage and tag the journal line. Pinned loads always
    re-execute (nonce IS_CHANGED), so the record is always fresh for
    rerun runs even though ComfyUI may cache follow-head loads."""
    try:
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, chain + PIN_SUFFIX)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"mode": mode, "checkpoint": int(checkpoint),
                       "ordinal": int(ordinal), "ts": ts}, f)
        os.replace(tmp, path)
    except Exception as e:  # an aid, never a blocker
        print("[H3LoadEndingLatent] pin record write failed: %s" % e)


def _read_pin_record(d, chain):
    try:
        with open(os.path.join(d, chain + PIN_SUFFIX)) as f:
            return json.load(f)
    except Exception:
        return None


def _consume_pin_record(d, chain):
    try:
        os.remove(os.path.join(d, chain + PIN_SUFFIX))
    except OSError:
        pass


# --------------------------------------------------------------------- nodes

class H3ExtractEndingLatent:
    """Slice the ending latent (video tokens + audio tail) off an H3
    sampler output, before any VAE decode."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "latent": ("LATENT",),
            "slices": ("INT", {"default": 1, "min": 1, "max": 32, "tooltip":
                "Ending VIDEO latent tokens to extract. The H3 temporal grid "
                "is (1,4,4,4,4) frames per 5 tokens, so the LAST token is "
                "always 4 pixel frames at 24 fps, 3 ending tokens are 9 "
                "frames, 5 tokens are 17 frames. 1 = tightest continuation "
                "(0.17s), 3-5 = smoother joins."}),
        }}

    RETURN_TYPES = ("LATENT", "INT", "STRING")
    RETURN_NAMES = ("tail", "pixel_frames", "info")
    FUNCTION = "extract"
    CATEGORY = "latent/H3"

    def extract(self, latent, slices):
        video, audio = unbind_av(latent, "H3ExtractEndingLatent")
        t_tokens = video.shape[2]
        k = max(1, min(int(slices), t_tokens))
        per = token_frames(t_tokens)
        tail_per = per[-k:]
        covered = sum(tail_per)
        src_frames = sum(per)
        ka = audio_tail_slices(audio.shape[-1], src_frames, covered)
        tail_v = video[:, :, -k:].clone()
        tail_a = audio[..., -ka:].clone()
        meta = _meta_from(tail_v, tail_a, tail_per, src_frames, audio.shape[-1])
        out = {
            "samples": pack_av(tail_v, tail_a),
            META_KEY: meta,
        }
        info = ("extracted %d/%d video tokens = %d pixel frames "
                "(%.2fs @24fps); audio tail %d/%d slices; canvas %dx%d; "
                "T grid covered: %s" %
                (k, t_tokens, covered, covered / float(FPS), ka,
                 audio.shape[-1], meta["width"], meta["height"],
                 per[-k:]))
        print("[H3ExtractEndingLatent] " + info)
        return (out, covered, info)


class H3SaveEndingLatent:
    """Persist an extracted ending latent to output/H3_LATENTS as
    safetensors (raw tensors + grid metadata). Keeps the original tensor
    shapes, dtype and grid info; no decode, no re-encode."""

    def __init__(self):
        self.out_dir = _output_dir()

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "latent": ("LATENT", {"tooltip": "The tail LATENT from "
                                        "H3ExtractEndingLatent."}),
            "filename": ("STRING", {"default": "h3_tail"}),
        }, "optional": {
            "overwrite": ("BOOLEAN", {"default": False, "tooltip":
                "True = reuse the same filename every run, replacing the "
                "previous file (chaining: the next run picks it up as its "
                "start). False = keep every save, auto-incrementing "
                "name_001, name_002... (archive every clip ending)."}),
            "update_head": ("BOOLEAN", {"default": False, "tooltip":
                "CHECKPOINT CHAIN MODE (takes precedence over overwrite). "
                "True = save as name_NNN.safetensors with N incrementing "
                "from 1 (nothing is ever lost), then point name.head at "
                "the new file and append to name.journal. Pair with "
                "H3LoadEndingLatent chain_name = this filename: normal "
                "runs follow the head pointer; a rerun sets start_at on "
                "the Load node to the checkpoint the failed clip started "
                "from, and the chain rolls forward from there."}),
        }}

    RETURN_TYPES = ("STRING", "LATENT")
    RETURN_NAMES = ("file", "tail")
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "latent/H3"

    def save(self, latent, filename="h3_tail", overwrite=False,
             update_head=False):
        video, audio = unbind_av(latent, "H3SaveEndingLatent")
        meta = dict(latent.get(META_KEY) or {})
        if not meta.get("format"):
            # no extractor metadata: reconstruct what we can from the tail's
            # own grid. The source alignment is unknowable here, so the
            # trim math in H3ContinueFromLatent falls back to this pattern.
            t_tokens = video.shape[2]
            per = token_frames(t_tokens)
            meta = _meta_from(video, audio, per, sum(per), audio.shape[-1])
            print("[H3SaveEndingLatent] WARNING: no extractor metadata on the "
                  "LATENT - grid phase unknown; token pattern assumed to "
                  "restart at the tail (extract via H3ExtractEndingLatent to "
                  "keep the true source alignment).")
        d = _output_dir()
        os.makedirs(d, exist_ok=True)
        base = os.path.splitext(os.path.basename(filename or "h3_tail"))[0] or "h3_tail"
        pin = _read_pin_record(d, base)  # written by this run's Load, if any
        path = os.path.join(d, base + ".safetensors")
        ckpt_n = 0
        rows = []
        provenance = ""
        if update_head:
            # checkpoint chain: explicit id name_NNN.safetensors, N = max+1
            ckpt_n = _next_checkpoint(d, base)
            path = os.path.join(d, "%s_%03d.safetensors" % (base, ckpt_n))
        elif overwrite:
            if os.path.exists(path):
                os.replace(path, path + ".bak")  # last tail stays recoverable
                print("[H3SaveEndingLatent] overwriting %s (previous kept as "
                      ".bak)" % (base + ".safetensors"))
        else:
            n = 1
            while os.path.exists(path):
                path = os.path.join(d, "%s_%03d.safetensors" % (base, n))
                n += 1
        if ckpt_n:
            # place this clip in the lineage BEFORE writing, so the saved
            # file's header carries the full chain provenance
            rows = _ensure_lineage(d, base)
            if pin:
                mode = str(pin.get("mode", ""))
                pinned_from = int(pin.get("checkpoint", 0) or 0)
                if mode == "fresh":
                    pinned_from = 0
                provenance = (" (fresh run)" if pinned_from == 0
                              else " (pinned from %03d)" % pinned_from)
            else:
                # no pin record: a cached follow-head Load (or no Load node
                # in this graph). Append after the lineage tip, no truncate.
                pinned_from = 0 if not rows else -1
                provenance = (" (fresh run)" if not rows else
                              " (no pin record - appended without truncation)")
            rows = _append_lineage_row(rows, ckpt_n, pinned_from,
                                       time.strftime("%Y-%m-%dT%H:%M:%S"))
            meta["chain"] = base
            meta["checkpoint"] = ckpt_n
            meta["pinned_from"] = pinned_from
            meta["clip_ordinal"] = rows[-1][0] if rows else 0
        tensors = {
            "video": video.detach().to(device="cpu").to(torch.float32).contiguous(),
            "audio": audio.detach().to(device="cpu").to(torch.float32).contiguous(),
        }
        header = {k: str(v) for k, v in meta.items()}
        header["format"] = meta.get("format", FORMAT_ID)
        safetensors.torch.save_file(tensors, path, metadata=header)
        rel = os.path.join(SAVE_DIRNAME, os.path.basename(path))
        if ckpt_n:
            # checkpoint chain: roll the head pointer + journal with pin
            # provenance + persist the lineage + consume the pin record
            ts = time.strftime("%Y-%m-%dT%H:%M:%S")
            head_path = os.path.join(d, base + ".head")
            tmp = head_path + ".tmp"
            with open(tmp, "w") as f:
                f.write(os.path.basename(path))
            os.replace(tmp, head_path)
            _write_lineage(d, base, rows)
            _consume_pin_record(d, base)
            try:
                with open(os.path.join(d, base + ".journal"), "a") as f:
                    f.write("%s SAVE checkpoint %03d -> %s%s\n" % (
                        ts, ckpt_n, os.path.basename(path), provenance))
            except Exception as e:  # journal is an aid, never a blocker
                print("[H3SaveEndingLatent] journal append failed: %s" % e)
            info = ("saved checkpoint %03d: %s%s (%d video slices, %d px "
                    "frames, %d audio slices; lineage clip %d)" % (
                    ckpt_n, rel, provenance,
                    meta.get("video_slices", 0), meta.get("pixel_frames", 0),
                    meta.get("audio_slices", 0), rows[-1][0] if rows else 0))
        else:
            info = "saved %s: %d video slices (%d px frames), %d audio slices" % (
                rel, meta.get("video_slices", 0), meta.get("pixel_frames", 0),
                meta.get("audio_slices", 0))
        print("[H3SaveEndingLatent] " + info)
        return {"ui": {"text": [rel, info]},
                "result": (rel, {"samples": pack_av(tensors["video"], tensors["audio"]),
                                 META_KEY: meta})}


class H3LoadEndingLatent:
    """Load an ending latent saved by H3SaveEndingLatent. Re-checks the
    file at run time (mtime), so re-queuing picks up the newest render."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "latent_file": (_list_files(), {"tooltip":
                "Files live under output/H3_LATENTS. The dropdown is read "
                "when the page loaded: press Ctrl+S, refresh the browser "
                "(F5) and reopen the node to see a file saved after that."}),
        }, "optional": {
            "allow_missing": ("BOOLEAN", {"default": False, "tooltip":
                "True = when the file does not exist yet, emit an EMPTY "
                "tail instead of failing validation. This is the first-run "
                "mode of a chain workflow: the fresh clip renders without "
                "continuation and stores its own ending; every later run "
                "finds the file and continues from it."}),
            "chain_name": ("STRING", {"default": "", "tooltip":
                "CHECKPOINT CHAIN MODE: set to the Save node's filename "
                "(e.g. h3_ide_chain_tail) to load through the chain head "
                "pointer instead of the fixed file above. Empty = the "
                "classic fixed-file behavior."}),
            "start_at": ("INT", {"default": 0, "min": 0, "tooltip":
                "0 = follow the head pointer (normal chaining: each queued "
                "clip picks up whatever the previous clip saved). N > 0 = "
                "start from checkpoint N (partial-chain RERUN: fix the "
                "prompt, set this to the checkpoint the failed clip started "
                "from - clip 5 started from checkpoint 4 - queue the fixed "
                "clip, then set back to 0 and queue the rest; they roll "
                "forward from the new checkpoints)."}),
            "start_after_clip": ("INT", {"default": 0, "min": 0, "tooltip":
                "RERUN BY CLIP NUMBER instead of checkpoint id. 0 = off "
                "(follow head, normal chaining). N = continue from the "
                "ending of clip N - the Nth accepted render in this "
                "chain's lineage. Redo clip N+1: fix its prompt, set this "
                "to N, queue it, set back to 0, queue the rest. Takes "
                "precedence over start_at. Older chains bootstrap their "
                "lineage from the journal automatically."}),
        }}

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("tail", "info")
    FUNCTION = "load"
    CATEGORY = "latent/H3"

    def load(self, latent_file, allow_missing=False, chain_name="",
             start_at=0, start_after_clip=0):
        d = _output_dir()
        fname = latent_file
        warns = []
        if chain_name:
            chain = os.path.splitext(os.path.basename(chain_name))[0]
            mode = "follow head"
            pin_ckpt = 0
            pin_ordinal = 0
            if start_after_clip > 0:
                if start_at > 0:
                    warns.append("start_at=%d is also set - start_after_clip "
                                 "wins" % start_at)
                rows = _ensure_lineage(d, chain)
                hit = [r for r in rows if r[0] == int(start_after_clip)]
                if not hit:
                    raise FileNotFoundError(
                        "clip %d is not in the lineage of chain '%s' (%s) - "
                        "open output/H3_LATENTS/%s.lineage to see the clips"
                        % (start_after_clip, chain,
                           ("clips 1-%d" % rows[-1][0]) if rows
                           else "the chain has no saved clips yet", chain))
                start_at = hit[0][1]
                mode = "start_after_clip %d" % start_after_clip
            if start_at > 0:
                fname = "%s_%03d.safetensors" % (chain, start_at)
                if mode == "follow head":
                    mode = "start_at %d" % start_at
                if not os.path.exists(os.path.join(d, fname)):
                    raise FileNotFoundError(
                        "checkpoint %03d of chain '%s' not found - open "
                        "output/H3_LATENTS/%s.journal to see the ids in use"
                        % (start_at, chain, chain))
                pin_ckpt = int(start_at)
                pin_ordinal = _ordinal_of_checkpoint(
                    _ensure_lineage(d, chain), pin_ckpt)
                # tripwire: pinning behind the head is a rerun; say so loud
                head_path0 = os.path.join(d, chain + ".head")
                if os.path.exists(head_path0):
                    try:
                        with open(head_path0) as f:
                            head_id = _ckpt_id_of(f.read().strip())
                    except OSError:
                        head_id = 0
                    if head_id and head_id != pin_ckpt:
                        warns.append(
                            "RERUN: pinning checkpoint %03d while the head "
                            "is at %03d - if this clip was meant to chain "
                            "normally, set start_at/start_after_clip back "
                            "to 0" % (pin_ckpt, head_id))
            else:
                head_path = os.path.join(d, chain + ".head")
                if not os.path.exists(head_path):
                    if allow_missing:
                        ts = time.strftime("%Y-%m-%dT%H:%M:%S")
                        try:  # branch roots belong in the lineage too
                            with open(os.path.join(d, chain + ".journal"),
                                      "a") as f:
                                f.write("%s LOAD fresh (no head yet) -> -\n"
                                        % ts)
                        except Exception as e:
                            print("[H3LoadEndingLatent] journal append "
                                  "failed: %s" % e)
                        _write_pin_record(d, chain, "fresh", 0, 0, ts)
                        out = {META_KEY: {"format": FORMAT_ID, "empty": True}}
                        info = ("chain '%s' has no head pointer yet - fresh "
                                "run, no continuation; this clip's ending "
                                "will be saved as its checkpoint 001"
                                % chain)
                        print("[H3LoadEndingLatent] " + info)
                        return (out, info)
                    raise FileNotFoundError(
                        "chain '%s' has no .head pointer and allow_missing "
                        "is off" % chain)
                with open(head_path) as f:
                    fname = f.read().strip()
                pin_ckpt = _ckpt_id_of(fname)
                pin_ordinal = _ordinal_of_checkpoint(
                    _ensure_lineage(d, chain), pin_ckpt)
            path = os.path.join(d, fname)
            try:
                with open(os.path.join(d, chain + ".journal"), "a") as f:
                    f.write("%s LOAD %s -> %s\n" % (
                        time.strftime("%Y-%m-%dT%H:%M:%S"), mode, fname))
                    for w in warns:
                        f.write("%s WARN %s\n" % (
                            time.strftime("%Y-%m-%dT%H:%M:%S"), w))
            except Exception as e:
                print("[H3LoadEndingLatent] journal append failed: %s" % e)
            _write_pin_record(d, chain, mode, pin_ckpt, pin_ordinal,
                              time.strftime("%Y-%m-%dT%H:%M:%S"))
        else:
            path = os.path.join(d, latent_file)
        if allow_missing and not os.path.exists(path):
            out = {META_KEY: {"format": FORMAT_ID, "empty": True}}
            info = ("no tail file yet (%s) - fresh run, no continuation; "
                    "render this clip and its ending latent will be saved "
                    "for the next run to pick up" % latent_file)
            print("[H3LoadEndingLatent] " + info)
            return (out, info)
        data = safetensors.torch.load_file(path, device="cpu")
        video, audio = data["video"].to(torch.float32), data["audio"].to(torch.float32)
        meta = {}
        try:
            with open(path, "rb") as f:
                n = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(n).decode("utf-8"))
            meta = header.get("__metadata__") or {}
        except Exception:
            meta = {}
        meta = {k: v for k, v in meta.items()}
        for intkey in ("video_slices", "video_T", "pixel_frames", "audio_slices",
                       "audio_T", "source_total_frames", "source_audio_T",
                       "latent_h", "latent_w", "width", "height",
                       "checkpoint", "pinned_from", "clip_ordinal"):
            if intkey in meta:
                meta[intkey] = int(meta[intkey])
        if isinstance(meta.get("token_frames"), str):
            try:
                meta["token_frames"] = [int(f) for f in
                                         json.loads(meta["token_frames"])]
            except Exception:
                meta.pop("token_frames", None)
        out = {"samples": pack_av(video, audio), META_KEY: meta}
        info = "loaded %s: %s" % (latent_file, json.dumps(meta))
        if warns:
            info += "; " + "; ".join(warns)
        print("[H3LoadEndingLatent] " + info)
        return (out, info)

    @classmethod
    def IS_CHANGED(cls, latent_file, allow_missing=False, chain_name="",
                   start_at=0, start_after_clip=0):
        # ALWAYS re-execute chain-mode loads. The follow-head fingerprint
        # optimization was a RACE: IS_CHANGED is evaluated at QUEUE time,
        # but the .head pointer rolls at EXECUTION time (when the previous
        # beat's Save finishes). Queuing beat N+1 while beat N is still
        # rendering validates against the PRE-roll head -> the fingerprint
        # matches the previous run's -> ComfyUI serves the Load from its
        # cross-prompt output cache -> beat N+1 silently pins the OLD tail
        # (proved live 2026-12-15: the cached beat has no journal LOAD line
        # and its Save logs "no pin record"). Tail files are tiny; the
        # re-read cost is negligible against a 14-minute render.
        return "chain-%f" % time.time()

    @classmethod
    def VALIDATE_INPUTS(cls, latent_file="", allow_missing=False,
                        chain_name="", start_at=0, start_after_clip=0):
        """Advisory-only validation for anything that can arrive as a wire.

        ComfyUI does NOT pass link-converted inputs to VALIDATE_INPUTS:
        a widget wired from another node (e.g. an H3ChainControls fan)
        reaches this call as its DEFAULT, not the linked value. A wired
        allow_missing=True / chain_name is invisible here, so any
        missing-file or no-head hard-fail false-400s first-run queues
        of wired graphs (live incident 2026-12-18: "Unknown latent file"
        with allow_missing correctly on). Execution resolves links and
        load() raises the precise errors, so validation DEFERS every
        existence check and only reports what a literal value can
        guarantee: an explicit checkpoint/clip pin against a chain name
        the user typed directly on this node."""
        try:
            if isinstance(chain_name, str) and chain_name:
                chain = os.path.splitext(os.path.basename(chain_name))[0]
                if isinstance(start_after_clip, int) and start_after_clip > 0:
                    rows = _ensure_lineage(_output_dir(), chain)
                    if not [r for r in rows if r[0] == int(start_after_clip)]:
                        return ("clip %d is not in the lineage of chain '%s' "
                                "(%s) - open output/H3_LATENTS/%s.lineage to "
                                "see the clips" % (start_after_clip, chain,
                                ("clips 1-%d" % rows[-1][0]) if rows
                                else "the chain has no saved clips yet", chain))
                    return True
                if isinstance(start_at, int) and start_at > 0:
                    ck = "%s_%03d.safetensors" % (chain, start_at)
                    if ck not in _list_files():
                        return ("checkpoint %03d of chain '%s' not found "
                                "(%s) - open output/H3_LATENTS/%s.journal "
                                "to see the ids in use"
                                % (start_at, chain, ck, chain))
                    return True
                # No head yet: defer to execution - allow_missing may be
                # wired and invisible. load() raises a precise error when
                # it is genuinely off, or fresh-runs when it is on.
            # Bare latent_file missing: defer to execution for the same
            # reason - load() raises precisely when allow_missing is
            # genuinely off, or emits the empty-tail marker when it is on.
            return True
        except Exception as e:  # never block the queue from validation side
            print("[H3LoadEndingLatent] VALIDATE_INPUTS internal skip: %s" % e)
            return True


class H3ContinueFromLatent:
    """Pin an ending latent at the head of a fresh H3 AV latent.

    The pinned video tokens and audio slices get a ZERO noise mask, so
    the stock KSampler keeps them at their exact values through every
    denoise step (the KSamplerX0Inpaint merge). Clip B therefore opens
    from the literal latent clip A ended on - not a reconstruction of a
    reference picture.

    Wire: the conditioning node's LATENT output (fresh empty AV latent
    for clip B) into `latent`, the loaded/extracted tail into `tail`,
    and this node's LATENT into the sampler's latent_image. Feed
    trim_frames into H3TrimClipHead applied to clip B's decoded output
    (the pinned head replays clip A's ending)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "latent": ("LATENT", {"tooltip": "Fresh empty H3 AV latent for "
                                     "the continuation clip (from the "
                                     "conditioning node). Defines canvas "
                                     "and duration."}),
            "tail": ("LATENT", {"tooltip": "Ending latent from "
                              "H3LoadEndingLatent / H3ExtractEndingLatent."}),
            "pin_audio": ("BOOLEAN", {"default": True, "tooltip":
                "Pin the audio tail too (voice / room tone continues "
                "across the join). Off = clip B starts with fresh audio; "
                "use it when the dialogue needs a clean beat."}),
            "use_tail": ("BOOLEAN", {"default": True, "tooltip":
                "THE CHAIN SWITCH. True = continue from the previous "
                "clip's ending latent. False = render this clip fresh, "
                "ignoring the tail (trim 0). Muting the Load node "
                "instead would prune this node too and starve the "
                "sampler - use this toggle, not node muting."}),
        }}

    RETURN_TYPES = ("LATENT", "INT", "STRING")
    RETURN_NAMES = ("latent", "trim_frames", "info")
    FUNCTION = "apply"
    CATEGORY = "latent/H3"

    def apply(self, latent, tail, pin_audio=True, use_tail=True):
        tmeta = dict((tail or {}).get(META_KEY) or {})
        if not use_tail:
            info = ("use_tail off: rendering fresh, previous tail ignored; "
                    "trim 0")
            if tmeta and not tmeta.get("empty"):
                info = ("WARNING: use_tail is OFF but a real tail is wired "
                        "- rendering FRESH anyway. If this clip should "
                        "continue the chain, flip use_tail on. trim 0")
                # Provenance guard (v1.4.1): this run's Load loaded a chain
                # checkpoint and wrote a pin record naming it, but this
                # render pinned NOTHING. Void the record to fresh so the
                # downstream checkpoint Save journals "(fresh run)" instead
                # of a false "(pinned from NNN)" - the tail was loaded but
                # never used. (Live case: a use-tail-off plate test chained
                # on a production chain and its Save claimed to pin the
                # checkpoint the Load had merely read.)
                chain = tmeta.get("chain")
                if chain:
                    try:
                        _write_pin_record(_output_dir(), chain, "fresh", 0, 0,
                                          time.strftime("%Y-%m-%dT%H:%M:%S"))
                        info += (" Pin record voided for chain '%s' (a "
                                 "checkpoint Save from this run records a "
                                 "fresh run)." % chain)
                        print("[H3ContinueFromLatent] use_tail is OFF - pin "
                              "record voided for chain '%s'" % chain)
                    except Exception as e:  # an aid, never a blocker
                        print("[H3ContinueFromLatent] pin record void "
                              "failed: %s" % e)
            print("[H3ContinueFromLatent] " + info)
            return (latent, 0, info)
        if tmeta.get("empty"):
            info = ("empty tail (first run of a chain): passing the fresh "
                    "latent through unchanged, trim 0")
            print("[H3ContinueFromLatent] " + info)
            return (latent, 0, info)
        video, audio = unbind_av(latent, "H3ContinueFromLatent")
        tvideo, taudio = unbind_av(tail, "H3ContinueFromLatent (tail)")
        meta = dict(tail.get(META_KEY) or {})

        if tuple(tvideo.shape[-2:]) != tuple(video.shape[-2:]):
            raise ValueError(
                "H3ContinueFromLatent: canvas mismatch. The tail is "
                "%dx%d px, the continuation latent is %dx%d px. The clips "
                "must share the same canvas for exact latent continuation "
                "(set the continuation clip's width/height to match)." % (
                    tvideo.shape[4] * SPATIAL, tvideo.shape[3] * SPATIAL,
                    video.shape[4] * SPATIAL, video.shape[3] * SPATIAL))

        v = video.clone()
        a = audio.clone()
        mv = torch.ones_like(v)
        ma = torch.ones_like(a)

        kv = min(tvideo.shape[2], v.shape[2] - 1)
        v[:, :, :kv] = tvideo[:, :, -kv:].to(device=v.device, dtype=v.dtype)
        mv[:, :, :kv] = 0.0
        # trim: the pixel frames the pinned tokens replay. Use the tail's
        # SOURCE-ALIGNED per-token counts from the extractor metadata; fall
        # back to the standalone grid pattern only when it is missing.
        tail_per = meta.get("token_frames")
        if isinstance(tail_per, (list, tuple)) and len(tail_per) == tvideo.shape[2]:
            trim = sum(int(f) for f in tail_per[-kv:])
        else:
            if tvideo.shape[2] > 1:
                print("[H3ContinueFromLatent] WARNING: no source-aligned "
                      "token_frames metadata; trim assumes the tail's own "
                      "grid phase (may be off by up to 3 frames a token)")
            trim = tail_pixel_frames(tvideo.shape[2], kv)
        ka = 0
        if pin_audio:
            ka = min(taudio.shape[-1], a.shape[-1] - 1)
            if kv < tvideo.shape[2]:
                # clamped head: keep the audio pin proportional to the
                # video span actually pinned
                ka = max(1, int(round(ka * kv / float(tvideo.shape[2]))))
            if ka > 0:
                a[..., :ka] = taudio[..., -ka:].to(device=a.device, dtype=a.dtype)
                ma[..., :ka] = 0.0

        out = dict(latent)
        out["samples"] = pack_av(v, a)
        out["noise_mask"] = pack_av(mv, ma)
        info = ("pinned %d video token(s) = %d px frames (%.2fs) + %d audio "
                "slice(s); canvas %dx%d; clip B grid T=%d" % (
                    kv, trim, trim / float(FPS), ka, v.shape[4] * SPATIAL,
                    v.shape[3] * SPATIAL, v.shape[2]))
        print("[H3ContinueFromLatent] " + info)
        return (out, trim, info)


class H3TrimClipHead:
    """Drop the replayed head of a continuation clip.

    H3ContinueFromLatent pins clip A's ending at the head of clip B, so
    clip B's first trim_frames frames duplicate clip A's last ones. Trim
    them here (video and, when wired, audio) and the two clips join
    seamlessly back to back."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "trim_frames": ("INT", {"default": 0, "min": 0, "max": 10000}),
            "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 60.0}),
        }, "optional": {
            "audio": ("AUDIO",),
        }}

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("images", "audio", "info")
    FUNCTION = "trim"
    CATEGORY = "latent/H3"

    def trim(self, images, trim_frames=0, fps=24.0, audio=None):
        n = max(0, min(int(trim_frames), images.shape[0] - 1))
        imgs = images[n:]
        info = "trimmed %d of %d frames -> %d" % (n, images.shape[0], imgs.shape[0])
        if audio is None or n == 0:
            return (imgs, audio, info)
        wav = audio["waveform"]
        sr = audio["sample_rate"]
        cut = int(round(n / float(fps) * sr))
        if wav.shape[-1] > cut:
            wav = wav[..., cut:]
        out_audio = {"waveform": wav, "sample_rate": sr}
        info += "; audio cut %d/%d samples" % (cut, wav.shape[-1] + cut)
        print("[H3TrimClipHead] " + info)
        return (imgs, out_audio, info)


class H3ChainControls:
    """One node to rule them all: every chain knob on a single panel.

    Outputs wire into the matching (widget-to-input converted) inputs on
    the H3 chain nodes. chain_name feeds BOTH Save filename and Load
    chain_name so the pair stays in lockstep; save_mode replaces Save's
    two booleans with one meaningful choice. Pure passthrough - no
    compute, no state."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "chain_name": ("STRING", {"default": "h3_ide_chain_tail",
                "multiline": False, "tooltip": "The chain id. Wire this "
                "single output to BOTH Save filename and Load chain_name - "
                "the pair can then never drift apart."}),
            "start_at": ("INT", {"default": 0, "min": 0, "tooltip":
                "0 = follow the head pointer (normal chaining - queue all "
                "clips with 0). N > 0 = rerun from checkpoint N: fix the "
                "failed clip's prompt, set this to the checkpoint it "
                "started from, queue it, then back to 0 for the rest."}),
            "use_tail": ("BOOLEAN", {"default": True, "tooltip":
                "THE CHAIN SWITCH. True = continue from the previous clip. "
                "False = render fresh (do not mute the Load node - that "
                "starves the sampler and the queue rejects)."}),
            "pin_audio": ("BOOLEAN", {"default": True, "tooltip":
                "Carry voice / room tone across the join. Off for a clean "
                "beat cut."}),
            "allow_missing": ("BOOLEAN", {"default": True, "tooltip":
                "First-run mode: render fresh when no checkpoint exists "
                "yet. Leave on unless you want a hard error on a virgin "
                "chain."}),
            "slices": ("INT", {"default": 3, "min": 1, "max": 8,
                "tooltip": "Pinned depth of the join. 3 = 9 frames = "
                "production setting (seam measured indistinguishable "
                "from normal motion). 1 = visible jump - do not use."}),
            "save_mode": (["checkpoint chain", "fixed name (overwrite)",
                           "archive only"], {"default": "checkpoint chain",
                "tooltip": "checkpoint chain = archive every tail as "
                "name_NNN + roll the head pointer (partial-rerun support). "
                "fixed name (overwrite) = single file, previous kept as "
                ".bak. archive only = auto-increment files, no head "
                "pointer."}),
            "start_after_clip": ("INT", {"default": 0, "min": 0, "tooltip":
                "RERUN BY CLIP NUMBER, not checkpoint id. 0 = off (follow "
                "head, normal chaining). N = continue from the ending of "
                "clip N - the Nth accepted render in this chain's "
                "lineage. Redo clip N+1: fix its prompt, set this to N, "
                "queue it, set back to 0, queue the rest. Takes "
                "precedence over start_at. Older chains bootstrap their "
                "lineage from the journal automatically."}),
        }}

    RETURN_TYPES = ("STRING", "INT", "BOOLEAN", "BOOLEAN", "BOOLEAN",
                    "INT", "BOOLEAN", "BOOLEAN", "INT")
    RETURN_NAMES = ("chain_name", "start_at", "use_tail", "pin_audio",
                    "allow_missing", "slices", "update_head", "overwrite",
                    "start_after_clip")
    FUNCTION = "panel"
    CATEGORY = "latent/H3"

    def panel(self, chain_name, start_at, use_tail, pin_audio,
              allow_missing, slices, save_mode, start_after_clip=0):
        update_head = save_mode == "checkpoint chain"
        overwrite = save_mode == "fixed name (overwrite)"
        return (chain_name, start_at, use_tail, pin_audio, allow_missing,
                slices, update_head, overwrite, start_after_clip)


class H3ChainStatus:
    """Live chain state as text, refreshed at the end of every run.

    The journal, head pointer and lineage live on disk next to the tails
    (output/H3_LATENTS) - invisible unless you know to look there. This
    node surfaces them inside the workflow itself: wire H3SaveEndingLatent's
    `file` output into `saved_file` (recommended - it orders this node
    right AFTER the save and names the chain automatically), or wire /
    type `chain_name`. The report returns as a STRING for any text display
    node (e.g. PreviewAny) and also shows under this node after each run."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "chain_name": ("STRING", {"default": "",
                "multiline": False, "tooltip": "Chain id to report on. "
                "Ignored when saved_file is wired - the saved file names "
                "the chain."}),
        }, "optional": {
            "saved_file": ("STRING", {"multiline": False, "tooltip":
                "Wire H3SaveEndingLatent's `file` output here: this node "
                "then executes right after the save and reports on the "
                "chain that was just written, including the new "
                "checkpoint."}),
            "tail_lines": ("INT", {"default": 8, "min": 1, "max": 60,
                "tooltip": "How many journal lines to include."}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "status"
    CATEGORY = "latent/H3"

    @classmethod
    def IS_CHANGED(cls, chain_name="", saved_file="", tail_lines=8):
        # Chain state lives in files on disk (journal / head / lineage),
        # not in node inputs - always re-read, same reasoning as the
        # chain-mode Load's unconditional nonce.
        return "h3-chain-status-%f" % time.time()

    def status(self, chain_name="", saved_file="", tail_lines=8):
        chain = (chain_name or "").strip()
        if saved_file:
            base = os.path.splitext(os.path.basename(str(saved_file)))[0]
            if _ckpt_id_of(base + ".safetensors"):
                base = re.sub(r"_\d{3,}$", "", base)
            if base:
                chain = base
        lines = []
        if not chain:
            lines.append("no chain selected - wire H3SaveEndingLatent's "
                         "`file` output into saved_file (runs after the "
                         "save, names the chain), or set chain_name.")
            report = "\n".join(lines)
            print("[H3ChainStatus] " + report)
            return {"ui": {"text": lines}, "result": (report,)}
        tail_lines = max(1, min(60, int(tail_lines or 8)))
        d = _output_dir()
        lines.append("chain: %s" % chain)
        head = ""
        try:
            with open(os.path.join(d, chain + ".head")) as f:
                head = f.read().strip()
        except OSError:
            pass
        lines.append("head: %s" % (head or "(none yet - the first "
                                       "checkpoint save rolls it)"))
        nxt = _next_checkpoint(d, chain)
        parts = []
        if nxt > 1:
            parts.append("%d checkpoints (next save -> %s_%03d)"
                         % (nxt - 1, chain, nxt))
        if os.path.exists(os.path.join(d, chain + ".safetensors")):
            parts.append("archive-mode base file present")
        lines.append("tails on disk: %s" % ("; ".join(parts) or "none yet"))
        rows = _lineage_rows(d, chain)
        if rows:
            lines.append("lineage (current branch):")
            for ordinal, ckpt, pinned, ts in rows[-8:]:
                pin = ("fresh" if pinned == 0 else
                       "pinned from %03d" % pinned if pinned > 0 else
                       "pin unknown")
                lines.append("  clip %d -> checkpoint %03d (%s) %s"
                             % (ordinal, ckpt, pin, ts))
        else:
            lines.append("lineage: (none - checkpoint-mode saves write it)")
        jlines = []
        try:
            with open(os.path.join(d, chain + ".journal")) as f:
                jlines = [ln.rstrip("\n") for ln in f if ln.strip()]
        except OSError:
            pass
        if jlines:
            shown = jlines[-tail_lines:]
            lines.append("journal (last %d of %d):"
                         % (len(shown), len(jlines)))
            lines.extend("  " + ln for ln in shown)
        else:
            lines.append("journal: (none - checkpoint-mode saves append here)")
        lines.append("rerun a failed clip: set start_at to the checkpoint "
                     "it started from, queue it alone, then back to 0.")
        report = "\n".join(lines)
        print("[H3ChainStatus] chain=%s head=%s checkpoints=%d"
              % (chain, head or "-", max(0, nxt - 1)))
        return {"ui": {"text": lines}, "result": (report,)}


NODE_CLASS_MAPPINGS = {
    "H3ChainControls": H3ChainControls,
    "H3ExtractEndingLatent": H3ExtractEndingLatent,
    "H3SaveEndingLatent": H3SaveEndingLatent,
    "H3LoadEndingLatent": H3LoadEndingLatent,
    "H3ContinueFromLatent": H3ContinueFromLatent,
    "H3TrimClipHead": H3TrimClipHead,
    "H3ChainStatus": H3ChainStatus,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3ExtractEndingLatent": "H3 Extract Ending Latent",
    "H3SaveEndingLatent": "H3 Save Ending Latent",
    "H3LoadEndingLatent": "H3 Load Ending Latent",
    "H3ContinueFromLatent": "H3 Continue From Latent",
    "H3TrimClipHead": "H3 Trim Clip Head",
    "H3ChainStatus": "H3 Chain Status",
}

# Cross-check the grid against the running ComfyUI build when available.
try:
    from comfy.ldm.minimax import model as _mm_model  # noqa: F401
    if tuple(_mm_model.FRAME_PER_TOKEN) != FRAME_PER_TOKEN:
        print("[RN-ComfyNodes] WARNING: H3 FRAME_PER_TOKEN drift: core says %s, "
              "this pack assumes %s" % (_mm_model.FRAME_PER_TOKEN, FRAME_PER_TOKEN))
except Exception:
    pass
