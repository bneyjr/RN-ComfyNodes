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
"""

import hashlib
import json
import os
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
        return "%d-%d" % (int(st.st_mtime), st.st_size)
    except OSError:
        return str(time.time())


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
        }}

    RETURN_TYPES = ("STRING", "LATENT")
    RETURN_NAMES = ("file", "tail")
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "latent/H3"

    def save(self, latent, filename="h3_tail", overwrite=False):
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
        path = os.path.join(d, base + ".safetensors")
        if overwrite:
            if os.path.exists(path):
                os.replace(path, path + ".bak")  # last tail stays recoverable
                print("[H3SaveEndingLatent] overwriting %s (previous kept as "
                      ".bak)" % (base + ".safetensors"))
        else:
            n = 1
            while os.path.exists(path):
                path = os.path.join(d, "%s_%03d.safetensors" % (base, n))
                n += 1
        tensors = {
            "video": video.detach().to(device="cpu").to(torch.float32).contiguous(),
            "audio": audio.detach().to(device="cpu").to(torch.float32).contiguous(),
        }
        header = {k: str(v) for k, v in meta.items()}
        header["format"] = meta.get("format", FORMAT_ID)
        safetensors.torch.save_file(tensors, path, metadata=header)
        rel = os.path.join(SAVE_DIRNAME, os.path.basename(path))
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
        }}

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("tail", "info")
    FUNCTION = "load"
    CATEGORY = "latent/H3"

    def load(self, latent_file, allow_missing=False):
        path = os.path.join(_output_dir(), latent_file)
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
                       "latent_h", "latent_w", "width", "height"):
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
        print("[H3LoadEndingLatent] " + info)
        return (out, info)

    @classmethod
    def IS_CHANGED(cls, latent_file, allow_missing=False):
        return _file_fingerprint(os.path.join(_output_dir(), latent_file))

    @classmethod
    def VALIDATE_INPUTS(cls, latent_file, allow_missing=False):
        if latent_file not in _list_files() and not allow_missing:
            return ("Unknown latent file: %s (saved after the page loaded? "
                    "F5 and reopen the node)" % latent_file)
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


NODE_CLASS_MAPPINGS = {
    "H3ExtractEndingLatent": H3ExtractEndingLatent,
    "H3SaveEndingLatent": H3SaveEndingLatent,
    "H3LoadEndingLatent": H3LoadEndingLatent,
    "H3ContinueFromLatent": H3ContinueFromLatent,
    "H3TrimClipHead": H3TrimClipHead,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3ExtractEndingLatent": "H3 Extract Ending Latent",
    "H3SaveEndingLatent": "H3 Save Ending Latent",
    "H3LoadEndingLatent": "H3 Load Ending Latent",
    "H3ContinueFromLatent": "H3 Continue From Latent",
    "H3TrimClipHead": "H3 Trim Clip Head",
}

# Cross-check the grid against the running ComfyUI build when available.
try:
    from comfy.ldm.minimax import model as _mm_model  # noqa: F401
    if tuple(_mm_model.FRAME_PER_TOKEN) != FRAME_PER_TOKEN:
        print("[RN-ComfyNodes] WARNING: H3 FRAME_PER_TOKEN drift: core says %s, "
              "this pack assumes %s" % (_mm_model.FRAME_PER_TOKEN, FRAME_PER_TOKEN))
except Exception:
    pass
