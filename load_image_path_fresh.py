"""LoadImagePathFresh - LoadImage variant that reads an explicit full file path
and ALWAYS picks up file changes.

Stock LoadImage only sees files inside ComfyUI's input folder, and path-based
loaders (VHS etc.) don't detect file changes, so an overwritten file keeps
serving stale pixels from the output cache. This node:

- image_path: type a full path (with filename) into the widget on the face of
  the node, or right-click -> Convert Node to Input and wire a STRING into it.
  Pairs with SaveImageFixedPath's file_path output for a zero-click loop:
  save writes fresh bytes, this node re-reads them.
- IS_CHANGED returns a sha256 of the file CONTENT (same scheme as stock
  LoadImage in 0.46.x): the node re-reads ONLY when the file bytes actually
  change - a genuine change never serves stale cache, and an unchanged file
  stays cached for instant re-queues.
- Outputs match stock LoadImage conventions: IMAGE (B,H,W,3) in 0..1, MASK
  from the alpha channel (1.0 = opaque) or a 64x64 zero mask when the file
  has no alpha. Animated files (webp/gif) load all frames like stock.
- EXIF orientation is respected (ImageOps.exif_transpose).
© 2026 Raspberry Productions.
"""

import hashlib
import os

_NODE_VERSION = "1.1"
_NODE_ID = "LoadImagePathFresh"


def _resolve(raw):
    path = (raw or "").strip().strip('"').strip().strip("'")
    if not path:
        raise ValueError(
            "LoadImagePathFresh: image_path is empty - type a full path in the "
            "widget or wire a STRING into the image_path input."
        )
    if not os.path.isfile(path):
        raise ValueError("LoadImagePathFresh: file not found: %s" % path)
    return path


def _file_hash(path):
    m = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            m.update(chunk)
    return m.digest().hex()


def _register_preview(abs_path):
    """Register the file with ComfyUI's asset manager so the UI shows the
    loaded image as an on-node preview via /view?filename=blake3:<hash>,
    even when the file lives outside the managed input/output/temp dirs
    (0.46.x asset system). Returns the ui images entry, or None when
    unavailable (no server / assets disabled)."""
    try:
        from server import PromptServer
        am = getattr(PromptServer.instance, "asset_manager", None)
        if am is None or not getattr(am, "enabled", False):
            return None
        view = am.register_upload(
            abs_path=abs_path,
            name=os.path.basename(abs_path),
            upload_type="output",
            subfolder="",
            content_written=True,
        )
        if view is None or not view.asset_hash:
            return None
        return {"filename": view.asset_hash, "subfolder": "", "type": "output"}
    except Exception:
        return None


class LoadImagePathFresh:
    CATEGORY = "image"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "load_image"
    DESCRIPTION = (
        "Load an image from an explicit full file path, re-reading whenever "
        "the file content changes (content-hash cache invalidation). Wire "
        "SaveImageFixedPath's file_path output straight into it."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_path": ("STRING", {"default": "", "multiline": False}),
            }
        }

    @classmethod
    def IS_CHANGED(cls, image_path=""):
        # Content hash, same scheme as stock LoadImage: value changes iff the
        # file bytes change. Missing/empty path raises -> ComfyUI treats the
        # error as always-changed and re-executes, where load_image gives the
        # clear error message.
        return _file_hash(_resolve(image_path))

    # NOTE: deliberately NO VALIDATE_INPUTS - in 0.46.3 the validator feeds
    # linked (wired) inputs to VALIDATE_INPUTS before upstream has executed,
    # and a failure there silently EXCLUDES every downstream output target
    # from the run (prompt still returns 200 and "succeeds" without them).
    # Bad paths are reported by load_image() at execution time instead.

    def load_image(self, image_path=""):
        import numpy as np
        import torch
        from PIL import Image, ImageOps, ImageSequence

        path = _resolve(image_path)
        try:
            import comfy.model_management
            dtype = comfy.model_management.intermediate_dtype()
            device = comfy.model_management.intermediate_device()
        except Exception:
            # Outside a live server (direct import/unit tests, CUDA-less env),
            # fall back to the standard CPU/float32 image convention.
            dtype = torch.float32
            device = torch.device("cpu")

        img = Image.open(path)
        output_images = []
        output_masks = []
        w = h = None
        for frame in ImageSequence.Iterator(img):
            t = ImageOps.exif_transpose(frame)
            if t is not None:
                frame = t
            image = frame.convert("RGB")
            if w is None:
                w, h = image.size
            if image.size != (w, h):
                continue
            arr = np.array(image).astype(np.float32) / 255.0
            image_t = torch.from_numpy(arr)[None,]
            if "A" in frame.getbands():
                mask = np.array(frame.getchannel("A")).astype(np.float32) / 255.0
                mask = 1.0 - torch.from_numpy(mask)
            else:
                mask = torch.zeros((64, 64), dtype=torch.float32, device="cpu")
            output_images.append(image_t.to(dtype=dtype))
            output_masks.append(mask.unsqueeze(0).to(dtype=dtype))

        if not output_images:
            raise ValueError("LoadImagePathFresh: no frames decoded from: %s" % path)

        image_out = torch.cat(output_images, dim=0).to(device=device, dtype=dtype)
        mask_out = torch.cat(output_masks, dim=0).to(device=device, dtype=dtype)

        # On-node preview: register the loaded file with the asset manager so
        # the UI can render it via /view?filename=blake3:<hash>. Purely
        # additive - the node still returns plain (IMAGE, MASK) without it.
        entry = _register_preview(path)
        if entry is not None:
            return {"ui": {"images": [entry]}, "result": (image_out, mask_out)}
        return (image_out, mask_out)


NODE_CLASS_MAPPINGS = {_NODE_ID: LoadImagePathFresh}

print("[%s] v%s loaded: LoadImagePathFresh (fresh-path image loader)" % (
    "load_image_path_fresh", _NODE_VERSION))
