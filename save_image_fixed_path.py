"""SaveImageFixedPath - a SaveImage variant that writes to an explicit, fixed file path.

Standard SaveImage only writes into ComfyUI's managed output folder with an
auto-numbered prefix (ComfyUI_00001_.png). This node saves the input IMAGE
batch to whatever full path you give it - same name every run, overwrites by
design - so external tools, watch folders, and pipelines can rely on a
stable filename.

- file_path: type a full path (with filename) into the widget on the face of
  the node, or right-click the widget -> Convert Node to Input and wire a
  STRING into it (socket wins over the widget when wired).
- Extension: taken from the path; no extension means .png. .jpg/.jpeg are
  saved as JPEG (8-bit, quality 95).
- Batches: a single image writes EXACTLY the given path. A batch of N writes
  <name>_00001.ext .. <name>_0000N.ext (the fixed path itself would be
  clobbered by the loop otherwise). The file_path OUTPUT returns the first
  frame's path in that case.
- Missing parent directories are created automatically.
- If the resolved path lives inside ComfyUI's output folder, the saved image
  also shows up in the UI preview pane (type "output").
© 2026 Raspberry Productions.
"""

import os

_NODE_VERSION = "1.1"
_NODE_ID = "SaveImageFixedPath"


def _normalize_path(raw):
    path = (raw or "").strip().strip('"').strip().strip("'")
    if not path:
        raise ValueError(
            "SaveImageFixedPath: file_path is empty - type a full path in the "
            "widget or wire a STRING into the file_path input."
        )
    base, ext = os.path.splitext(path)
    if not ext:
        ext = ".png"
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return base, ext, path if path.lower().endswith(ext.lower()) else base + ext


def _output_dir_entry(path):
    """Return a SaveImage-style ui entry if path is inside the output dir."""
    try:
        from folder_paths import output_directory
    except Exception:
        return None
    try:
        rel = os.path.relpath(os.path.abspath(path), os.path.abspath(output_directory))
    except Exception:
        return None
    if rel == os.pardir or rel.startswith(os.pardir + os.sep):
        return None
    sub, fname = os.path.split(rel)
    return {"filename": fname, "subfolder": sub, "type": "output"}


def _register_preview(abs_path):
    """Register the file with ComfyUI's asset manager so the UI can preview it
    via /view?filename=blake3:<hash> even when it lives outside the managed
    input/output/temp directories (0.46.x asset system). Returns the ui
    images entry, or None when unavailable (no server / assets disabled)."""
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


class SaveImageFixedPath:
    CATEGORY = "image"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("file_path",)
    FUNCTION = "save"
    DESCRIPTION = (
        "Save the input image batch to an explicit fixed file path (overwrites "
        "the file every run). Path goes in the widget or is wired into the "
        "file_path socket; the resolved path is returned on the file_path output."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
            },
            "optional": {
                "file_path": ("STRING", {"default": "", "multiline": False}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, images, file_path=""):
        # Always re-execute: a fixed-path saver must rewrite the file on every
        # queue, even when the graph is unchanged (the file may have been
        # deleted/moved/consumed externally). NaN never matches the cache key.
        return float("NaN")

    def save(self, images, file_path=""):
        import numpy as np
        from PIL import Image

        base, ext, path = _normalize_path(file_path)

        frames = images
        if hasattr(frames, "detach"):
            frames = frames.detach()
        n = int(frames.shape[0])

        written = []
        ui_images = []
        for i in range(n):
            out_path = path if n == 1 else "%s_%05d%s" % (base, i + 1, ext)
            arr = frames[i]
            if hasattr(arr, "float"):
                arr = arr.float().clamp(0.0, 1.0).cpu().numpy()
            else:
                arr = np.clip(np.asarray(arr, dtype="float32"), 0.0, 1.0)
            arr = (arr * 255.0).round().astype(np.uint8)
            if arr.ndim == 3 and arr.shape[2] == 1:
                arr = arr[:, :, 0]
            img = Image.fromarray(arr)
            if ext.lower() in (".jpg", ".jpeg"):
                img = img.convert("RGB")
                img.save(out_path, quality=95)
            else:
                img.save(out_path)
            written.append(out_path)
            entry = _register_preview(out_path) or _output_dir_entry(out_path)
            if entry is not None:
                ui_images.append(entry)

        ui = {"text": ["[%s] wrote %d frame(s) -> %s" % (_NODE_ID, n, "; ".join(written))]}
        if ui_images:
            ui["images"] = ui_images
        return {"ui": ui, "result": (written[0],)}


NODE_CLASS_MAPPINGS = {_NODE_ID: SaveImageFixedPath}

print("[%s] v%s loaded: SaveImageFixedPath (fixed-path image saver)" % (
    "save_image_fixed_path", _NODE_VERSION))
