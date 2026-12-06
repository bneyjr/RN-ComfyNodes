"""Unit tests for LoadImagePathFresh (needs torch + PIL; the ui-payload part
runs inside a ComfyUI environment via the COMFYUI_ROOT env var, default /app).
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("COMFYUI_ROOT", "/app"))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "path_io")))

import numpy as np
import torch
from PIL import Image

import load_image_path_fresh as mod

Node = mod.LoadImagePathFresh
TMP = "/tmp/load_fresh_tests"


def check(name, cond, extra=""):
    print(("PASS  " if cond else "FAIL  ") + name + " " + extra)
    if not cond:
        raise SystemExit(1)


def main():
    os.system("rm -rf %s && mkdir -p %s" % (TMP, TMP))
    node = Node()

    # 1. RGB png roundtrip
    p = os.path.join(TMP, "rgb.png")
    src = (np.arange(48 * 64 * 3, dtype=np.float32).reshape(48, 64, 3) % 251) / 250.0
    Image.fromarray((src * 255).round().astype(np.uint8), "RGB").save(p)
    img, mask = node.load_image(p)
    check("1 rgb roundtrip", img.shape == (1, 48, 64, 3)
          and torch.abs(img[0] - torch.from_numpy(src)).max() <= 0.5 / 255.0 + 1e-6)

    # 2. alpha -> inverted mask
    p = os.path.join(TMP, "rgba.png")
    arr = np.zeros((10, 12, 4), dtype=np.uint8)
    arr[:, :, 3] = np.tile(np.linspace(0, 255, 12).astype(np.uint8), (10, 1))
    Image.fromarray(arr, "RGBA").save(p)
    img, mask = node.load_image(p)
    expect = 1.0 - torch.from_numpy(arr[:, :, 3].astype(np.float32) / 255.0)
    check("2 alpha mask", mask.shape == (1, 10, 12)
          and torch.abs(mask[0] - expect).max() < 1e-6)

    # 3. no alpha -> 64x64 zero mask
    img, mask = node.load_image(os.path.join(TMP, "rgb.png"))
    check("3 no-alpha mask", mask.shape == (1, 64, 64) and float(mask.abs().max()) == 0.0)

    # 4. missing file -> ValueError with path in message
    try:
        node.load_image(os.path.join(TMP, "nope.png"))
        ok = False
    except ValueError as e:
        ok = "file not found" in str(e) and "nope.png" in str(e)
    check("4 missing file ValueError", ok)

    # 5. empty path -> ValueError
    try:
        node.load_image("   ")
        ok = False
    except ValueError as e:
        ok = "image_path is empty" in str(e)
    check("5 empty path ValueError", ok)

    # 6. quoted path stripped
    img, _ = node.load_image('  "%s"  ' % os.path.join(TMP, "rgb.png"))
    check("6 quoted path", img.shape == (1, 48, 64, 3))

    # 7. grayscale L -> RGB
    p = os.path.join(TMP, "gray.png")
    Image.fromarray(np.full((6, 6), 128, np.uint8), "L").save(p)
    img, _ = node.load_image(p)
    check("7 grayscale", img.shape == (1, 6, 6, 3)
          and torch.abs(img - 128.0 / 255.0).max() < 1e-6)

    # 8. animated gif 2 frames -> batch
    p = os.path.join(TMP, "anim.gif")
    Image.fromarray(np.zeros((8, 8, 3), np.uint8), "RGB").save(
        p, save_all=True,
        append_images=[Image.fromarray(np.full((8, 8, 3), 200, np.uint8), "RGB")])
    img, _ = node.load_image(p)
    check("8 gif 2 frames", img.shape == (2, 8, 8, 3)
          and img[0].mean() < 0.01 and img[1].mean() > 0.7)

    # 9. IS_CHANGED: content hash semantics
    p = os.path.join(TMP, "hash.png")
    Image.fromarray(np.zeros((4, 4, 3), np.uint8), "RGB").save(p)
    h1 = Node.IS_CHANGED(p)
    h_manual = hashlib.sha256(open(p, "rb").read()).hexdigest()
    Image.fromarray(np.zeros((4, 4, 3), np.uint8), "RGB").save(p)
    h2 = Node.IS_CHANGED(p)
    Image.fromarray(np.full((4, 4, 3), 90, np.uint8), "RGB").save(p)
    h3 = Node.IS_CHANGED(p)
    check("9 IS_CHANGED hash", h1 == h_manual and h1 == h2 and h3 != h1,
          "%s.. vs %s.." % (h1[:8], h3[:8]))

    # 10. IS_CHANGED missing file -> raises (ComfyUI treats as always-changed)
    try:
        Node.IS_CHANGED(os.path.join(TMP, "gone.png"))
        raised = False
    except (ValueError, OSError):
        raised = True
    check("10 IS_CHANGED raises on missing", raised)

    # 11. NO VALIDATE_INPUTS (silently kills wired downstream targets in 0.46.3)
    check("11 no VALIDATE_INPUTS", not hasattr(Node, "VALIDATE_INPUTS"))

    # 12. unit-context dtype: model_management import falls back to float32/CPU
    img, _ = node.load_image(p)
    check("12 fallback dtype float32", img.dtype == torch.float32
          and img.device.type == "cpu", str(img.dtype))

    print("ALL UNIT TESTS PASS")


if __name__ == "__main__":
    main()
