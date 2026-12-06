"""Unit tests for SaveImageFixedPath (needs torch + PIL; the folder_paths part
runs inside a ComfyUI environment via the COMFYUI_ROOT env var, default /app).
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("COMFYUI_ROOT", "/app"))

import torch
from PIL import Image

sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "path_io")))
import importlib
import save_image_fixed_path as mod
importlib.reload(mod)

Node = mod.SaveImageFixedPath
TMP = "/tmp/save_fixed_tests"


def img(b=1, h=8, w=10, c=3):
    return torch.rand(b, h, w, c)


def clean():
    os.system("rm -rf %s" % TMP)


def check(name, cond, extra=""):
    status = "PASS" if cond else "FAIL"
    print("%s  %s %s" % (status, name, extra))
    if not cond:
        raise SystemExit(1)


def main():
    clean()
    node = Node()

    # 1. single frame -> exact path, png magic, pixel roundtrip
    p = os.path.join(TMP, "single.png")
    r = node.save(img(), file_path=p)
    check("1 exact fixed path", r["result"][0] == p and os.path.exists(p))
    check("1b png magic", open(p, "rb").read(8) == b"\x89PNG\r\n\x1a\n")
    t = img().clamp(0, 1)
    r = node.save(t, file_path=p)
    back = torch.from_numpy(__import__("numpy").asarray(Image.open(p))).float() / 255.0
    check("1c pixel roundtrip", (back - t[0]).abs().max() <= 0.5 / 255.0 + 1e-6)

    # 2. no extension -> .png appended
    p = os.path.join(TMP, "sub", "noext")
    r = node.save(img(), file_path=p)
    check("2 ext default .png", r["result"][0] == p + ".png" and os.path.exists(p + ".png"))

    # 3. jpg ext -> JPEG
    p = os.path.join(TMP, "pic.jpg")
    r = node.save(img(), file_path=p)
    im = Image.open(p)
    check("3 jpeg saved", im.format == "JPEG" and im.mode == "RGB")

    # 4. auto-mkdir deep nested
    p = os.path.join(TMP, "a", "b", "c", "deep.png")
    node.save(img(), file_path=p)
    check("4 auto-mkdir", os.path.exists(p))

    # 5. batch of 3 -> _00001.. suffixes, result = first
    p = os.path.join(TMP, "batch.png")
    r = node.save(img(b=3), file_path=p)
    ok = (r["result"][0] == os.path.join(TMP, "batch_00001.png")
          and os.path.exists(os.path.join(TMP, "batch_00002.png"))
          and os.path.exists(os.path.join(TMP, "batch_00003.png"))
          and not os.path.exists(p))
    check("5 batch suffixes", ok)

    # 6. batch with no ext -> suffix keeps .png
    r = node.save(img(b=2), file_path=os.path.join(TMP, "be"))
    check("6 batch ext default",
          os.path.exists(os.path.join(TMP, "be_00002.png")))

    # 7. quoted path + whitespace stripped
    p = os.path.join(TMP, "quoted.png")
    r = node.save(img(), file_path='  "%s"  ' % p)
    check("7 quote/whitespace strip", r["result"][0] == p)

    # 8. empty path -> ValueError with clear message
    try:
        node.save(img(), file_path="   ")
        raised = False
    except ValueError as e:
        raised = "file_path is empty" in str(e)
    check("8 empty path ValueError", raised)

    # 9. overwrite: same path twice, second content differs
    p = os.path.join(TMP, "over.png")
    node.save(torch.zeros(1, 8, 10, 3), file_path=p)
    node.save(torch.ones(1, 8, 10, 3), file_path=p)
    px = torch.from_numpy(__import__("numpy").asarray(Image.open(p))).float() / 255.0
    check("9 overwrite", px.mean() > 0.99)

    # 10. RGBA (4ch) png preserved
    p = os.path.join(TMP, "rgba.png")
    node.save(torch.rand(1, 8, 10, 4), file_path=p)
    check("10 rgba png", Image.open(p).mode == "RGBA")

    # 11. single-channel input
    p = os.path.join(TMP, "gray.png")
    node.save(torch.rand(1, 8, 10, 1), file_path=p)
    check("11 1ch input", Image.open(p).mode == "L")

    # 12. wired socket path (positional call = wired value)
    p = os.path.join(TMP, "wired.png")
    r = node.save(img(), file_path=p)
    check("12 wired path", r["result"][0] == p)

    # 13. ui entry when inside output dir
    from folder_paths import output_directory
    p = os.path.join(output_directory, "fixed_test_ui.png")
    r = node.save(img(), file_path=p)
    ent = r["ui"].get("images", [None])[0]
    check("13 output-dir ui preview",
          ent is not None and ent["filename"] == "fixed_test_ui.png"
          and ent["type"] == "output" and ent["subfolder"] == "")

    # 14. outside output dir -> no ui images, no crash
    r = node.save(img(), file_path=os.path.join(TMP, "outside.png"))
    check("14 outside dir no ui crash", "images" not in r["ui"])

    # 15. result is a 1-tuple STRING path
    r = node.save(img(), file_path=os.path.join(TMP, "tuple.png"))
    check("15 result tuple", isinstance(r["result"], tuple) and len(r["result"]) == 1
          and isinstance(r["result"][0], str))

    # 16. IS_CHANGED always invalidates the output cache (NaN never matches)
    ic = Node.IS_CHANGED(img())
    check("16 IS_CHANGED always-changed",
          ic != ic if isinstance(ic, float) else False)

    clean()
    print("ALL UNIT TESTS PASS")


if __name__ == "__main__":
    main()
