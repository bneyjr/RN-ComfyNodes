"""Live-API E2E for LoadImagePathFresh (run INSIDE the verify container)."""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image


def api(path, payload=None, method=None):
    url = "http://localhost:8188" + path
    if method is None:
        method = "POST" if payload is not None else "GET"
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def api_raw(path, payload):
    url = "http://localhost:8188" + path
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def run(prompt, timeout=60):
    code, resp = api_raw("/prompt", {"prompt": prompt, "client_id": "e2e-load-fresh"})
    if code != 200 or "prompt_id" not in resp:
        print("RAW /prompt %s: %s" % (code, json.dumps(resp)[:800]))
        raise SystemExit("no prompt_id")
    pid = resp["prompt_id"]
    t0 = time.time()
    while time.time() - t0 < timeout:
        h = api("/history/" + pid).get(pid)
        if h:
            return h
        time.sleep(0.5)
    raise SystemExit("prompt timed out")


def check(name, cond, extra=""):
    print(("PASS  " if cond else "FAIL  ") + name + " " + extra)
    if not cond:
        raise SystemExit(1)


def mean_of(h, node_id):
    txt = h["outputs"][node_id]["text"][0]
    return float(txt.split("|")[0].split("=")[1])


def p00_of(h, node_id):
    txt = h["outputs"][node_id]["text"][0]
    return float(txt.split("|")[1].split("=")[1])


def main():
    d = "/tmp/e2e_load_fresh"
    os.system("rm -rf %s && mkdir -p %s" % (d, d))
    black = os.path.join(d, "black.png")

    # --- E2E 1: widget path + external overwrite + identical re-queue reloads
    Image.fromarray(np.zeros((16, 16, 3), np.uint8), "RGB").save(black)
    prompt = {
        "1": {"class_type": "LoadImagePathFresh", "inputs": {"image_path": black}},
        "2": {"class_type": "ImageMean", "inputs": {"image": ["1", 0]}},
    }
    m1 = mean_of(run(prompt), "2")
    check("E2E 1 initial black", m1 < 0.01, str(m1))
    Image.fromarray(np.full((16, 16, 3), 255, np.uint8), "RGB").save(black)
    m2 = mean_of(run(prompt), "2")  # IDENTICAL prompt, only the file changed
    check("E2E 1 auto-reload on overwrite", m2 > 0.99, str(m2))
    m3 = mean_of(run(prompt), "2")  # unchanged file - still correct
    check("E2E 1 stable when unchanged", m3 > 0.99, str(m3))

    # --- E2E 2: full wired chain SaveImageFixedPath -> LoadImagePathFresh
    chain = {
        "1": {"class_type": "ImageTestSource", "inputs": {"count": 1, "invert": "false"}},
        "2": {"class_type": "SaveImageFixedPath",
              "inputs": {"images": ["1", 0], "file_path": os.path.join(d, "chain.png")}},
        "3": {"class_type": "LoadImagePathFresh", "inputs": {"image_path": ["2", 0]}},
        "4": {"class_type": "ImageMean", "inputs": {"image": ["3", 0]}},
    }
    c1_h = run(chain)
    c1 = p00_of(c1_h, "4")
    chain["1"]["inputs"]["invert"] = "true"
    c2 = p00_of(run(chain), "4")
    check("E2E 2 wired chain works", True, "p00 %.4f" % c1)
    check("E2E 2 reloads through the chain", abs(c2 - c1) > 0.5,
          "p00 %.4f vs %.4f" % (c1, c2))

    # --- E2E 3: missing file -> clean execution error, server survives
    prompt = {
        "1": {"class_type": "LoadImagePathFresh",
              "inputs": {"image_path": os.path.join(d, "nope.png")}},
        "2": {"class_type": "ImageMean", "inputs": {"image": ["1", 0]}},
    }
    h = run(prompt)
    msgs = json.dumps([m for m in h["status"]["messages"] if m[0] == "execution_error"])
    check("E2E 3 error surfaced",
          h["status"]["status_str"] == "error" and "file not found" in msgs,
          h["status"]["status_str"] + " | " + msgs[:200])
    v = api("/system_stats")["system"]["comfyui_version"]
    check("E2E 3 server alive", v == "0.46.3", v)

    # --- E2E 4: blake3 preview entry emitted for an arbitrary path + served
    prompt = {
        "1": {"class_type": "LoadImagePathFresh", "inputs": {"image_path": black}},
        "2": {"class_type": "ImageMean", "inputs": {"image": ["1", 0]}},
    }
    h = run(prompt)
    imgs = h["outputs"].get("1", {}).get("images", [])
    check("E2E 4 preview entry emitted",
          len(imgs) == 1 and imgs[0]["filename"].startswith("blake3:"),
          json.dumps(imgs)[:160])
    url = "/view?filename=" + urllib.parse.quote(imgs[0]["filename"]) + "&type=output&subfolder="
    with urllib.request.urlopen("http://localhost:8188" + url, timeout=15) as r:
        data = r.read()
    check("E2E 4 /view serves blake3", data[:8] == b"\x89PNG\r\n\x1a\n",
          "%d bytes" % len(data))

    # --- E2E 5: save node emits blake3 preview for arbitrary paths too
    prompt = {
        "1": {"class_type": "ImageTestSource", "inputs": {"count": 1, "invert": "false"}},
        "2": {"class_type": "SaveImageFixedPath",
              "inputs": {"images": ["1", 0], "file_path": os.path.join(d, "prev.png")}},
    }
    h = run(prompt)
    imgs = h["outputs"]["2"].get("images", [])
    check("E2E 5 save emits blake3 preview",
          len(imgs) == 1 and imgs[0]["filename"].startswith("blake3:"),
          json.dumps(imgs)[:160])
    url = "/view?filename=" + urllib.parse.quote(imgs[0]["filename"]) + "&type=output&subfolder="
    with urllib.request.urlopen("http://localhost:8188" + url, timeout=15) as r:
        data = r.read()
    check("E2E 5 /view serves saved bytes", data[:8] == b"\x89PNG\r\n\x1a\n")

    print("ALL E2E PASS")


if __name__ == "__main__":
    main()
