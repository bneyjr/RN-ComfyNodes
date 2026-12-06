"""Live-API E2E for SaveImageFixedPath against the verify server (localhost:8188).
The STRING output is captured via the test-only PathEcho OUTPUT_NODE because
/history only records ui payloads, not result tuples."""
import json
import os
import time
import urllib.request


def api(path, payload=None, method=None):
    url = "http://localhost:8188" + path
    if method is None:
        method = "POST" if payload is not None else "GET"
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def run(prompt, timeout=60):
    pid_resp = api("/prompt", {"prompt": prompt, "client_id": "e2e-save-fixed"})
    if "prompt_id" not in pid_resp:
        print("RAW /prompt response: " + json.dumps(pid_resp)[:1000])
        raise SystemExit("no prompt_id")
    pid = pid_resp["prompt_id"]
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


def echo(h, node_id):
    return h["outputs"][node_id]["text"][0]


def main():
    os.system("rm -rf /tmp/e2e_fixed && mkdir -p /tmp/e2e_fixed")

    # --- E2E 1: single frame, widget-style path, png
    prompt = {
        "1": {"class_type": "ImageTestSource", "inputs": {"count": 1, "invert": "false"}},
        "2": {"class_type": "SaveImageFixedPath",
              "inputs": {"images": ["1", 0],
                         "file_path": "/tmp/e2e_fixed/shot.png"}},
        "3": {"class_type": "PathEcho", "inputs": {"string": ["2", 0]}},
    }
    h = run(prompt)
    check("E2E 1 completed", h["status"]["status_str"] == "success")
    check("E2E 1 exact file", os.path.exists("/tmp/e2e_fixed/shot.png"))
    check("E2E 1 path output", echo(h, "3") == "/tmp/e2e_fixed/shot.png", echo(h, "3"))

    # --- E2E 2: wired file_path socket, auto-mkdir, jpg ext
    prompt = {
        "1": {"class_type": "ImageTestSource", "inputs": {"count": 1, "invert": "false"}},
        "2": {"class_type": "PathStringSource",
              "inputs": {"text": "/tmp/e2e_fixed/nested/dir/cam1.jpg"}},
        "3": {"class_type": "SaveImageFixedPath",
              "inputs": {"images": ["1", 0], "file_path": ["2", 0]}},
        "4": {"class_type": "PathEcho", "inputs": {"string": ["3", 0]}},
    }
    h = run(prompt)
    check("E2E 2 completed", h["status"]["status_str"] == "success")
    check("E2E 2 nested jpg written", os.path.exists("/tmp/e2e_fixed/nested/dir/cam1.jpg"))
    check("E2E 2 path output", echo(h, "4") == "/tmp/e2e_fixed/nested/dir/cam1.jpg")

    # --- E2E 3: batch of 2 -> suffixes, output = first frame path
    prompt = {
        "1": {"class_type": "ImageTestSource", "inputs": {"count": 2, "invert": "false"}},
        "2": {"class_type": "SaveImageFixedPath",
              "inputs": {"images": ["1", 0],
                         "file_path": "/tmp/e2e_fixed/batch.png"}},
        "3": {"class_type": "PathEcho", "inputs": {"string": ["2", 0]}},
    }
    h = run(prompt)
    check("E2E 3 completed", h["status"]["status_str"] == "success")
    check("E2E 3 frame files",
          os.path.exists("/tmp/e2e_fixed/batch_00001.png")
          and os.path.exists("/tmp/e2e_fixed/batch_00002.png"))
    check("E2E 3 output = first frame", echo(h, "3") == "/tmp/e2e_fixed/batch_00001.png")

    # --- E2E 4: overwrite same fixed name, mtime advances
    p = "/tmp/e2e_fixed/shot.png"
    m1 = os.path.getmtime(p)
    time.sleep(1.1)
    run({
        "1": {"class_type": "ImageTestSource", "inputs": {"count": 1, "invert": "false"}},
        "2": {"class_type": "SaveImageFixedPath",
              "inputs": {"images": ["1", 0], "file_path": p}},
    })
    check("E2E 4 overwrite", os.path.getmtime(p) > m1)

    # --- E2E 5: empty path -> execution error surfaced, server survives
    prompt = {
        "1": {"class_type": "ImageTestSource", "inputs": {"count": 1, "invert": "false"}},
        "2": {"class_type": "SaveImageFixedPath",
              "inputs": {"images": ["1", 0], "file_path": ""}},
    }
    h = run(prompt)
    msgs = json.dumps([m for m in h["status"]["messages"] if m[0] == "execution_error"])
    check("E2E 5 error surfaced",
          h["status"]["status_str"] == "error" and "file_path is empty" in msgs,
          h["status"]["status_str"] + " | " + msgs[:160])
    v = api("/system_stats")["system"]["comfyui_version"]
    check("E2E 5 server alive", v == "0.46.3", v)

    # --- E2E 6: cache-bypass - identical re-queue still rewrites the file
    p = "/tmp/e2e_fixed/shot.png"
    prompt = {
        "1": {"class_type": "ImageTestSource", "inputs": {"count": 1, "invert": "false"}},
        "2": {"class_type": "SaveImageFixedPath",
              "inputs": {"images": ["1", 0], "file_path": p}},
    }
    run(prompt)  # first queue
    os.remove(p)
    h = run(prompt)  # identical re-queue
    check("E2E 6 requeue rewrites", os.path.exists(p) and h["status"]["status_str"] == "success")

    print("ALL E2E PASS")


if __name__ == "__main__":
    main()
