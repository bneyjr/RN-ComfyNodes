"""Unit tests for h3_ide_to_ltx - run direct (pure stdlib)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location(
    "h3_ide_to_ltx", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "h3_ide_to_ltx.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_fixture_ide_prompt.txt")
failures = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ((" - " + detail) if detail and not cond else ""))
    if not cond:
        failures.append(name)


# ---------- fixture: Bob's real fire-station IDE prompt ----------
fixture = open(FIXTURE).read()
single, shots_json, frames, info = m.H3IdeToLtx().convert(fixture)

data = json.loads(shots_json)
shots = data["prompts"]

check("4 shots parsed", len(shots) == 4, str(len(shots)))
check("frames from longest span (2.5s -> 8n+1)", frames == 65, str(frames))
check("scene in every shot",
      all("fire station is burning" in s for s in shots))
check("audio prose appended",
      all("Audio:" in s and "diesel" in s for s in shots))
allt = " ".join(shots) + single
check("no <Picture> tokens remain", "<Picture" not in allt)
check("no timestamps remain", "At 00:0" not in allt, allt[:200])
check("no [Length] tag text", "[Length]" not in allt)
check("no IDE field labels", "integrated_multimodal_description" not in allt)
check("no section brackets in shots", not any(
    x in s for s in shots for x in ("[SCENE]", "[AUDIO]", "[Shot")))
check("ref desc becomes prose",
      "opening image shows" in shots[0].lower(), shots[0][:150])
check("shot beats distinct", shots[1] != shots[2] != shots[3])
check("beat content present",
      "Engine Four begins moving forward" in shots[1] and
      "passes the camera and exits" in shots[3])
check("single prompt: scene once", single.count("fire station is burning") == 1,
      str(single.count("fire station is burning")))
check("single prompt: label join", "Then, without moving the camera," in single)
check("single prompt: has all beats",
      "fully raised position" in single and "exits the frame" in single)
check("info mentions spans", "shot 1" in info and "frames_per_shot" in info)

# manual override
_, _, fo, _ = m.H3IdeToLtx().convert(fixture, frames_per_shot=193)
check("manual frames override", fo == 193, str(fo))

# ---------- degenerate: garbage / empty ----------
s2, j2, f2, i2 = m.H3IdeToLtx().convert("")
check("empty input -> no crash", json.loads(j2)["prompts"] == [""], j2)
check("empty frames default", f2 == m._grid_align(192 + 1), str(f2))

s3, j3, f3, i3 = m.H3IdeToLtx().convert("Just a single scene description, no grammar at all.")
check("no-grammar passthrough 1 shot",
      json.loads(j3)["prompts"] == ["Just a single scene description, no grammar at all."])
check("no-grammar warning", "no [Shot N] blocks" in i3)

# ---------- sections but no shots ----------
s4, j4, f4, i4 = m.H3IdeToLtx().convert(
    "[SCENE]\nA quiet room.\n\n[Length] 10 seconds\n\n[AUDIO]\nclock ticking.")
d4 = json.loads(j4)["prompts"]
check("sections-no-shots: one shot", len(d4) == 1)
check("sections-no-shots: scene+audio",
      "quiet room" in d4[0] and "clock ticking" in d4[0])
check("sections-no-shots: frames from length",
      f4 == m._grid_align(round(10 * 24) + 1), str(f4))

# ---------- CRLF + inline timestamps + field label ----------
crlf = ("integrated_multimodal_description:\r\n\r\n[SCENE]\r\nA street.\r\n\r\n"
        "[Length] 6 seconds\r\n\r\n[SHOT DESCRIPTION]\r\n"
        "[Shot 1] At 00:00.000, a car pulls up.\r\n"
        "[Shot 2] At 00:03.000, the driver steps out, in <Picture 1>.\r\n\r\n"
        "[AUDIO]\r\nengine idle.\r\n")
s5, j5, f5, i5 = m.H3IdeToLtx().convert(crlf)
d5 = json.loads(j5)["prompts"]
check("CRLF handled, 2 shots", len(d5) == 2, str(len(d5)))
check("field label stripped", "integrated_multimodal" not in " ".join(d5))
check("inline ref preposition stripped",
      "in <Picture" not in " ".join(d5) and "steps out." in d5[1], d5[1])
check("span math CRLF (3s -> 73)",
      f5 == m._grid_align(round(3 * 24) + 1), str(f5))

# ---------- grid align sanity ----------
for n, want in [(1, 25), (60, 65), (64, 65), (192, 193), (0, 25)]:
    got = m._grid_align(n)
    check("grid %d -> %d" % (n, want), got == want, str(got))

print()
print("FAILURES:", failures if failures else "none - all %d checks passed" % 33)
sys.exit(1 if failures else 0)
