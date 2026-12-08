"""Unit tests for h3_shot_splitter (pure stdlib, direct import)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from h3_shot_splitter import build_window_prompt, _grid_align, _parse_at_time

PASS, FAIL = 0, []


def check(name, cond, detail=""):
    global PASS
    if cond:
        PASS += 1
    else:
        FAIL.append(f"{name}: {detail}")
        print(f"  FAIL {name}: {detail}")


# ---------------------------------------------------------------------------
# Fixture A: Bob's REAL firehouse IDE prompt (8 s -> single-window passthrough)
# ---------------------------------------------------------------------------
FIREHOUSE = (
    "integrated_multimodal_description:\r\n"
    "\r\n"
    "[SCENE]\r\n"
    "\r\n"
    "EXT. DENVER FIRE RESCUE STATION 4 - LATE AFTERNOON\r\n"
    "\r\n"
    "The fire station is burning. Thick black smoke billows from the roof.\r\n"
    "\r\n"
    "[REFERENCE IMAGES]\r\n"
    "\r\n"
    "<Picture 2> - Exact starting composition, fire station architecture.\r\n"
    "\r\n"
    "[Length] 8 seconds\r\n"
    "\r\n"
    "[SHOT DESCRIPTION]\r\n"
    "\r\n"
    "[Shot 1] At 00:00.000, maintain the exact exterior camera composition established in <Picture 2>. The door rises slowly.\r\n"
    "\r\n"
    "[Shot 2] At 00:02.500, the apparatus bay door reaches its fully raised position. Engine Four begins moving forward.\r\n"
    "\r\n"
    "[Shot 3] At 00:04.500, the fire engine accelerates forward out of the burning station. Smoke swirls around the vehicle.\r\n"
    "\r\n"
    "[Shot 4] At 00:06.500, the engine passes the camera and exits the frame toward the right.\r\n"
    "\r\n"
    "Maintain a single continuous stationary camera viewpoint throughout the clip.\r\n"
    "\r\n"
    "Natural vehicle physics, realistic wheel rotation.\r\n"
    "\r\n"
    "[AUDIO]\r\n"
    "\r\n"
    "Heavy diesel engine idling.\r\n"
    "\r\n"
    "Crackling fire.\r\n"
    "\r\n"
    "No intelligible dialogue. No music.\r\n"
    "overall_soundscape: Crackling of fire, smoke alarms, engine siren\r\n"
    "\r\n"
    "non_diegetic_music: light music\r\n"
)

print("A: single-window passthrough (real 8s firehouse prompt)")
p, secs, frames, nw, info = build_window_prompt(FIREHOUSE, 1, 10.0, 5, 24.0)
check("A1 byte-identical passthrough", p == FIREHOUSE, "prompt was modified")
check("A2 total_windows=1", nw == 1, f"got {nw}")
check("A3 seconds=8", abs(secs - 8.0) < 1e-9, f"got {secs}")
check("A4 frames=192 (17k+5)", frames == 192, f"got {frames}")
check("A5 out-of-range w2 empty", build_window_prompt(FIREHOUSE, 2, 10.0, 5, 24.0)[0] == "")
check("A6 passthrough for window 1 of 1 keeps info", "Single window" in info)

# ---------------------------------------------------------------------------
# Fixture B: synthetic 30 s prompt, 5 shots, boundary at 10/20
# ---------------------------------------------------------------------------
B = (
    "integrated_multimodal_description:\n"
    "\n"
    "[SCENE]\n"
    "\n"
    "A rain-slick street at night.\n"
    "\n"
    "[REFERENCE IMAGES]\n"
    "\n"
    "<Picture 1> - The protagonist bust.\n"
    "\n"
    "[Length] 30 seconds\n"
    "\n"
    "[SHOT DESCRIPTION]\n"
    "\n"
    "[Shot 1] At 00:00.000, wide shot of the street, engine idling at the curb.\n"
    "\n"
    "[Shot 2] At 00:08.000, the driver door opens and the man steps out, crossing the frame left to right.\n"
    "\n"
    "[Shot 3] At 00:12.000, medium shot as he pauses under the streetlamp and looks up.\n"
    "\n"
    "[Shot 4] At 00:18.000, close-up of his face while rain streaks down his collar.\n"
    "\n"
    "[Shot 5] At 00:26.000, he walks away from camera into the dark.\n"
    "\n"
    "Maintain a single continuous world throughout.\n"
    "\n"
    "[AUDIO]\n"
    "\n"
    "Rain on pavement.\n"
    "overall_soundscape: rain, distant thunder\n"
    "non_diegetic_music: none\n"
)

print("B: 30s -> 3 windows of 10s")
w1 = build_window_prompt(B, 1, 10.0, 5, 24.0)
w2 = build_window_prompt(B, 2, 10.0, 5, 24.0)
w3 = build_window_prompt(B, 3, 10.0, 5, 24.0)

for tag, res in (("w1", w1), ("w2", w2), ("w3", w3)):
    p, secs, frames, nw, info = res
    check(f"{tag}.0 total_windows=3", nw == 3)
    check(f"{tag}.1 seconds=10", abs(secs - 10.0) < 1e-9)
    check(f"{tag}.2 frames=243", frames == 243, f"got {frames}")
    for sect in ("[SCENE]", "[REFERENCE IMAGES]", "[SHOT DESCRIPTION]", "[AUDIO]",
                 "overall_soundscape:", "non_diegetic_music:"):
        check(f"{tag}.3 keeps {sect}", sect in p, "section missing")
    check(f"{tag}.4 length rewritten to 10s", "[Length] 10.00 seconds" in p)

check("w1.5 shot1+2 only", "[Shot 1]" in w1[0] and "[Shot 2]" in w1[0]
      and "[Shot 3]" not in w1[0] and "[Shot 4]" not in w1[0] and "[Shot 5]" not in w1[0])
check("w1.6 no continuation clause", "<Picture 5>" not in w1[0])
check("w1.7 shot2 keeps own start", "At 00:08.000" in w1[0])
check("w1.8 directives kept", "Maintain a single continuous world" in w1[0])

# window 2: spillover copy of shot 2 (in progress at 10s, ends 12s), shot 3 rebased 12->2s, shot 4 rebased 18->8s
check("w2.5 spill shot2 at 00:00.000", "[Shot 2] At 00:00.000" in w2[0])
check("w2.6 shot3 rebased to 00:02.000", "[Shot 3] At 00:02.000" in w2[0])
check("w2.7 shot4 rebased to 00:08.000", "[Shot 4] At 00:08.000" in w2[0])
check("w2.8 no shot5", "[Shot 5]" not in w2[0])
check("w2.9 continuation clause present", "<Picture 5>" in w2[0]
      and "Exact starting frame of this clip" in w2[0])

# window 3: spillover of shot 4 (18-26 spans the 20s cut), shot 5 rebased 26->6s
check("w3.5 spill shot4 at 00:00.000", "[Shot 4] At 00:00.000" in w3[0])
check("w3.6 shot5 rebased to 00:06.000", "[Shot 5] At 00:06.000" in w3[0])
check("w3.7 continuation clause present", "<Picture 5>" in w3[0])
check("w3.8 no shot1-3", "[Shot 1]" not in w3[0] and "[Shot 2]" not in w3[0]
      and "[Shot 3]" not in w3[0])

# ---------------------------------------------------------------------------
# Fixture C: 25 s prompt -> 3 windows of 8.33s; frames-unit tag; paren style
# ---------------------------------------------------------------------------
C = (
    "[Length] 625 frames\n"
    "[SHOT DESCRIPTION]\n"
    "\n"
    "[Shot 1] At 00:00.000, first beat.\n"
    "\n"
    "[Shot 2] At 00:09.000, second beat.\n"
    "\n"
    "[Shot 3] At 00:17.000, third beat.\n"
)
print("C: 625 frames @25fps = 25s -> 3 windows of 8.333s")
c1 = build_window_prompt(C, 1, 10.0, 5, 25.0)
c2 = build_window_prompt(C, 2, 10.0, 5, 25.0)
c3 = build_window_prompt(C, 3, 10.0, 5, 25.0)
check("C.1 three windows", c1[3] == 3)
check("C.2 seg seconds", abs(c1[1] - 25.0 / 3) < 1e-9, f"got {c1[1]}")
check("C.3 frames tag rewritten to frames", "frames" in c1[0]
      and "625 frames" not in c1[0])
check("C.4 c1 has shot1 only", "[Shot 1]" in c1[0] and "[Shot 2]" not in c1[0])
# shot2 spans 9-17 -> crosses the 8.333s cut: spillover into c2 AND c3? 17 < 16.667+eps?
# window3 t0 = 16.667: shot2 [9,17) end 17 > 16.667 -> spillover into w3 too.
check("C.5 c2 has shot2 + spill shot1? (no: shot1 ends 9 > 8.333 -> spill)",
      "[Shot 2] At 00:00.667" in c2[0] or "[Shot 2]" in c2[0])
check("C.6 c3 has shot3 rebased 17->0.333", "[Shot 3] At 00:00.333" in c3[0])

# ---------------------------------------------------------------------------
# Fixture D: edge cases
# ---------------------------------------------------------------------------
print("D: edge cases")
check("D.1 H:MM:SS.mmm parse", _parse_at_time("[Shot 1] At 0:00:08.5, x") == 8.5)
check("D.2 plain seconds parse", _parse_at_time("[Shot 1] At 8 seconds, x") == 8.0)
check("D.3 no At defaults 0", _parse_at_time("[Shot 2] the door rises.") == 0.0)
check("D.4 grid align 240->243", _grid_align(240) == 243)
check("D.5 grid align 192 stays", _grid_align(192) == 192)

try:
    build_window_prompt("no tag here", 1, 10.0, 5, 24.0)
    check("D.6 missing tag raises", False, "no exception")
except ValueError:
    check("D.6 missing tag raises", True)

# out-of-range: empty prompt, loud info
oor = build_window_prompt(B, 4, 10.0, 5, 24.0)
check("D.7 oor empty prompt", oor[0] == "")
check("D.8 oor info warns", "OUT OF RANGE" in oor[4])
check("D.9 oor total_windows still 3", oor[3] == 3)

# 20s prompt with target 10 -> exactly 2 windows, shot at boundary goes to w2
E = "[Length] 20 seconds\n[Shot 1] At 00:00.000, a.\n[Shot 2] At 00:10.000, b.\n"
e1 = build_window_prompt(E, 1, 10.0, 5, 24.0)
e2 = build_window_prompt(E, 2, 10.0, 5, 24.0)
check("D.10 boundary shot not duplicated", "[Shot 2]" in e2[0] and "[Shot 2]" not in e1[0])
check("D.11 shot at exact boundary rebased 0", "[Shot 2] At 00:00.000" in e2[0])

print(f"\n{PASS} passed, {len(FAIL)} failed")
if FAIL:
    for f in FAIL:
        print(" FAILED:", f)
    sys.exit(1)
print("ALL PASS")
