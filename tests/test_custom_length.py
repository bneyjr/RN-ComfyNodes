"""Unit tests for custom_length node logic (no ComfyUI needed — node imports stdlib only)."""
import importlib.util
import os
import sys

_NODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "custom_length.py")
spec = importlib.util.spec_from_file_location("custom_length", os.path.normpath(_NODE))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

failures = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name} {detail}")
    if not cond:
        failures.append(name)


# --- schema sanity ---
it = mod.CustomLength.INPUT_TYPES()
check("string is required + forceInput socket", "string" in it.get("required", {}) and it["required"]["string"][1].get("forceInput") is True)
check("align is an OPTIONAL dropdown", "align" in it.get("optional", {}))
check("align options == presets", it["optional"]["align"][0] == list(mod._ALIGN_PRESETS.keys()), str(it["optional"]["align"][0]))
check("align default 'none'", it["optional"]["align"][1].get("default") == "none")
check("fps is an OPTIONAL input", "fps" in it.get("optional", {}))
check("fps widget default == 24.0", it["optional"]["fps"][1]["default"] == 24.0)
check("RETURN_TYPES == (STRING, FLOAT, INT, INT)", tuple(mod.CustomLength.RETURN_TYPES) == ("STRING", "FLOAT", "INT", "INT"), str(mod.CustomLength.RETURN_TYPES))
check("RETURN_NAMES == (string, seconds, frames, frames_raw)", tuple(mod.CustomLength.RETURN_NAMES) == ("string", "seconds", "frames", "frames_raw"))
check("NODE_CLASS_MAPPINGS registers CustomLength", "CustomLength" in mod.NODE_CLASS_MAPPINGS)
check("FUNCTION 'run' exists", callable(getattr(mod.CustomLength, mod.CustomLength.FUNCTION, None)))

run = mod.CustomLength().run

# --- baseline: align none (default) ---
s = "A cinematic alley shot. [Length] 7.2S Snow falling softly."
out = run(s, 24.0)
check("none: string passthrough identical", out[0] == s)
check("none: 7.2S @24 -> (7.2, 173, 173)", out[1:] == (7.2, 173, 173), f"got {out[1:]}")
out = run("Moscow meeting. (Length) 256 F Whispered dialogue.", 24.0)
check("none: 256 F @24 -> (10.6667, 256, 256)", abs(out[1] - 256 / 24) < 1e-9 and out[2] == 256 and out[3] == 256, f"got {out[1:]}")

# --- H3 preset (must reproduce the proven ComfyMathExpression exactly) ---
out = run("[Length] 7.2S", 24.0, "H3 (MiniMax)")
check("H3: 7.2S @24 -> (7.2, 175, 173)", out == ("[Length] 7.2S", 7.2, 175, 173), f"got {out[1:]}")
out = run("(Length) 216 F", 24.0, "H3 (MiniMax)")
check("H3: 216 F @24 -> (9.0, 226, 216)", out == ("(Length) 216 F", 9.0, 226, 216), f"got {out[1:]}")
out = run("(Length) 256 F", 24.0, "H3 (MiniMax)")
check("H3: 256 F @24 -> (10.6667, 260, 256)", abs(out[1] - 256 / 24) < 1e-9 and out[2] == 260 and out[3] == 256, f"got {out[1:]}")
out = run("[Length] 3.5S", 32.0, "H3 (MiniMax)")
check("H3: 3.5S @32 -> raw 112, aligned 124", out[2] == 124 and out[3] == 112, f"got {out[1:]}")
out = run("(Length) 3 F", 24.0, "H3 (MiniMax)")
check("H3 floor: 3 F -> max(5,3)=5 -> frames 5", out[2] == 5 and out[3] == 3, f"got {out[1:]}")
check("H3: seconds stays exact (unpadded)", abs(run("[Length] 7.2S", 24.0, "H3 (MiniMax)")[1] - 7.2) < 1e-9)

# --- LTX preset (8k+1) ---
out = run("(Length) 216 F", 24.0, "LTX")
check("LTX: 216 F -> 8k+1 -> 217", out[2] == 217 and out[3] == 216, f"got {out[1:]}")
out = run("(Length) 5 F", 24.0, "LTX")
check("LTX floor: 5 F -> 9", out[2] == 9 and out[3] == 5, f"got {out[1:]}")

# --- Wan / Hunyuan presets (4k+1) ---
out = run("(Length) 10 F", 24.0, "Wan 2.x")
check("Wan: 10 F -> 4k+1 -> 13", out[2] == 13 and out[3] == 10, f"got {out[1:]}")
out = run("(Length) 10 F", 24.0, "HunyuanVideo")
check("Hunyuan: 10 F -> 4k+1 -> 13", out[2] == 13 and out[3] == 10, f"got {out[1:]}")

# --- align defaults + fps fallback ---
out = run("(Length) 256 F")  # fps omitted AND align omitted
check("fps+align omitted: raw @24", out == ("(Length) 256 F", 256 / 24, 256, 256), f"got {out[1:]}")

# --- syntax tolerance (ANY case: units AND the Length keyword - 2026-12-13 fix) ---
check("no space after ]", run("[Length]5S", 10.0) == ("[Length]5S", 5.0, 50, 50))
check("lowercase unit ok", run("(Length) 10 s", 30.0) == ("(Length) 10 s", 10.0, 300, 300))
check("word unit 'frames'", run("[Length] 172 frames", 24.0) == ("[Length] 172 frames", 172 / 24, 172, 172))
check("word unit 'seconds'", run("[Length] 7.2 seconds", 24.0) == ("[Length] 7.2 seconds", 7.2, 173, 173))
check("word unit singular 'frame'", run("(Length) 300 frame", 25.0) == ("(Length) 300 frame", 12.0, 300, 300))
check("first tag wins", run("[Length] 2S ... [Length] 9S", 10.0)[1] == 2.0)

# --- case-insensitivity regression (2026-12-13: '[Length] 7 Seconds' blew up) ---
check("REGRESSION: '[Length] 7 Seconds' (capital S)", run("[Length] 7 Seconds", 24.0)[1] == 7.0,
      f"got {run('[Length] 7 Seconds', 24.0)[1]}")
for tag, want in [
    ("[Length] 7 SECONDS", 7.0), ("(Length) 7 Second", 7.0),
    ("[LENGTH] 7.2S", 7.2), ("(Length) 7.2 s.", 7.2),
    ("(Length) 256 Frames", 256 / 24), ("(length) 256 FRAMES", 256 / 24),
    ("[length] 7 s", 7.0), ("(Length) 172 Frame", 172 / 24),
]:
    out = run(tag, 24.0)
    check("any-case tag %r -> %s" % (tag, want), abs(out[1] - want) < 1e-9, f"got {out[1]}")
try:
    run("[Length] 172 Frogs", 24.0)
    check("word boundary: '172 Frogs' rejected", False, "(no exception)")
except ValueError:
    check("word boundary: '172 Frogs' rejected", True)

# --- errors ---
for bad_name, bad_fn in [
    ("missing tag raises ValueError", lambda: run("no tag here", 24.0)),
    ("fps=0 raises ValueError", lambda: run("[Length] 5S", 0.0)),
    ("unknown align preset raises ValueError", lambda: run("[Length] 5S", 24.0, "SD 1.5")),
]:
    try:
        bad_fn()
        check(bad_name, False, "(no exception)")
    except ValueError as e:
        check(bad_name, True, f"msg: {str(e)[:55]}...")

print()
if failures:
    print(f"RESULT: {len(failures)} FAILED -> {failures}")
    sys.exit(1)
print("RESULT: all tests passed")
