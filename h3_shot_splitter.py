"""
h3_shot_splitter - from-scratch ComfyUI custom node (pure stdlib, no torch).

Takes ONE long MiniMax H3 IDE prompt that defines several shots on a
timeline and extracts the sub-prompt for a single chained clip ("window")
of a multi-clip render:

  - Reads the total timeline length from the prompt's length tag
    ([Length] 30 seconds / (Length) 750 F - same grammar as CustomLength).
  - Splits the timeline into windows of about `target_seconds` each
    (30 s with a 10 s target -> 3 windows of exactly 10.0 s).
  - Shot blocks (lines starting with "[Shot N]") are assigned to the
    window in which they START (their "At MM:SS.mmm" timestamp). A shot
    still in progress at a window boundary (its nominal end = the next
    shot's start) is ALSO carried into the following window re-based to
    "At 00:00.000", so the continuation clip picks the action up where
    the previous clip's last frame left it.
  - Everything outside the shot blocks (scene, reference images, audio
    sections, global directives between shots) is kept verbatim; the
    length tag is rewritten to the window length; for windows >= 2 a
    continuation clause is injected naming <Picture C> (the previous
    clip's last frame, wired into the continuation ref slot).
  - Single-window case (prompt no longer than the target): the prompt is
    returned BYTE-IDENTICAL, seconds/frames reflect the full tag - the
    node degrades to a passthrough, so short prompts render exactly as
    the un-chained graph did.

Prompt grammar expected (Bob's IDE format):

    [SCENE] ...
    [REFERENCE IMAGES]
    <Picture 2> - ...
    [Length] 30 seconds
    [SHOT DESCRIPTION]
    [Shot 1] At 00:00.000, ...
    [Shot 2] At 00:08.500, ...
    ...
    [AUDIO] ...

Bracket style is loose: "[Shot 3]", "[shot 3]", "[SHOT 3]" all start a
block. Timestamps: "At 00:08.500", "At 0:00:08.5", "At 8 seconds",
"At 8.5 s"; a block with no readable time starts at 00:00.000.

Wire one splitter per render branch, window_index = 1..N, all fed from
the same prompt source. An out-of-range window_index returns an EMPTY
prompt (with a loud warning in info) rather than guessing - check the
info preview and bypass extra branches.

ASCII-clean on purpose (no em-dashes) so chat/clipboard delivery
cannot mangle the source.
© 2026 Raspberry Productions.
"""

import math
import re

# Same grammar as custom_length._TAG_RE.
_TAG_RE = re.compile(
    r"[\[\(]\s*Length\s*[\]\)]\s*(\d+(?:\.\d+)?)\s*(frames?|seconds?|[fF]|[sS])\b"
)

# A shot block header: "[Shot 1]", "[shot 12]" (case-insensitive).
_SHOT_RE = re.compile(r"^\s*\[\s*shot\s+(\d+)\s*\]", re.IGNORECASE)

# A "section" header line: ALL-CAPS words in brackets, e.g. [SCENE],
# [REFERENCE IMAGES], [SHOT DESCRIPTION], [AUDIO]. "[Shot 2]" does NOT
# match (lowercase word "shot" + digits).
_SECTION_RE = re.compile(r"^\s*\[\s*[A-Z][A-Z0-9 _/&'\-]*\s*\]\s*$")

# A timestamp on a shot header line: "At 00:08.500" / "At 0:00:08.5" /
# "At 8 seconds" / "At 8.5 s" (case-insensitive, first match wins).
_AT_TIME_RE = re.compile(
    r"\bat\s+(\d{1,2}:)?(\d{1,2}):(\d{1,2}(?:\.\d{1,3})?)"
    r"|\bat\s+(\d+(?:\.\d+)?)\s*(?:s\b|sec(?:ond)?s?\b)",
    re.IGNORECASE,
)

# H3 REF2V frame grid (same preset as custom_length): n % 17 == 5, min 5.
_GRID, _OFFSET, _FLOOR = 17, 5, 5

_EPS = 1e-6


def _grid_align(n):
    """Round frames up to the H3 17k+5 grid (n % 17 == 5, minimum 5)."""
    n = max(_FLOOR, int(n))
    return n + ((_OFFSET - n % _GRID) % _GRID)


def _parse_at_time(line):
    """Seconds value of the first 'At <time>' on a shot header line (default 0)."""
    m = _AT_TIME_RE.search(line)
    if m is None:
        return 0.0
    if m.group(4) is not None:  # plain seconds form
        return float(m.group(4))
    hours = float(m.group(1)[:-1]) if m.group(1) else 0.0
    minutes = float(m.group(2))
    seconds = float(m.group(3))
    return hours * 3600.0 + minutes * 60.0 + seconds


def _format_at(sec):
    """Render seconds in Bob's IDE style: 'At 00:08.500' (MM:SS.mmm)."""
    sec = max(0.0, sec)
    minutes = int(sec // 60)
    rem = sec - minutes * 60.0
    return "At {:02d}:{:06.3f}".format(minutes, rem)


def _rebase_header_time(line, new_sec):
    """Replace the first 'At <time>' on a shot header line with a new time."""
    return _AT_TIME_RE.sub(_format_at(new_sec), line, count=1)


def _split_lines(text):
    """Split into lines, remembering the line ending so we can rejoin exactly."""
    eol = "\r\n" if "\r\n" in text else "\n"
    return text.split(eol), eol


def _find_shot_blocks(lines):
    """Yield (start_idx, num, header_time_sec, end_idx) per shot block.

    A block runs from its header line to the first blank line, the next
    shot header, or the next all-caps [SECTION] header - whichever comes
    first (shot paragraphs are blank-line delimited; prose paragraphs
    between shots are GLOBAL directives and must not join a block).
    """
    blocks = []
    for i, line in enumerate(lines):
        m = _SHOT_RE.match(line)
        if not m:
            continue
        end = len(lines)
        for j in range(i + 1, len(lines)):
            lj = lines[j]
            if _SHOT_RE.match(lj) or _SECTION_RE.match(lj) or lj.strip() == "":
                end = j
                break
        blocks.append((i, int(m.group(1)), _parse_at_time(line), end))
    return blocks


def _parse_length(text, fps):
    """Return (total_seconds, match_object) from the length tag; (None, None) if absent."""
    m = _TAG_RE.search(text)
    if m is None:
        return None, None
    value = float(m.group(1))
    unit = m.group(2).lower()
    if unit.startswith("s"):
        return value, m
    frames = int(round(value))
    return frames / float(fps), m


def plan_windows(total_seconds, target_seconds):
    """Number of windows and the exact per-window length."""
    if total_seconds is None or total_seconds <= 0:
        return 1, 0.0
    if target_seconds is None or target_seconds <= 0:
        raise ValueError("h3_shot_splitter: target_seconds must be > 0")
    n = max(1, int(math.ceil(total_seconds / target_seconds - _EPS)))
    return n, total_seconds / n


def build_window_prompt(prompt, window_index, target_seconds,
                        continuation_picture, fps):
    """Core splitter. Returns (window_prompt, seconds, frames, total_windows, info).

    window_index is 1-based. Out-of-range -> empty prompt + loud info warning.
    Single-window -> prompt returned byte-identical.
    """
    if prompt is None:
        prompt = ""
    lines, eol = _split_lines(prompt)
    total_seconds, tag_match = _parse_length(prompt, fps)
    if total_seconds is None:
        raise ValueError(
            "h3_shot_splitter: no length tag found in the prompt. Expected a "
            "tag like '[Length] 30 seconds' or '(Length) 750 F' giving the "
            "total timeline length."
        )

    blocks = _find_shot_blocks(lines)
    shots = []
    for bi, (start_idx, num, t_start, end_idx) in enumerate(blocks):
        t_end = blocks[bi + 1][2] if bi + 1 < len(blocks) else (
            total_seconds if total_seconds else t_start)
        shots.append({"num": num, "start": start_idx, "end": end_idx,
                      "t_start": t_start, "t_end": t_end})

    n_windows, seg = plan_windows(total_seconds, target_seconds)

    # ---- out of range: no guessing -------------------------------------
    if window_index > n_windows:
        info = (
            "OUT OF RANGE: window_index {} but this prompt splits into {} "
            "window(s) of {:.3f}s (total {:.3f}s). Output prompt is EMPTY - "
            "bypass this branch or lower the index."
        ).format(window_index, n_windows, seg or 0.0, total_seconds or 0.0)
        return "", 0.0, _grid_align(1), n_windows, info

    # ---- single window: byte-identical passthrough ---------------------
    if n_windows == 1:
        frames = _grid_align(round((total_seconds or 0.0) * fps))
        info = (
            "Single window: total {:.3f}s <= target {:.3f}s. Prompt passed "
            "through UNCHANGED (no split, no continuation clause). Frames {}."
        ).format(total_seconds or 0.0, target_seconds, frames)
        return prompt, float(total_seconds or 0.0), frames, 1, info

    # ---- multi-window: cut, rebase, inject ------------------------------
    k = window_index - 1
    t0 = k * seg

    keep, spill = [], []
    for s in shots:
        s_start = min(s["t_start"], total_seconds - _EPS)
        s_end = min(max(s["t_end"], s_start + _EPS), total_seconds)
        if t0 - _EPS <= s_start < t0 + seg - _EPS:
            keep.append((s, max(0.0, s_start - t0)))          # starts here
        elif s_start < t0 - _EPS and s_end > t0 + _EPS:
            spill.append((s, 0.0))                            # in progress at cut

    # Region: first shot header .. end of last kept block's section.
    region_start = min((s["start"] for s, _t in keep + spill), default=None)
    if region_start is None:
        # No shots land in this window: keep directives, warn.
        info = (
            "Window {}/{}: NO shot blocks start in {:.3f}s..{:.3f}s. Prompt "
            "keeps scene/directives only - check your [Shot N] timestamps."
        ).format(window_index, n_windows, t0, t0 + seg)
        return prompt, float(seg), _grid_align(round(seg * fps)), n_windows, info

    kept_starts = {s["start"]: t for s, t in keep}
    kept_ids = {id(s) for s, _t in keep + spill}
    drop_set = set()
    for s in shots:
        if id(s) not in kept_ids:
            drop_set.update(range(s["start"], s["end"]))

    out = []
    for i, line in enumerate(lines):
        if i in drop_set:
            continue
        if i in kept_starts:
            out.append(_rebase_header_time(line, kept_starts[i]))
            continue
        out.append(line)

    # Spillover copies (action in progress at the cut) go right after the
    # [SHOT DESCRIPTION] header if present, else before the first kept shot.
    if spill:
        insert_at = None
        for i, line in enumerate(out):
            if re.match(r"^\s*\[\s*SHOT\s+DESCRIPTION\s*\]\s*$", line, re.IGNORECASE):
                insert_at = i + 1
                break
        if insert_at is None:
            # First surviving shot header line in the rebuilt output.
            insert_at = next((j for j, line in enumerate(out)
                              if _SHOT_RE.match(line)), 0)
        chunk = []
        for s, t_new in spill:
            for i in range(s["start"], s["end"]):
                line = lines[i]
                chunk.append(_rebase_header_time(line, t_new)
                             if i == s["start"] else line)
            chunk.append("")
        out[insert_at:insert_at] = chunk

    # Continuation clause for windows >= 2: before the [SHOT DESCRIPTION]
    # header (tail of [REFERENCE IMAGES]), or before the first shot line.
    if window_index >= 2:
        cont_line = (
            "<Picture {}> - Exact starting frame of this clip: the final "
            "frame of the previous part. The scene continues seamlessly "
            "from this frame; keep composition, wardrobe, lighting and "
            "motion consistent with it."
        ).format(continuation_picture)
        insert_at = None
        for i, line in enumerate(out):
            if re.match(r"^\s*\[\s*SHOT\s+DESCRIPTION\s*\]\s*$", line, re.IGNORECASE):
                insert_at = i
                break
        if insert_at is None:
            insert_at = next((j for j, line in enumerate(out)
                             if _SHOT_RE.match(line)), len(out))
        out[insert_at:insert_at] = [cont_line, ""]

    window_prompt = eol.join(out)

    # Rewrite the length tag to this window's length. The tag's original
    # string offsets are stale after the line surgery above, so rewrite it
    # on the rebuilt text directly.
    frames = _grid_align(round(seg * fps))
    unit = tag_match.group(2).lower() if tag_match else "seconds"
    if unit.startswith("s"):
        new_val = "{:.2f} seconds".format(seg)
    else:
        new_val = "{} frames".format(frames)
    if tag_match and tag_match.group(0).lstrip()[0] == "(":
        new_tag = "(Length) {}".format(new_val)
    else:
        new_tag = "[Length] {}".format(new_val)
    window_prompt = _TAG_RE.sub(new_tag, window_prompt, count=1)

    info_lines = [
        "H3 Shot Splitter - window {}/{} of {:.3f}s total, {:.3f}s each (target {:.3f}s).".format(
            window_index, n_windows, total_seconds, seg, target_seconds),
        "This window covers {:.3f}s..{:.3f}s of the timeline; length tag rewritten to {}.".format(
            t0, t0 + seg, new_val),
        "Shots starting here: {}.".format(", ".join(
            "[Shot {}] -> {}".format(s["num"], _format_at(t)) for s, t in keep) or "(none)"),
        "Carried over (in progress at the cut, re-based to 00:00.000): {}.".format(
            ", ".join("[Shot {}]".format(s["num"]) for s, _t in spill) or "(none)"),
        "Frames {} (H3 17k+5 grid).{}".format(
            frames, " Continuation clause injected for <Picture {}>.".format(
                continuation_picture) if window_index >= 2 else ""),
    ]
    info = eol.join(info_lines)
    return window_prompt, float(seg), frames, n_windows, info


class H3ShotSplitter:
    """Split one multi-shot H3 IDE prompt into chained per-clip sub-prompts."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": (
                            "The full multi-shot prompt from the IDE (H3PromptIDE "
                            "or any STRING source). Contains a [Length] tag and "
                            "[Shot N] At MM:SS.mmm blocks."
                        ),
                    },
                ),
                "window_index": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "tooltip": (
                            "Which chained clip this node extracts: 1 = first clip. "
                            "Wire one splitter per render branch with index 1..N."
                        ),
                    },
                ),
                "target_seconds": (
                    "FLOAT",
                    {
                        "default": 10.0,
                        "min": 1.0,
                        "step": 0.5,
                        "tooltip": (
                            "Target clip length in seconds. The timeline is split into "
                            "windows of about this length (30s at target 10 -> 3 x 10s)."
                        ),
                    },
                ),
            },
            "optional": {
                "continuation_picture": (
                    "INT",
                    {
                        "default": 5,
                        "min": 1,
                        "tooltip": (
                            "<Picture N> index the continuation clause names for "
                            "windows >= 2. Must match the ref slot the previous "
                            "clip's last frame is wired into (default: Picture 5)."
                        ),
                    },
                ),
                "fps": (
                    "FLOAT",
                    {
                        "default": 24.0,
                        "min": 0.1,
                        "step": 0.01,
                        "tooltip": "Frame rate for seconds<->frames conversion.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "FLOAT", "INT", "INT", "STRING")
    RETURN_NAMES = ("prompt", "seconds", "frames", "total_windows", "info")
    FUNCTION = "run"
    CATEGORY = "H3 Shot Chain"
    DESCRIPTION = (
        "Extract one chained clip's sub-prompt from a single multi-shot H3 IDE "
        "prompt. Reads the [Length] tag, splits the timeline into windows of about "
        "target_seconds, keeps shot blocks by their 'At' timestamps (a shot in "
        "progress at a cut carries over re-based to 00:00.000), rewrites the length "
        "tag, and injects a continuation clause for windows >= 2. Short prompts "
        "(<= target) pass through byte-identical. Out-of-range window -> empty prompt."
    )

    def run(self, prompt, window_index, target_seconds,
            continuation_picture=5, fps=24.0):
        if fps is None or fps <= 0:
            raise ValueError("h3_shot_splitter: fps must be > 0")
        return build_window_prompt(prompt, int(window_index),
                                    float(target_seconds),
                                    int(continuation_picture), float(fps))


NODE_CLASS_MAPPINGS = {"H3ShotSplitter": H3ShotSplitter}
NODE_DISPLAY_NAME_MAPPINGS = {"H3ShotSplitter": "H3 Shot Splitter"}
