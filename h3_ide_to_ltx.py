"""
h3_ide_to_ltx - from-scratch ComfyUI custom node (pure stdlib, no torch).

Takes ONE H3 Prompt IDE prompt (Bob's IDE grammar, the same grammar
h3_shot_splitter parses) and converts it into JoyLTX / LTX-2.5 prompt
forms, so the IDE a writer already maintains drives the LTX lane:

    [SCENE] ...                 -> stated once, shared by every shot
    [REFERENCE IMAGES]          -> <Picture N> tokens stripped; the
                                   picture descriptions become plain
                                   "The opening image shows ..." prose
                                   (LTX takes image refs via the
                                   sampler's start_image/ref_inputs,
                                   not via text tokens)
    [Length] 30 seconds         -> per-shot frame budget (8n+1 grid)
    [SHOT DESCRIPTION]
      [Shot N] At MM:SS.mmm, .. -> per-shot beats; the shot's span
                                   (its timestamp to the next shot's
                                   timestamp) sets frames_per_shot
                                   from the LONGEST span so no shot
                                   truncates
    [AUDIO] ...                 -> kept as prose - LTX-2.5 (JoyAI-Echo)
                                   generates voice and ambience from
                                   the prompt itself, so the audio
                                   section is appended to each shot

Outputs:
  ltx_prompt      one condensed single-take prompt (scene once, beats
                  joined with ltx_shot_label) - for the Take canvas or
                  inspection
  shots_json      {"prompts": [...]} ready for JoyLTX_Multishot.prompts
                  (each item self-contained: scene + beat + audio)
  frames_per_shot 8n+1 frames at fps from the longest shot span, or the
                  manual override widget when > 0
  info            parse report

Degenerate cases never error: no [Shot N] blocks -> one shot (the whole
cleaned text); no [Length] -> 193-frame default. Everything the H3 lane
needs and LTX does not understand (timestamps, <Picture>/<Audio> tokens,
length tags, IDE field labels) is stripped or rewritten.

ASCII-clean on purpose (no em-dashes) so chat/clipboard delivery cannot
mangle the source.
© 2026 Raspberry Productions.
"""

import json
import re

# --- grammar (same as h3_shot_splitter / custom_length) ----------------------

_TAG_RE = re.compile(
    r"[\[\(]\s*Length\s*[\]\)]\s*(\d+(?:\.\d+)?)\s*(frames?|seconds?|[fF]|[sS])\b"
)
_SHOT_RE = re.compile(r"^\s*\[\s*shot\s+(\d+)\s*\]", re.IGNORECASE)
_SECTION_RE = re.compile(r"^\s*\[\s*[A-Z][A-Z0-9 _/&'\-]*\s*\]\s*$")
_AT_TIME_RE = re.compile(
    r"\bat\s+(\d{1,2}:)?(\d{1,2}):(\d{1,2}(?:\.\d{1,3})?)"
    r"|\bat\s+(\d+(?:\.\d+)?)\s*(?:s\b|sec(?:ond)?s?\b)",
    re.IGNORECASE,
)
_AT_INLINE_RE = re.compile(r",?\s*\bat\s+\d[\d:.]*\s*(?:s\b|sec(?:ond)?s?\b)?", re.IGNORECASE)

# IDE writer-field labels the IDE export may leave at the head of the text.
_FIELD_LABEL_RE = re.compile(
    r"^\s*(integrated_multimodal_description|overall_soundscape|"
    r"non_diegetic_music|dialogue|sound_design|music)\s*:?\s*$",
    re.IGNORECASE,
)

# H3 reference tokens LTX does not understand.
_PIC_REF_RE = re.compile(
    r"\s*,?\s*(?:established\s+|set\s+|shown\s+|defined\s+|captured\s+)?"
    r"(?:in|from|of)\s*<\s*(?:picture|video|audio)\s+\d+\s*>",
    re.IGNORECASE,
)
_BARE_TOKEN_RE = re.compile(r"<\s*(?:picture|video|audio)\s+\d+\s*>", re.IGNORECASE)

_PIC_DESC_RE = re.compile(
    r"^\s*<\s*picture\s+(\d+)\s*>\s*[-:\u2014\u2013]\s*(.+)$", re.IGNORECASE)

_LTX_GRID = 8       # LTX-2.5 latent: frames = 8n+1
_LTX_MIN_F = 25     # JoyLTX_Multishot widget minimum
_LTX_MAX_F = 1441   # JoyLTX_Multishot widget maximum
_DEFAULT_F = 193    # pack default (8 s @ 24 fps)


def _grid_align(n):
    """Round frames up to the LTX 8n+1 grid (minimum 25)."""
    n = max(_LTX_MIN_F, int(n))
    n += (1 - n % _LTX_GRID) % _LTX_GRID
    return min(_LTX_MAX_F, n)


def _parse_at_time(line):
    m = _AT_TIME_RE.search(line)
    if m is None:
        return 0.0
    if m.group(4) is not None:
        return float(m.group(4))
    hours = float(m.group(1)[:-1]) if m.group(1) else 0.0
    return hours * 3600.0 + float(m.group(2)) * 60.0 + float(m.group(3))


def _clean_prose(text):
    """Strip H3-only tokens and tidy whitespace in one piece of prose."""
    t = _PIC_REF_RE.sub("", text or "")
    t = _BARE_TOKEN_RE.sub("", t)
    t = _AT_INLINE_RE.sub("", t)      # trailing 'At 00:02.500' on beat headers
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r",\s*\.", ".", t)      # residue from token removal
    t = re.sub(r",\s*,", ",", t)
    t = re.sub(r"\.\s*,", ".", t)
    return t.strip()


def _condense(lines):
    """Non-empty stripped lines of a block."""
    return [l.strip() for l in (lines or []) if l.strip()]


class _Parsed:
    __slots__ = ("scene", "ref_descs", "directives", "shots", "audio",
                 "total_seconds", "warnings")

    def __init__(self):
        self.scene = []          # SCENE body lines
        self.ref_descs = []      # [(n, description)] from REFERENCE IMAGES
        self.directives = []     # non-shot lines in SHOT DESCRIPTION
        self.shots = []          # [(number, start_seconds, text_lines)]
        self.audio = []          # AUDIO body lines
        self.total_seconds = 0.0
        self.warnings = []


def _parse(script):
    """Split the IDE text into its sections and shot blocks."""
    p = _Parsed()
    lines = (script or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")

    m = _TAG_RE.search(script or "")
    if m:
        val = float(m.group(1))
        unit = m.group(2).lower()
        p.total_seconds = val * 24.0 if unit.startswith("f") else val

    section = None
    cur_shot = None
    for raw in lines:
        line = raw.rstrip()
        if _FIELD_LABEL_RE.match(line):
            continue
        if _TAG_RE.search(line) and _SECTION_RE.match(line) is None:
            # the [Length] N seconds line: consumed by the tag parse,
            # never filed into a section body
            continue
        if _SECTION_RE.match(line):
            name = line.strip()[1:-1].strip().upper()
            section = name
            cur_shot = None
            continue
        if _SHOT_RE.match(line):
            # a shot header can be its own line or carry the beat text
            body = _SHOT_RE.sub("", line, count=1).strip()
            cur_shot = (len(p.shots) + 1, _parse_at_time(line), [])
            p.shots.append(cur_shot)
            if body:
                cur_shot[2].append(_AT_TIME_RE.sub("", body, count=1).strip())
            continue
        # normal line: file it under the current section
        if section == "SCENE":
            p.scene.append(line.strip())
        elif section == "REFERENCE IMAGES":
            dm = _PIC_DESC_RE.match(line)
            if dm:
                p.ref_descs.append((int(dm.group(1)), dm.group(2).strip()))
        elif section == "SHOT DESCRIPTION":
            if cur_shot is not None:
                cur_shot[2].append(line.strip())
            elif line.strip():
                p.directives.append(line.strip())
        elif section == "AUDIO":
            p.audio.append(line.strip())
        else:
            # text before any section header (rare): treat as scene
            if line.strip():
                p.scene.append(line.strip())
                if section is None:
                    p.warnings.append("text found before the first [SECTION] header; kept as scene")
    # drop empty trailing/leading lines from shots
    for _n, _t, body in p.shots:
        while body and not body[-1]:
            body.pop()
        while body and not body[0]:
            body.pop(0)
    return p


def _spans(p):
    """[(start, end)] seconds for each shot (nominal, from timestamps)."""
    out = []
    n = len(p.shots)
    for i, (num, start, _body) in enumerate(p.shots):
        if i + 1 < n:
            end = p.shots[i + 1][1]
        elif p.total_seconds:
            end = p.total_seconds
        else:
            end = start + 3.0     # single/last shot, no length tag: 3 s
        if end <= start:
            end = start + 1.0
            p.warnings.append("shot %d: next timestamp is not later; using a 1 s span" % num)
        out.append((start, end))
    return out


def _build(p, ltx_shot_label, fps, frames_override):
    scene_bits = _condense(p.scene)
    scene = " ".join(scene_bits)

    # picture descriptions -> plain prose (the actual image is wired
    # separately; this keeps the composition words)
    ref_bits = []
    for _n, desc in p.ref_descs:
        ref_bits.append(_clean_prose(desc))
    ref_sentence = ""
    if ref_bits:
        ref_sentence = "The opening image shows " + \
            " and ".join(ref_bits) + "."

    dir_sentence = " ".join(_condense(p.directives))

    audio_bits = [_clean_prose(a) for a in _condense(p.audio)]
    audio_para = ""
    if audio_bits:
        audio_para = "Audio: " + ". ".join(audio_bits) + "."
        audio_para = audio_para.replace("..", ".")

    # per-shot prompts (self-contained: scene + beat + audio)
    shots = []
    for num, _start, body in p.shots:
        beat = _clean_prose(" ".join(_condense(body)))
        parts = [scene, ref_sentence, beat, dir_sentence, audio_para]
        shots.append(re.sub(r"\s{2,}", " ", " ".join(x for x in parts if x)).strip())

    # single-take prompt: scene once, beats joined with the label
    label = (ltx_shot_label or "").strip()
    joined = ""
    for i, (num, _start, body) in enumerate(p.shots):
        beat = _clean_prose(" ".join(_condense(body)))
        if i == 0:
            joined = beat
        elif label:
            if (beat[:1].isupper() and not beat[:2].isupper()
                    and not beat.startswith(('"', "'", "\u201c", "\u2018"))):
                beat = beat[0].lower() + beat[1:]
            joined = joined + " " + label + " " + beat
        else:
            joined = joined + " " + beat
    single = " ".join(x for x in
                      (scene, ref_sentence, joined, dir_sentence, audio_para)
                      if x)
    single = re.sub(r"\s{2,}", " ", single).strip()

    # frames per shot: longest nominal span, 8n+1 grid
    if frames_override and frames_override > 0:
        fps_out = int(frames_override)
        frames_note = "manual override"
    else:
        sp = _spans(p)
        longest = max((e - s) for s, e in sp) if sp else 0.0
        if longest <= 0:
            longest = p.total_seconds or float(_DEFAULT_F - 1) / 24.0
        fps_out = _grid_align(round(longest * fps) + 1)
        frames_note = "longest shot span %.2f s" % longest

    return single, shots, fps_out, frames_note, p


class H3IdeToLtx:
    """H3 Prompt IDE text -> JoyLTX / LTX-2.5 prompt forms."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "script": ("STRING", {
                    "multiline": True, "default": "",
                    "tooltip": "The H3 Prompt IDE output (same grammar as the "
                               "shot splitter: [SCENE], [REFERENCE IMAGES], "
                               "[Length], [SHOT DESCRIPTION] with [Shot N] At "
                               "MM:SS.mmm blocks, [AUDIO])."}),
            },
            "optional": {
                "ltx_shot_label": ("STRING", {
                    "default": "Then, without moving the camera,",
                    "tooltip": "Joins the per-shot beats in the single-take "
                               "ltx_prompt. LTX-2.5 decides its own cut "
                               "points; for hard cuts try 'Cut to:'."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 12.0, "max": 60.0,
                                  "step": 1.0}),
                "frames_per_shot": ("INT", {
                    "default": 0, "min": 0, "max": 1441, "step": 8,
                    "tooltip": "0 = auto: the LONGEST [Shot] span on the IDE "
                               "timeline, rounded up to the LTX 8n+1 grid. "
                               "Set > 0 to force every shot to a fixed length."}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "INT", "STRING")
    RETURN_NAMES = ("ltx_prompt", "shots_json", "frames_per_shot", "info")
    FUNCTION = "convert"
    CATEGORY = "JoyLTX"
    DESCRIPTION = ("Convert an H3 Prompt IDE prompt into JoyLTX / LTX-2.5 "
                   "forms: one single-take prompt, a per-shot prompts JSON "
                   "for the Multishot sampler, and the per-shot frame count.")

    def convert(self, script, ltx_shot_label="Then, without moving the camera,",
                fps=24.0, frames_per_shot=0):
        p = _parse(script)
        single, shots, fps_out, frames_note, p2 = _build(
            p, ltx_shot_label, fps, frames_per_shot)
        if not p2.shots:
            # degenerate: whole cleaned text as the one shot
            cleaned = _clean_prose("\n".join(
                p2.scene + p2.directives + p2.audio))
            shots = [cleaned]
            single = cleaned
            p2.warnings.append("no [Shot N] blocks: whole text is one shot")

        shots_json = json.dumps({"prompts": shots})

        info_lines = [
            "shots: %d" % len(shots),
            "scene block: %s" % ("%d chars" % len(" ".join(p2.scene))
                                  if p2.scene else "not found"),
            "length tag: %s" % ("%g s" % p2.total_seconds
                                if p2.total_seconds else "not found"),
            "frames_per_shot: %d (%s, fps %g)" % (fps_out, frames_note, fps),
            "per-shot prompt chars: %s" % ", ".join(str(len(s)) for s in shots),
            "single-take prompt: %d chars" % len(single),
        ]
        for i, (num, start, _b) in enumerate(p2.shots):
            end = _spans(p2)[i][1] if p2.shots else 0
            info_lines.append("  shot %d: %06.2f s - %06.2f s" % (num, start, end))
        info_lines.extend("WARNING: " + w for w in p2.warnings)

        print("[H3IdeToLtx] " + " | ".join(info_lines[:4]), flush=True)
        return (single, shots_json, fps_out, "\n".join(info_lines))


NODE_CLASS_MAPPINGS = {"H3IdeToLtx": H3IdeToLtx}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3IdeToLtx": "H3 IDE -> JoyLTX (LTX prompt + shots + frames)"}
