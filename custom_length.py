"""
custom_length - from-scratch ComfyUI custom node.

Passthrough text node that reads a length tag out of a prompt:

    [Length] 7.2S / (Length) 7.2 seconds -> tag value is in SECONDS (frames = value * fps)
    (Length) 256 F / [Length] 172 frames  -> tag value is in FRAMES  (seconds = value / fps)

Outputs:
    string     - the input text, UNCHANGED (tag stays in so the model reads it)
    seconds    - FLOAT, tagged length in seconds (exact, never padded - music/beat math)
    frames     - INT, frames grid-ALIGNED per the 'align' selector (feed the video node)
    frames_raw - INT, frames with no alignment applied

Align presets (frame-count grids the target model's VAE actually samples):
    none         - raw round(seconds * fps), untouched
    H3 (MiniMax) - MiniMax H3 REF2V: 17-frame grid, anchor 5 (n % 17 == 5), minimum 5
    LTX          - LTX-Video: 8k+1  ((n-1) % 8 == 0), minimum 9
    Wan 2.x      - (n-1) % 4 == 0, minimum 5
    HunyuanVideo - (n-1) % 4 == 0, minimum 5
© 2026 Raspberry Productions.
"""

import re

# Matches "[Length] 7.2S" / "(Length) 256 F" / "[Length] 172 frames" /
# "(Length) 7.2 seconds" - either bracket style, optional whitespace,
# any case for the unit AND the Length word (7 Seconds / 172 FRAMES /
# lowercase all fine). First match wins.
_TAG_RE = re.compile(
    r"[\[\(]\s*Length\s*[\]\)]\s*(\d+(?:\.\d+)?)\s*(frames?|seconds?|[fs])\b",
    re.IGNORECASE,
)

_ALIGN_PRESETS = {
    "none": None,
    "H3 (MiniMax)": {"grid": 17, "offset": 5, "floor": 5},
    "LTX": {"grid": 8, "offset": 1, "floor": 9},
    "Wan 2.x": {"grid": 4, "offset": 1, "floor": 5},
    "HunyuanVideo": {"grid": 4, "offset": 1, "floor": 5},
}


def _grid_align(n, grid, offset, floor):
    """Round n UP to the next frame count that is >= floor and == offset (mod grid)."""
    n = max(floor, n)
    return n + ((offset - n % grid) % grid)


class CustomLength:
    """Passthrough text node: extracts a [Length] tag as seconds + (optionally grid-aligned) frames."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "string": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": "Prompt text containing a length tag: [Length] 7.2S or (Length) 7.2 seconds, (Length) 256 F or [Length] 172 frames. Passed through unchanged.",
                    },
                ),
            },
            "optional": {
                "align": (
                    list(_ALIGN_PRESETS.keys()),
                    {
                        "default": "none",
                        "tooltip": "Grid-align the frames output for the target model's VAE. none = raw frames. H3 = MiniMax H3 REF2V 17-frame grid (n % 17 == 5, min 5). LTX = 8k+1. Wan 2.x / HunyuanVideo = 4k+1. seconds and frames_raw are never padded.",
                    },
                ),
                "fps": (
                    "FLOAT",
                    {
                        "default": 24.0,
                        "min": 0.1,
                        "step": 0.01,
                        "tooltip": "Frame rate used to convert between seconds and frames. Type it here on the node face, or wire a FLOAT frame rate into the fps_in socket to override this value.",
                    },
                ),
                "fps_in": (
                    "FLOAT",
                    {
                        "forceInput": True,
                        "tooltip": "Optional socket: wire a FLOAT frame rate here to override the fps widget. Leave unlinked to use the widget value on the node face.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "FLOAT", "INT", "INT")
    RETURN_NAMES = ("string", "seconds", "frames", "frames_raw")
    FUNCTION = "run"
    CATEGORY = "text"
    DESCRIPTION = (
        "Passthrough text node. Reads the length tag from the input text "
        "([Length] 7.2S / 7.2 seconds = seconds, (Length) 256 F / 172 frames = frames) and outputs the text "
        "unchanged, plus seconds (FLOAT, exact), frames (INT, grid-aligned per the align selector), "
        "and frames_raw (INT, unaligned). Frame rate: set the fps widget on the node face, "
        "or wire a FLOAT into the fps_in socket to override it."
    )

    def run(self, string, fps=24.0, align="none", fps_in=None):
        if fps_in is not None:
            fps = fps_in
        if fps is None or fps <= 0:
            raise ValueError("custom_length: fps must be > 0 (got {!r})".format(fps))
        m = _TAG_RE.search(string)
        if m is None:
            raise ValueError(
                "custom_length: no length tag found in the input text. "
                "Expected a tag like '[Length] 7.2S' (seconds) or '(Length) 256 F' (frames)."
            )
        if align not in _ALIGN_PRESETS:
            raise ValueError(
                "custom_length: unknown align preset {!r} (expected one of: {})".format(
                    align, ", ".join(_ALIGN_PRESETS)
                )
            )
        value = float(m.group(1))
        unit = m.group(2).lower()
        if unit.startswith("s"):  # s / second / seconds
            seconds = value
            frames_raw = int(round(seconds * fps))
        else:
            frames_raw = int(round(value))
            seconds = frames_raw / fps
        preset = _ALIGN_PRESETS[align]
        frames = frames_raw if preset is None else _grid_align(
            frames_raw, preset["grid"], preset["offset"], preset["floor"]
        )
        return (string, seconds, frames, frames_raw)


NODE_CLASS_MAPPINGS = {"CustomLength": CustomLength}
NODE_DISPLAY_NAME_MAPPINGS = {"CustomLength": "Custom Length"}
