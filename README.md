# RN-ComfyNodes

A growing collection of custom nodes for [ComfyUI](https://github.com/comfyanonymous/ComfyUI),
built for real production work: 8mm film restoration, AI-video prompt plumbing, and
pipeline-friendly image I/O.

## What's inside

| Module | Nodes | What it does |
|---|---|---|
| [`film_restore.py`](film_restore.py) | FilmDecimate, FilmIlluminationFix, FilmBlobRemove, FilmStabilize, FilmDirtRemove, FilmScratchRemove, FilmBandRemove | Full restoration chain for captured film: duplicate-frame decimation, illumination/flicker fix, persistent-optics-dirt removal, gate-drift stabilization, temporal dirt repair, scratch-line removal, electrical-noise-band removal. |
| [`web/`](web/) | FilmNote | UI companion for film_restore: a Note node with **per-note font size + italic** (stock notes have one global size). |
| [`custom_length.py`](custom_length.py) | CustomLength | Reads a length tag out of prompt text (`[Length] 7.2S`, `(Length) 172 frames`, ...) and outputs exact `seconds` / grid-aligned `frames` for the video node. |
| [`h3_shot_splitter.py`](h3_shot_splitter.py) | H3ShotSplitter | Splits ONE multi-shot MiniMax H3 IDE prompt (`[Length] 30 seconds` + `[Shot N] At MM:SS.mmm` blocks) into per-clip sub-prompts for a chained multi-clip render: ~10 s windows, timestamps re-based, shots in progress carried over, continuation clause injected. |
| [`mm_h3_ref_to_video_socket.py`](mm_h3_ref_to_video_socket.py) | MiniMaxH3ReferenceToVideoSocket | Clone of the stock **MiniMax H3 Reference to Video** node with `prompt` as a wireable STRING socket, plus **absolute `<Picture N>` binding** (tags bind by ref slot number, not position). |
| [`load_image_path_fresh.py`](load_image_path_fresh.py) / [`save_image_fixed_path.py`](save_image_fixed_path.py) | LoadImagePathFresh, SaveImageFixedPath | Load/save image batches at **explicit full paths**: fixed-path saving for watch folders and external pipelines, and cache-safe re-loading that always picks up file changes. |

The repository is **one installable pack** - everything loads together.

## Install

**ComfyUI Manager / Registry** (easiest): search "RN-ComfyNodes" in the Manager's node
browser and install (registry id `rn-comfynodes`).

**Manual**: clone the repo into your `custom_nodes/` directory and restart ComfyUI:
```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/bneyjr/RN-ComfyNodes.git
```
(Windows/ComfyUI Desktop: the default is
`%LOCALAPPDATA%\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI\custom_nodes`.)

Custom nodes load only at boot - **fully restart ComfyUI** after installing.
Verify: right-click the canvas → *Add Node* → the categories
(`film_restore`, `custom_length`, ...).

No extra pip dependencies beyond ComfyUI itself (torch/numpy/PIL).

## Pack notes

### film_restore — captured-film restoration

Built and battle-tested against real 8mm/Super-8 projector captures (camera
filming a ~16-18 fps projector at 48-60 fps). The recommended chain order:

```
Decimate → Illumination Fix → Blob Remove → Stabilize → Band Remove → Dirt Remove → Scratch Remove → save
```

- **Decimate first**: the camera captures every film frame 2-4 times; duplicates
  blind the detection gates downstream. Play the output at the film's true speed
  (16 fps standard-8, 18 fps Super-8).
- **Illumination fix** with `mode=reference`: wire a few blank **leader frames**
  captured with the same setup and the node divides by the *measured*
  illumination field - exact, handles broad gradients. No leader? It falls back
  to an analytic corner-vignette fit.
- Every repair node ships a **mask/field preview output** so you can see exactly
  what was touched before trusting the output.

A ready-to-load example workflow with an embedded install note and a full knob
guide lives at
[`workflows/film_restore_sample_workflow.json`](workflows/film_restore_sample_workflow.json)
(the two FilmNote nodes need `film_restore_note`; delete them and the workflow
still works).

Verified on ComfyUI 0.44.x through 0.47.x, CPU and CUDA (4070 12GB).

### custom_length

Feed prompt text in, get frame-count plumbing out:

```
[Length] 7.2S   →  seconds=7.2, frames=round(7.2*fps)   (aligned per 'align')
[Length] 172 F  →  frames=172
```

`align` snaps `frames` onto the sampler's duration grid - H3 17-frame grid,
LTX `8k+1`, Wan 2.x/HunyuanVideo `4k+1` - so the value you wire into the video
node is always one the model actually supports. The input is a socket (v3), so
it composes: `String → CustomLength → prompt of any video node`.

### mm_h3_ref_socket

Two things the stock node can't do:

1. **`prompt` is a STRING socket** instead of a fixed multiline widget (the stock
   widget cannot be converted to an input), so prompt text can be wired in from
   other nodes - prompt IDEs, boards, string pipelines.
2. **`<Picture N>` binds by ref slot**: `<Picture 4>` always refers to whatever is
   wired to `ref_image_4`, regardless of which other slots are wired. The node
   remaps tags to positional ordinals before tokenizing, so the model still sees
   the contiguous `<Picture 1>..<Picture k>` sequence it was trained on.
   Contiguous wiring behaves identically to stock; dangling tags pass through.

`<Video k>` / `<Audio j>` tags stay positional as in stock. Everything else
(autogrow ref slots, execute semantics) is inherited unchanged. Requires a
ComfyUI build that ships `comfy_extras/nodes_minimax_h3.py`; verified against
0.44.2 and 0.47.1 stock behavior.

### h3_shot_splitter

One long prompt, many chained clips. Wire the IDE's output into N splitters,
one per render branch, `window_index` 1..N:

- Reads the **total timeline** from the `[Length]` tag (same grammar as
  CustomLength) and splits it into windows of about `target_seconds`
  (30 s at target 10 -> 3 x 10.0 s).
- Shot blocks (`[Shot 2] At 00:08.000, ...`) are assigned to the window in
  which they START; a shot still in progress at a cut is carried into the
  next window re-based to `At 00:00.000` so the continuation clip picks the
  action up from the previous clip's last frame.
- Everything else in the prompt (scene, reference images, audio, global
  directives) passes through verbatim - each window is a complete
  IDE-format prompt. The length tag is rewritten to the window length.
- Windows >= 2 get a continuation clause naming `<Picture C>`
  (`continuation_picture`, default 5) - wire the previous clip's last frame
  into that ref slot.
- A prompt no longer than the target passes through **byte-identical**, so
  the same graph still works for single-clip prompts. Out-of-range
  `window_index` -> empty prompt + a loud `info` warning (bypass the branch).

Verified on ComfyUI 0.47.1 (unit + live API + frontend load); example chain
workflow: "H3 Minimax Ref (IDE) Shot Chain" on the render rig's workflow
library.

### path_io

- **SaveImageFixedPath** - writes the input batch to whatever full path you
  give it, same name every run, overwriting by design, so external tools and
  watch folders can rely on a stable filename. Extension from the path
  (`.png` default, `.jpg/.jpeg` → JPEG q95); batches write
  `<name>_00001.ext .. <name>_0000N.ext`.
- **LoadImagePathFresh** - loads from an explicit full path and **re-reads when
  the file bytes change** (`IS_CHANGED` = sha256 of file content), unlike
  path-based loaders that keep serving cached pixels for overwritten files.
  Pairs with SaveImageFixedPath for a zero-click save → reload loop.

## Tests

See [`tests/README.md`](tests/README.md). Unit tests cover the pure node logic
(torch, no GPU needed); a few parts exercise the live ComfyUI runtime and expect
a server/verify container.

## License

GPL-3.0 - see [LICENSE](LICENSE). `mm_h3_ref_socket` embeds and modifies code
from ComfyUI itself (GPL-3.0), and the collection follows suit.
