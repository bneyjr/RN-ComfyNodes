# h3_latent_continuation — deep dive

**by Raspberry Productions**

Seamless sequential MiniMax H3 clips for ComfyUI: chain video segments with an
invisible join by pinning the previous clip's **ending latent** at the next
clip's head — no last-frame-as-reference drift.

This is the full documentation for the `rn_h3_latent_continue.py` module
(nodes `H3ChainControls`, `H3ExtractEndingLatent`, `H3SaveEndingLatent`,
`H3LoadEndingLatent`, `H3ContinueFromLatent`, `H3TrimClipHead`,
`H3ChainStatus`). The repo README covers every module briefly; this document
covers this one in depth: the mechanism, every node input and output, the
chain state on disk, the rerun system, and two ready-to-run sample workflows.

The same module also ships as the standalone
[ComfyUI-H3-LatentContinuation](https://github.com/bneyjr/ComfyUI-H3-LatentContinuation)
pack (registry: `comfyui-h3-latent-continuation`); the node file is
byte-identical between the two. If you only want the chain nodes, install
that; if you want the whole collection, install RN-ComfyNodes.

## The problem it solves

The common way to chain H3 clips — decode the last clip's final frame and feed
it back as a reference image — does not actually pin anything. In the H3
reference-to-video path the image is *reference conditioning*: the model
**reconstructs** it every step, so composition, pose, camera and identity
drift across the join and the seam jumps.

This module keeps the **native ending latent** (video + audio) straight off
the sampler, before any VAE decode, and pins it into the next clip's latent
with a zero noise mask. The stock sampler's per-step mask merge (the
`KSamplerX0Inpaint` merge in ComfyUI core) keeps those tokens at their exact
values through every denoise step — verified line-by-line against core — so
the continuation clip opens on the *literal* latent the previous clip ended
on, and the model renders forward from that context.

Two properties make the pin bit-exact rather than approximate:

- The pinned tokens carry `noise_mask = 0`, which the sampler enforces at
  **every** step. It works through plain `KSampler` and
  `SamplerCustomAdvanced` alike (both pass `latent['noise_mask']` through).
- The MiniMax H3 latent `scale_factor` is 1.0, so `process_latent_in` is the
  identity — the latent you save is the latent you get back, no round-trip
  drift.

And because the tail is the raw AV latent, `pin_audio` carries voice and room
tone across the join too, not just the picture.

## The H3 latent grid (why `slices` is not "frames")

MiniMax H3 latents are not one-token-per-frame. The video latent is
`[B, 24, T, H/16, W/16]` where `T = 2 + 5k` tokens decode to `5 + 17k` pixel
frames at 24 fps, and the frames-per-token cycle is `(1, 4, 4, 4, 4)`:

- the **last** token is always **4 pixel frames** (~0.17 s),
- the last **3** tokens are **9 frames** (~0.375 s),
- the last **5** tokens are **17 frames** (~0.71 s).

`H3ExtractEndingLatent.slices` is how many *ending video tokens* to pin.
The audio latent (`[B, 32, 2, T_audio]` @ 40 Hz) is sliced proportionally to
the frames the video tail covers.

A subtle trap the nodes handle for you: recomputing a tail's frame count
from the tail's **own** token count restarts the phase cycle and is wrong (a
1-slice tail of a 37-token clip would compute as 1 frame instead of 4). The
extractor stores the source-aligned `token_frames` pattern in the tail
metadata and every consumer reads that, so trim counts are always exact.
This is also why you should always extract via `H3ExtractEndingLatent` rather
than hand-editing tail files: a tail without extractor metadata loses the
source grid alignment.

## The nodes

### H3ExtractEndingLatent

Slices the ending latent off the sampler's LATENT output, before any VAE
decode, preserving the source-aligned frame-grid metadata.

| Input | Type | Default | Notes |
|---|---|---|---|
| `latent` | LATENT | — | The sampler output. |
| `slices` | INT (1–32) | 1 | Ending video tokens to extract. 3 = 9 frames (production), 5 = 17 frames. |

Outputs: `tail` (LATENT), `pixel_frames` (INT — the exact number of replayed
frames this tail decodes to; wire into the trim path), `info` (STRING).

### H3SaveEndingLatent

Persists the tail to `output/H3_LATENTS/` as safetensors — raw tensors plus
grid metadata, no decode, no re-encode. This is an output node.

| Input | Type | Default | Notes |
|---|---|---|---|
| `latent` | LATENT | — | The tail from `H3ExtractEndingLatent`. |
| `filename` | STRING | `h3_tail` | Chain id / base name. |
| `overwrite` | BOOLEAN | False | Fixed-name mode: same file every run, previous kept as `.bak`. |
| `update_head` | BOOLEAN | False | Checkpoint-chain mode (takes precedence over `overwrite`): archive as `name_001, _002, ...`, roll `name.head`, append `name.journal`, write `name.lineage`. |

Outputs: `file` (STRING — relative path of what was written; wire into
`H3ChainStatus.saved_file`), `tail` (LATENT passthrough).

A tail saved without extractor metadata gets a loud console warning and a
guessed grid phase — always extract first.

### H3LoadEndingLatent

Loads a tail back. Fixed-file mode, or **chain mode**: `chain_name` follows
the `name.head` pointer, resolved at **execution** time (so a queued
sequence self-chains even when you queue clip N+1 while clip N is still
rendering).

| Input | Type | Default | Notes |
|---|---|---|---|
| `latent_file` | combo | — | Fixed-file mode. The dropdown is read at page load: F5 to see a file saved after that, or use chain mode, which reads the directory at run time. |
| `allow_missing` | BOOLEAN | False | First-run mode: when no tail/checkpoint exists yet, emit an **empty** tail instead of failing. Clip 1 renders fresh and seeds its own checkpoint. |
| `chain_name` | STRING | "" | Chain mode: load through the head pointer. Empty = fixed-file behavior. |
| `start_at` | INT (0+) | 0 | 0 = follow the head (normal chaining). N > 0 = pin to checkpoint N (partial-rerun). |
| `start_after_clip` | INT (0+) | 0 | Rerun by **clip number**: continue from the ending of clip N via the `.lineage` file. Takes precedence over `start_at`. Older chains bootstrap their lineage from the journal automatically. |

Outputs: `tail` (LATENT — empty with `allow_missing` on a virgin chain),
`info` (STRING).

Chain-mode loads bust the output cache **unconditionally** and always
journal a `LOAD` line, so the chain never silently reuses a stale tail (see
version history below). A missing **explicit** checkpoint fails loudly; a
missing head on a fresh chain follows `allow_missing`.

### H3ContinueFromLatent

Pins the tail at the head of the fresh clip's latent and outputs the zero
noise mask that protects it every sampler step.

| Input | Type | Default | Notes |
|---|---|---|---|
| `latent` | LATENT | — | Fresh empty AV latent for the continuation clip (from the conditioning node) — defines canvas and duration. |
| `tail` | LATENT | — | From `H3LoadEndingLatent` / `H3ExtractEndingLatent`. |
| `pin_audio` | BOOLEAN | True | Carry voice / room tone across the join. Off = clip B starts with fresh audio (clean beat cut). |
| `use_tail` | BOOLEAN | True | **The chain switch.** True = continue; False = render fresh, ignoring the tail (trim 0). Do NOT mute the Load node instead — that prunes this node too and starves the sampler. |

Outputs: `latent` (LATENT → the sampler's `latent_image`), `trim_frames`
(INT — wire into `H3TrimClipHead`), `info` (STRING).

Canvas mismatch is a hard error (see Recommended settings). An empty tail
(first run) passes the fresh latent through unchanged with trim 0 — one
wiring stays valid for the first run and every chained run.

### H3TrimClipHead

Drops the replayed overlap frames (and matching audio samples) from the
decoded output, so the saved clip starts where the previous one ended with
no duplicate frames. Trim count comes wired from `H3ContinueFromLatent`.
Frame math is exact: a 90-frame clip pinned with 3 slices (9 frames) saves
81 unique frames; with 1 slice (4 frames) it saves 86.

| Input | Type | Default | Notes |
|---|---|---|---|
| `images` | IMAGE | — | From `VAEDecode`. |
| `trim_frames` | INT | 0 | From `H3ContinueFromLatent`. |
| `fps` | FLOAT | 24.0 | Used to compute the audio sample cut. |
| `audio` | AUDIO (optional) | — | From `VAEDecodeAudio`. |

Outputs: `images`, `audio`, `info`.

### H3ChainControls

One panel for every chain knob — wire its outputs into the matching
(widget-to-input converted) inputs on the other nodes. `chain_name` feeds
BOTH Save `filename` and Load `chain_name`, so the pair can never drift
apart. Pure passthrough: no compute, no state. Disconnect any wire and that
node's own control takes over again — nothing is forced through the panel.

| Input | Default | Meaning |
|---|---|---|
| `chain_name` | `h3_ide_chain_tail` | Chain id. |
| `start_at` | 0 | Checkpoint pin (0 = follow head). |
| `use_tail` | True | Chain switch. |
| `pin_audio` | True | Carry audio across the join. |
| `allow_missing` | True | First-run mode. |
| `slices` | 3 | Pinned depth of the join (1–8; 3 = production). |
| `save_mode` | `checkpoint chain` | `checkpoint chain` / `fixed name (overwrite)` / `archive only`. |
| `start_after_clip` | 0 | Rerun by clip number. |

Outputs (in order): `chain_name`, `start_at`, `use_tail`, `pin_audio`,
`allow_missing`, `slices`, `update_head` (derived from `save_mode`),
`overwrite` (derived), `start_after_clip`. Widgets are append-only, so
existing saved workflows keep their positional `widgets_values` binding.

### H3ChainStatus

Live chain state as text, refreshed at the end of every run. The journal,
head pointer and lineage live on disk next to the tails — invisible unless
you go looking there. Wire the Save node's `file` output into `saved_file`
(recommended — it orders this node right after every save and names the
chain automatically) or set `chain_name`. The report returns as a STRING
for any text display node (e.g. `PreviewAny`) and also renders under the
node itself.

| Input | Type | Default | Notes |
|---|---|---|---|
| `chain_name` | STRING | "" | Ignored when `saved_file` is wired. |
| `saved_file` (optional) | STRING | — | From `H3SaveEndingLatent.file`. |
| `tail_lines` (optional) | INT (1–60) | 8 | How many journal lines to include. |

Output: `report` (STRING). Re-executes unconditionally every run, so the
report is always fresh.

## Chain state on disk

A **checkpoint is the sampler's ending latent**, not the exported media. It
is written the moment the render finishes, so a failed video export never
costs the render: the tail is on disk, re-run the export or the next clip
from it. Everything lives under `output/H3_LATENTS/`:

```
mychain_001.safetensors   mychain_002.safetensors   ...   (archived tails, never overwritten)
mychain.head              -> mychain_002.safetensors (pointer, rolled on every checkpoint save)
mychain.journal           append-only audit trail: which run loaded / saved which checkpoint
mychain.lineage          clip ordinal -> checkpoint map (the CURRENT branch, not full history)
```

Journal line formats (`YYYY-MM-DDTHH:MM:SS` timestamps):

```
2026-12-15T09:41:02 LOAD follow head -> mychain_001.safetensors
2026-12-15T09:41:02 SAVE checkpoint 002 -> mychain_002.safetensors (pinned from 001)
2026-12-15T09:12:44 LOAD fresh (no head yet) -> -
```

SAVE lines end with the pin provenance: `(pinned from 00N)`, `(fresh run)`,
or `(no pin record - appended without truncation)` for a cached Load. The
provenance is cache-proof: the Load node writes a pin record next to the
tails and the checkpoint Save consumes it, so even a fully output-cached
Load records what the run pinned. Since 1.4.1 the handshake also tracks the
chain switch: when `H3ContinueFromLatent` runs with `use_tail` off it voids
the pin record to fresh, so a plate-test render that merely *loaded* a
checkpoint can never journal a false "(pinned from …)" — the Save records
"(fresh run)" instead.

The `.lineage` file is the **current branch**: rerun rows truncate it.
Pre-v1.1 chains bootstrap it from the journal on first touch; delete the
`.lineage` file to rebuild it. A journal tail with only LOAD lines is
normal in `archive only` mode (archive saves write files, no journal).

**Single-writer operation**: one ComfyUI queue runs one prompt at a time and
the chain assumes that. Do not point two simultaneous ComfyUI instances at
the same chain name.

## Save modes

- **checkpoint chain** (`update_head` on) — production mode. Every tail is
  archived as `name_001, _002, ...`, nothing is ever lost, the head pointer
  and journal roll on every save, and partial-rerun support (below) works.
- **fixed name (overwrite)** — single file, same name every run, previous
  kept as `.bak`. Legacy chaining mode; superseded by the checkpoint chain.
- **archive only** — auto-increment files, **no** head pointer: every clip
  renders fresh, but each ending is kept for later cherry-picking (continue
  from one of them by switching back to checkpoint chain and setting
  `start_at = NNN`, the raw file id — archive files have no lineage
  ordinals).

**Mode-transition trap**: a fixed-name (overwrite-era) tail is invisible to
checkpoint mode — bridge it first with a bare
`H3LoadEndingLatent` (legacy file) → `H3SaveEndingLatent` (`update_head`)
graph, else the first checkpoint-mode clip silently renders fresh.

## Operating patterns

### First run, then chained runs

One graph, zero toggles. `allow_missing` on means the first queue of a
virgin chain renders fresh and stores checkpoint 001; every later queue
follows the head pointer and stores its own. **Queue it once per clip**,
editing the prompt between queues.

### Partial rerun (the reason checkpoints exist)

Clip 5 of a ten-clip chain fails artistically:

1. Fix clip 5's prompt.
2. `start_after_clip = 4` (or `start_at = 4` — the checkpoint clip 5
   started from).
3. Queue the fixed clip: it re-renders from checkpoint 4 and saves a NEW
   checkpoint id; the head rolls forward; the old, rejected checkpoint
   stays on disk untouched.
4. Reset `start_at` / `start_after_clip` back to 0 and queue clips 6-10:
   they roll forward from the new checkpoints.

Non-obvious rerun cases:

- **Checkpoint ids are not clip numbers.** After the first rerun, redoing
  clip 2 saves a *new* checkpoint id while the clip number stays 2. Use
  `start_after_clip` (id resolution is automatic); keep raw `start_at` for
  pinning a specific file id on pre-v1.1 chains.
- **Redoing clip 1 / a fresh take has no pin.** There is no "clip 0": use a
  **new `chain_name`** and render fresh (`start_at = 0`, `allow_missing`
  on, `use_tail` off). Re-queueing the *same* chain name with `start_at = 0`
  **follows the head and pins the broken take's ending** — that renders a
  *continuation* of the bad clip, not a redo. The abandoned chain stays
  archived on disk.
- **After any rerun, reset the knobs.** A stale pin continues the chain
  from the wrong checkpoint; the Load node detects it and warns
  `RERUN: pinning 001 while the head is at 005` (also journaled as WARN).

### Series without continuation (independent fresh clips)

- **Option A — throwaway series, zero bookkeeping**: `use_tail` off +
  **mute the Save node** + queue everything. Keep Load *un-muted* (muting
  Load starves the sampler). The console prints `WARNING: use_tail is OFF
  but a real tail is wired` each run — that is the fresh-mode confirmation,
  not an error. Point `chain_name` at a scratch name so Load's journal
  lines stay out of your real chains.
- **Option B — series with archived endings (cherry-pickable later)**:
  `save_mode` = `archive only` + `use_tail` off. No head pointer, so every
  clip renders fresh, but each ending latent is kept.

### What the tail carries (design guidance)

The pinned tail is the previous clip's **full end-state**: composition and
framing, but also *who was mid-sentence and what action was in progress*.
Continuation is for **extending a moment** — same shot, same composition,
the action flowing on. It is not a transition device: a beat whose opening
speaker or composition differs from the previous beat's ending is a new
shot and should render fresh (`use_tail` off) with a cut made in the edit.
Prompting "against" a pinned tail (different framing, different speaker at
00:00) tends to lose to the tail — the seed state is stronger than prose.

## Recommended settings

- **slices = 3** (9 pinned frames at 24 fps) — the production setting.
  Measured live against a 0.80 normal-motion SSIM baseline: 3-slice seam
  0.75 — indistinguishable from ordinary frame-to-frame motion, spliced in
  an NLE and passed a blind review. **slices = 1** (4 frames) measured 0.42
  — a visible jump; do not use.
- Clips must share the same canvas (width/height) — continuation pins
  latents, it cannot re-project them. The node errors loudly on mismatch.
- Clip durations may differ; both must be on the H3 frame grid
  (`5 + 17k` frames — the stock conditioning nodes align to it).

## Models (not bundled)

Requires the ComfyUI core MiniMax H3 implementation
(`comfy_extras/nodes_minimax_h3.py`, ComfyUI 0.44+) and the MiniMax H3
model set, e.g. from the
[Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)
Hugging Face repository: the H3 diffusion model (an int8 pruned build such
as `minimax_h3_fl2va_pruned_int8_convrot.safetensors`), the Qwen3-VL text
encoder (`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`), the video VAE
and the audio VAE. No weights are redistributed by this pack.

## Sample workflows

Two ready-to-run examples live in
[`workflows/`](../workflows/) — no external images, plain text-to-video
conditioning, this pack plus ComfyUI core only:

- [`workflows/h3_basic_continuation.json`](../workflows/h3_basic_continuation.json)
  — the self-chaining one-branch graph. **Queue it once per clip.**
- [`workflows/h3_checkpoint_branching.json`](../workflows/h3_checkpoint_branching.json)
  — the same graph with the partial-rerun flow surfaced on the canvas.

### Walkthrough: `h3_basic_continuation.json`

The graph (21 nodes) reads left to right:

| Stage | Nodes | Role |
|---|---|---|
| Model loading | `UNETLoader` (int8 pruned DiT), `CLIPLoader` (Qwen3-VL, type `minimax`), 2× `VAELoader` (video + audio VAE) | The four H3 model files. |
| Prompt | `MiniMaxH3ImageToVideo` "segment prompt (edit per clip)" | The per-clip prompt. Edit this node between queues; it outputs the fresh empty AV latent and the conditioning. |
| Chain controls | `H3ChainControls` "CHAIN CONTROLS" | `chain_name = h3lc_basic_chain`, `start_at = 0`, `use_tail = on`, `pin_audio = on`, `allow_missing = on`, `slices = 3`, `save_mode = checkpoint chain`. Every output fans into the node it controls — `chain_name` into BOTH Save and Load. |
| Load + pin | `H3LoadEndingLatent` → `H3ContinueFromLatent` | Load follows the head pointer; Continue pins the tail at the head of the fresh latent and hands `trim_frames` to the trim node. |
| Sample | `RandomNoise` (seed 42, fixed) → `KSamplerSelect` (`res_multistep`) + `BasicScheduler` (`simple`, 20 steps) + `BasicGuider` → `SamplerCustomAdvanced` | Standard H3 sampling on the pinned latent. |
| Checkpoint | `H3ExtractEndingLatent` (slices 3, wired from the panel) → `H3SaveEndingLatent` | Every queue's ending latent is archived as `h3lc_basic_chain_001, _002, ...` and the head rolls. |
| Deliver | `VAEDecode` + `VAEDecodeAudio` → `H3TrimClipHead` (fps 24) → `CreateVideo` (24 fps) → `SaveVideo` (`video/h3lc_basic`) | The decoded clip, with the replayed 9 head frames trimmed, saved with synced audio. |

Operating loop:

1. Load the workflow, queue. No checkpoint exists → `allow_missing` makes
   Load emit an empty tail, Continue passes the fresh latent through, the
   clip renders fresh, its ending latent saves as checkpoint 001. The
   journal logs `LOAD fresh (no head yet)`.
2. Edit the prompt node for clip 2, queue. Load follows the head to 001,
   the tail is pinned, clip 2 opens on clip 1's ending; its own ending
   saves as 002.
3. Repeat for each clip. Each saved file starts where the previous one
   ended — splice them back to back in your NLE.

If a clip comes out wrong, use the partial-rerun recipe above — do not
re-render from scratch.

## Troubleshooting

- **Nodes missing after install** — custom nodes load at boot; fully
  restart ComfyUI, not just refresh the browser.
- **The Load dropdown doesn't show a file that exists** — the combo is read
  when the page loaded. F5 and reopen the node, or use chain mode, which
  reads the directory at run time.
- **"canvas mismatch"** — the continuation clip's width/height differ from
  the saved tail's. Set both clips to the same canvas.
- **Trim count looks off after hand-editing a tail file** — a tail saved
  without extractor metadata loses the source grid alignment; always
  extract via `H3ExtractEndingLatent`.
- **First clip of a chain renders fresh** — that is `allow_missing`
  first-run mode, not a bug; the clip seeds its own checkpoint.
- **A wired-up chain false-failed at queue time ("Unknown latent file")
  on its very first run** — fixed in the validation-defer change: when the
  Load node's widgets are wired from another node, ComfyUI passes only
  defaults to validation, so existence checks now defer to execution time
  (where wired values resolve). Explicit typed pins still validate at queue
  time.
- **A queued clip chained from an OLD checkpoint while the previous clip
  was still rendering** — the cache-race fix: chain-mode loads bust the
  output cache unconditionally so the head is resolved at execution time.
  A missing journal `LOAD` line for a queued beat was the old failure's
  fingerprint — read the journal first when diagnosing a mis-chain.

## Version history

- **1.1.0** — per-chain `.lineage` file, rerun by clip number
  (`start_after_clip`), cache-proof pin provenance (Load→Save pin
  handshake), rerun tripwires (`RERUN: pinning ...` warnings).
- **1.2.0** — cache-race fix: unconditional output-cache bust for
  chain-mode loads; the head pointer is always resolved at execution time.
- **1.3.0** — validation defers to execution time (wired-input blindness
  fix; first-run queues of wired graphs no longer false-fail).
- **1.4.0** — new node **H3ChainStatus**: live chain state (head, checkpoint
  count, lineage branch, journal tail) as text inside the workflow.
- **1.4.1** — pin-provenance fix: `use_tail`-off runs void the pin record, so
  a fresh render that merely loaded a checkpoint journals "(fresh run)"
  instead of a false "(pinned from NNN)".

## Tested

- Unit suite: 150 checks (frame-grid math incl. source alignment,
  save/load roundtrip bit-exactness, mask enforcement, checkpoint chain,
  branch lineage, controls passthrough) —
  `python tests/test_h3_latent_continue.py`.
- Executor E2E on ComfyUI 0.47.1 (CPU) and live production use on
  ComfyUI 0.48.2 (RTX 4070, 12 GB): two ~11-12 s H3 dialogue clips joined
  with the 9-frame overlap; the seam measured indistinguishable from
  normal motion and passed a blind NLE splice review. Longer chains and
  the checkpoint journal are unit-tested; 4+ segment production chains
  have not been separately validated — no compatibility beyond the above
  is claimed.

## License

GPL-3.0 — see [LICENSE](../LICENSE).
© 2026 Raspberry Productions.
