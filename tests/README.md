# Tests

The node files themselves import nothing beyond ComfyUI + torch at runtime, so
the unit tests run without a GPU - they just need `torch` (+ `numpy`, `PIL`).

## Run

```bash
# stdlib-only, runs anywhere
python tests/test_custom_length.py

# torch-based, run from the repo root
python tests/test_film_restore.py
python tests/test_film_decimate.py          # real-footage mode: python tests/test_film_decimate.py <frames_dir>
python tests/test_load_image_path_fresh.py
python tests/test_save_image_fixed_path.py

# or all at once via pytest
pytest tests/ -q
```

### ComfyUI-runtime bits

`test_save_image_fixed_path.py` and `test_load_image_path_fresh.py` exercise
small parts that need a live ComfyUI install (`folder_paths`, on-node preview
registration). Point the tests at one with:

```bash
COMFYUI_ROOT=/path/to/ComfyUI python tests/test_save_image_fixed_path.py
```

Inside the stock verify container (`/app` = ComfyUI root) the default just works.

### test-only helper nodes (`test_only/`)

`film_restore_test_only.py` (synthetic film-frame generator used by the unit
tests), `decimate_test_source_test_only.py` / `image_test_source_test_only.py`
(batch sources for live-API E2E) and `debug_echo_test_only.py` (OUTPUT_NODE
that echoes text into the UI so `/history` can assert on it) are **not** for
production installs - they register extra nodes when loaded. Keep them out of
`custom_nodes/`; the unit tests import them via `sys.path`.

### E2E scripts (`e2e/`)

`e2e_load_image_path_fresh.py` / `e2e_save_image_fixed_path.py` drive a
**running** ComfyUI server through the HTTP API (they hardcode
`http://localhost:8188` - edit the constant at the top). They queue real prompts, poll
`/history`, and assert on saved files; run them against a throwaway instance.

### Real-footage test assets (not shipped)

`test_film_restore.py` picks up `test_background.png` / `test_scratch_fp.png`
if present next to it (real captured frames - great regression coverage) and
otherwise falls back to synthetic content. Same for
`test_film_decimate.py <frames_dir>`.
