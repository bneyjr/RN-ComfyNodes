"""RN-ComfyNodes - custom nodes for ComfyUI by Robert Ney.

Single installable pack: film restoration (FilmRestore), CustomLength,
MiniMaxH3ReferenceToVideoSocket, LoadImagePathFresh / SaveImageFixedPath,
plus the FilmNote frontend extension (web/).
© 2026 Raspberry Productions.
"""

print("Loading RN-ComfyNodes...")

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
_comfy_entrypoints = []  # V3 comfy_entrypoint() coroutines, re-exported below


def _load(mod_name):
    """Import a submodule; a module that cannot import on this ComfyUI build
    is skipped with a console warning instead of killing the whole pack.

    V3-schema nodes (io.Schema / ComfyExtension, e.g. the MiniMax H3 socket
    clone) can't ride the package's comfy_entrypoint: the loader's V1 lane
    (NODE_CLASS_MAPPINGS) returns early and the elif comfy_entrypoint branch
    never runs for a module that has both. So we register their classes here
    exactly like the loader's own V3 lane does
    (NODE_CLASS_MAPPINGS[schema.node_id] = node_cls)."""
    try:
        module = __import__(f"{__name__}.{mod_name}", fromlist=["_"])
    except Exception as e:  # noqa: BLE001 - degrade gracefully per-module
        print(f"[RN-ComfyNodes] WARNING: could not load {mod_name}: {e}")
        return None
    mappings = getattr(module, "NODE_CLASS_MAPPINGS", None)
    if mappings:
        NODE_CLASS_MAPPINGS.update(mappings)
        NODE_DISPLAY_NAME_MAPPINGS.update(
            getattr(module, "NODE_DISPLAY_NAME_MAPPINGS", {}))
    else:
        # V3 module: pull the node classes out of its ComfyExtension.
        for attr in dir(module):
            obj = getattr(module, attr)
            if (isinstance(obj, type) and hasattr(obj, "define_schema")
                    and attr != "ComfyExtension"):
                try:
                    schema = obj.define_schema()
                except Exception:  # not a node class
                    continue
                if getattr(schema, "node_id", None):
                    NODE_CLASS_MAPPINGS[schema.node_id] = obj
    if hasattr(module, "comfy_entrypoint"):
        _comfy_entrypoints.append(module.comfy_entrypoint)
    return module


for _m in ("film_restore", "custom_length", "load_image_path_fresh",
           "save_image_fixed_path", "mm_h3_ref_to_video_socket",
           "h3_shot_splitter", "rn_h3_latent_continue", "h3_ide_to_ltx"):
    _load(_m)


async def comfy_entrypoint():
    """V3 entrypoint: forward to every loaded submodule that defines one and
    RETURN the extension(s) they create - the loader consumes the coroutine's
    result, not just its side effects (e.g. the MiniMax H3 socket clone
    registers its node through a ComfyExtension)."""
    exts = []
    for entry in _comfy_entrypoints:
        result = await entry()
        if result is None:
            continue
        exts.extend(result if isinstance(result, (list, tuple)) else [result])
    return exts[0] if len(exts) == 1 else exts


WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS",
           "WEB_DIRECTORY", "comfy_entrypoint"]
