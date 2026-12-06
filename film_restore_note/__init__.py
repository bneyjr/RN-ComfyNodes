# film_restore_note -- UI-only companion pack for the film_restore node pack.
# Registers nothing on the server; serves one frontend extension (web/film_restore_note.js)
# which adds the FilmNote node: a Note node with per-note font_size + italic widgets.
# (Stock ComfyUI note font size is a single global setting; MarkdownNote cannot render
# smaller text because HTML is disabled in its Tiptap markdown config.)

WEB_DIRECTORY = "./web"

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
