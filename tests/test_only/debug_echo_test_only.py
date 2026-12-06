"""TEST-ONLY nodes for the local Docker verification boot. NOT part of the deliverable.
DebugEcho: OUTPUT_NODE so CustomLength's outputs surface in /history.
TextSource: widget-fed STRING source, needed because CustomLength's string input is forceInput."""

class DebugEcho:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "string": ("STRING", {"forceInput": True}),
                "seconds": ("FLOAT", {"forceInput": True}),
                "frames": ("INT", {"forceInput": True}),
                "frames_raw": ("INT", {"forceInput": True}),
            }
        }

    RETURN_TYPES = ("STRING", "FLOAT", "INT", "INT")
    RETURN_NAMES = ("string", "seconds", "frames", "frames_raw")
    FUNCTION = "run"
    CATEGORY = "text"
    OUTPUT_NODE = True

    def run(self, string, seconds, frames, frames_raw):
        return {
            "ui": {"text": [f"{seconds:.6f}|{frames}|{frames_raw}|{string}"]},
            "result": (string, seconds, frames, frames_raw),
        }


class TextSource:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"text": ("STRING", {"multiline": True, "default": ""})}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "run"
    CATEGORY = "text"

    def run(self, text):
        return (text,)


NODE_CLASS_MAPPINGS = {"DebugEcho": DebugEcho, "TextSource": TextSource}
NODE_DISPLAY_NAME_MAPPINGS = {
    "DebugEcho": "Debug Echo (verify-boot only)",
    "TextSource": "Text Source (verify-boot only)",
}
