"""TEST-ONLY nodes for SaveImageFixedPath E2E on the verify container. Do NOT install on the rig."""

import torch


class ImageTestSource:
    """Returns a deterministic (count, H, W, 3) gradient IMAGE, no inputs."""
    CATEGORY = "_test"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "gen"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "count": ("INT", {"default": 1, "min": 1, "max": 64}),
                "invert": (["false", "true"],),
            }
        }

    def gen(self, count=1, invert="false"):
        b, h, w = int(count), 48, 64
        ys = torch.linspace(0, 1, h).view(1, h, 1, 1).expand(b, h, w, 1)
        xs = torch.linspace(0, 1, w).view(1, 1, w, 1).expand(b, h, w, 1)
        img = torch.cat([xs, ys, (xs + ys) / 2], dim=3)
        if b > 1:
            img[1:] = 1.0 - img[1:]
        if invert == "true":
            img = 1.0 - img
        return (img,)


class ImageMean:
    """OUTPUT_NODE: echoes a wired IMAGE's mean + shape into history ui text."""
    CATEGORY = "_test"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE", {"forceInput": True})}}

    def run(self, image):
        m = float(image.float().mean())
        p00 = float(image[0, 0, 0].float().mean())
        s = str(tuple(image.shape))
        return {"ui": {"text": ["mean=%.6f|p00=%.6f|shape=%s" % (m, p00, s)]},
                "result": (image,)}


class PathEcho:
    """OUTPUT_NODE: echoes a wired STRING into history ui text."""
    CATEGORY = "_test"
    RETURN_TYPES = ("STRING",)
    FUNCTION = "run"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"string": ("STRING", {"forceInput": True})}}

    def run(self, string):
        return {"ui": {"text": [str(string)]}, "result": (string,)}


class PathStringSource:
    """Returns a fixed STRING (path), for wiring into file_path."""
    CATEGORY = "_test"
    RETURN_TYPES = ("STRING",)
    FUNCTION = "gen"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"default": "", "multiline": False}),
            }
        }

    def gen(self, text):
        return (text,)


NODE_CLASS_MAPPINGS = {
    "ImageTestSource": ImageTestSource,
    "PathStringSource": PathStringSource,
    "PathEcho": PathEcho,
    "ImageMean": ImageMean,
}
