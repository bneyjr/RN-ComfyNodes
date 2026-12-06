"""TEST-ONLY node for the comfy-verify container (never install on the
rig): loads a directory of PNG frames as an IMAGE batch, to exercise
batch nodes end-to-end through the API."""
import os

import numpy as np
import torch
from PIL import Image


class DecimateTestSource:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "path": ("STRING", {"default": "/app/test_frames_decimate"}),
                "count": ("INT", {"default": 96}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "load"
    CATEGORY = "film_restore_test"

    def load(self, path, count):
        files = sorted(f for f in os.listdir(path)
                       if f.endswith(".png"))[:count]
        frames = []
        for f in files:
            a = np.asarray(Image.open(os.path.join(path, f)),
                           dtype=np.float32) / 255.0
            frames.append(torch.from_numpy(a))
        return (torch.stack(frames),)


NODE_CLASS_MAPPINGS = {"DecimateTestSource": DecimateTestSource}
