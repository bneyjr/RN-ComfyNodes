"""MiniMax H3 Reference to Video - prompt-socket clone + absolute <Picture N> binding.

Same node as before: `prompt` is a STRING input socket instead of the fixed
multiline widget (the stock node's prompt widget cannot be converted to an
input), so prompt text can be wired in from other nodes.

NEW in this revision: <Picture N> tags in the prompt bind by SLOT NUMBER.
`<Picture 4>` always refers to whatever is wired to ref_image_4, regardless of
which other ref slots are wired. Implementation: before tokenization the node
rewrites each <Picture N> tag to the positional ordinal the tokenizer will
assign (socket -> position among wired images), so the presentation sent to
the model is always contiguous <Picture 1>..<Picture k> - identical to stock
and to MiniMax's ref2va training format. Wiring ref_image_1..k contiguously
produces an identity remap (existing graphs are unaffected). A tag whose socket
has nothing wired is left untouched and dangles exactly as before.

Reference tags still: <Picture i> (binds by slot) / <Video k> / <Audio j>.
Video/audio tags are positional as in stock (videos already pair audio by slot
number for the soundtrack wiring).

Built against ComfyUI 0.47.1: MiniMaxH3ReferenceToVideo.execute and
MiniMaxH3Tokenizer.tokenize_with_weights verified identical to 0.44.2; the only
0.47.x delta in nodes_minimax_h3.py is an unrelated ModelMergeMiniMaxH3 node.
© 2026 Raspberry Productions.
"""

import math
import re

from comfy_api.latest import ComfyExtension, io
from comfy_extras import nodes_minimax_h3 as _mm
import node_helpers

NODE_ID = "MiniMaxH3ReferenceToVideoSocket"

# "<Picture 4>" etc. - case-sensitive to match the documented tag format;
# prose like "picture 4" is never touched.
_TAG_RE = re.compile(r"<Picture (\d+)>")
# slot names arrive as "ref_image_1".."ref_image_9" (autogrow TemplatePrefix)
_SLOT_RE = re.compile(r"ref_image_(\d+)$")


def remap_picture_tags(prompt, ref_images):
    """Rewrite <Picture N> tags from socket numbers to positional ordinals.

    Returns (prompt, wired) where wired is the [(name, image), ...] list of
    non-None ref images in slot order - the exact list the execute loop should
    process, so it doesn't have to be re-derived.
    """
    wired = [(name, img) for name, img in sorted((ref_images or {}).items())
             if img is not None]
    slot_to_pos = {}
    for pos, (name, _img) in enumerate(wired, 1):
        m = _SLOT_RE.match(name)
        if m:
            slot_to_pos[int(m.group(1))] = pos
    if not slot_to_pos or not isinstance(prompt, str):
        return prompt, wired

    def _sub(mm):
        pos = slot_to_pos.get(int(mm.group(1)))
        return "<Picture %d>" % pos if pos is not None else mm.group(0)

    return _TAG_RE.sub(_sub, prompt), wired


class MiniMaxH3ReferenceToVideoSocket(_mm.MiniMaxH3ReferenceToVideo):
    """MiniMax H3 Reference to Video: prompt socket + absolute <Picture N>."""

    @classmethod
    def define_schema(cls):
        # Fresh schema instance from the core node each call; re-point it at
        # this node's id so the stock node stays registered untouched.
        schema = _mm.MiniMaxH3ReferenceToVideo.define_schema()
        schema.node_id = NODE_ID
        schema.display_name = "MiniMax H3 Reference to Video (Prompt Socket)"
        schema.description = (
            "MiniMax H3 Reference to Video with `prompt` as a STRING input "
            "socket instead of the multiline widget. <Picture i> tags bind by "
            "REF SLOT number (ref_image_i), not by position; <Video k> / "
            "<Audio j> are positional as in stock."
        )
        schema.inputs = [
            io.String.Input(
                "prompt",
                force_input=True,
                tooltip="Prompt text, wired from a STRING output. <Picture i> "
                        "binds by ref slot (ref_image_i); the node remaps tags "
                        "to positional ordinals before tokenizing. <Video k> / "
                        "<Audio j> tags: positional as in stock.",
            )
            if getattr(inp, "id", None) == "prompt"
            else inp
            for inp in schema.inputs
        ]
        return schema

    @classmethod
    def execute(cls, clip, prompt, width, height, length, ref_image_size="match", vae=None, audio_vae=None,
                ref_images=None, ref_videos=None, ref_video_audios=None, ref_audios=None) -> io.NodeOutput:
        # only delta vs stock: absolute <Picture N> binding (socket -> position)
        prompt, wired = remap_picture_tags(prompt, ref_images)

        latent, frame_count = _mm._empty_av_latent(width, height, length)

        ref_items = []   # for the tokenizer presentation, in request order
        ref_blocks = []  # for the DiT payload, same order

        for _name, img in wired:
            h, w = img.shape[1], img.shape[2]
            if ref_image_size == "match":
                # aspect-preserving scale (down only) to the generation's pixel area
                scale = min(1.0, math.sqrt((width * height) / (w * h)))
            else:
                scale = min(1.0, _mm.REF_IMAGE_SHORT_EDGE / min(w, h))
            tw = max(_mm.CANVAS_MULTIPLE, round(w * scale / _mm.CANVAS_MULTIPLE) * _mm.CANVAS_MULTIPLE)
            th = max(_mm.CANVAS_MULTIPLE, round(h * scale / _mm.CANVAS_MULTIPLE) * _mm.CANVAS_MULTIPLE)
            resized = _mm._resize(img[:1], tw, th, "disabled")
            ref_items.append({"type": "image", "data": resized})
            if vae is not None:
                z = vae.encode(resized)
                ref_blocks.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16, "latent": z})

        ref_video_audios = ref_video_audios or {}
        for name, video_frames in (ref_videos or {}).items():
            if video_frames is None:
                continue
            # index-paired soundtrack: ref_video_audio_N belongs to ref_video_N
            soundtrack = ref_video_audios.get("ref_video_audio_" + name.rsplit("_", 1)[-1])
            vh, vw = video_frames.shape[1], video_frames.shape[2]
            cw, ch = _mm.adapt_canvas(vw, vh)
            if vw * vh < cw * ch:
                cw = max(_mm.CANVAS_MULTIPLE, round(vw / _mm.CANVAS_MULTIPLE) * _mm.CANVAS_MULTIPLE)
                ch = max(_mm.CANVAS_MULTIPLE, round(vh / _mm.CANVAS_MULTIPLE) * _mm.CANVAS_MULTIPLE)
            frames = _mm._resize(video_frames, cw, ch, "disabled")
            if frames.shape[0] > frame_count:
                frames = frames[:frame_count]
            n = frames.shape[0]
            if n < 5:
                raise ValueError("MiniMax H3 reference videos need at least 5 frames (~0.2s at 24 fps)")
            while n % 17 != 5:
                n -= 1
            frames = frames[:n]
            if soundtrack is not None:
                # the soundtrack gets its own <Audio j> label, emitted before <Video k>
                ref_items.append({"type": "audio"})
            # Qwen sees the video at 2 fps with timestamps
            sample_idx = list(range(0, frames.shape[0], _mm.FPS // 2))
            qwen_frames = frames[sample_idx]
            ref_items.append({"type": "video", "data": qwen_frames,
                              "timestamps": [i / 2.0 for i in range(len(sample_idx))]})
            if vae is None:
                continue
            z = vae.encode(frames)
            audio_latent, ref_audio_t = (None, 0)
            if soundtrack is not None and audio_vae is not None:
                audio_latent, ref_audio_t = _mm._encode_ref_audio(audio_vae, soundtrack)
            ref_blocks.append({"kind": "video_audio" if ref_audio_t else "video",
                               "latent_t": z.shape[2], "latent_h": ch // 16, "latent_w": cw // 16,
                               "ref_audio_t": ref_audio_t, "latent": z, "audio_latent": audio_latent})

        for audio in (ref_audios or {}).values():
            if audio is None:
                continue
            ref_items.append({"type": "audio"})
            if audio_vae is not None:
                audio_latent, ref_audio_t = _mm._encode_ref_audio(audio_vae, audio)
                ref_blocks.append({"kind": "audio", "ref_audio_t": ref_audio_t, "audio_latent": audio_latent})

        tokens = clip.tokenize(prompt, minimax_ref_items=ref_items)
        cond = clip.encode_from_tokens_scheduled(tokens)
        if ref_blocks:
            cond = node_helpers.conditioning_set_values(cond, {"minimax_refs": ref_blocks})
        return io.NodeOutput(cond, latent)


class MiniMaxH3SocketExtension(ComfyExtension):
    async def get_node_list(self):
        return [MiniMaxH3ReferenceToVideoSocket]


async def comfy_entrypoint() -> MiniMaxH3SocketExtension:
    return MiniMaxH3SocketExtension()
