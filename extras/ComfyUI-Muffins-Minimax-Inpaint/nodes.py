"""MiniMax H3 editing, derived from nuvulabs' MIT-licensed inpaint node.

This extension owns its canvas, masks, sampler wrapper and final composite.
It does not replace existing nodes or modify model methods or ComfyUI files.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.nested_tensor
import comfy.sampler_helpers
import comfy.samplers
import comfy.utils
import latent_preview
import node_helpers
from comfy.ldm.minimax.model import FRAME_PER_TOKEN
from comfy_api.latest import ComfyExtension, io


Edit = io.Custom("MUFFINS_MINIMAX_EDIT")


def _aligned_length(length):
    length = max(5, length)
    return length + (5 - length % 17) % 17


def _timeline(tensor, length):
    if tensor.shape[0] >= length:
        return tensor[:length]
    return torch.cat([tensor, tensor[-1:].expand(length - tensor.shape[0], *tensor.shape[1:])])


def _input_mask(mask, images, invert):
    count, height, width = images.shape[:3]
    if mask is None:
        return images.new_zeros((1, height, width))
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim != 3 or mask.shape[0] not in (1, count):
        raise ValueError("Mask must be [1,H,W] or have one mask for each source frame.")
    mask = mask.to(device=images.device, dtype=torch.float32)
    if not torch.isfinite(mask).all():
        raise ValueError("Mask contains non-finite values.")
    mask = F.interpolate(mask.unsqueeze(1), size=(height, width), mode="bilinear", align_corners=False)[:, 0]
    return (1.0 - mask if invert else mask).clamp(0.0, 1.0)


def _edit_alpha(mask, grow, feather):
    mask = mask.unsqueeze(1)
    if grow:
        mask = F.max_pool2d(F.pad(mask, (grow,) * 4, mode="replicate"), grow * 2 + 1, stride=1)
    if feather:
        frames = []
        for frame in mask[:, 0].detach().cpu().numpy():
            if np.any(frame > 0) and np.any(frame == 0):
                distance, nearest = distance_transform_edt(frame == 0, return_indices=True)
                strength = frame[tuple(nearest)]
                ramp = np.maximum(1.0 - distance / (feather + 1), 0.0) * strength
                frame = np.maximum(frame, ramp).astype(np.float32)
            frames.append(torch.from_numpy(frame))
        mask = torch.stack(frames).unsqueeze(1).to(mask)
    return mask[:, 0]


def _latent_mask(mask, frame_count, latent_t, height, width):
    mask = _timeline(mask, frame_count)
    pooled = F.adaptive_max_pool2d(mask.unsqueeze(1), (height, width))[:, 0]
    rows = []
    cursor = 0
    for index in range(latent_t):
        stop = cursor + FRAME_PER_TOKEN[index % len(FRAME_PER_TOKEN)]
        rows.append(pooled[cursor:stop].amax(dim=0))
        cursor = stop
    if cursor != frame_count:
        raise ValueError("Video VAE temporal shape does not match MiniMax H3's frame grid.")
    # Sample the whole affected latent cell; keep soft blending at image resolution.
    return (torch.stack(rows) > 0).float().unsqueeze(0).unsqueeze(0)


def _sampling_overlap(mask, pixels):
    radius = (int(pixels) + 15) // 16
    if not radius:
        return mask
    height, width = mask.shape[-2:]
    expanded = F.max_pool2d(mask.reshape(-1, 1, height, width),
                            radius * 2 + 1, stride=1, padding=radius)
    return expanded.reshape_as(mask)


class MuffinsMinimaxInpaint(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MuffinsMinimaxInpaint",
            display_name="Muffins Minimax Inpaint",
            category="Muffins/MiniMax H3",
            description="Prepare an H3 edit. White regenerates; black preserves. Outpaint adds its own padding mask. Use the matching sampler and composite nodes for source preservation.",
            inputs=[
                io.Vae.Input("vae", tooltip="MiniMax H3 video VAE"),
                io.Image.Input("images", tooltip="Source video at 24 fps; a single image is also accepted."),
                io.DynamicCombo.Input("operation", options=[
                    io.DynamicCombo.Option("inpaint", []),
                    io.DynamicCombo.Option("outpaint", [
                        io.Int.Input("canvas_width", default=640, min=32, max=8192, step=32),
                        io.Int.Input("canvas_height", default=640, min=32, max=8192, step=32),
                        io.Float.Input("source_scale", default=0.8, min=0.05, max=1.0, step=0.01,
                                       tooltip="Static source fit inside the canvas. This does not animate a zoom."),
                    ]),
                ]),
                io.Int.Input("length", default=0, min=0, max=3600, step=1,
                             tooltip="0 uses the source frame count. H3 sampling pads internally; compositing removes that tail."),
                io.Int.Input("grow_mask", default=0, min=0, max=128, step=1),
                io.Int.Input("feather", default=8, min=0, max=128, step=1,
                             tooltip="Blend into the protected picture in output pixels. Set 0 for a hard boundary."),
                io.Boolean.Input("invert_mask", default=False,
                                 tooltip="Invert only the supplied mask, never the automatic outpaint padding mask."),
                io.Int.Input("sampling_overlap", default=0, min=0, max=128, step=16, advanced=True,
                             tooltip="Hidden sampling overlap inside the source, rounded up to 16-pixel cells. Does not enlarge the final composite mask. Larger values can cause geometry drift; 0 keeps the original sampling boundary."),
                io.Mask.Input("mask", optional=True,
                              tooltip="Required for inpaint. For outpaint, optionally edit regions inside the source too."),
                io.Image.Input("completed_first_frame", optional=True,
                               tooltip="Optional already-completed full-canvas opening frame. Must match the sampling canvas. Original protected pixels are restored over it. Use the Inpaint Guide node before the guider to condition subsequent frames."),
            ],
            outputs=[io.Latent.Output(), Edit.Output(display_name="edit"),
                     io.Mask.Output(display_name="edit_mask"), io.Int.Output(display_name="width"),
                     io.Int.Output(display_name="height"), io.Int.Output(display_name="length"),
                     io.Image.Output(display_name="plate")],
        )

    @classmethod
    def execute(cls, vae, images, operation, length=0, grow_mask=0, feather=8,
                invert_mask=False, mask=None, completed_first_frame=None, sampling_overlap=0):
        if images.ndim != 4 or images.shape[0] == 0 or images.shape[-1] < 3:
            raise ValueError("Source must be a nonempty IMAGE frame batch.")
        images = images[..., :3]
        count, in_h, in_w = images.shape[:3]
        mode = operation["operation"]
        if mode == "inpaint" and mask is None:
            raise ValueError("Connect a mask for inpainting; white edits and black preserves.")
        supplied_mask = _input_mask(mask, images, invert_mask)
        if mode == "outpaint":
            width = (int(operation["canvas_width"]) + 31) // 32 * 32
            height = (int(operation["canvas_height"]) + 31) // 32 * 32
            scale = min(width / in_w, height / in_h) * float(operation["source_scale"])
            if not 0 < float(operation["source_scale"]) <= 1:
                raise ValueError("source_scale must be greater than 0 and at most 1.")
            sw, sh = max(1, round(in_w * scale)), max(1, round(in_h * scale))
            frames = F.interpolate(images.movedim(-1, 1), size=(sh, sw), mode="bilinear", align_corners=False)
            supplied_mask = F.interpolate(supplied_mask.unsqueeze(1), size=(sh, sw), mode="bilinear", align_corners=False)[:, 0]
            left, top = (width - sw) // 2, (height - sh) // 2
            pad = (left, width - sw - left, top, height - sh - top)
            source = F.pad(frames, pad, mode="replicate").movedim(1, -1)
            alpha = F.pad(supplied_mask, pad, value=1.0)
            crop = (height, width)
            source_box = (left, top, sw, sh)
        elif mode == "inpaint":
            width, height = (in_w + 31) // 32 * 32, (in_h + 31) // 32 * 32
            pad = (0, width - in_w, 0, height - in_h)
            source = F.pad(images.movedim(-1, 1), pad, mode="replicate").movedim(1, -1)
            alpha = F.pad(_edit_alpha(supplied_mask, int(grow_mask), int(feather)), pad, value=1.0)
            crop = (in_h, in_w)
            source_box = (0, 0, in_w, in_h)
        else:
            raise ValueError("Choose inpaint or outpaint.")

        count = int(length) if length else count
        if count < 1:
            raise ValueError("Frame count must be positive.")
        source = _timeline(source, count)
        if mode == "outpaint":
            alpha = _edit_alpha(alpha, int(grow_mask), int(feather))
        alpha = _timeline(alpha, count)
        frame_count = _aligned_length(count)
        first = None
        if completed_first_frame is not None:
            if completed_first_frame.shape[0] < 1 or tuple(completed_first_frame.shape[1:3]) != (height, width):
                raise ValueError(f"completed_first_frame must match the {width}x{height} sampling canvas.")
            first = torch.lerp(source[:1], completed_first_frame[:1, ..., :3].to(source), alpha[:1, ..., None])

        dev = comfy.model_management.intermediate_device()
        latent_t = 2 + (frame_count - 5) // 17 * 5
        noise_mask = _latent_mask(alpha, frame_count, latent_t, height // 16, width // 16).to(dev)
        noise_mask = _sampling_overlap(noise_mask, sampling_overlap)
        if first is not None:
            noise_mask[:, :, 0] = 0.0
        if torch.all(noise_mask == 1):
            video = torch.zeros((1, 24, latent_t, height // 16, width // 16), device=dev)
        else:
            encode_source = source
            if mode == "inpaint":
                encode_source = torch.lerp(source, torch.full_like(source, 0.5), alpha[..., None])
            encode_source = _timeline(encode_source, frame_count)
            if first is not None:
                encode_source = encode_source.clone()
                encode_source[:1] = first
            video = vae.encode(encode_source).to(dev)
            if tuple(video.shape) != (1, 24, latent_t, height // 16, width // 16):
                raise ValueError("Expected a MiniMax H3 video VAE with 24 channels and 16x spatial compression.")
            video = video * (1.0 - noise_mask)

        audio = torch.zeros((1, 32, 2, round(frame_count / 24 * 40)), device=dev)
        latent = {"samples": comfy.nested_tensor.NestedTensor((video, audio)),
                  "noise_mask": comfy.nested_tensor.NestedTensor((noise_mask, torch.ones_like(audio)))}
        edit = {"source": source, "alpha": alpha, "crop": crop, "source_box": source_box, "first": first}
        return io.NodeOutput(latent, edit, alpha, width, height, frame_count, source)


class MuffinsMinimaxInpaintGuide(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MuffinsMinimaxInpaintGuide",
            display_name="Muffins Minimax Inpaint Guide",
            category="Muffins/MiniMax H3",
            description="When a completed opening frame was supplied, add its source-restored image as native H3 frame-zero conditioning. Otherwise leave conditioning unchanged. Wire before BasicGuider.",
            inputs=[io.Conditioning.Input("positive"), io.Vae.Input("vae"), Edit.Input("edit")],
            outputs=[io.Conditioning.Output()],
        )

    @classmethod
    def execute(cls, positive, vae, edit):
        first = edit.get("first")
        if first is None:
            return io.NodeOutput(positive)
        keyframes = list(positive[0][1].get("minimax_keyframes", []))
        if any(k.get("resolved_frame_index") == 0 and k.get("latent") is not None for k in keyframes):
            raise ValueError("A frame-zero image guide already exists. Use one completed opening-frame guide.")
        z = vae.encode(first)
        if tuple(z.shape) != (1, 24, 1, first.shape[1] // 16, first.shape[2] // 16):
            raise ValueError("Use the same MiniMax H3 video VAE as the preparation node.")
        keyframes.append({"resolved_frame_index": 0, "latent": z})
        return io.NodeOutput(node_helpers.conditioning_set_values(positive, {"minimax_keyframes": keyframes}))


class _MaskedModel(comfy.samplers.KSamplerX0Inpaint):
    def __init__(self, model, mask):
        super().__init__(model.inner_model, model.sigmas)
        self.latent_image = model.latent_image
        self.noise = model.noise
        self.mask = mask.to(self.latent_image)

    def __call__(self, x, sigma, denoise_mask=None, **kwargs):
        sampling = self.inner_model.inner_model.model_sampling
        known = sampling.noise_scaling(sigma, self.noise, self.latent_image)
        x = torch.lerp(known, x, self.mask)
        predicted = self.inner_model(x, sigma, **kwargs)
        return torch.lerp(self.latent_image, predicted, self.mask)


class MuffinsMinimaxInpaintSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MuffinsMinimaxInpaintSampler",
            display_name="Muffins Minimax Inpaint Sampler",
            category="Muffins/MiniMax H3",
            description="Use H3's native masked timestep conditioning by default. Standard flow masking is an experimental comparison mode and can produce shifted or duplicated geometry. Neither mode patches model methods.",
            inputs=[io.Noise.Input("noise"), io.Guider.Input("guider"), io.Sampler.Input("sampler"),
                    io.Sigmas.Input("sigmas"), io.Latent.Input("latent_image"),
                    io.Combo.Input("method", options=["native", "standard"], default="native")],
            outputs=[io.Latent.Output()],
        )

    @classmethod
    def execute(cls, noise, guider, sampler, sigmas, latent_image, method="native"):
        samples = latent_image["samples"]
        if not samples.is_nested or len(samples.unbind()) != 2 or "noise_mask" not in latent_image:
            raise ValueError("Use the LATENT from Muffins Minimax Inpaint.")
        denoise_mask = latent_image["noise_mask"]
        if not denoise_mask.is_nested or len(denoise_mask.unbind()) != 2:
            raise ValueError("Use the paired video/audio mask from Muffins Minimax Inpaint.")
        selected = sampler
        if method == "standard":
            if not isinstance(sampler, comfy.samplers.KSAMPLER):
                raise ValueError("Standard mode requires a KSAMPLER, such as KSamplerSelect/res_multistep.")
            streams = samples.unbind()
            masks = denoise_mask.unbind()
            masks = [comfy.sampler_helpers.prepare_mask(m, x.shape, x.device) for m, x in zip(masks, streams)]
            packed_mask, _ = comfy.utils.pack_latents(masks)

            def masked_sampler(model, x, *args, **kwargs):
                return sampler.sampler_function(_MaskedModel(model, packed_mask), x, *args, **kwargs)

            selected = comfy.samplers.KSAMPLER(masked_sampler, dict(sampler.extra_options), dict(sampler.inpaint_options))
            denoise_mask = None
        elif method != "native":
            raise ValueError("Choose standard or native sampling.")

        callback = latent_preview.prepare_callback(guider.model_patcher, sigmas.shape[-1] - 1)
        result = guider.sample(noise.generate_noise(latent_image), samples, selected, sigmas,
                               denoise_mask=denoise_mask, callback=callback,
                               disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=noise.seed)
        out = latent_image.copy()
        out["samples"] = result.to(comfy.model_management.intermediate_device())
        return io.NodeOutput(out)


class MuffinsMinimaxInpaintComposite(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MuffinsMinimaxInpaintComposite",
            display_name="Muffins Minimax Inpaint Composite",
            category="Muffins/MiniMax H3",
            description="Restore protected source pixels, apply the full-resolution soft mask, remove the H3 padding tail, and crop any alignment padding. Use after VAEDecode.",
            inputs=[io.Image.Input("generated"), Edit.Input("edit")],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, generated, edit):
        source, alpha = edit["source"], edit["alpha"]
        if generated.shape[0] < source.shape[0] or tuple(generated.shape[1:3]) != tuple(source.shape[1:3]):
            raise ValueError("Decoded output must cover the prepared frame count and match the sampling canvas.")
        result = torch.lerp(source, generated[:source.shape[0], ..., :3].to(source), alpha[..., None])
        if edit["first"] is not None:
            result[:1] = edit["first"]
        height, width = edit["crop"]
        return io.NodeOutput(result[:, :height, :width].contiguous())


class MuffinsMinimaxInpaintExtension(ComfyExtension):
    async def get_node_list(self):
        return [MuffinsMinimaxInpaint, MuffinsMinimaxInpaintGuide,
                MuffinsMinimaxInpaintSampler, MuffinsMinimaxInpaintComposite]


async def comfy_entrypoint():
    return MuffinsMinimaxInpaintExtension()
