"""Run with the portable Python, --comfy-root pointing at the ComfyUI folder."""

import argparse
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

parser = argparse.ArgumentParser()
parser.add_argument("--comfy-root", required=True)
args, remaining = parser.parse_known_args()
sys.path.insert(0, args.comfy_root)
sys.argv = [sys.argv[0], "--cpu"]

import torch
import comfy.model_sampling
import comfy.nested_tensor
import comfy.utils

spec = importlib.util.spec_from_file_location("muffins_inpaint_under_test", Path(__file__).parents[1] / "nodes.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
sys.argv = [sys.argv[0], *remaining]


class FakeVAE:
    def __init__(self):
        self.frames = None

    def encode(self, frames):
        self.frames = frames.clone()
        length = frames.shape[0]
        latent_t = 1 if length == 1 else 2 + (length - 5) // 17 * 5
        return torch.full((1, 24, latent_t,
                           frames.shape[1] // 16, frames.shape[2] // 16), 0.25)


class PreparationTests(unittest.TestCase):
    def prepare(self, frames, mask=None, **kwargs):
        self.vae = FakeVAE()
        return m.MuffinsMinimaxInpaint.execute(self.vae, frames, mask=mask,
                                              feather=kwargs.pop("feather", 0), **kwargs).result

    def test_v3_schemas(self):
        schemas = [c.GET_SCHEMA() for c in (m.MuffinsMinimaxInpaint, m.MuffinsMinimaxInpaintGuide,
                    m.MuffinsMinimaxInpaintSampler, m.MuffinsMinimaxInpaintComposite)]
        self.assertEqual(len({s.node_id for s in schemas}), 4)

    def test_feather_reaches_boundary_without_half_strength_jump(self):
        mask = torch.zeros(1, 64, 64)
        mask[:, :, :32] = 1
        alpha = m._edit_alpha(mask, 0, 20)
        self.assertEqual(alpha[0, 32, 31], 1)
        self.assertAlmostEqual(alpha[0, 32, 32].item(), 20 / 21, places=6)
        self.assertEqual(alpha[0, 32, 52], 0)
        differences = alpha[0, 32, 31:53].diff()
        self.assertTrue(torch.all(differences <= 0))
        self.assertLess(differences.abs().max().item(), .05)

    def test_feather_handles_thin_edits_and_soft_mask_strength(self):
        mask = torch.zeros(1, 64, 64)
        mask[:, 32, 32] = .25
        alpha = m._edit_alpha(mask, 0, 8)
        self.assertEqual(alpha[0, 32, 32], .25)
        self.assertAlmostEqual(alpha[0, 32, 33].item(), .25 * 8 / 9, places=6)
        self.assertEqual(alpha[0, 0, 0], 0)
        self.assertTrue(torch.equal(m._edit_alpha(torch.zeros_like(mask), 0, 8), torch.zeros_like(mask)))

    def test_hidden_overlap_does_not_change_visible_edit_or_source(self):
        images = torch.rand(5, 96, 96, 3)
        mask = torch.zeros(1, 96, 96)
        mask[:, 48, 48] = 1
        base, edit0, alpha0, *_ = self.prepare(images, mask, operation={"operation": "inpaint"})
        expanded, edit1, alpha1, *_ = self.prepare(images, mask, operation={"operation": "inpaint"}, sampling_overlap=16)
        self.assertTrue(torch.equal(alpha0, alpha1))
        self.assertTrue(torch.equal(edit0["source"], edit1["source"]))
        self.assertGreater(expanded["noise_mask"].unbind()[0].sum(), base["noise_mask"].unbind()[0].sum())
        result = m.MuffinsMinimaxInpaintComposite.execute(torch.zeros(5, 96, 96, 3), edit1).result[0]
        self.assertTrue(torch.equal(result[:, :48], images[:, :48]))

    def test_outpaint_preserves_geometry_and_all_four_edges(self):
        source = torch.rand(2, 32, 16, 3)
        latent, edit, alpha, width, height, length, _ = self.prepare(source,
            operation={"operation": "outpaint", "canvas_width": 64, "canvas_height": 64, "source_scale": 0.5})
        self.assertEqual((width, height, length), (64, 64, 5))
        self.assertEqual(edit["source_box"], (24, 16, 16, 32))
        self.assertTrue(torch.equal(edit["source"][:, 16:48, 24:40], source))
        for edge in (alpha[:, 0], alpha[:, -1], alpha[:, :, 0], alpha[:, :, -1]):
            self.assertTrue(torch.all(edge == 1))
        self.assertTrue(torch.all(alpha[:, 16:48, 24:40] == 0))
        self.assertEqual(tuple(latent["samples"].unbind()[0].shape), (1, 24, 2, 4, 4))

    def test_temporal_max_pool_keeps_brief_moving_mask(self):
        images = torch.rand(22, 64, 64, 3)
        mask = torch.zeros(22, 64, 64)
        mask[1, 0, 0] = 1
        latent, *_ = self.prepare(images, mask, operation={"operation": "inpaint"})
        mask = latent["noise_mask"].unbind()[0]
        self.assertEqual(mask[0, 0, 0, 0, 0], 0)
        self.assertEqual(mask[0, 0, 1, 0, 0], 1)
        self.assertEqual(mask[0, 0, 2, 0, 0], 0)
        self.assertEqual(mask.sum(), 1)

    def test_single_pixel_at_last_corner_is_not_lost(self):
        images = torch.rand(5, 64, 64, 3)
        mask = torch.zeros(1, 64, 64)
        mask[:, -1, -1] = 1
        latent, *_ = self.prepare(images, mask, operation={"operation": "inpaint"})
        video_mask = latent["noise_mask"].unbind()[0]
        self.assertTrue(torch.all(video_mask[..., -1, -1] == 1))
        self.assertTrue(torch.all(latent["samples"].unbind()[0][..., -1, -1] == 0))

    def test_static_mask_broadcast_and_aligned_tail(self):
        images = torch.rand(49, 64, 64, 3)
        mask = torch.zeros(1, 64, 64)
        mask[:, :16] = 1
        latent, edit, _, _, _, length, _ = self.prepare(images, mask, operation={"operation": "inpaint"})
        self.assertEqual(length, 56)
        self.assertEqual(self.vae.frames.shape[0], 56)
        self.assertTrue(torch.equal(self.vae.frames[48], self.vae.frames[-1]))
        masks = latent["noise_mask"].unbind()
        self.assertEqual(tuple(masks[0].shape), (1, 1, 17, 4, 4))
        self.assertTrue(torch.equal(masks[0][:, :, 0], masks[0][:, :, -1]))
        self.assertTrue(torch.all(masks[1] == 1))
        result = m.MuffinsMinimaxInpaintComposite.execute(torch.rand(56, 64, 64, 3), edit).result[0]
        self.assertEqual(result.shape[0], 49)
        self.assertTrue(torch.equal(result[:, 16:], images[:, 16:]))

    def test_all_white_matches_empty_h3_latent(self):
        latent, *_ = self.prepare(torch.rand(5, 64, 64, 3), torch.ones(1, 64, 64),
                                  operation={"operation": "inpaint"})
        self.assertIsNone(self.vae.frames)
        self.assertTrue(all(torch.count_nonzero(x) == 0 for x in latent["samples"].unbind()))

    def test_alignment_padding_does_not_edit_source(self):
        images = torch.rand(1, 35, 37, 3)
        _, edit, _, width, height, _, _ = self.prepare(images, torch.zeros(1, 35, 37),
            operation={"operation": "inpaint"}, feather=8)
        self.assertEqual((width, height), (64, 64))
        result = m.MuffinsMinimaxInpaintComposite.execute(torch.rand(5, 64, 64, 3), edit).result[0]
        self.assertTrue(torch.equal(result, images))

    def test_inversion_does_not_invert_automatic_padding(self):
        _, _, alpha, *_ = self.prepare(torch.rand(2, 32, 32, 3), torch.ones(1, 32, 32),
            operation={"operation": "outpaint", "canvas_width": 64, "canvas_height": 64, "source_scale": 0.5},
            invert_mask=True, feather=3)
        self.assertTrue(torch.all(alpha[:, 0] == 1))
        self.assertTrue(torch.all(alpha[:, 32, 32] == 0))

    def test_completed_opening_frame_and_original_pixels(self):
        images = torch.rand(2, 32, 32, 3)
        anchor = torch.rand(1, 64, 64, 3)
        latent, edit, *_ = self.prepare(images,
            operation={"operation": "outpaint", "canvas_width": 64, "canvas_height": 64, "source_scale": 0.5},
            completed_first_frame=anchor)
        self.assertTrue(torch.all(latent["noise_mask"].unbind()[0][:, :, 0] == 0))
        self.assertTrue(torch.equal(self.vae.frames[:1], edit["first"]))
        result = m.MuffinsMinimaxInpaintComposite.execute(torch.zeros(5, 64, 64, 3), edit).result[0]
        self.assertTrue(torch.equal(result[:1], edit["first"]))
        self.assertTrue(torch.equal(result[:, 16:48, 16:48], images))
        self.assertTrue(torch.equal(result[:1, :16], anchor[:, :16]))

    def test_bad_mask_timeline_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one mask for each"):
            self.prepare(torch.rand(22, 64, 64, 3), torch.zeros(3, 64, 64),
                         operation={"operation": "inpaint"})

    def test_inpaint_requires_mask(self):
        with self.assertRaisesRegex(ValueError, "Connect a mask"):
            self.prepare(torch.rand(5, 64, 64, 3), operation={"operation": "inpaint"})


class GuideTests(unittest.TestCase):
    def test_no_anchor_does_not_encode_or_change_conditioning(self):
        positive = [[torch.zeros(1), {}]]
        vae = FakeVAE()
        result = m.MuffinsMinimaxInpaintGuide.execute(positive, vae, {"first": None}).result[0]
        self.assertIs(result, positive)
        self.assertIsNone(vae.frames)

    def test_anchor_adds_frame_zero_without_mutating_existing_guides(self):
        old = [{"resolved_frame_index": 5, "latent": torch.zeros(1)},
               {"resolved_frame_index": 0, "audio_latent": torch.zeros(1)}]
        refs = [{"kind": "video"}]
        positive = [[torch.zeros(1), {"minimax_keyframes": old, "minimax_refs": refs}]]
        first = torch.rand(1, 64, 64, 3)
        vae = FakeVAE()
        result = m.MuffinsMinimaxInpaintGuide.execute(positive, vae, {"first": first}).result[0]
        guides = result[0][1]["minimax_keyframes"]
        self.assertEqual(len(old), 2)
        self.assertEqual(len(guides), 3)
        self.assertEqual(guides[-1]["resolved_frame_index"], 0)
        self.assertEqual(tuple(guides[-1]["latent"].shape), (1, 24, 1, 4, 4))
        self.assertIs(result[0][1]["minimax_refs"], refs)
        self.assertTrue(torch.equal(vae.frames, first))

    def test_duplicate_opening_image_guide_is_rejected(self):
        positive = [[torch.zeros(1), {"minimax_keyframes": [{"resolved_frame_index": 0, "latent": torch.zeros(1)}]}]]
        with self.assertRaisesRegex(ValueError, "already exists"):
            m.MuffinsMinimaxInpaintGuide.execute(positive, FakeVAE(), {"first": torch.rand(1, 64, 64, 3)})


class SamplerTests(unittest.TestCase):
    def test_real_euler_loop_routes_masks_without_native_model_conditions(self):
        class Sampling(comfy.model_sampling.CONST):
            sigma_max = torch.tensor(1.0)

        class Guider:
            def __init__(self):
                self.inner_model = SimpleNamespace(model_sampling=Sampling())
                self.model_patcher = SimpleNamespace(model=self.inner_model,
                    get_model_object=lambda name: getattr(self.inner_model, name))
                self.cfg = 1.0
                self.calls = 0

            def __call__(self, x, sigma, **kwargs):
                self.calls += 1
                self.assert_no_mask = "denoise_mask" not in kwargs
                return torch.full_like(x, 0.7)

            def sample(self, noise, samples, sampler, sigmas, denoise_mask, callback, disable_pbar, seed):
                if denoise_mask is not None:
                    raise AssertionError("Native masked conditioning must not be requested in standard mode")
                clean, shapes = comfy.utils.pack_latents(samples.unbind())
                noise, _ = comfy.utils.pack_latents(noise.unbind())
                result = sampler.sample(self, sigmas, {"seed": seed, "model_options": {}},
                                        callback, noise, clean, denoise_mask=None, disable_pbar=True)
                return comfy.nested_tensor.NestedTensor(comfy.utils.unpack_latents(result, shapes))

        class Noise:
            seed = 42

            def generate_noise(self, latent):
                return comfy.nested_tensor.NestedTensor([torch.full_like(x, .8) for x in latent["samples"].unbind()])

        video = torch.full((1, 24, 2, 2, 2), .3)
        audio = torch.zeros((1, 32, 2, 8))
        mask = torch.zeros((1, 1, 2, 2, 2))
        mask[..., 1] = 1
        latent = {"samples": comfy.nested_tensor.NestedTensor((video, audio)),
                  "noise_mask": comfy.nested_tensor.NestedTensor((mask, torch.ones_like(audio)))}
        for name in ("euler", "res_multistep"):
            with self.subTest(sampler=name):
                guider = Guider()
                before = dict(guider.inner_model.__dict__)
                with patch.object(m.latent_preview, "prepare_callback", return_value=None):
                    result = m.MuffinsMinimaxInpaintSampler.execute(Noise(), guider,
                        comfy.samplers.ksampler(name), torch.tensor([1., .75, .5, 0.]), latent, method="standard").result[0]
                out_video, out_audio = result["samples"].unbind()
                self.assertGreaterEqual(guider.calls, 2)
                self.assertTrue(guider.assert_no_mask)
                self.assertTrue(torch.equal(out_video[..., 0], video[..., 0]))
                self.assertTrue(torch.allclose(out_video[..., 1], torch.tensor(.7)))
                self.assertTrue(torch.allclose(out_audio, torch.tensor(.7)))
                self.assertEqual(guider.inner_model.__dict__, before)

    def test_default_native_route_keeps_paired_mask_and_selected_sampler(self):
        samples = comfy.nested_tensor.NestedTensor((torch.zeros(1, 24, 2, 2, 2), torch.zeros(1, 32, 2, 8)))
        masks = comfy.nested_tensor.NestedTensor((torch.zeros(1, 1, 2, 2, 2), torch.ones(1, 32, 2, 8)))
        chosen = comfy.samplers.ksampler("res_multistep")

        class Guider:
            model_patcher = object()

            def sample(self, noise, latent, sampler, sigmas, denoise_mask, **kwargs):
                if denoise_mask is not masks or sampler is not chosen:
                    raise AssertionError("Native mode must forward the original paired mask and sampler")
                return latent

        noise = SimpleNamespace(seed=42, generate_noise=lambda latent: samples)
        with patch.object(m.latent_preview, "prepare_callback", return_value=None):
            result = m.MuffinsMinimaxInpaintSampler.execute(noise, Guider(), chosen,
                torch.tensor([1., 0.]), {"samples": samples, "noise_mask": masks}).result[0]
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(result["samples"].unbind(), samples.unbind())))

    def test_known_pixels_have_correct_noise_and_clean_prediction(self):
        clean = torch.full((1, 1, 4), 0.3)
        noise = torch.full_like(clean, 0.8)
        mask = torch.tensor([[[0., 1., 0., 1.]]])

        class Guider:
            inner_model = SimpleNamespace(model_sampling=comfy.model_sampling.CONST())

            def __call__(self, x, sigma, **kwargs):
                self.seen = x.clone()
                self.kwargs = kwargs
                return torch.full_like(x, 0.7)

        guider = Guider()
        base = SimpleNamespace(inner_model=guider, sigmas=torch.tensor([1., .5, 0.]),
                               latent_image=clean, noise=noise)
        wrapped = m._MaskedModel(base, mask)
        result = wrapped(torch.full_like(clean, 9), torch.tensor([.5]), denoise_mask=None, seed=123)
        self.assertTrue(torch.allclose(guider.seen[..., ::2], torch.tensor(.55)))
        self.assertTrue(torch.all(guider.seen[..., 1::2] == 9))
        self.assertTrue(torch.equal(result[..., ::2], clean[..., ::2]))
        self.assertTrue(torch.allclose(result[..., 1::2], torch.tensor(.7)))
        self.assertEqual(guider.kwargs, {"seed": 123})
        self.assertFalse(hasattr(guider.inner_model, "extra_conds"))


if __name__ == "__main__":
    unittest.main()
