# Validation — 0.1.1

Target: Windows portable ComfyUI 0.43.2, Python 3.13.12, PyTorch 2.13.0+cu130,
RTX 3090. Only this separate extension is changed.

20 automated tests pass. Coverage includes all four V3 schemas; geometry and
outer edges; temporal mask pooling and 49→56 alignment; mask inversion;
distance-feather continuity and soft strength; independent sampling overlap;
exact protected-pixel compositing; completed first-frame restoration; native
mask forwarding; actual Euler/res_multistep loops with a deterministic denoiser;
and guide conditioning, existing guide preservation, and duplicate rejection.
See test-results.txt.

Actual installed H3 video VAE checks used 64×64 canvases: five-frame inpaint
encoded [1,24,2,4,4] and decoded five frames; 49-frame anchored outpaint encoded
[1,24,17,4,4], decoded 56, and composited 49. Protected pixels and completed first
frame matched exactly as tensors. See vae_validation.json. Video encoding is lossy.

Actual 640×640, 49-frame GPU diffusion comparisons used the installed Ref model,
8-step Ref Turbo LoRA, res_multistep/linear_quadratic, denoise 1 and video/audio
sigma shifts 12/3. The supplied black blobs and glow artifacts were already
present before final compositing. Standard mode often generated duplicate or
shifted subjects. Native conditioning materially improved this scene. Independent
32-pixel sampling overlap and corrected 20-pixel feather helped the working join,
but did not alone guarantee clean scenery. Base-model 24-step native testing
left blank bars; it is not shipped as a recommended workflow.

The cleanest test used a completed opening image, source-restored in the prepare
node and added as native H3 frame-zero conditioning. Inspected frames
0, 1, 4, 12, 24 and 48 showed stable scenery without the circled black blobs or
neon glows. This is evidence for this clip, not a guarantee for arbitrary videos.
The source stays at one fixed scale and position; no animated zoom is added.
Automatic unanchored outpainting remains less reliable. Faint style or geometry
mismatches may still require a better guide or another generation.

Workflow checks performed separately retained the optional scene prompt and modified only
the video-outpainting branch. Workflow files are not included in this extension package. Existing upstream extension/core source hashes
are checked separately during packaging; no such files are replaced.
