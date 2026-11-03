# Muffins Minimax Inpaint

Four MiniMax H3 editing nodes, supplied as a separate installable ComfyUI extension:

- **Muffins Minimax Inpaint** prepares a fixed source canvas and masks.
- **Muffins Minimax Inpaint Guide** adds a supplied compatible opening frame as native H3 conditioning.
- **Muffins Minimax Inpaint Sampler** routes paired video/audio masks through native H3 sampling by default.
- **Muffins Minimax Inpaint Composite** restores protected source pixels, blends edit boundaries and removes temporal alignment padding.

## Install

Copy this entire `ComfyUI-Muffins-Minimax-Inpaint` folder out of `extras` into
`ComfyUI/custom_nodes/ComfyUI-Muffins-Minimax-Inpaint`, beside the main
`Muffins-Flat-2-Panoramic-node` folder, then restart ComfyUI. ComfyUI does not
load this nested extras folder automatically. If the standalone Muffins Minimax
extension is already installed, update that copy; do not install a second copy.
The existing panoramic extension and its node loader remain unchanged.

Requires ComfyUI with native MiniMax H3 and V3 node APIs (tested on 0.43.2).
NumPy and SciPy are needed; they are normally present in ComfyUI. If missing,
install this folder's requirements with the same Python environment as ComfyUI.
Model files are selected separately and are not included.

## Connections

Source frames + H3 video VAE -> Inpaint -> Inpaint Sampler -> VAEDecode -> Composite.
Pass Inpaint's `edit` output into Composite. Keep H3 Ref conditioning, the normal
video/audio sigma shifts, noise, selected sampler and scheduler connected.

For outpaint, select `outpaint`, choose a canvas, and connect the original
unpadded source. A lower `source_scale` creates more surrounding space at one
fixed source placement; it does not animate a zoom. White mask pixels regenerate,
black preserves. An optional mask adds edits inside the original picture.

`feather` changes the visible blend; `sampling_overlap` changes only the hidden
sampling context band. Native masking is the default. The experimental standard
path can generate duplicate or shifted subject geometry.

A generated wide reference image can be used with MiniMaxH3ReferenceToVideo as
semantic scenery guidance. Do not also force it into `completed_first_frame`
unless its geometry already matches the source canvas. For a compatible opening
frame, connect Inpaint's `edit`, VAE and positive conditioning through Inpaint
Guide before BasicGuider. Composite restores the protected source over that guide.
A semantic reference image is different from an exact pixel keyframe.

Source audio must be connected separately to the final video combiner. The nodes
preserve protected RGB pixels before lossy encoding; fully seamless scenery and
temporal consistency remain model-dependent. See VALIDATION.md for tested scope.

## Tests and attribution

Run `python tests/test_nodes.py --comfy-root PATH_TO_COMFYUI -v` using ComfyUI's
Python. The 20 CPU tests cover schemas, canvas geometry, temporal masks, feather,
source restoration, native routing, and guide conditioning.

Derived from https://github.com/nuvulabs/ComfyUI-MiniMaxH3-Inpaint under MIT.
The upstream license and copyright are retained in LICENSE. MiniMax model weights
have their own license and are not distributed here.
