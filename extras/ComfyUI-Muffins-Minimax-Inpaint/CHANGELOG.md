# Changes

## 0.1.1

- Added Inpaint Guide conditioning: a supplied completed opening image is now
  used as native H3 frame-zero conditioning in the updated workflows, instead
  of only pinning the opening target latent. Without an opening image it is a
  no-op. Duplicate frame-zero image guides are rejected.
- Made native H3 mask conditioning the sampler default. The previous standard
  default produced duplicate/shifted subject geometry in actual outpainting tests.
  Existing workflows explicitly set to standard must select native themselves or
  load the updated example.
- Fixed a composite-feather discontinuity: the original box-blur/max approach
  could jump from approximately 0.5 to 1.0 at the edit boundary. Feathering now
  uses a distance ramp that approaches full edit strength at that boundary.
- Preserved soft-mask strength when extending its feather into black regions.
- Added an independent, advanced `sampling_overlap` control. It changes only the
  latent sampling mask, not the full-resolution final composite mask. Default 0
  retains the old working boundary; large overlaps can introduce geometry drift.
- Calculate a static outpaint feather before broadcasting it through time.
- Added regression tests for boundary continuity, thin/soft masks, and overlap
  leaving the visible mask and source picture unchanged.

## 0.1.0

- Initial separate preparation, sampler and composite nodes for MiniMax H3.
- Correct temporal mask pooling and exact protected-pixel compositing.
- Optional completed opening-frame anchor.
