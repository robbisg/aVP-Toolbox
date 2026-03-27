# Data Preparation

The preparation pipeline converts raw manual segmentation NIfTI files into
the standardized multi-label combined masks used by all downstream steps.

## Steps

### 1. Segmentation extraction (`_01a_segmentation_prep`)

- Reads per-subject raw segmentation files from `data/orig/<subject>/`.
- Applies intensity thresholds to isolate each anatomical region and assigns
  segment-specific label values (powers of two).
- Saves one NIfTI file per region/side to `data/proc/<subject>/`.
- Combines all regions into a single multi-label `on_<side>.nii.gz`.

### 2. Affine correction (`_01b_affine_prep`)

- Validates and repairs `sform`/`qform` consistency in the NIfTI headers.
- Recomputes the affine translation using the centre of mass of the nerve mask.
- Processes `on_l.nii.gz` and `on_r.nii.gz` in-place.

### Optional sanity check (debug mode)

When `--debug` is passed, `_00_sanity_check` verifies that all subjects share
the same voxel resolution and origin, and writes a CSV report to
`affine_sanity_check.csv`.

## Command

```bash
avp_all --root-dir /path/to/study --steps prep
```
