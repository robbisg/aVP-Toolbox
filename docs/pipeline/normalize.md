# Normalization

The normalization stage straightens, linearizes, and normalizes the optic
nerve along its longitudinal axis, enabling comparison across subjects
regardless of individual length variability.

## Steps

### Straightening and linearization (`_03a_normalize`)

1. Loads the combined nerve mask for each subject and hemisphere.
2. Iterates over axial slices from orbital to cranial, finds the centroid of
   each cross-section, and shifts it to the image centre (straightening).
3. Builds a **10× upsampled linearized** volume where gaps between
   consecutive slices are filled proportionally to the 3-D inter-centroid
   distance.
4. Normalizes the linearized volume to a fixed anatomical length of
   **104 slices** (after 10× expansion: 1041 slices), preserving proportional
   segment lengths.
5. Outputs:
   - `on<side>_linearize_4bc.nii.gz`
   - `on<side>_normalized_4bc.nii.gz`
   - `results/CSA_slice.xlsx` (per-slice morphometry)

### Isotropic resampling (`_03b_resample`)

Resamples both linearized and normalized images to **isotropic 0.6 mm**
resolution using nearest-neighbour interpolation, producing
`*_iso06.nii.gz` files.

### Morphometric statistics (`_03c_normalize`)

Computes per-slice area, eccentricity, and axis lengths from the resampled
images. Detects segment transitions and accumulates per-segment averages.

Outputs:

- `results/CSA_slice_iso.xlsx`
- `results/CSA_section_iso06.xlsx`
- `results/CSA_total_iso06.xlsx`

## Command

```bash
avp_all --root-dir /path/to/study --steps normalize-normalize_stats
```
