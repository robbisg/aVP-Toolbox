#!/usr/bin/env python3
"""
This script is part of the aVP-Toolbox software.

Applies the optic nerve normalization computed by _03a to additional images
(e.g. MP2RAGE T1 maps) that live in the same voxel space as the original
segmentation, and extracts per-slice values within the aVP mask.

Reads in:
- results/CSA_slice.xlsx: per-slice transform (original slice, circular shifts,
  upsampled gaps) written by _03a
- data/proc/<subject>/on_<side>.nii.gz: segmentation mask in native space
- data/proc/<subject>/on<side>_{linearize,normalized}_4bc.nii.gz: reference
  geometry written by _03a
- data/<name>/<subject>/{onc,onl,onr,otl,otr}.nii.gz: additional images
  (e.g. name = t1) given with --extra-imgs, same grid as the
  segmentations in data/orig/<subject>/

Produces:
- data/proc/<subject>/<name><side>_{linearize,normalized}_4bc_iso06.nii.gz
- columns <name>_mean, <name>_median, <name>_std, <name>_nvox added to
  results/CSA_slice_iso.xlsx
"""

import os
import numpy as np
import nibabel as nib
import pandas as pd
from skimage import measure
import logging
from avpy.config import (
    RESOLUTION_INCREASE, NORMALIZED_N_SLICES, NORM_TARGET_SHAPE,
    LINEARIZE_SUFFIX, NORMALIZE_SUFFIX,
    ISO_LINEARIZE_SUFFIX, ISO_NORMALIZE_SUFFIX, NAME_TO_LABEL,
)
from avpy._03b_resample import resample_to_iso
logger = logging.getLogger(__name__)

NAME = "apply_normalization"

MERGE_KEYS = ['subject', 'side', 'image_type', 'original_slice_yz']


def compute_slice_gaps(sliceframe, zooms):
    """Recompute slice_gap_upsampled as in _03a (for CSA_slice.xlsx files
    written before the column was kept)."""
    x_res, y_res, z_res = zooms[:3]
    x = sliceframe['orig_centroid_x'].values
    z = sliceframe['orig_centroid_z'].values
    y = sliceframe['original_slice_yz'].values

    gaps = []
    for i in range(len(sliceframe)):
        if i == 0:
            x_prev, z_prev, y_prev = x[i], z[i], y[i] + 1
        else:
            x_prev, z_prev, y_prev = x[i-1], z[i-1], y[i-1]

        xx = x_res * np.round(x[i] - x_prev)
        yy = y_res * np.round(y[i] - y_prev)
        zz = z_res * np.round(z[i] - z_prev)
        distance = np.sqrt(xx*xx + yy*yy + zz*zz)
        residual_distance = distance - y_res
        gaps.append(round(residual_distance / y_res * RESOLUTION_INCREASE))

    return np.array(gaps, dtype=int)


def center_slices(volume, sliceframe, is_mask=False):
    """Shift each processed slice so the nerve centroid is at image center.

    For the mask, only the largest connected component is kept, as in _03a.
    """
    centered = volume.copy()
    for y, dx, dz in sliceframe[['original_slice_yz', 'circshift_x', 'circshift_z']].values:
        selected_y_slice = volume[:, y, :].copy()
        if is_mask:
            labeled_image = measure.label(selected_y_slice > 0)
            props = measure.regionprops(labeled_image)
            if len(props) > 1:
                props = sorted(props, key=lambda p: p.area, reverse=True)[:1]
                selected_y_slice[labeled_image != props[0].label] = 0
        centered[:, y, :] = np.roll(np.roll(selected_y_slice, dx, axis=0), dz, axis=1)
    return centered


def linearize(centered, sliceframe, gaps, n_slices):
    """Build the upsampled, straightened volume as in _03a."""
    upsampled_slices = gaps + RESOLUTION_INCREASE
    original_slices = sliceframe['original_slice_yz'].values

    x_dim, _, z_dim = centered.shape
    hres_linear_image = np.zeros((x_dim, n_slices, z_dim), dtype=np.float32)

    slice_counter = 0
    for i in range(len(original_slices)):
        y_curr = original_slices[i]
        y_prev = 0 if i == 0 else original_slices[i-1]

        tba_minislices = upsampled_slices[i] - RESOLUTION_INCREASE
        for k in range(tba_minislices):
            if k < tba_minislices // 2:
                hres_linear_image[:, slice_counter, :] = centered[:, y_prev, :]
            else:
                hres_linear_image[:, slice_counter, :] = centered[:, y_curr, :]
            slice_counter += 1

        hres_linear_image[
            :, slice_counter:slice_counter + RESOLUTION_INCREASE, :
        ] = centered[:, y_curr, :][:, np.newaxis, :]
        slice_counter += RESOLUTION_INCREASE + 1

    return hres_linear_image, slice_counter


def fill_holes(hres_mask, *volumes):
    """Fill single empty slices as in _03a. Holes are detected on the mask
    and the same copy is applied to every other volume."""
    nonempty = hres_mask.max(axis=(0, 2)) > 0
    for slice_idx in range(1, hres_mask.shape[1] - 2):
        if not nonempty[slice_idx+1] and nonempty[slice_idx] and nonempty[slice_idx+2]:
            for volume in (hres_mask, *volumes):
                volume[:, slice_idx+1, :] = volume[:, slice_idx+2, :]
            nonempty[slice_idx+1] = True


def normalize_length(hres_linear_image, slice_counter):
    """Stretch/compress the linearized volume to NORMALIZED_N_SLICES as in _03a."""
    source_slices = [max(1, round(ii / NORMALIZED_N_SLICES * slice_counter))
                     for ii in range(NORMALIZED_N_SLICES)]
    return hres_linear_image[:, source_slices, :]


def check_replay(replayed, reference, label):
    """Warn if the replayed mask does not match the one written by _03a/_03b."""
    reference = np.asarray(reference)
    if replayed.shape != reference.shape:
        logger.warning(f"{label}: shape mismatch {replayed.shape} vs {reference.shape}")
        return False
    mismatch = np.count_nonzero(np.round(replayed) != np.round(reference))
    if mismatch > 0:
        logger.warning(f"{label}: replayed mask differs from reference in {mismatch} voxels")
        return False
    logger.debug(f"{label}: replayed mask matches reference")
    return True


def extract_slice_values(mask, image, subject, side, image_type, key):
    """Summarise image values within the mask for each slice along y."""
    rows = []
    for y in range(mask.shape[1]):
        in_mask = mask[:, y, :] > 0
        if not np.any(in_mask):
            continue
        values = image[:, y, :][in_mask]
        values = values[np.isfinite(values)]
        rows.append({
            'subject': subject,
            'side': side,
            'image_type': image_type,
            'original_slice_yz': y,
            f'{key}_mean': np.mean(values) if values.size else np.nan,
            f'{key}_median': np.median(values) if values.size else np.nan,
            f'{key}_std': np.std(values) if values.size else np.nan,
            f'{key}_nvox': values.size,
        })
    return rows


def load_extra_image(study_path, key, subject, side, mask):
    """Assemble the image for one side from data/<key>/<subject>/.

    Files are named as the segmentations; each voxel takes its value from the
    file of the structure it belongs to in the combined mask (on<side> for
    the nerve segments, onc for the chiasm, ot<side> for the tract).
    """
    image_path = os.path.join(study_path, 'data', key, subject)
    seg_path = os.path.join(study_path, 'data', 'orig', subject)

    base_file = f"on{side}.nii.gz"
    component_files = {NAME_TO_LABEL['OC']: "onc.nii.gz", NAME_TO_LABEL['OT']: f"ot{side}.nii.gz"}

    if not os.path.exists(os.path.join(image_path, base_file)):
        logger.warning(f"Could not find {os.path.join(image_path, base_file)}, skipping.")
        return None

    volume = None
    for label, filename in [(None, base_file), *component_files.items()]:
        image_file = os.path.join(image_path, filename)
        if not os.path.exists(image_file):
            logger.warning(f"Could not find {image_file}, using {base_file} values instead.")
            continue

        img = nib.load(image_file)
        if img.shape[:3] != mask.shape:
            logger.error(f"{image_file} has shape {img.shape[:3]}, expected {mask.shape}. Skipping.")
            return None
        seg_file = os.path.join(seg_path, filename)
        if os.path.exists(seg_file) and not np.allclose(img.affine, nib.load(seg_file).affine, atol=1e-3):
            logger.warning(f"{image_file} affine differs from {seg_file}: "
                           "images are assumed to share the same voxel grid.")

        data = img.get_fdata(dtype=np.float32)
        data = data if data.ndim == 3 else data[..., 0]
        if label is None:
            volume = data.copy()
        else:
            # Labels on disk may carry scaling errors (e.g. 8.0001), as in _03a
            in_label = np.round(mask) == label
            volume[in_label] = data[in_label]

    return volume


def process_subject_side(study_path, subject, side, sliceframe, extra_images):
    """Apply the normalization of one subject/side to all extra images."""
    proc_path = os.path.join(study_path, 'data', 'proc', subject)

    mask_img = nib.load(os.path.join(proc_path, f"on_{side}.nii.gz"))
    mask = mask_img.get_fdata(dtype=np.float32)

    volumes = {}
    for key in extra_images:
        volume = load_extra_image(study_path, key, subject, side, mask)
        if volume is not None:
            volumes[key] = volume

    if not volumes:
        return []

    if 'slice_gap_upsampled' in sliceframe.columns:
        gaps = sliceframe['slice_gap_upsampled'].values.astype(int)
    else:
        gaps = compute_slice_gaps(sliceframe, mask_img.header.get_zooms())

    # Reference geometry written by _03a
    lin_ref = nib.load(os.path.join(proc_path, f"on{side}{LINEARIZE_SUFFIX}"))
    norm_ref = nib.load(os.path.join(proc_path, f"on{side}{NORMALIZE_SUFFIX}"))

    # Replay on the mask (needed for hole detection and as a sanity check)
    hres_mask, slice_counter = linearize(
        center_slices(mask, sliceframe, is_mask=True), sliceframe, gaps, lin_ref.shape[1]
    )
    hres_volumes = {
        key: linearize(center_slices(volume, sliceframe), sliceframe, gaps, lin_ref.shape[1])[0]
        for key, volume in volumes.items()
    }
    fill_holes(hres_mask, *hres_volumes.values())

    geometries = {
        'linearize': (hres_mask, hres_volumes, lin_ref, None, ISO_LINEARIZE_SUFFIX),
        'normalized': (
            normalize_length(hres_mask, slice_counter),
            {k: normalize_length(v, slice_counter) for k, v in hres_volumes.items()},
            norm_ref, NORM_TARGET_SHAPE, ISO_NORMALIZE_SUFFIX,
        ),
    }

    rows = []
    for image_type, (mask_data, image_data, reference, target_shape, iso_suffix) in geometries.items():
        label = f"{subject} {side} {image_type}"
        check_replay(mask_data, reference.dataobj, label)

        iso_mask = resample_to_iso(
            nib.Nifti1Image(mask_data, reference.affine, reference.header), target_shape
        ).get_fdata()
        iso_ref = nib.load(os.path.join(proc_path, f"on{side}{iso_suffix}"))
        check_replay(iso_mask, iso_ref.dataobj, f"{label} iso")

        for key, data in image_data.items():
            iso_img = resample_to_iso(
                nib.Nifti1Image(data, reference.affine, reference.header), target_shape
            )
            nib.save(iso_img, os.path.join(proc_path, f"{key}{side}{iso_suffix}"))
            rows += extract_slice_values(
                iso_mask, iso_img.get_fdata(), subject, side, image_type, key
            )

    return rows


def main(path="./", extra_images=None, debug=False):
    """Apply the normalization to the image folders in extra_images
    (e.g. ['t1'] for data/t1/<subject>/)."""

    if debug:
        logging.basicConfig(level=logging.DEBUG)

    if not extra_images:
        logger.info("No extra images given, nothing to do.")
        return

    study_path = path
    results_path = os.path.join(study_path, 'results')
    slice_file = os.path.join(results_path, 'CSA_slice.xlsx')
    slice_iso_file = os.path.join(results_path, 'CSA_slice_iso.xlsx')

    with open(os.path.join(study_path, 'data', 'sbj.list'), 'r') as fileID:
        subject_list = [line.strip() for line in fileID if line.strip()]

    transforms = pd.read_excel(slice_file, dtype={'subject': str})

    rows = []
    for subject in subject_list:
        for side in ['l', 'r']:
            sliceframe = transforms[
                (transforms['subject'] == subject) & (transforms['side'] == side)
            ].sort_values('current_slice_yz')

            if sliceframe.empty:
                logger.warning(f"No transform found for {subject} side {side}, skipping.")
                continue

            logger.info(f"Applying normalization to {subject} side {side}")
            rows += process_subject_side(study_path, subject, side, sliceframe, extra_images)

    if not rows:
        logger.warning("No additional images processed, CSA_slice_iso.xlsx unchanged.")
        return

    values = pd.DataFrame(rows)

    # Add values to CSA_slice_iso, replacing columns from previous runs
    slice_iso = pd.read_excel(slice_iso_file, dtype={'subject': str})
    new_columns = [c for c in values.columns if c not in MERGE_KEYS]
    slice_iso = slice_iso.drop(columns=[c for c in new_columns if c in slice_iso.columns])
    slice_iso = slice_iso.merge(values, on=MERGE_KEYS, how='left')

    slice_iso.to_excel(slice_iso_file, index=False, header=True)
    logger.info(f"Added {', '.join(new_columns)} to {slice_iso_file}")


if __name__ == "__main__":
    main()
