#!/usr/bin/env python3
# 
# This script is part of the aVP-Toolbox v0.11 - 2023 software. 
#
# aVP-Toolbox ("The software") is licensed under the Creative Commons Attribution 4.0 International License, 
# permitting use, sharing, adaptation, distribution and reproduction in any medium or format, 
# as long as you give appropriate credit to the original author(s) and the source, provide 
# a link to the Creative Commons licence, and indicate if changes were made. 
# The licensor offers the Licensed Material as-is and as-available, and makes no 
# representations or warranties of any kind concerning the Licensed Material, 
# whether express, implied, statutory, or other. This includes, without limitation, 
# warranties of title, merchantability, fitness for a particular purpose, non-infringement, 
# absence of latent or other defects, accuracy, or the presence or absence of errors, 
# whether or not known or discoverable. Where disclaimers of warranties are not allowed 
# in full or in part, this disclaimer may not apply to You. 
# Please go to http://creativecommons.org/licenses/by/4.0/ to view a complete copy of this licence.
#
# Affine preparation module: handles resampling and affine transformations,
# managing sform and qform issues in NIfTI images.

import os
import nibabel as nib
import numpy as np
from nilearn import image
from scipy.ndimage import center_of_mass
import logging
from avpy.config import VOXEL_SIZE_MM, ORIG_TARGET_SHAPE
logger = logging.getLogger(__name__)

NAME = "affine_prep"


def fix_affine_orientation(img):
    """Recompute the affine translation using the image's centre of mass.

    Computes the centre of mass of the non-zero voxels in ``img`` and sets the
    translation components of the affine matrix to the corresponding world
    coordinates, preserving the sign of each diagonal element (encoding
    orientation).  The rotation/scaling part of the affine is left untouched.

    Args:
        img (nibabel.Nifti1Image): Input NIfTI image whose affine will be
            corrected.

    Returns:
        np.ndarray: A ``(4, 4)`` affine matrix with updated translation
            components.
    """
    affine = img.affine.copy()
    
    data = img.get_fdata()
    center = center_of_mass(data != 0)
    
    world_center =  center
    
    affine[0, 3] = world_center[0] * np.sign(affine[0, 0])
    affine[1, 3] = world_center[1] * np.sign(affine[1, 1])
    affine[2, 3] = world_center[2] * np.sign(affine[2, 2])

    logger.debug(f"Affine from {img.affine[:3, 3]} to {world_center}")
    
    return affine


def check_and_fix_sform_qform(img):
    """Ensure that both the sform and qform in a NIfTI header are valid.

    Inspects the sform and qform codes stored in the NIfTI header.  If one
    form code is zero (not set) while the other is non-zero, the valid form is
    copied into the missing slot.  If both codes are zero the affine matrix is
    used to set both forms with code 1 (scanner anatomy).

    Args:
        img (nibabel.Nifti1Image): Input NIfTI image to inspect and repair.

    Returns:
        nibabel.Nifti1Image: A new NIfTI image with the same data and affine
            but with a corrected header.
    """
    header = img.header
    
    # Check sform and qform codes
    sform_code = header.get_sform(coded=True)[1]
    qform_code = header.get_qform(coded=True)[1]
    
    logger.debug(f"Original sform code: {sform_code}, qform code: {qform_code}")
    
    # Ensure proper sform/qform alignment
    if sform_code == 0 and qform_code > 0:
        # No sform, copy qform to sform
        qform, _ = header.get_qform(coded=True)
        header.set_sform(qform, code=qform_code)
        logger.debug("Copied qform to sform")
    elif qform_code == 0 and sform_code > 0:
        # No qform, copy sform to qform  
        sform, _ = header.get_sform(coded=True)
        header.set_qform(sform, code=sform_code)
        logger.debug("Copied sform to qform")
    elif sform_code == 0 and qform_code == 0:
        # Neither form is set, use affine matrix
        header.set_sform(img.affine, code=1)
        header.set_qform(img.affine, code=1)
        logger.debug("Set both sform and qform from affine")
    
    return nib.Nifti1Image(img.get_fdata(), img.affine, header)


def resample_to_isotropic(img, target_resolution=VOXEL_SIZE_MM):
    """Resample a NIfTI image to isotropic voxel resolution.

    If the current voxel size differs from ``target_resolution`` in any
    dimension, the affine diagonal is updated to the target spacing (preserving
    orientation sign) and :func:`nilearn.image.resample_img` is called with
    nearest-neighbour interpolation.  If the image is already isotropic at
    the requested resolution it is returned unchanged.

    Args:
        img (nibabel.Nifti1Image): Input NIfTI image.
        target_resolution (float): Desired isotropic voxel size in mm.
            Defaults to ``0.6``.

    Returns:
        nibabel.Nifti1Image: Resampled (or unchanged) NIfTI image.
    """
    target_voxel_size = (target_resolution, target_resolution, target_resolution)
    
    if not np.allclose(img.header.get_zooms()[:3], target_voxel_size):
        logger.warning(f"Resampling from {img.header.get_zooms()} to {target_voxel_size}")
                        
        affine = img.affine.copy()
        affine[0, 0] = target_resolution * np.sign(img.affine[0, 0])
        affine[1, 1] = target_resolution * np.sign(img.affine[1, 1])
        affine[2, 2] = target_resolution * np.sign(img.affine[2, 2])
        
        resampled_img = image.resample_img(img, 
                                          target_affine=affine, 
                                          interpolation='nearest')
        return resampled_img
    
    return img


def resample_to_target_shape(img, target_shape=ORIG_TARGET_SHAPE):
    """Resample a NIfTI image to a fixed spatial extent.

    If the current array shape differs from ``target_shape``, the affine
    translation is set to the standard aVP field-of-view origin
    (x: ±76.8 mm, y: ±60.6 mm, z: ±21.0 mm, signs follow the affine
    diagonal) and :func:`nilearn.image.resample_img` maps the data to the new
    grid with nearest-neighbour interpolation.

    Args:
        img (nibabel.Nifti1Image): Input NIfTI image.
        target_shape (tuple[int, int, int]): Desired output array dimensions
            ``(x, y, z)``. Defaults to ``(256, 256, 72)``.

    Returns:
        nibabel.Nifti1Image: Resampled (or unchanged) NIfTI image.
    """
    current_shape = img.get_fdata().shape
    
    if current_shape != target_shape:
        logger.warning(f"Reshaping from {current_shape} to {target_shape}")
        
        affine = img.affine.copy()
        zooms = np.diag(affine)[:-1]
        
        # Adjust translation for target shape
        affine[0, 3] = -76.8 * np.sign(zooms[0])
        affine[1, 3] = -60.6 * np.sign(zooms[1])
        affine[2, 3] = -21.0 * np.sign(zooms[2])
        
        resampled_img = image.resample_img(
            img, 
            target_affine=affine, 
            target_shape=target_shape,
            interpolation='nearest',
            force_resample=False,
        )
        
        return resampled_img
    
    return img


def validate_affine_consistency(img):
    """Validate sform/qform consistency and align qform to sform if needed.

    When both form codes are non-zero but the sform and qform matrices differ
    by more than a small tolerance (1e-3), the qform is overwritten with the
    sform values (sform takes priority for spatial consistency).

    Args:
        img (nibabel.Nifti1Image): Input NIfTI image to validate.

    Returns:
        nibabel.Nifti1Image: A new NIfTI image with a corrected header where
            sform and qform are guaranteed to be consistent.
    """
    header = img.header
    sform, sform_code = header.get_sform(coded=True)
    qform, qform_code = header.get_qform(coded=True)
    
    if sform_code > 0 and qform_code > 0:
        # Both forms are present, check consistency
        if not np.allclose(sform, qform, atol=1e-3):
            logger.warning("sform and qform are not consistent")
            # Prefer sform over qform for spatial consistency
            header.set_qform(sform, code=sform_code)
            logger.debug("Updated qform to match sform")
    
    return nib.Nifti1Image(img.get_fdata(), img.affine, header)


def process_affine_transformations(img):
    """
    Process all affine transformations for a NIfTI image.
    
    This function handles:
    1. sform/qform consistency checks
    2. Affine orientation fixes
    3. Resampling to isotropic voxels (0.6mm)
    4. Resampling to target shape (256, 256, 72)
    5. Final validation
    """
    # Step 1: Fix sform/qform issues
    img = check_and_fix_sform_qform(img)
    
    # Step 2: Fix affine orientation
    fixed_affine = fix_affine_orientation(img)
    img = nib.Nifti1Image(img.get_fdata(), fixed_affine, img.header)

    # Step 3: Resample to isotropic voxels if needed
    #img = resample_to_isotropic(img)
    
    # Step 4: Resample to target shape if needed  
    # img = resample_to_target_shape(img)
    
    # Step 5: Final validation
    # img = validate_affine_consistency(img)
    
    return img


def process_nifti_file(input_path, output_path):
    """Load, correct, and save a single NIfTI file.

    Convenience wrapper around :func:`process_affine_transformations` that
    handles I/O: loads from ``input_path``, applies the full affine correction
    pipeline, and saves the result to ``output_path`` (which may be the same
    path for in-place processing).

    Args:
        input_path (str): Absolute path to the input NIfTI file.
        output_path (str): Absolute path where the processed image will be
            saved.

    Returns:
        nibabel.Nifti1Image: The processed NIfTI image object.
    """
    img = nib.load(input_path)
    processed_img = process_affine_transformations(img)
    nib.save(processed_img, output_path)
    logger.info(f"Processed {input_path} -> {output_path}")
    return processed_img


def main(path="./", debug=False):
    """Run in-place affine correction on all subjects' combined nerve images.

    Reads the subject list from ``data/sbj.list``, then for each subject
    applies :func:`process_nifti_file` to ``on_l.nii.gz`` and ``on_r.nii.gz``
    inside ``data/proc/<subject>/``.  Files are processed in-place (overwritten
    with the corrected version).  Missing directories or files are skipped with
    a warning.

    Args:
        path (str): Root study directory. Defaults to ``'./'``.
        debug (bool): When ``True`` enables DEBUG logging. Defaults to
            ``False``.

    Returns:
        None
    """
    if debug:
        logging.basicConfig(level=logging.DEBUG)
    
    study_path = path
    proc_path = os.path.join(study_path, "data", "proc")

    targeted_files = ['on_l.nii.gz', 'on_r.nii.gz']

    if not os.path.exists(proc_path):
        logger.error(f"Processed data directory not found: {proc_path}")
        return
    
    # Get subject list
    sbj_list_path = os.path.join(study_path, "data", "sbj.list")
    if not os.path.exists(sbj_list_path):
        logger.error(f"Subject list not found: {sbj_list_path}")
        return
    
    with open(sbj_list_path, 'r') as f:
        subjects = [line.strip() for line in f.readlines()]
    
    # Process each subject's files
    for subject in subjects:
        sbj_dir = os.path.join(proc_path, subject)
        if not os.path.exists(sbj_dir):
            logger.warning(f"Subject directory not found: {sbj_dir}")
            continue
        
        # Process all NIfTI files in subject directory
        for filename in os.listdir(sbj_dir):
            if filename in targeted_files and (filename.endswith('.nii') or filename.endswith('.nii.gz')):
                input_path = os.path.join(sbj_dir, filename)
                output_path = input_path  # Process in-place
                
                try:
                    process_nifti_file(input_path, output_path)
                except Exception as e:
                    logger.error(f"Error processing {input_path}: {e}")


if __name__ == "__main__":
    main()