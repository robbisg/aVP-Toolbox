#!/usr/bin/env python3
# 
# This script is part of aVP-Toolbox v0.11 - 2023. 
# Python implementation of aVP_basics.sh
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

import os
import pandas as pd
import numpy as np
import nibabel as nib
from nilearn import image
import csv
from pathlib import Path
import sentry_sdk
import logging
logger = logging.getLogger(__name__)

NAME = "basics"

def main(path='./', debug=False):
    """Calculate raw volume statistics for each optic nerve segment.

    Reads the processed NIfTI masks for every subject from
    ``data/proc/<subject>/``, computes the voxel count and volume (mm³) for
    each segment (``ot``, ``oc``, ``onincr``, ``oninca``, ``oninor``) on both
    sides, and writes the results to ``results/CSA_raw_stats.xlsx``.

    In debug mode, the affine translation and resolution components are also
    included in the output spreadsheet.

    Args:
        path (str): Root study directory. Defaults to ``'./'``.
        debug (bool): When ``True`` enables DEBUG logging and adds affine
            metadata columns to the output. Defaults to ``False``.

    Returns:
        None
    """
    study_path = path
    
    if debug:
        logging.basicConfig(level=logging.DEBUG)

    # Set up paths
    in_path = f"{study_path}/data/proc"
    out_path = f"{study_path}/results"
    out_file = "CSA_raw_stats.xlsx"

    # Create output directory if it doesn't exist
    os.makedirs(out_path, exist_ok=True)

    # Read subject list
    with open(f"{study_path}/data/sbj.list", 'r') as f:
        subjects = [line.strip() for line in f]

    # Process each subject
    
    volume_data = []
    for sbj in subjects:
        ii = os.path.join(in_path, sbj)
        
        # For each side
        for ss in ['r', 'l']:
            # For each nerve segment
            for nn in ['ot', 'oc', 'onincr', 'oninca', 'oninor']:
                mask_file = os.path.join(ii, f"{nn}_{ss}.nii.gz")
                
                # Check if file exists
                if os.path.exists(mask_file):
                    # Load the mask
                    img = nib.load(mask_file)
                    data = img.get_fdata()
                    
                    # Get image shape
                    dim_x, dim_y, dim_z = data.shape
                    
                    # Calculate voxel volume in mm³
                    voxel_size = np.prod(img.header.get_zooms())
                    
                    # Calculate number of voxels (non-zero values in the mask)
                    num_voxels = np.count_nonzero(data)
                    
                    # Calculate volume
                    volume = num_voxels * voxel_size
                    
                    logger.debug(mask_file)
                    logger.debug(f"{sbj} {nn} {ss} {num_voxels} {volume} {dim_x} {dim_y} {dim_z}")
                    
                    volume_dict = {
                        'Subject': sbj,
                        'NerveSegment': nn,
                        'Side': ss,
                        'NumberVoxels': num_voxels,
                        'Volume': volume,
                        'dim_x': dim_x,
                        'dim_y': dim_y,
                        'dim_z': dim_z,
                    }
                    
                    if debug:
                        volume_dict['res_x'] = img.affine[0, 0]
                        volume_dict['res_y'] = img.affine[1, 1]
                        volume_dict['res_z'] = img.affine[2, 2]
                        volume_dict['tra_x'] = img.affine[0, 3]
                        volume_dict['tra_y'] = img.affine[1, 3]
                        volume_dict['tra_z'] = img.affine[2, 3]                  
                    
                    volume_data.append(volume_dict)
                    
                else:
                    logger.warning(f"Warning: File {mask_file} does not exist.")
    
    # Write volume data to CSV
    volume_data = pd.DataFrame(volume_data)
    volume_data.to_excel(os.path.join(out_path, out_file), header=True, index=False)
    logger.info(f"Volume data written to {os.path.join(out_path, out_file)}")
                
if __name__ == "__main__":
    main()
