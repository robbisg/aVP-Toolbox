"""
FSL-based Nipype workflow for computing optic nerve segment volumes.

Defines a Nipype workflow that uses FSL ``ImageStats`` to count voxels and
compute volumes (mm³) for each nerve segment mask, and collects results into
a CSV file.  This module is provided as a legacy reference; the pure-Python
implementation in ``_02_basics.py`` is preferred for new analyses.
"""

import os
from nipype.interfaces.fsl import ImageStats
from nipype import Node, Workflow
from nipype.interfaces.io import DataGrabber, DataSink
import pandas as pd

StudyPath = '/path/to/StudyPath'  # Update this path accordingly

# Create a DataGrabber node
dg = Node(DataGrabber(infields=['subject_id'], outfields=['files']),
          name='datagrabber')
dg.inputs.base_directory = os.path.join(StudyPath, 'data', 'proc')
dg.inputs.template = '*'
dg.inputs.field_template = dict(files='%s/*')
dg.inputs.template_args = dict(files=[['subject_id']])
dg.inputs.sort_filelist = True

# Create a DataSink node
ds = Node(DataSink(base_directory=os.path.join(StudyPath, 'results')),
          name='datasink')

# Initialize the output CSV file
outFile = os.path.join(StudyPath, 'results', 'volume_orig_20230708.csv')
if not os.path.exists(os.path.dirname(outFile)):
    os.makedirs(os.path.dirname(outFile))
with open(outFile, 'w') as f:
    f.write("Subject;NerveSegment;Side;NumberVoxels;Volume\n")

# Define the processing nodes
def compute_volume(file_path):
    """Compute the number of non-zero voxels and volume of a NIfTI mask.

    Runs FSL ``ImageStats`` with the ``-V`` flag, which returns the count of
    non-zero voxels and the corresponding volume in mm³.

    Args:
        file_path (str): Absolute path to a binary NIfTI mask file.

    Returns:
        tuple[int, float]: ``(num_voxels, volume_mm3)`` where ``num_voxels``
            is the count of non-zero voxels and ``volume_mm3`` is their total
            volume in cubic millimetres.
    """
    stats = ImageStats(in_file=file_path, op_string='-V')
    result = stats.run()
    num_voxels, volume = result.outputs.out_stat
    return num_voxels, volume

def process_subject(subject_id, files):
    """Extract volume statistics for all nerve-segment files of one subject.

    Filters ``files`` for those belonging to the five nerve segments
    (``ot``, ``oc``, ``onincr``, ``oninca``, ``oninor``), calls
    :func:`compute_volume` on each, and collects the results.

    Args:
        subject_id (str): Subject identifier.
        files (list[str]): List of absolute file paths for this subject.

    Returns:
        list[list]: Each inner list contains
            ``[subject_id, nerve_segment, side, num_voxels, volume_mm3]``.
    """
    results = []
    for file_path in files:
        if any(seg in file_path for seg in ['ot', 'oc', 'onincr', 'oninca', 'oninor']):
            num_voxels, volume = compute_volume(file_path)
            nerve_segment = os.path.basename(file_path).split('_')[0]
            side = os.path.basename(file_path).split('_')[1][0]
            results.append([subject_id, nerve_segment, side, num_voxels, volume])
    return results

# Create the workflow
workflow = Workflow(name='aVP_basics_workflow', base_dir='/path/to/workflow_dir')  # Update base_dir accordingly

# Define the processing function
def process_and_save(subject_id, files):
    """Process one subject and append the results to the output CSV.

    Calls :func:`process_subject` and appends the resulting rows to the
    global ``outFile`` CSV without writing a header (header is written once
    at module level).

    Args:
        subject_id (str): Subject identifier passed to :func:`process_subject`.
        files (list[str]): File paths passed to :func:`process_subject`.

    Returns:
        None
    """
    results = process_subject(subject_id, files)
    df = pd.DataFrame(results, columns=["Subject", "NerveSegment", "Side", "NumberVoxels", "Volume"])
    df.to_csv(outFile, mode='a', header=False, index=False)

# Create a Node for the processing function
process_node = Node(name='process_node', interface=Function(input_names=['subject_id', 'files'], output_names=[], function=process_and_save))

# Connect the DataGrabber outputs to the processing node
workflow.connect([
    (dg, process_node, [('files', 'files')]),
    (dg, process_node, [('subject_id', 'subject_id')])
])

workflow.run()