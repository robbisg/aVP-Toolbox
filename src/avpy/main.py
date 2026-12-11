"""
Main entry point for the aVP-Toolbox pipeline.

This module provides the command-line interface and orchestrates the execution
of the aVP-Toolbox processing steps, from preparation through statistics and
report generation. Steps can be run individually, in ranges, or all at once.
"""

import argparse
from textwrap import dedent
import time
import numpy as np
import logging
from pathlib import Path
import sentry_sdk

from avpy import _01_prep, _01a_segmentation_prep, _01b_affine_prep, _02_basics, _03a_normalize, \
    _03b_resample, _03c_normalize, _03d_apply_normalization, _05_doatlas, _04_plot, _06_stats, \
    _07_report

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

# Define all available step modules with their names for better management
STEP_MODULES = {
    'prep': _01_prep,
    'basics': _02_basics,
    'normalize': _03a_normalize,
    'resample': _03b_resample,
    'normalize_stats': _03c_normalize,
    'apply_normalization': _03d_apply_normalization,
    'plot': _04_plot,
    'atlas': _05_doatlas,
    'stats': _06_stats,
    'report': _07_report
}

def parse_steps_argument(steps_arg):
    """Parse the steps argument and return the list of step names to execute.

    Supports the following formats:

    - ``"all"`` - Run all available steps.
    - ``"step_name"`` - Run a single named step.
    - ``"step_name-end"`` - Run from the given step through to the last step.
    - ``"step1-step2"`` - Run steps in the inclusive range from step1 to step2.

    Args:
        steps_arg (str): The steps specification string provided by the user.

    Returns:
        list[str]: Ordered list of step names to execute. Falls back to all
            available steps and logs a warning when the format is unrecognised.
    """
    available_steps = list(STEP_MODULES.keys())
    
    if steps_arg == "all":
        return available_steps
    
    # Check if it's a single step
    if steps_arg in available_steps:
        return [steps_arg]
    
    # Check for range formats
    if "-" in steps_arg:
        parts = steps_arg.split("-")
        
        # Handle "step-end" format
        if len(parts) == 2 and parts[0] in available_steps and parts[1] == "end":
            start_idx = available_steps.index(parts[0])
            return available_steps[start_idx:]
        
        # Handle "step1-step2" format
        if len(parts) == 2 and parts[0] in available_steps and parts[1] in available_steps:
            start_idx = available_steps.index(parts[0])
            end_idx = available_steps.index(parts[1])
            if start_idx <= end_idx:  # Ensure valid range
                return available_steps[start_idx:end_idx+1]
    
    # Invalid format, return all steps as default and log a warning
    logger.warning(f"Invalid steps format: '{steps_arg}'. Using 'all' instead.")
    return available_steps

def main():
    """Main entry point for aVP-toolbox."""
    sentry_sdk.init(
        dsn="https://f2866916959e41bc81abdfaf580f3d26@o252224.ingest.us.sentry.io/1439199",
        # Add request headers and IP for users
        send_default_pii=True,
    )

    parser = argparse.ArgumentParser(description="aVP-toolbox: Analysis tools for optic nerve processing")
    
    parser.add_argument(
        "steps",
        default="all",
        help=dedent(
            """\
        The processing steps to run:
        - 'all': Run all processing steps
        - 'step_name': Run only a specific step (e.g., 'prep', 'basics', etc.)
        - 'step_name-end': Run from specified step to the end
        - 'step1-step2': Run a range of steps from step1 to step2
        
        Available steps: prep, segmentation_prep, affine_prep, basics, normalize, resample, normalize_stats, apply_normalization, atlas, stats"""
        ),
    )
    parser.add_argument(
        "--debug", 
        action="store_true", 
        dest="debug",
        help="Enable debug mode for more verbose output.")
    parser.add_argument(
        "--root-dir",
        dest="root_dir",
        default="./",
        help="Directory of the data to process.",
    )
    parser.add_argument(
        "--deriv_root",
        dest="deriv_root",
        default="./",
        help=dedent(
            """\
        The root of the derivatives directory
        in which the pipeline will store the processing results.
        If unspecified, this will be derivatives/mne-bids-pipeline
        inside the BIDS root."""
        ),
    )
    parser.add_argument(
        "--test", dest="test", default=None, help="The subject to process. \
        Currently not used in this script."
    )
    # Add argument from stats function
    parser.add_argument("--features", type=str, nargs='+', default=['area'], help="Features to analyze (e.g. area, eccentricity).")
    parser.add_argument("--sides", type=str, nargs='+', choices=['r', 'l', 'average'], default=['average'], help="Side to analyze (r, l, or average).")
    parser.add_argument("--use-lm", action="store_true", default=True)
    parser.add_argument("--covariate_file", type=str,
                        default="participants.xlsx", 
                        help="Path to covariate file (Excel).")
    parser.add_argument("--formula", type=str, help="Custom formula for linear model (e.g. 'feature ~ group + age')." +  
                        "Use 'feature' as placeholder for the feature name.")
    parser.add_argument("--correction", type=str, default='fdr_bh',
                       choices=['bonferroni', 'fdr_bh', 'fdr_by', 'holm', 'hommel'])
    parser.add_argument("--extra-imgs", "--extra_imgs", dest="extra_imgs", type=str, nargs='+',
                        default=None,
                        help="Additional image folders in data/ (e.g. t1), with the same filenames " +
                        "as the segmentations, to be normalized by the apply_normalization step. " +
                        "If not given, apply_normalization is skipped.")
    options = parser.parse_args()
    
    # Convert paths to Path objects for better handling
    root_dir = Path(options.root_dir)
    deriv_root = Path(options.deriv_root)
    debug = options.debug
    
    # Parse the steps argument to determine which steps to run
    steps_to_run = parse_steps_argument(options.steps)
    logger.info(f"Will run steps: {', '.join(steps_to_run)}")
    
    try:
        # Special handling for stats which requires datasets
        if 'stats' in steps_to_run and len(steps_to_run) > 1:
            logger.warning("Skipping 'stats' step. Run it separately if needed.")
            steps_to_run.remove('stats')
        
        if 'atlas' in steps_to_run and len(steps_to_run) > 1:
            # Ensure atlas step is run only if datasets are provided
            logger.warning("Skipping 'atlas' step. Run it separately if needed.")
            steps_to_run.remove('atlas')
            
        if 'report' in steps_to_run and len(steps_to_run) > 1:
            # Ensure report step is run only if datasets are provided
            logger.warning("Skipping 'report' step. Run it separately if needed.")
            steps_to_run.remove('report')
                
        if 'apply_normalization' in steps_to_run and not options.extra_imgs:
            logger.info("Skipping 'apply_normalization' step. Use --extra-imgs to enable it.")
            steps_to_run.remove('apply_normalization')

        # Run the processing steps
        for step_name in steps_to_run:
            if step_name == 'stats':
                # Special case for stats which needs dataset arguments
                start = time.time()
                logger.info(f"Running {step_name}...")
                STEP_MODULES[step_name].main(
                    path=options.root_dir,
                    use_linear_model=options.use_lm, 
                    covariate_file=options.covariate_file,
                    formula=options.formula, 
                    correction_method=options.correction,
                    sides=options.sides,
                    debug=options.debug
                )
            elif step_name == 'apply_normalization':
                start = time.time()
                logger.info(f"Running {step_name}...")
                STEP_MODULES[step_name].main(
                    path=options.root_dir,
                    extra_images=options.extra_imgs,
                    debug=debug
                )
            else:
                # Standard processing steps
                step_module = STEP_MODULES[step_name]
                
                # Skip stats if datasets aren't provided
                if step_name == 'stats' and (not options.dataset_a or not options.dataset_b):
                    logger.warning(f"Skipping {step_name} because datasets are not provided.")
                    continue
                
                start = time.time()
                logger.info(f"Running {step_name}...")
                
                # Check if the module supports the new interface with main_folder and output_folder
                import inspect
                sig = inspect.signature(step_module.main)
                
                if 'main_folder' in sig.parameters and 'output_folder' in sig.parameters:
                    # New interface
                    step_module.main(main_folder=root_dir, output_folder=deriv_root)
                else:
                    # Legacy interface
                    step_module.main(options.root_dir, debug=debug)
                
            # Log execution time
            elapsed = time.time() - start
            hours, remainder = divmod(elapsed, 3600)
            hours = int(hours)
            minutes, seconds = divmod(remainder, 60)
            minutes = int(minutes)
            seconds = int(np.ceil(seconds))  # always take full seconds
            elapsed = f"{seconds}s"
            if minutes:
                elapsed = f"{minutes}m {elapsed}"
            if hours:
                elapsed = f"{hours}h {elapsed}"
            logger.info(f"Completed {step_name} ({elapsed})")
    
    except Exception as e:
        sentry_sdk.capture_exception(e)
        logger.error(f"Error occurred: {e}")
        raise

if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    main()

