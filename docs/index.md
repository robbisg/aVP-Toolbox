# aVP-Toolbox

![Logo](../aVP_Toolbox-logo.png){ width="300" }

**Current version:** v0.12, 2025
**Maintainer:** Riccardo Navarra
**Original Author:** Emanuele Pravatà — Neurocenter of Southern Switzerland

---

## Background

MRI has been employed by numerous scientific projects and clinical applications for conducting studies and extracting morphometric biomarkers of the brain and spinal cord. The availability of standardized methods for extracting metrics and methodological frameworks for making comparisons across populations has enabled the advancement of disease knowledge, and promises to facilitate the personalization of prognosis and therapeutic decision-making for many people with neurological disorders, such as multiple sclerosis, neurodegenerative diseases, and brain tumors.

## Aim

The aVP-Toolbox project proposes an innovative dedicated methodology to allow morphometric MRI analysis of the whole anterior visual pathway (aVP). It aims to:

- Advance the in-vivo knowledge of the aVP structure by MRI
- Define a standardized common anatomical space to allow interindividual comparison and group studies
- Provide tools for the extraction of morphometry biomarkers of the entire anterior optic pathway, including the nerve, chiasm, and optic tract

This project continues the development of a methodological framework for high-resolution study of aVP by MRI, which began with the development of the STIR-ZOOMit MRI sequence (see Pravatà E, et al., *AJNR Am J Neuroradiol.* 2021 Jun;42(6):1061-1068).

## Features

- Extraction of volume, length, cross-section area (CSA), eccentricity, and morphometric parameters of the intraorbital, intracanalicular, and intracranial divisions of the optic nerve, chiasm, and optic tract
- Normalization of aVP segmentations along the longitudinal axis with preservation of nerve CSA
- Generation of customized probabilistic templates of the entire aVP and anatomical subdivisions
- Statistical analysis with linear models supporting covariate correction (age, sex, etc.)
- Multiple comparison correction for slice-wise and segment-wise analyses (FDR, Bonferroni, Holm, …)
- Automated nerve map and bar-plot visualization

The **aVP-24 probabilistic atlas**, generated from 24 healthy volunteers using 3T-MRI images, is included in the `atlas/` directory.

## Installation

```bash
git clone https://github.com/yourusername/aVP-toolbox.git
cd aVP-toolbox
pip install -e .
```

This installs the `avp_all` command-line entry point.

## Quick Start

```bash
# Run the full pipeline
avp_all --root-dir /path/to/study

# Run only specific steps
avp_all --root-dir /path/to/study --steps prep-normalize

# Run statistical analysis
avp_all --root-dir /path/to/study --steps stats \
    --covariate_file participants.xlsx \
    --formula "area ~ group + age" \
    --correction fdr_bh
```

See the [Pipeline Overview](pipeline.md) for a full walkthrough.

## Citation

If you use aVP-Toolbox in your research, please cite:

> Pravatà, E., Diociasi, A., Navarra, R. et al. Biometry extraction and probabilistic anatomical atlas of the anterior Visual Pathway using dedicated high-resolution 3-D MRI. *Sci Rep* **14**, 453 (2024). <https://doi.org/10.1038/s41598-023-50980-x>

## License

aVP-Toolbox is licensed under the **Creative Commons Attribution 4.0 International License**.
See <http://creativecommons.org/licenses/by/4.0/> for the full license.
