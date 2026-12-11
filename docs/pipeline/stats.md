# Statistical Analysis

The statistics step fits linear models (or t-tests) to the morphometric data
and generates nerve-map visualizations of the results.

## Inputs

- `results/CSA_slice_iso.xlsx` – per-slice morphometry from `normalize_stats`
- `participants.xlsx` – covariate table with at least a `subject` column

## Analysis modes

### Linear model (default)

OLS models are fit using [statsmodels](https://www.statsmodels.org/) at both
the segment and slice level. The formula can be specified manually or
auto-generated from the covariate columns:

```bash
avp_all --root-dir /path/to/study --steps stats \
    --covariate_file participants.xlsx \
    --formula "area ~ group + age" \
    --correction fdr_bh
```

### T-test (two-group comparison)

When `--use-lm` is not set and the covariate file contains exactly two groups,
independent-samples t-tests are performed per segment.

## Multiple-comparison correction

Supported methods (passed via `--correction`):

| Method | Description |
|--------|-------------|
| `fdr_bh` | Benjamini–Hochberg FDR (default) |
| `fdr_by` | Benjamini–Yekutieli FDR |
| `bonferroni` | Bonferroni |
| `holm` | Holm step-down |
| `hommel` | Hommel |

## Outputs

Written to `stats-<covariate_file_stem>/`:

- `segment_statistics_linear_model.csv`
- `slice_statistics_linear_model.csv`
- `segment_stats_lm_<feature>_<param>_effect.png` – bar plots per segment
- `nerve_map_<feature>_<side>_<param>_<stat>.png` – nerve maps
