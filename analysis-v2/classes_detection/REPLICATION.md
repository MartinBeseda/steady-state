# Replication notes — automated SSD recommendation

This repository accompanies the manuscript **“Towards Automated Recommendation of Steady-State Detection Algorithms for Software Performance Benchmarks.”**

## Scope

The repository contains both:

1. **upstream provenance code** used to run and compare CP-SSD and KB-KSSD; and
2. the **downstream recommendation pipeline** used for the clustering, hybrid recommender, statistical validation, and manuscript figures.

The upstream detector code depends on research software and local dependencies that are not packaged as a clean standalone environment. It is included for transparency and provenance, but the intended reproducible starting point for the paper analysis is the archived set of intermediate results described below.

## Reproducible starting inputs

The main downstream analysis starts from:

```text
analysis-v2/man_steady_comparison/
    ssd_best_cpssd_comparison_results/
        ssd_best_config_comparison_table.csv

analysis-v2/classes_detection/
    series_kbkssd.json
    tsfresh_testing_2/
        feature_cache/
            drop_first1_normalized_efficient_features.pkl

data/
    timeseries/
        all/
            *.json
```

The archived files used for the submitted analysis have the following properties:

```text
ssd_best_config_comparison_table.csv
    407 rows x 19 columns
    SHA-256:
    754eafc4eecef26237e6afa55cddadc6d82e82fe744562022c273f71e58816cd

drop_first1_normalized_efficient_features.pkl
    pandas DataFrame, 5860 rows x 772 columns
    no missing or infinite values
    SHA-256:
    c40f66e11926be0fde28f83855dd2936f8ca5a5b6fd47d7d8eb36e2247c43ddb
```

`ssd_best_config_comparison_table.csv` stores the JAGT reference index together with the fitted CP-SSD, original CP-SSD, and KB-KSSD outputs and their errors. The TSFresh pickle contains the cached Efficient TSFresh representation used by the clustering/recommendation experiments.

## Important target convention

For the submitted recommender results, the binary supervised target is:

```text
CP-SSD  if CP-SSD has strictly smaller absolute error;
KB-KSSD otherwise.
```

If only one method returns a valid steady-state index, the valid method is selected. With the submitted setting `MIN_ABS_ADVANTAGE = 0.0`, exact equal-error cases therefore fall into the KB-KSSD class. The archived dataset contains 152 CP-SSD labels and 255 KB-KSSD labels.

Cluster-level exploratory comparisons may still report equal-error cases as ties when describing cluster specialization. This is distinct from the binary supervised target above.

## Main downstream workflow

Run the analysis from:

```bash
cd analysis-v2/classes_detection
```

### 1. Clustering sweep and interpretation

Use the **aligned** version of the clustering script:

```bash
python targeted_tsfresh_cp_kb_cluster_search_aligned.py
```

This version explicitly aligns the raw benchmark series and cached TSFresh rows to the canonical keys from `series_kbkssd.json`, rather than assuming filesystem enumeration order.

The main output directory is:

```text
tsfresh_targeted_clustering_results_aligned/
```

The submitted selected configurations are:

```text
steady_jagt_only:
    pca50_umap10_nn30_md0.0_mcs20

all_timeseries:
    pca50_umap5_nn30_md0.0_mcs50
```

### 2. Hybrid recommendation experiment

Use the **aligned** recommender script.

The experiment must be run once for each clustering population:

```text
steady_jagt_only
all_timeseries
```

If the script reads the analysis mode from the environment, run:

```bash
ANALYSIS_MODE=steady_jagt_only \
python cluster_signature_ssd_recommendation_aligned.py

ANALYSIS_MODE=all_timeseries \
python cluster_signature_ssd_recommendation_aligned.py
```

If `ANALYSIS_MODE` is still a hard-coded Python constant in the archived script, set it manually to each of the two values above and run the script twice.

The main output directory is:

```text
tsfresh_targeted_clustering_results_aligned/
    HYBRID_CLUSTER_SIGNATURE_SSD_RECOMMENDATION/
```

The submitted recommender uses:

```text
model                 = hybrid_random_forest
feature selection     = mutual_info
base TSFresh features = 100
signature features    = 20
repeated holdouts     = 20
test fraction         = 0.30
random seed           = 42
```

### 3. Statistical validation

Run:

```bash
python ssd_statistical_validation.py
```

The statistical-validation script automatically discovers the archived recommender outputs for the two clustering populations.

Fixed settings:

```text
bootstrap replications = 50,000
random seed            = 42
```

Expected primary results for `steady_jagt_only`:

```text
N                                      407
CP-SSD labels                          152
KB-KSSD labels                         255
correct recommendations                297
accuracy                               72.97%
always-KB accuracy                     62.65%
accuracy gain                          10.32 percentage points
balanced accuracy                      67.40%
CP precision                           71.88%
CP recall                              45.39%
CP F1                                  55.65%
McNemar discordant counts              69 vs 27
McNemar exact two-sided p              2.148e-05
matched-pairs odds ratio               2.56
series-bootstrap gain 95% CI           [6.63, 14.00] pp
project-bootstrap gain 95% CI          [5.25, 15.97] pp
```

Expected robustness comparison between clustering populations:

```text
identical recommendations              399 / 407
agreement                              98.03%
Cohen's kappa                          0.946
McNemar exact p                        1.0
```

### 4. Manuscript figures

Run:

```bash
python make_hybrid_ssd_paper_figures.py
```

The script regenerates manuscript figures from the archived recommender outputs. For complete regeneration, keep the relevant clustering evaluation tables and cached selected clustering objects under:

```text
tsfresh_targeted_clustering_results_aligned/
    tables/
    configuration_cache/
```

If those optional artifacts are absent, figures depending on them may be skipped, while figures derived directly from the archived recommender outputs can still be generated.

## Python dependencies for the downstream analysis

The downstream clustering/recommendation/statistical workflow uses standard scientific Python packages, including:

```text
numpy
pandas
scipy
matplotlib
scikit-learn
hdbscan
umap-learn
tsfresh
```

The exact historical upstream CP-SSD/KB-KSSD environment is not provided as a portable environment file because several detector-side dependencies are research/local packages. The corresponding scripts are retained in the repository as provenance code.

## Upstream provenance scripts

The repository also contains scripts such as:

```text
compare_configurations_cpssd.py
compare_methods_cpssd_fitted.py
tsfresh_clustering_prominent_features.py
```

These document how CP-SSD configurations were evaluated, how the hard CP-SSD/KB-KSSD comparison table was generated, and how the cached TSFresh representation was obtained.

They are **not required** to reproduce the paper's downstream recommendation and statistical analyses when the archived intermediate files are used.

## Sanity checks

A successful reproduction should preserve the following dimensions and counts:

```text
cached TSFresh matrix                  5860 x 772
hard-comparison table                  407 x 19
supervised recommendation dataset      407 series
CP-SSD target labels                   152
KB-KSSD target labels                  255
```

The statistical-validation step should reproduce the numerical results listed above up to normal floating-point formatting.

## Archival

For archival, the complete repository can be exported and deposited on Zenodo. The Zenodo record should contain the repository snapshot used for the manuscript, including the archived intermediate inputs and final result tables. The manuscript should cite the final Zenodo DOI rather than a mutable development branch.
