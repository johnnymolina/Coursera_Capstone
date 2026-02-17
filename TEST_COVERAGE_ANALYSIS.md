# Test Coverage Analysis

## Current State

The project has **zero test coverage**. There are no test files, no test
configuration, and no CI/CD pipeline. The entire codebase consists of a single
Jupyter Notebook (`Capstone Project Notebook.ipynb`) that imports `pandas` and
`numpy` but performs no data processing.

## Areas Where Tests Should Be Added

### 1. Dependency Availability (Priority: High)

**Gap:** The notebook imports `pandas` and `numpy` but there is no verification
that these libraries are installed at compatible versions. A broken environment
silently produces import errors only when the notebook is run manually.

**Proposed tests:** `TestDependencyAvailability` — verify both libraries import
successfully and meet minimum version requirements.

### 2. Core Pandas Operations (Priority: High)

**Gap:** The project is a data-science capstone that will rely heavily on pandas
for data ingestion, cleaning, filtering, and aggregation. None of these
operations are tested.

**Proposed tests:** `TestPandasOperations` — DataFrame creation, row filtering,
groupby aggregation, CSV round-trip, and missing-value handling.

### 3. Core NumPy Operations (Priority: Medium)

**Gap:** numpy is imported but never exercised. As the project grows to include
numerical analysis, untested array operations are a source of silent bugs
(e.g., shape mismatches, dtype coercion).

**Proposed tests:** `TestNumpyOperations` — array creation, element-wise
arithmetic, statistical functions, matrix multiplication, and random seed
reproducibility.

### 4. Notebook Structure Validation (Priority: Medium)

**Gap:** Jupyter notebooks are JSON files that can silently become corrupted
(e.g., missing cells, broken metadata). There is no automated check that the
notebook maintains a valid structure.

**Proposed tests:** `TestNotebookStructure` — valid JSON, presence of cells,
code cells exist, required imports present, kernel specification declared.

### 5. Data Pipeline / ETL (Priority: High — future)

**Gap:** Once the capstone adds real data processing (loading datasets,
cleaning, feature engineering), each transformation step should have tests that
verify input/output schemas, handle edge cases (empty DataFrames, unexpected
dtypes), and assert expected row counts.

**Recommendation:** Add `test_data_pipeline.py` when data processing code is
introduced. Each pipeline stage should have:
- A "happy path" test with known input/output
- An edge-case test (empty input, nulls, duplicates)
- A schema assertion (column names, dtypes)

### 6. Visualization / Reporting (Priority: Low — future)

**Gap:** Capstone projects typically include Matplotlib/Seaborn/Folium
visualizations. These are hard to unit-test but should at minimum be tested for:
- No runtime errors when generating plots
- Output figure objects have expected type
- Map objects render without exceptions

### 7. Machine Learning Models (Priority: High — future)

**Gap:** If the capstone includes ML models, tests should cover:
- Model training completes without error
- Predictions have the expected shape
- Accuracy/metric is above a minimum threshold on a fixed test set
- Model serialization round-trip (save/load)

## Recommended Next Steps

1. Run the initial test suite: `pytest -v`
2. Add `pytest` and `pytest-cov` to a `requirements.txt`
3. Set up a GitHub Actions workflow for CI
4. Expand tests as notebook code grows
