"""
Tests for the Capstone Project Notebook environment and dependencies.

These tests validate that the project's runtime environment is correctly
configured and that core data-processing operations work as expected.
"""

import pytest


# ---------------------------------------------------------------------------
# Area 1: Dependency availability
#   The notebook imports pandas and numpy but never verifies they are
#   importable or at compatible versions. These tests guard against
#   broken environments.
# ---------------------------------------------------------------------------

class TestDependencyAvailability:
    """Verify that all required libraries can be imported."""

    def test_pandas_import(self):
        """pandas must be importable."""
        import pandas as pd
        assert pd is not None

    def test_numpy_import(self):
        """numpy must be importable."""
        import numpy as np
        assert np is not None

    def test_pandas_minimum_version(self):
        """pandas should be at least version 1.0 for modern API support."""
        import pandas as pd
        major = int(pd.__version__.split(".")[0])
        assert major >= 1, f"pandas version {pd.__version__} is below 1.0"

    def test_numpy_minimum_version(self):
        """numpy should be at least version 1.18 for consistent behaviour."""
        import numpy as np
        parts = np.__version__.split(".")
        major, minor = int(parts[0]), int(parts[1])
        assert (major, minor) >= (1, 18), (
            f"numpy version {np.__version__} is below 1.18"
        )


# ---------------------------------------------------------------------------
# Area 2: Core pandas operations
#   The notebook is a data-science project but contains no data processing
#   yet. These tests establish a baseline for common pandas operations that
#   the project will rely on.
# ---------------------------------------------------------------------------

class TestPandasOperations:
    """Verify core pandas functionality the project will depend on."""

    def test_dataframe_creation(self):
        """A DataFrame can be created from a dict."""
        import pandas as pd
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        assert list(df.columns) == ["a", "b"]
        assert len(df) == 3

    def test_dataframe_filtering(self):
        """Row filtering produces correct subsets."""
        import pandas as pd
        df = pd.DataFrame({"value": [10, 20, 30, 40]})
        filtered = df[df["value"] > 20]
        assert len(filtered) == 2
        assert list(filtered["value"]) == [30, 40]

    def test_dataframe_groupby(self):
        """Groupby aggregation returns expected results."""
        import pandas as pd
        df = pd.DataFrame({
            "category": ["A", "A", "B", "B"],
            "amount": [10, 20, 30, 40],
        })
        result = df.groupby("category")["amount"].sum()
        assert result["A"] == 30
        assert result["B"] == 70

    def test_csv_round_trip(self, tmp_path):
        """DataFrames survive a CSV write/read cycle."""
        import pandas as pd
        df = pd.DataFrame({"x": [1, 2], "y": ["a", "b"]})
        path = tmp_path / "test.csv"
        df.to_csv(path, index=False)
        loaded = pd.read_csv(path)
        pd.testing.assert_frame_equal(df, loaded)

    def test_missing_value_handling(self):
        """NaN values are detected and can be dropped."""
        import pandas as pd
        import numpy as np
        df = pd.DataFrame({"col": [1, np.nan, 3]})
        assert df["col"].isna().sum() == 1
        cleaned = df.dropna()
        assert len(cleaned) == 2


# ---------------------------------------------------------------------------
# Area 3: Core numpy operations
#   Similar to pandas, numpy is imported but never exercised. These tests
#   validate fundamental numerical operations.
# ---------------------------------------------------------------------------

class TestNumpyOperations:
    """Verify core numpy functionality the project will depend on."""

    def test_array_creation(self):
        """Arrays can be created from lists."""
        import numpy as np
        arr = np.array([1, 2, 3])
        assert arr.shape == (3,)
        assert arr.dtype in (np.int64, np.int32)

    def test_array_arithmetic(self):
        """Element-wise arithmetic works correctly."""
        import numpy as np
        a = np.array([1, 2, 3])
        b = np.array([4, 5, 6])
        result = a + b
        np.testing.assert_array_equal(result, [5, 7, 9])

    def test_statistical_functions(self):
        """Mean, std, and sum produce correct results."""
        import numpy as np
        arr = np.array([2, 4, 6, 8])
        assert np.mean(arr) == 5.0
        assert np.sum(arr) == 20
        assert np.std(arr) == pytest.approx(2.2360679, rel=1e-5)

    def test_matrix_operations(self):
        """Matrix multiplication returns correct shape and values."""
        import numpy as np
        a = np.array([[1, 2], [3, 4]])
        b = np.array([[5, 6], [7, 8]])
        result = a @ b
        expected = np.array([[19, 22], [43, 50]])
        np.testing.assert_array_equal(result, expected)

    def test_random_seed_reproducibility(self):
        """Setting a seed produces reproducible random numbers."""
        import numpy as np
        np.random.seed(42)
        first = np.random.rand(5)
        np.random.seed(42)
        second = np.random.rand(5)
        np.testing.assert_array_equal(first, second)


# ---------------------------------------------------------------------------
# Area 4: Notebook structure validation
#   The notebook itself should maintain a valid structure. These tests parse
#   the .ipynb JSON to verify cell integrity.
# ---------------------------------------------------------------------------

class TestNotebookStructure:
    """Validate the Jupyter notebook file structure."""

    NOTEBOOK_PATH = "Capstone Project Notebook.ipynb"

    def _load_notebook(self):
        import json
        with open(self.NOTEBOOK_PATH) as f:
            return json.load(f)

    def test_notebook_is_valid_json(self):
        """The notebook file must be parseable JSON."""
        nb = self._load_notebook()
        assert isinstance(nb, dict)

    def test_notebook_has_cells(self):
        """The notebook must contain at least one cell."""
        nb = self._load_notebook()
        assert "cells" in nb
        assert len(nb["cells"]) > 0

    def test_notebook_has_code_cells(self):
        """At least one code cell must exist."""
        nb = self._load_notebook()
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) >= 1, "Notebook has no code cells"

    def test_notebook_imports_pandas(self):
        """The notebook should import pandas."""
        nb = self._load_notebook()
        code_sources = []
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                code_sources.append("".join(cell["source"]))
        all_code = "\n".join(code_sources)
        assert "import pandas" in all_code, "pandas import not found"

    def test_notebook_imports_numpy(self):
        """The notebook should import numpy."""
        nb = self._load_notebook()
        code_sources = []
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                code_sources.append("".join(cell["source"]))
        all_code = "\n".join(code_sources)
        assert "import numpy" in all_code, "numpy import not found"

    def test_notebook_kernel_spec(self):
        """The notebook should declare a kernel specification."""
        nb = self._load_notebook()
        metadata = nb.get("metadata", {})
        assert "kernelspec" in metadata, "No kernelspec in notebook metadata"
