import pandas as pd
import pytest

@pytest.fixture
def small_df():
    return pd.DataFrame({
        "Hours Studied": [1, 2, 3, 4, 5, 6, 7, 8, 9, 2],
        "Previous Scores": [50, 55, 60, 65, 70, 75, 80, 85, 90, 58],
        "Extracurricular Activities": ["Yes", "No"] * 5,
        "Sleep Hours": [5, 6, 7, 8, 5, 6, 7, 8, 5, 6],
        "Sample Question Papers Practiced": [0, 1, 2, 3, 4, 5, 6, 7, 8, 2],
        "Performance Index": [20, 25, 30, 35, 40, 45, 50, 55, 60, 28],
    })
