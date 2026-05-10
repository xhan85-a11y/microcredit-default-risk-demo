
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.data_generator import generate_synthetic_credit_data


def test_data_generation():
    df = generate_synthetic_credit_data(100)

    assert len(df) == 100
    assert "default" in df.columns
