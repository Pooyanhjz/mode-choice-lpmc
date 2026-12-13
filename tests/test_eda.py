import pandas as pd
import pytest

from mode_choice_lpmc.eda import mode_shares


def test_mode_shares():
    df = pd.DataFrame({"travel_mode": [4, 4, 3, 1]})
    result = mode_shares(df)
    assert list(result.index) == ["walk", "cycle", "public_transport", "drive"]
    assert result["walk"] == pytest.approx(0.25)
    assert result["cycle"] == pytest.approx(0.0)
    assert result["public_transport"] == pytest.approx(0.25)
    assert result["drive"] == pytest.approx(0.5)

def test_mode_shares_does_not_modify_input():
    df = pd.DataFrame({"travel_mode": [4, 4, 3, 1]})
    result = mode_shares(df)
    assert df["travel_mode"].tolist() == [4, 4, 3, 1]
