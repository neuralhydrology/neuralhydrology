"""Unit tests for hydrological signatures."""
import numpy as np
import pandas as pd
import pytest
import xarray

from neuralhydrology.evaluation.signatures import baseflow_index

# Daily flow (ML/d) of the Bass River at Loch, the worked example in Ladson et al. (2013), Table 3.
_BASS_RIVER = [
    5, 7, 108, 117, 57, 36, 26, 95, 1169, 308, 144, 89, 62, 48, 40, 35, 73, 82, 342, 393, 310, 275, 260, 245, 256, 141,
    119, 934, 382, 158, 96, 122, 103, 83, 67, 148, 366, 161, 119, 82, 330, 294, 261, 266, 153, 247, 703, 498, 286, 163,
    124, 85, 94, 81, 62, 47, 37, 30, 26, 24, 24, 22, 21, 20, 19, 18, 18
]


def _discharge(values: list) -> xarray.DataArray:
    dates = pd.date_range('1974-06-30', periods=len(values))
    return xarray.DataArray(np.array(values, dtype=float), coords={'date': dates}, dims=['date'])


def test_baseflow_index_returns_baseflow_in_chronological_order():
    """Baseflow index as published for BFI.R (Ladson), baseflow from evaluating Eq. 1 of the paper pass by pass."""
    discharge = _discharge(_BASS_RIVER)

    bfi, baseflow = baseflow_index(discharge)

    assert bfi == pytest.approx(0.1965759, abs=1e-7)
    np.testing.assert_allclose(baseflow.values[[0, 8, 27, 46, 66]], [5.0, 26.3764, 41.0226, 47.3024, 18.0], atol=1e-3)
    assert (baseflow <= discharge).all()


def test_baseflow_index_keeps_order_within_segments():
    """Each segment between missing values has to be in chronological order."""
    discharge = _discharge(_BASS_RIVER + [np.nan] + _BASS_RIVER[::-1])

    _, baseflow = baseflow_index(discharge)

    n = len(_BASS_RIVER)
    np.testing.assert_allclose(baseflow[:n], baseflow_index(discharge[:n])[1])
    np.testing.assert_allclose(baseflow[n + 1:], baseflow_index(discharge[n + 1:])[1])
    assert np.isnan(baseflow[n])
    assert (baseflow <= discharge)[discharge.notnull()].all()
