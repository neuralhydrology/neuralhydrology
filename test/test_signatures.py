import numpy as np
import pandas as pd
import pytest
import xarray

from neuralhydrology.evaluation.signatures import hfd_mean, high_q_freq, low_q_freq, stream_elas


def _daily(values: np.ndarray, start: str) -> xarray.DataArray:
    dates = pd.date_range(start, periods=len(values))
    return xarray.DataArray(values, coords={'date': dates}, dims=['date'])


def test_annual_signatures_include_last_complete_year():
    """A year that ends with the last time step of the data is complete and has to be used."""
    # one calendar year (1990) and one water year (1998-10-01 to 1999-09-30) of daily flows 1, 2, ..., 365
    calendar_year = _daily(np.arange(1., 366.), '1990-01-01')
    water_year = _daily(np.arange(1., 366.), '1998-10-01')

    # 182 days above the median flow (183) and 182 days below the mean flow (183)
    assert high_q_freq(calendar_year, threshold=1.) == 182
    assert low_q_freq(calendar_year, threshold=1.) == 182
    # the cumulative flow first exceeds half of the annual flow (33397.5) on day 258, i.e., at step 257
    assert hfd_mean(water_year) == 257

    # without its last day, the water year is incomplete and is not used
    with pytest.warns(RuntimeWarning):
        assert np.isnan(hfd_mean(water_year[:-1]))


def test_stream_elas_includes_last_complete_water_year():
    # three water years (1996-10-01 to 1999-09-30, 365 days each) with constant flow and precipitation per year
    discharge = _daily(np.repeat([1., 2., 9.], 365), '1996-10-01')
    precipitation = _daily(np.repeat([2., 3., 7.], 365), '1996-10-01')

    # both long-term means are 4, so the annual elasticities are 1.5, 2 and 5/3, with a median of 5/3
    assert stream_elas(discharge, precipitation) == pytest.approx(5 / 3)
