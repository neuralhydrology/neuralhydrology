import pickle

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

from neuralhydrology.datasetzoo import get_dataset
from neuralhydrology.evaluation import get_tester
from neuralhydrology.utils.config import Config


class HistoryModel(torch.nn.Module):

    def pre_model_hook(self, data, is_train):
        return data

    def forward(self, data):
        return {"y_hat": data["x_d"]["x"].nan_to_num().cumsum(dim=1)}


@pytest.fixture
def evaluate(tmp_path):
    (tmp_path / "time_series").mkdir()
    (tmp_path / "train_data").mkdir()
    (tmp_path / "ids.txt").write_text("a\n")
    days = np.arange(1, 32, dtype="float32")
    xr.Dataset({
        "x": ("date", days + (days > 8)),
        "q": ("date", days)
    },
               coords={
                   "date": pd.date_range("2001-01-01", periods=31)
               }).to_netcdf(tmp_path / "time_series/a.nc")
    base = dict(dataset="generic",
                data_dir=str(tmp_path),
                train_dir=str(tmp_path / "train_data"),
                train_start_date="03/01/2001",
                train_end_date="08/01/2001",
                device="cpu",
                model="cudalstm",
                head="regression",
                loss="MSE",
                verbose=0,
                validate_n_random_basins=1,
                batch_size=4,
                seq_length=3,
                predict_last_n=1,
                dynamic_inputs=["x"],
                target_variables=["q"],
                **{s + "_basin_file": str(tmp_path / "ids.txt") for s in ("train", "validation", "test")})
    get_dataset(Config(base.copy()), is_train=True, period="train", scaler={})

    def run(period, n, starts, ends, per_basin=False):
        cfg = dict(base, predict_last_n=n)
        if per_basin:
            path = tmp_path / "periods.p"
            dates = {
                "start_dates": pd.to_datetime(starts, dayfirst=True).tolist(),
                "end_dates": pd.to_datetime(ends, dayfirst=True).tolist()
            }
            path.write_bytes(pickle.dumps({"a": dates}))
            cfg[f"per_basin_{period}_periods_file"] = str(path)
        else:
            cfg[f"{period}_start_date"] = starts
            cfg[f"{period}_end_date"] = ends
        tester = get_tester(Config(cfg), tmp_path, period, init_model=False)
        return tester.evaluate(model=HistoryModel(), metrics=["MSE"], save_results=False)["a"]["1D"]

    return run


@pytest.mark.parametrize("period", ["validation", "test"])
@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("per_basin", [False, True])
def test_split_evaluation(evaluate, period, n, per_basin):
    starts = ["12/01/2001", "22/01/2001"]
    ends = ["14/01/2001", "24/01/2001"]
    separate = [evaluate(period, n, start, end)["xr"] for start, end in zip(starts, ends)]
    expected = xr.concat(separate, dim="date")
    assert expected.date.dt.day.values.tolist() == ([12, 13, 14, 22, 23, 24] if n == 1 else [13, 14, 23, 24])
    combined = evaluate(period, n, starts, ends, per_basin)
    actual = combined["xr"]
    xr.testing.assert_allclose(actual.dropna("date", how="all"), expected)
    # The tester scores only the last prediction at daily resolution.
    error = (expected.q_obs - expected.q_sim).isel(time_step=-1)
    assert combined["MSE"] == pytest.approx(float((error**2).mean()))


@pytest.mark.parametrize("per_basin", [False, True])
def test_mismatched_dates(evaluate, per_basin):
    with pytest.raises(ValueError, match="same length"):
        evaluate("test", 1, ["12/01/2001"], ["14/01/2001", "24/01/2001"], per_basin)


def test_reversed_dates(evaluate):
    with pytest.raises(ValueError, match="Start date must not exceed"):
        evaluate("validation", 1, ["14/01/2001"], ["12/01/2001"])


def test_overlapping_warmup(evaluate):
    starts = ["12/01/2001", "15/01/2001"]
    ends = ["14/01/2001", "17/01/2001"]
    separate = [evaluate("test", 2, start, end)["xr"] for start, end in zip(starts, ends)]
    combined = evaluate("test", 2, starts, ends)["xr"]
    xr.testing.assert_allclose(combined.dropna("date", how="all"), xr.concat(separate, dim="date"))
