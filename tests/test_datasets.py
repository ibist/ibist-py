import gzip
import hashlib
from importlib.resources import files
import json

import numpy as np
import pandas as pd
import pytest

from ibist import data


SIZES = {"asah": (309, 4), "depress": (1730, 8), "fluorosis": (24, 5),
         "midbp": (16, 4), "mihdl": (24, 4), "nrs": (91795, 6), "rds": (16, 4)}


@pytest.mark.parametrize("name", SIZES)
def test_exports_load_with_metadata_and_matching_hash(name):
    dataset = data(name)
    assert (len(dataset), len(dataset.columns)) == SIZES[name]
    assert dataset.attrs["ibist"]["schema_version"] == 1
    assert dataset.attrs["ibist"]["name"] == name
    columns = dataset.attrs["ibist"]["columns"]
    assert tuple(dataset) == tuple(c["name"] for c in columns)
    path = files("ibist").joinpath("_data", f"{name}.json.gz")
    payload = path.read_bytes()
    expected_hash = dataset.attrs["ibist"]["provenance"]["data_md5"]
    assert hashlib.md5(payload).hexdigest() == expected_hash
    raw = json.loads(gzip.decompress(payload))
    for column in dataset.attrs["ibist"]["columns"]:
        assert column["description"]
        values = raw[column["name"]]
        assert len(values) == len(dataset)
        assert sum(v is None for v in values) == column["missing_count"]
        if column["type"] == "category":
            assert all(v is None or v in column["levels"] for v in values)


def test_r_factor_order_and_numeric_labels_are_preserved():
    asah = data("asah")
    assert asah["scale"].cat.categories.tolist() == ["WFNS", "HH", "PAASH"]
    assert asah["observer1"].cat.ordered
    assert asah["observer1"].cat.categories.tolist() == list("12345")
    wfns = asah[asah["scale"] == "WFNS"]
    table = pd.crosstab(wfns["observer1"], wfns["observer2"], dropna=False)
    np.testing.assert_array_equal(table, [[37, 9, 0, 0, 0], [9, 27, 1, 2, 0],
                                         [0, 2, 3, 0, 0], [0, 3, 1, 4, 0],
                                         [0, 0, 0, 1, 4]])
    gender = data("depress").attrs["ibist"]["columns"][1]
    assert gender["value_labels"] == [{"value": 0, "label": "Male"},
                                      {"value": 1, "label": "Female"}]
    assert gender["label"] == "A Gender"
    assert gender["description"] == "Gender coded as 1 = women and 0 = men."
    assert data("midbp").attrs["ibist"]["columns"][1]["levels"] == [
        "Women", "Men"]
    assert data("mihdl").attrs["ibist"]["columns"][1]["levels"] == [
        "Women", "Men"]


def test_missing_values_and_nullable_integer_columns():
    nrs = data("nrs")
    assert str(nrs["ex"].dtype) == "Int64"
    assert nrs.isna().sum().to_dict() == {"id": 0, "gender": 0, "age": 0,
                                         "ex": 1405, "pa": 1445, "nrs": 1480}
    assert len(nrs.dropna()) == 90122
    depress = data("depress")
    assert "IEStert" not in depress
    assert len(depress.loc[depress["IESgrp"] != 1]) == 1126
    assert depress["depress2yr"].isna().sum() == 499


def test_units_counts_and_factor_labels():
    fluorosis = data("fluorosis")
    assert fluorosis["count"].sum() == 308
    description = fluorosis.attrs["ibist"]["columns"][0]["description"]
    assert description.startswith("Otitis media")
    rds = data("rds")
    assert rds.attrs["ibist"]["columns"][0]["units"] == "grams"
    assert rds.attrs["ibist"]["columns"][0]["levels"] == [
        "500-749g", "750-999g", "1000-1249g", "1250-1500g"]
    midbp = data("midbp")
    assert set(midbp["dbp"]) == set(range(1, 9))
    assert midbp.attrs["ibist"]["columns"][-1]["units"] == "person-years"


def test_load_returns_independent_data_and_metadata():
    first = data("fluorosis")
    first["count"][0] = -1
    first.attrs["ibist"]["columns"][0]["levels"].append("changed")
    second = data("fluorosis")
    assert second["count"][0] == 2
    assert second.attrs["ibist"]["columns"][0]["levels"] == ["0", "1"]


@pytest.mark.parametrize("name", ["unknown", "../rds", "", 1])
def test_rejects_unknown_dataset_names(name):
    with pytest.raises(ValueError, match="Unknown dataset"):
        data(name)


def test_no_dataset_name_lists_available_names():
    assert "fluorosis" in data()


def test_missing_raw_inputs_are_explicit_in_provenance():
    source = data("nrs").attrs["ibist"]["provenance"]
    assert source["prepared_file"] == "data/nrs.rda"
    assert source["raw_inputs"] == [
        {"path": "data-raw/nrs.csv", "available": False, "md5": None}]
