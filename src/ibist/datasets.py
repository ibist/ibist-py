"""Load teaching datasets exported by the R data-preparation workflow."""

from copy import deepcopy
import gzip
from importlib.resources import files
import json

import numpy as np
import pandas as pd


def _available() -> tuple[str, ...]:
    """List bundled teaching dataset names in index order."""
    resource = files("ibist").joinpath("_data", "index.json")
    return tuple(json.loads(resource.read_text(encoding="utf-8"))["datasets"])


def data(name: str | None = None) -> pd.DataFrame | tuple[str, ...]:
    """List bundled dataset names or return one dataset as a DataFrame.

    Parameters
    ----------
    name : str, optional
        Dataset name. If omitted, return the available names in index order.
        Unknown names raise ValueError; files are not downloaded on demand.

    Returns
    -------
    tuple of str or pandas.DataFrame
        With no name, the available dataset names. With a name, a new frame
        with categorical order, nullable integer types, and metadata in
        ``frame.attrs["ibist"]``.

    Notes
    -----
    Data are bundled exports of the R data-preparation workflow. Categorical
    columns retain factor labels and order; integer columns with missing
    values use pandas' nullable ``Int64`` type. Metadata is copied to
    ``frame.attrs["ibist"]``. See docs/datasets.md for
    provenance, source references, and the shared preparation workflow.

    See Also
    --------
    data : Load a dataset by name or list available names.

    Examples
    --------
    >>> "rds" in data()
    True
    >>> frame = data("rds")
    >>> frame.attrs["ibist"]["name"]
    'rds'
    """
    available = _available()
    if name is None:
        return available
    if not isinstance(name, str) or name not in available:
        message = f"Unknown dataset {name!r}; choose from {available}."
        raise ValueError(message)
    root = files("ibist").joinpath("_data")
    metadata_path = root.joinpath(f"{name}.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    with root.joinpath(f"{name}.json.gz").open("rb") as raw:
        with gzip.GzipFile(fileobj=raw) as compressed:
            values = json.load(compressed)
    data = {}
    for info in metadata["columns"]:
        column = values[info["name"]]
        if info["type"] == "number":
            dtype = float
        elif info["type"] == "integer" and not info["missing_count"]:
            dtype = np.int64
        else:
            dtype = object
        data[info["name"]] = np.array(column, dtype=dtype)
    columns = {}
    for info in metadata["columns"]:
        name = info["name"]
        values = data[name]
        if info["type"] == "category":
            columns[name] = pd.Categorical(
                values, categories=info["levels"], ordered=info["ordered"])
        elif info["type"] == "integer" and info["missing_count"]:
            columns[name] = pd.array(values, dtype="Int64")
        else:
            columns[name] = values.copy()
    frame = pd.DataFrame(columns)
    frame.attrs["ibist"] = deepcopy(metadata)
    return frame
