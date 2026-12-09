"""Conversions between node vectors (`Vector` values) and matrices, lists and Polars columns.

A `Vector` is stored as an ordinary attribute value, so these are only needed where vectors come
in (`set_node_vectors()`, DataFrames, Parquet files) or go out as columns (`get_node_df()`,
`get_node_vectors()`, `to_parquet()`). NumPy isn't required: with it, a matrix converts as one
block of bytes; without it, row by row.
"""

from __future__ import annotations

from typing import Any, Optional

import polars as pl

from edgecase._core import Vector, vectors_from_bytes, vectors_to_bytes


def _numpy():
    try:
        import numpy
    except ImportError:
        return None
    return numpy


def as_vector(value: Any) -> Vector:
    """One vector, from a `Vector`, a sequence of numbers, a 1-D array or a Polars Series."""
    if isinstance(value, Vector):
        return value
    if isinstance(value, pl.Series):
        value = value.to_list()
    elif hasattr(value, "__array__") and not isinstance(value, (list, tuple)):
        numpy = _numpy()
        if numpy is not None:
            array = numpy.asarray(value)
            if array.ndim != 1:
                raise ValueError(f"a vector must be one row of numbers; got shape {array.shape}")
            if not numpy.issubdtype(array.dtype, numpy.number) or array.dtype.kind == "c":
                raise TypeError(f"a vector holds real numbers; got an array of {array.dtype}")
            return vectors_from_bytes(array.astype("<f4").tobytes(), len(array))[0]
    return Vector(value)


def as_vectors(rows: Any) -> list[Optional[Vector]]:
    """
    The rows of a matrix as vectors, with `None` for a missing row.

    `rows` is a 2-D NumPy array (or anything with `__array__`), a Polars Series of arrays or
    lists, or a sequence whose items are vectors in any form `as_vector()` takes, or `None`.
    """
    if isinstance(rows, pl.Series):
        numpy = _numpy()
        if (
            numpy is not None
            and isinstance(rows.dtype, pl.Array)
            and rows.null_count() == 0
            and len(rows)
        ):
            return as_vectors(rows.to_numpy())
        return [None if row is None else as_vector(row) for row in rows.to_list()]
    if hasattr(rows, "__array__") and not isinstance(rows, (list, tuple, Vector)):
        numpy = _numpy()
        if numpy is not None:
            array = numpy.asarray(rows)
            if array.ndim != 2:
                raise ValueError(
                    f"vectors must be a matrix with a row for each node; got shape {array.shape}"
                )
            if array.dtype == object:
                return [None if row is None else as_vector(row) for row in array.tolist()]
            if not numpy.issubdtype(array.dtype, numpy.number) or array.dtype.kind == "c":
                raise TypeError(f"vectors hold real numbers; got an array of {array.dtype}")
            if array.shape[1] == 0:
                raise ValueError("a vector needs at least one value")
            data = numpy.ascontiguousarray(array, dtype="<f4").tobytes()
            return vectors_from_bytes(data, array.shape[1])
    if isinstance(rows, (str, bytes, Vector)) or not hasattr(rows, "__iter__"):
        raise TypeError(
            "vectors must be a matrix (a NumPy array, a list of rows or a Polars Series) or a "
            f"dict of node to vector; got {type(rows).__name__}"
        )
    return [None if row is None else as_vector(row) for row in rows]


def vector_series(name: str, values: list) -> pl.Series:
    """
    A column of vectors (and `None`), as `Array(Float32, d)`, or `List(Float32)` when their
    lengths differ.
    """
    present = [v for v in values if v is not None]
    dims = {len(v) for v in present}
    if len(dims) != 1:
        rows = [None if v is None else v.tolist() for v in values]
        return pl.Series(name, rows, dtype=pl.List(pl.Float32))
    dim = dims.pop()
    numpy = _numpy()
    if numpy is not None and len(present) == len(values):
        matrix = numpy.frombuffer(vectors_to_bytes(values), dtype="<f4").reshape(-1, dim)
        return pl.Series(name, matrix, dtype=pl.Array(pl.Float32, dim))
    rows = [None if v is None else v.tolist() for v in values]
    return pl.Series(name, rows, dtype=pl.Array(pl.Float32, dim))


def is_vector_dtype(dtype: Any) -> bool:
    """Whether a column holds vectors: arrays of 32-bit floats, as `vector_series()` writes."""
    return isinstance(dtype, pl.Array) and dtype.inner == pl.Float32


def series_vectors(column: pl.Series) -> list[Optional[Vector]]:
    """A column of arrays or lists of numbers as vectors, with `None` for nulls."""
    if len(column) == 0:
        return []
    if column.null_count() == 0:
        return as_vectors(column)
    return [None if row is None else as_vector(row) for row in column.to_list()]


def frame_vectors(frame: pl.DataFrame, names: tuple = ()) -> dict[str, list]:
    """The vector columns of a DataFrame (those of 32-bit float arrays, and `names`), as lists
    of vectors."""
    return {
        name: series_vectors(frame[name])
        for name, dtype in frame.schema.items()
        if is_vector_dtype(dtype)
        or (name in names and isinstance(dtype, (pl.Array, pl.List)) and dtype.inner.is_numeric())
    }
