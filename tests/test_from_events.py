"""Tests for Graph.from_events()."""

import datetime as dt
import warnings

import edgecase as ec
import polars as pl
import pytest

UTC = dt.timezone.utc


def calls():
    return pl.DataFrame(
        {
            "caller": ["ana", "ben", "ana", "cy"],
            "callee": ["ben", "cy", "cy", "ana"],
            "at": [
                dt.datetime(2024, 3, 1, 9),
                dt.datetime(2024, 3, 1, 11),
                dt.datetime(2024, 3, 2, 10),
                dt.datetime(2024, 3, 3, 8),
            ],
            "minutes": [5, 12, 3, 8],
        }
    )


def jobs():
    return pl.DataFrame(
        {
            "person": ["Ana", "Ben", "Ana", "Cy"],
            "company": ["Acme", "Acme", "Bolt", "Bolt"],
            "start": [
                dt.date(2020, 1, 1),
                dt.date(2021, 6, 1),
                dt.date(2023, 3, 1),
                dt.date(2019, 1, 1),
            ],
            "end": [dt.date(2023, 3, 1), None, None, dt.date(2020, 1, 1)],
        }
    )


def ends(g):
    """(source label, target label) for every edge, in ID order."""
    out = []
    for edge_id in sorted(g.get_edge_ids()):
        e = g.get_edge(edge_id)
        out.append((g.get_label_from_id(e.source), g.get_label_from_id(e.target)))
    return out


def build(data=None, **options):
    options = {"source": "caller", "target": "callee", "time": "at", **options}
    return ec.Graph.from_events(calls() if data is None else data, **options)


class TestFromEvents:
    def test_a_graph_with_time(self):
        g = build()
        assert g.is_directed()
        assert g.time is not None
        assert ends(g) == [("ana", "ben"), ("ben", "cy"), ("ana", "cy"), ("cy", "ana")]
        assert g.get_edge(sorted(g.get_edge_ids())[0]).attributes["minutes"] == 5
        assert g.time.window(dt.datetime(2024, 3, 2), dt.datetime(2024, 3, 4)).count_edges() == 2

    def test_undirected(self):
        g = build(directed=False)
        assert not g.is_directed()

    def test_weight_and_rel(self):
        g = build(calls().with_columns(kind=pl.lit("call")), weight="minutes", rel="kind")
        edges = [g.get_edge(i) for i in sorted(g.get_edge_ids())]
        assert [e.weight for e in edges] == [5.0, 12.0, 3.0, 8.0]
        assert set(g.get_edge_df()["rel"].to_list()) == {"call"}

    def test_lazyframe_and_pandas(self):
        assert ends(build(calls().lazy())) == ends(build())
        pd = pytest.importorskip("pandas")
        pytest.importorskip("pyarrow")
        assert ends(build(calls().to_pandas())) == ends(build())

    def test_one_step(self):
        g = build(graph_name="calls")
        assert len(g.steps) == 1
        step = g.steps[-1]
        assert step.code == (
            "Graph.from_events(<4 events>, source='caller', target='callee', time='at', "
            "graph_name='calls')"
        )

    def test_spans(self):
        g = ec.Graph.from_events(jobs(), source="person", target="company", time="start", end="end")
        at = g.time.at(dt.date(2022, 1, 1))
        assert sorted(ends(at)) == [("Ana", "Acme"), ("Ben", "Acme")]

    def test_key(self):
        g = build(key=("caller", "callee", "at"))
        assert g.get_edge_key() == ("source", "target", "at")
        with pytest.raises(ValueError, match="already has the edge key"):
            g.add_edge("ana", "ben", at=dt.datetime(2024, 3, 1, 9))

    def test_key_maps_weight_and_rel(self):
        data = calls().with_columns(kind=pl.lit("call"))
        g = build(data, key=("caller", "callee", "kind"), rel="kind")
        assert g.get_edge_key() == ("source", "target", "rel")

    def test_key_that_is_taken_twice_raises(self):
        with pytest.raises(ValueError, match="two of the edges would have the edge key tx = 1"):
            build(calls().with_columns(tx=pl.lit(1)), key="tx")

    @pytest.mark.parametrize(
        ("key", "message"),
        [("nope", "isn't a column of the events"), ("id", "can't be part of the edge key")],
    )
    def test_bad_key(self, key, message):
        with pytest.raises(ValueError, match=message):
            build(calls().with_columns(id=pl.lit(1)), key=key)

    def test_missing_column_raises(self):
        with pytest.raises(ValueError, match="the events have no 'when' column"):
            build(time="when")

    def test_column_name_must_be_a_string(self):
        with pytest.raises(TypeError, match="time= must be a column name"):
            build(time=3)

    def test_time_naming_an_endpoint_raises(self):
        with pytest.raises(ValueError, match="names a column that isn't a time's"):
            build(time="minutes", weight="minutes")

    def test_no_events_raises(self):
        with pytest.raises(ValueError, match="there are no events"):
            build(calls().clear())

    def test_not_events_raises(self):
        with pytest.raises(TypeError, match="the events must be"):
            ec.Graph.from_events([1, 2], source="a", target="b", time="c")

    def test_warnings_point_at_the_caller(self):
        data = calls().with_columns(
            at=pl.when(pl.col("caller") == "ben").then(None).otherwise(pl.col("at"))
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            g = build(data)
        assert len(caught) == 1
        assert "1 edge has no 'at'" in str(caught[0].message)
        assert caught[0].filename == __file__
        assert g.count_edges() == 4


class TestFiles:
    def test_a_file(self, tmp_path):
        path = tmp_path / "calls.parquet"
        calls().write_parquet(path)
        g = build(path)
        assert ends(g) == ends(build())
        assert g.steps[-1].code.startswith(f"Graph.from_events({str(path)!r}, ")

    @pytest.mark.parametrize("suffix", [".csv", ".ipc", ".arrow", ".ndjson", ".jsonl", ".pq"])
    def test_formats(self, tmp_path, suffix):
        path = tmp_path / f"calls{suffix}"
        data = calls()
        if suffix in (".ndjson", ".jsonl"):
            # JSON has no datetimes, so the times are numbers here
            data = data.with_columns(at=pl.col("at").dt.epoch("s"))
        {
            ".csv": data.write_csv,
            ".ipc": data.write_ipc,
            ".arrow": data.write_ipc,
            ".ndjson": data.write_ndjson,
            ".jsonl": data.write_ndjson,
            ".pq": data.write_parquet,
        }[suffix](path)
        assert ends(build(str(path))) == ends(build())

    def test_a_glob(self, tmp_path):
        calls().head(2).write_parquet(tmp_path / "part-1.parquet")
        calls().tail(2).write_parquet(tmp_path / "part-2.parquet")
        assert ends(build(str(tmp_path / "*.parquet"))) == ends(build())

    def test_a_directory(self, tmp_path):
        calls().head(2).write_parquet(tmp_path / "part-1.parquet")
        calls().tail(2).write_parquet(tmp_path / "part-2.parquet")
        assert ends(build(tmp_path)) == ends(build())

    def test_a_hive_directory(self, tmp_path):
        data = calls().with_columns(day=pl.col("at").dt.day())
        data.write_parquet(tmp_path, partition_by="day")
        g = build(tmp_path)
        assert sorted(ends(g)) == sorted(ends(build()))
        assert {e.attributes["day"] for e in map(g.get_edge, g.get_edge_ids())} == {1, 2, 3}

    def test_an_unknown_extension_raises(self, tmp_path):
        with pytest.raises(ValueError, match=r"can't tell how to read .* from its extension"):
            build(str(tmp_path / "calls.xlsx"))


class TestBetween:
    def test_matches_window(self):
        lo, hi = dt.datetime(2024, 3, 1, 10), dt.datetime(2024, 3, 3, 8)
        g = build(between=(lo, hi))
        assert ends(g) == ends(build().time.window(lo, hi))
        assert ends(g) == [("ben", "cy"), ("ana", "cy")]

    def test_strings(self):
        g = build(between=("2024-03-01", "2024-03-02"))
        assert ends(g) == [("ana", "ben"), ("ben", "cy")]
        assert "between=('2024-03-01', '2024-03-02')" in g.steps[-1].code

    @pytest.mark.parametrize(
        "between", [(None, dt.datetime(2024, 3, 2)), (dt.datetime(2024, 3, 2), None)]
    )
    def test_open_bounds(self, between):
        assert ends(build(between=between)) == ends(build().time.window(*between))

    def test_lazy_input(self):
        between = (dt.datetime(2024, 3, 2), None)
        assert ends(build(calls().lazy(), between=between)) == [("ana", "cy"), ("cy", "ana")]

    def test_aware_datetimes(self):
        data = calls().with_columns(pl.col("at").dt.replace_time_zone("UTC"))
        between = (dt.datetime(2024, 3, 1, 10, tzinfo=UTC), dt.datetime(2024, 3, 3, tzinfo=UTC))
        g = build(data, between=between)
        assert ends(g) == ends(build(data).time.window(*between))
        assert ends(g) == [("ben", "cy"), ("ana", "cy")]

    def test_other_time_zone(self):
        data = calls().with_columns(pl.col("at").dt.replace_time_zone("Europe/Paris"))
        between = (dt.datetime(2024, 3, 1, 9, tzinfo=UTC), None)
        assert ends(build(data, between=between)) == ends(build(data).time.window(*between))

    def test_dates(self):
        data = calls().with_columns(pl.col("at").dt.date())
        between = (dt.date(2024, 3, 2), dt.date(2024, 3, 3))
        assert ends(build(data, between=between)) == ends(build(data).time.window(*between))

    def test_numbers(self):
        data = calls().with_columns(at=pl.Series([1, 2, 3, 4]))
        assert ends(build(data, between=(2, 4))) == ends(build(data).time.window(2, 4))
        assert ends(build(data, between=(2, 4))) == [("ben", "cy"), ("ana", "cy")]

    @pytest.mark.parametrize("end_inclusive", [None, True, "1d"])
    def test_spans(self, end_inclusive):
        options = dict(source="person", target="company", time="start", end="end")
        if end_inclusive is not None:
            options["end_inclusive"] = end_inclusive
        between = (dt.date(2023, 3, 1), dt.date(2024, 1, 1))
        g = ec.Graph.from_events(jobs(), between=between, **options)
        whole = ec.Graph.from_events(jobs(), **options)
        assert ends(g) == ends(whole.time.window(*between))

    def test_a_span_ending_where_the_window_starts(self):
        options = dict(source="person", target="company", time="start", end="end")
        between = (dt.date(2020, 1, 1), dt.date(2020, 6, 1))
        exclusive = ec.Graph.from_events(jobs(), between=between, **options)
        inclusive = ec.Graph.from_events(jobs(), between=between, end_inclusive=True, **options)
        assert ("Cy", "Bolt") not in ends(exclusive)
        assert ("Cy", "Bolt") in ends(inclusive)

    def test_no_warning_for_spans_filtered_out(self):
        options = dict(source="person", target="company", time="start", end="end")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            g = ec.Graph.from_events(jobs(), between=(dt.date(2023, 6, 1), None), **options)
        assert sorted(ends(g)) == [("Ana", "Bolt"), ("Ben", "Acme")]

    def test_nothing_in_between_raises(self):
        with pytest.raises(ValueError, match="no events in between="):
            build(between=(dt.datetime(2030, 1, 1), None))

    def test_reversed_bounds_raise(self):
        with pytest.raises(ValueError, match="between= ends before it starts"):
            build(between=(dt.datetime(2024, 3, 3), dt.datetime(2024, 3, 1)))

    @pytest.mark.parametrize("between", ["2024-03-01", 5])
    def test_not_a_pair_raises(self, between):
        with pytest.raises(TypeError, match=r"between= must be a \(start, end\) pair"):
            build(between=between)

    def test_wrong_length_raises(self):
        with pytest.raises(ValueError, match=r"between= must be a \(start, end\) pair"):
            build(between=(1, 2, 3))
