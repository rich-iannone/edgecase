"""Tests of the flights tables generated for Apache Ossie's flights example, and of the Ossie
documents that ship with EdgeCase."""

from pathlib import Path

import polars as pl
import pytest

import edgecase as ec

EXAMPLES = Path(__file__).parent / "data" / "ossie" / "examples"


@pytest.fixture(scope="module")
def tables():
    return ec.flights_tables()


@pytest.mark.parametrize("name", ["flights.ontology", "flights.mapping", "flights.semantic_model"])
def test_shipped_documents_are_ossies(name):
    path = ec.ossie_example(name)
    assert path.is_file()
    assert path.read_bytes() == (EXAMPLES / path.name).read_bytes()


def test_shipped_license_and_notice():
    folder = ec.ossie_example("flights.ontology").parent
    assert "Apache License" in (folder / "LICENSE").read_text()
    assert "Apache Ossie" in (folder / "NOTICE").read_text()


def test_unknown_example():
    with pytest.raises(ValueError, match="'flights.mapping'"):
        ec.ossie_example("flights")


def test_tables_match_the_semantic_model(tables):
    model = ec.read_ossie(ec.ossie_example("flights.semantic_model"))
    assert list(tables) == [d["name"] for d in model["datasets"]]
    for dataset in model["datasets"]:
        fields = {f["name"] for f in dataset["fields"]}
        columns = set(tables[dataset["name"]].columns)
        # AIRPORT.opened is the one field the mapping doesn't read
        assert fields - columns <= {"opened"}
        assert columns <= fields


def test_same_seed_same_tables():
    one, two = ec.flights_tables(300, seed=7), ec.flights_tables(300, seed=7)
    for name in one:
        assert one[name].equals(two[name])
    other = ec.flights_tables(300, seed=8)
    assert not one["FLIGHT"].equals(other["FLIGHT"])


@pytest.mark.parametrize(
    ("flights", "aircraft", "routes"),
    [(0, 6, 20), (10, 6, 20), (4_000, 100, 400), (8_000, 200, 462)],
)
def test_size(flights, aircraft, routes):
    tables = ec.flights_tables(flights)
    assert tables["FLIGHT"].height == flights
    assert tables["AIRCRAFT"].height == aircraft
    assert tables["ROUTE"].height == routes
    assert tables["AIRPORT"].height == 22
    assert tables["CARRIER"].height == 6


@pytest.mark.parametrize("flights", [-1, 1.5, True, "10"])
def test_bad_size(flights):
    with pytest.raises(ValueError, match="flights="):
        ec.flights_tables(flights)


def test_bad_seed():
    with pytest.raises(TypeError, match="seed="):
        ec.flights_tables(seed="0")


def test_keys_are_unique_and_references_resolve(tables):
    assert tables["AIRPORT"]["code"].is_unique().all()
    assert tables["CARRIER"]["code"].is_unique().all()
    assert tables["AIRCRAFT"]["tail_nr"].is_unique().all()
    assert tables["ROUTE"]["id"].is_unique().all()
    assert tables["FLIGHT"]["id"].is_unique().all()
    assert tables["RUNWAY"].select("designator", "airport_code").is_unique().all()
    airports = set(tables["AIRPORT"]["code"])
    assert set(tables["RUNWAY"]["airport_code"]) <= airports
    assert (
        set(tables["ROUTE"]["orig_airport_code"]) | set(tables["ROUTE"]["dest_airport_code"])
        <= airports
    )
    flight = tables["FLIGHT"]
    assert set(flight["route_id"]) <= set(tables["ROUTE"]["id"])
    # A flight's aircraft is one of its carrier's
    joined = flight.join(tables["AIRCRAFT"], on="tail_nr", suffix="_aircraft")
    assert joined.height == flight.height
    assert (joined["carrier_code"] == joined["carrier_code_aircraft"]).all()
    # A flight number is a carrier's, on one route
    assert flight.group_by("nr").agg(pl.col("route_id").n_unique())["route_id"].max() == 1
    assert flight["nr"].str.starts_with(flight["carrier_code"]).all()


def test_values_keep_the_ontologys_rules(tables):
    route = tables["ROUTE"]
    assert route["dist_grp"].is_between(1, 10).all()
    assert (route["orig_airport_code"] != route["dest_airport_code"]).all()
    flight = tables["FLIGHT"].join(
        route.select("id", "distance"), left_on="route_id", right_on="id"
    )
    assert (flight["distance"] == flight["distance_right"]).all()
    assert (flight["scheduled_departure"] < flight["scheduled_arrival"]).all()
    flown = flight.filter(pl.col("arrival").is_not_null())
    assert (flown["departure"] < flown["arrival"]).all()
    assert (flown["wheels_off"] < flown["wheels_on"]).all()
    assert (flight["date"] == flight["scheduled_departure"].dt.date()).all()
    assert flight["date"].dt.month().unique().to_list() == [1]
    airport = tables["AIRPORT"]
    assert airport["latitude"].is_between(-90, 90).all()
    assert airport["longitude"].is_between(-180, 180).all()


def test_cancelations_and_diversions():
    flight = ec.flights_tables(20_000)["FLIGHT"]
    cancelled = flight.filter("cancelled")
    assert 0.01 < cancelled.height / flight.height < 0.02
    assert set(cancelled["cancel_code"]) <= {"A", "B", "C", "D"}
    assert (
        cancelled.select("departure", "arrival", "dep_delay", "arr_delay")
        .null_count()
        .sum_horizontal()
        .item()
        == 4 * cancelled.height
    )
    assert (
        flight.filter(~pl.col("cancelled"))["cancel_code"].null_count()
        == flight.height - cancelled.height
    )
    diverted = flight.filter("diverted")
    assert 0.001 < diverted.height / flight.height < 0.005
    assert diverted["arrival"].is_null().all()
    assert diverted["departure"].is_not_null().all()


def test_materialize(tables):
    graph = ec.materialize(ec.ossie_example("flights.mapping"), tables)
    nodes = graph.get_node_df()
    concepts = dict(nodes.group_by(pl.col("type").list.first()).len().iter_rows())
    assert concepts["Flight"] == 500
    assert concepts["Airport"] == 22
    assert concepts["Route"] == tables["ROUTE"].height
    assert concepts["Runway"] == tables["RUNWAY"].height
    edges = graph.get_edge_df()
    assert edges.filter(rel="aircraft").height == 500
    assert edges.filter(rel="canceled_due_to").height == tables["FLIGHT"]["cancelled"].sum()
    # The tables keep to the constraints of the ontology, and the graph to all of it
    assert graph.validate(ec.ossie_example("flights.ontology"), closed=True).height == 0
