"""Tests of `Graph.validate()`, which checks a graph against an Apache Ossie ontology."""

import polars as pl
import pytest

import edgecase as ec
from edgecase.errors import OssieError
from tests.test_ossie_materialize import CUSTOMERS, ORDERS, SHOP, customers, orders, shop_mapping

ONTOLOGY = ec.ossie_example("flights.ontology")

COLUMNS = ["rule", "declared", "constraint", "node", "source", "target", "rel", "message"]


def flights(count: int = 100, tables=None) -> ec.Graph:
    tables = ec.flights_tables(count) if tables is None else tables
    return ec.materialize(ec.ossie_example("flights.mapping"), tables)


def found(graph: ec.Graph, ontology=ONTOLOGY, *columns: str, **kwargs) -> list[tuple]:
    columns = columns or ("rule", "declared", "node", "message")
    return graph.validate(ontology, **kwargs).select(columns).rows()


def labeled(graph: ec.Graph, prefix: str) -> list[str]:
    return [label for label in graph.get_node_df()["label"] if label.startswith(prefix)]


@pytest.fixture(scope="module")
def shop() -> ec.Graph:
    tables = {"CUSTOMER": customers(), "ORDERS": orders()}
    return ec.materialize(shop_mapping(CUSTOMERS, ORDERS), tables, ontology=SHOP)


# =============================================================================
# Conforming graphs
# =============================================================================


@pytest.mark.parametrize("closed", [False, True])
def test_flights_conform(closed):
    result = flights().validate(ONTOLOGY, closed=closed)
    assert result.shape == (0, 8)
    assert result.columns == COLUMNS
    assert set(result.schema.values()) == {pl.String}


def test_shop_conforms(shop):
    # Value links, lists of structs, a unary relationship and the nodes of n-ary links
    assert shop.validate(SHOP, closed=True).height == 0


def test_an_empty_graph():
    # Only the constraints of the ontology as a whole can be broken
    assert ec.Graph(directed=True).validate(SHOP, closed=True).height == 0
    assert found(ec.Graph(directed=True), ONTOLOGY, "rule", "constraint", "message") == [
        ("requires", "COUNT[Airport] > 0", "is false: COUNT[Airport] is 0"),
        ("requires", "COUNT[Carrier] > 0", "is false: COUNT[Carrier] is 0"),
    ]


def test_an_ontology_graph():
    # A graph from_ossie() makes stands for its ontology, without the ontology's own requires
    tables = ec.flights_tables(50)
    tables["ROUTE"] = tables["ROUTE"].with_columns(
        dist_grp=pl.when(pl.int_range(pl.len()) == 1).then(11).otherwise("dist_grp")
    )
    graph = flights(tables=tables)
    assert found(graph, ec.from_ossie(ONTOLOGY), "rule", "declared", "message") == [
        (
            "requires",
            "DistanceGroup",
            "is false for the DistanceGroup of Route.lies_in: DistanceGroup is 11",
        )
    ]
    assert found(ec.Graph(directed=True), ec.from_ossie(ONTOLOGY)) == []


def test_ontology_inputs(tmp_path):
    graph = flights(20)
    text = ONTOLOGY.read_text()
    path = tmp_path / "flights.ontology.yaml"
    path.write_text(text)
    for ontology in (ONTOLOGY, str(path), text, ec.read_ossie(ONTOLOGY)):
        assert graph.validate(ontology).height == 0


# =============================================================================
# The structural rules
# =============================================================================


def test_endpoints():
    graph = flights().add_edge("Flight:0000001", "Airport:ATL", rel="aircraft")
    graph.add_edge("Airport:ATL", "Airport:BOS", rel="aircraft")
    rows = found(graph, ONTOLOGY, "rule", "declared", "source", "target", "rel", "message")
    assert rows[0] == (
        "endpoint",
        "Flight.aircraft",
        "Flight:0000001",
        "Airport:ATL",
        "aircraft",
        "links a Flight to Airport:ATL as its Aircraft, which isn't an Aircraft",
    )
    assert (
        "endpoint",
        "Flight.aircraft",
        "Airport:ATL",
        "Airport:BOS",
        "aircraft",
        "comes from Airport:ATL, but aircraft is a relationship of a Flight",
    ) in rows


def test_many_to_one():
    graph = flights()
    tails = labeled(graph, "Aircraft:")
    first = graph.get_edge_df(labels=True).filter(
        (pl.col("source") == "Flight:0000001") & (pl.col("rel") == "aircraft")
    )["target"][0]
    other = next(tail for tail in tails if tail != first)
    graph.add_edge("Flight:0000001", other, rel="aircraft")
    rows = [row for row in found(graph) if row[0] == "multiplicity"]
    assert rows == [
        (
            "multiplicity",
            "Flight.aircraft",
            "Flight:0000001",
            f"Flight.aircraft is ManyToOne, but this has 2 Aircraft values: {first}, {other}",
        )
    ]


def test_one_to_one_and_identifiers():
    graph = flights().set_node_attrs("code", "AA", nodes=["Carrier:DL"])
    assert found(graph) == [
        (
            "multiplicity",
            "Carrier.code",
            None,
            "Carrier.code is OneToOne, but 'AA' is the CarrierCode of 2 Carrier objects: "
            "Carrier:AA, Carrier:DL",
        ),
        (
            "identifier",
            "Carrier",
            "Carrier:AA",
            "has the same code as 1 other Carrier object, Carrier:DL, but code identifies a "
            "Carrier",
        ),
        (
            "identifier",
            "Carrier",
            "Carrier:DL",
            "has the same code as 1 other Carrier object, Carrier:AA, but code identifies a "
            "Carrier",
        ),
    ]


def test_a_shadowed_attribute():
    # get_node_df() keeps a node's id in its id column, so the attribute id is read apart
    graph = flights()
    graph.set_node_attrs("id", "0000001", nodes=["Flight:0000002"])
    rules = [(rule, node) for rule, _, node, _ in found(graph)]
    assert rules == [
        ("multiplicity", None),
        ("identifier", "Flight:0000001"),
        ("identifier", "Flight:0000002"),
    ]


def test_a_missing_identifier():
    graph = ec.Graph(directed=True).add_node("Airport:X", type="Airport", latitude=1.0)
    graph.set_node_attrs("longitude", 2.0, nodes=["Airport:X"])
    assert found(graph)[0] == (
        "identifier",
        "Airport",
        "Airport:X",
        "has no code, which identifies an Airport",
    )


def test_datatypes():
    graph = flights()
    graph.set_node_attrs("distance", "far", nodes=["Flight:0000003"])
    graph.set_node_attrs("number_of_seats", 180.5, nodes=labeled(graph, "Aircraft:")[:1])
    seats = graph.get_node_df()["number_of_seats"].drop_nulls().len()
    assert found(graph) == [
        (
            "datatype",
            "Aircraft.number_of_seats",
            None,
            "the number_of_seats values of Aircraft.number_of_seats are Float64 "
            f"({seats} of them), but each is to be an Integer",
        ),
        (
            "datatype",
            "Flight.distance",
            "Flight:0000003",
            "has the Distance 'far', which isn't a Distance (which extends Decimal)",
        ),
    ]


def test_numbers_are_lenient():
    # An integer passes for a Decimal, as a Float64 column does
    graph = flights()
    graph.set_node_attrs("distance", 5, nodes=["Flight:0000003"])
    assert found(graph) == []


def test_undeclared():
    graph = (
        flights(20)
        .add_node("stray", type="Gate", gate_nr=4)
        .add_node("untyped")
        .add_edge("untyped", "stray", rel="near", meters=3)
        .add_edge("Flight:0000001", "Airport:ATL", rel="aircraft", note="x")
    )
    graph.set_node_attrs("color", "red", nodes=["Airport:ATL"])
    assert found(graph, ONTOLOGY, "rule", "message", closed=True)[2:] == [
        ("undeclared", "1 node has no type: untyped"),
        ("undeclared", "1 node is of the type Gate, which isn't a concept of the ontology: stray"),
        (
            "undeclared",
            "1 node has the attribute color, which no relationship of its concepts declares: "
            "Airport:ATL",
        ),
        (
            "undeclared",
            "1 node has the attribute gate_nr, which no relationship of its concepts declares: "
            "stray",
        ),
        (
            "undeclared",
            "1 edge has the rel near, which the ontology doesn't declare: untyped -> stray",
        ),
        (
            "undeclared",
            "1 edge has the attribute meters, which is a role of no relationship it is a link "
            "of: untyped -> stray",
        ),
        (
            "undeclared",
            "1 edge has the attribute note, which is a role of no relationship it is a link of: "
            "Flight:0000001 -> Airport:ATL",
        ),
    ]
    # An open check leaves them be
    assert "undeclared" not in [rule for rule, *_ in found(graph)]


def test_a_relationship_node_lacks_a_role():
    # The node of a rated link without its edge to the store
    graph = ec.materialize(
        shop_mapping(CUSTOMERS, ORDERS),
        {"CUSTOMER": customers(), "ORDERS": orders()},
        ontology=SHOP,
    )
    edge = graph.get_edge_df(labels=True).filter(pl.col("rel") == "Store")
    graph.delete_edge(edge["source"][0], edge["target"][0])
    rows = found(graph, SHOP, "rule", "declared", "node", "message")
    assert rows == [
        (
            "endpoint",
            "Customer.rated",
            edge["source"][0],
            "is a link of Customer.rated with no Store edge, to a Store",
        )
    ]


# =============================================================================
# The constraints of requires
# =============================================================================


def broken_flights() -> ec.Graph:
    tables = ec.flights_tables(200)
    tables["ROUTE"] = tables["ROUTE"].with_columns(
        dest_airport_code=pl.when(pl.int_range(pl.len()) == 0)
        .then(pl.col("orig_airport_code"))
        .otherwise("dest_airport_code"),
    )
    tables["AIRPORT"] = tables["AIRPORT"].with_columns(
        latitude=pl.when(pl.col("code") == "ATL").then(95.0).otherwise("latitude"),
        longitude=pl.when(pl.col("code") == "BOS").then(None).otherwise("longitude"),
    )
    flight = tables["FLIGHT"]
    other = tables["AIRCRAFT"].filter(pl.col("carrier_code") != flight["carrier_code"][4])
    tables["FLIGHT"] = flight.with_columns(
        cancel_code=pl.when(pl.int_range(pl.len()) == 2).then(pl.lit("Z")).otherwise("cancel_code"),
        scheduled_arrival=pl.when(pl.int_range(pl.len()) == 3)
        .then(pl.col("scheduled_departure") - pl.duration(minutes=5))
        .otherwise("scheduled_arrival"),
        tail_nr=pl.when(pl.int_range(pl.len()) == 4)
        .then(pl.lit(other["tail_nr"][0]))
        .otherwise("tail_nr"),
    )
    return flights(tables=tables)


def test_flights_constraints():
    rows = broken_flights().validate(ONTOLOGY)
    assert rows["rule"].unique().to_list() == ["requires"]
    by_constraint = {
        constraint: (node or source, message)
        for constraint, node, source, message in rows.select(
            "constraint", "node", "source", "message"
        ).rows()
    }
    assert by_constraint["DegreesLatitude <= 90"] == (
        "Airport:ATL",
        "is false for the DegreesLatitude of Airport.latitude: DegreesLatitude is 95.0",
    )
    assert by_constraint["Airport.longitude"] == (
        "Airport:BOS",
        "is false: Airport.longitude is null",
    )
    assert by_constraint["Flight.scheduled_departure < Flight.scheduled_arrival"][1].startswith(
        "is false: Flight.scheduled_departure is "
    )
    node, message = by_constraint[
        "CancelationCode == 'A' OR CancelationCode == 'B' OR CancelationCode == 'C' OR "
        "CancelationCode == 'D'"
    ]
    assert node == "CancelationReason:Z"
    assert (
        message
        == "is false for the CancelationCode of CancelationReason.code: CancelationCode is 'Z'"
    )
    source, message = by_constraint["Flight.operated_by(Aircraft.carrier)"]
    assert source.startswith("Flight:") and message.startswith("is false: Aircraft.carrier is ")
    # A route from an airport back to it breaks both of the ways it's said
    assert {
        "NOT Route.departure(Airport)",
        "NOT Route.destination(Airport)",
    } <= set(by_constraint)


SHOP_REQUIRES = SHOP.replace(
    "concepts:\n", "requires: ['COUNT[Product] > 3', 'COUNT[Customer] = 2']\nconcepts:\n", 1
).replace(
    "    identify_by: [nr]\n",
    "    identify_by: [nr]\n"
    "    requires: [Customer.vip, Customer.joined > DATE '2025-12-31', Customer.credit < 2]\n",
)


def with_rated(*constraints: str) -> str:
    requires = ", ".join(f'"{c}"' for c in constraints)
    pattern = 'verbalizes: ["{Customer} rated {Product} bought at {Store} with {Integer:stars}"]'
    return SHOP_REQUIRES.replace(pattern, f"{pattern}\n        requires: [{requires}]")


def test_ontology_and_concept_constraints(shop):
    assert found(shop, SHOP_REQUIRES, "constraint", "declared", "node", "message") == [
        ("COUNT[Product] > 3", None, None, "is false: COUNT[Product] is 2"),
        ("Customer.vip", "Customer", "Customer:2", "is false: Customer.vip is null"),
        ("Customer.credit < 2", "Customer", "Customer:2", "is false: Customer.credit is 2.25"),
    ]


def test_relationship_constraints(shop):
    ontology = with_rated(
        "stars < 5", "Customer.bought(Product, 2)", "Store.code = 's1'", "COUNT[Customer] = 2"
    )
    assert found(shop, ontology, "constraint", "declared", "node", "message")[3:] == [
        ("stars < 5", "Customer.rated", "Customer.rated:(1, p1, s1, 5)", "is false: stars is 5")
    ]


def test_unsupported_constraints(shop):
    ontology = with_rated("Customer.email = 'x'", "nope(", "stars + 1", "Customer.lives_at")
    rows = found(shop, ontology, "rule", "constraint", "node", "message")[3:]
    many = "which can link an object to more than one object"
    assert [row[:3] for row in rows] == [
        ("unsupported", "Customer.email = 'x'", None),
        ("unsupported", "nope(", None),
        ("unsupported", "stars + 1", None),
        ("unsupported", "Customer.lives_at", None),
    ]
    assert rows[0][3].startswith(f"follows Customer.email, {many}")
    assert rows[1][3] == "can't be read: expected a value, but found the end"
    assert rows[2][3] == "is Int64, not a condition"
    assert rows[3][3].startswith(f"follows Customer.lives_at, {many}")


def test_a_null_constraint_holds():
    ontology = """
version: 0.3.0.dev0
name: pets
concepts:
  - name: Person
    type: EntityType
    relationships:
      - {name: age, roles: [{concept: Integer}], multiplicity: ManyToOne,
         verbalizes: ["{Person} is {Integer} years old"]}
  - name: Pet
    type: EntityType
    requires: [Pet.age <= Pet.owner.age]
    relationships:
      - {name: age, roles: [{concept: Integer}], multiplicity: ManyToOne,
         verbalizes: ["{Pet} is {Integer} years old"]}
      - {name: owner, roles: [{concept: Person}], multiplicity: ManyToOne,
         verbalizes: ["{Pet} is owned by {Person}"]}
"""
    graph = (
        ec.Graph(directed=True)
        .add_node("Ann", type="Person", age=34)
        .add_node("Rex", type="Pet", age=40)
        .add_node("Tom", type="Pet", age=3)
        .add_node("Kit", type="Pet", age=2)
        .add_edge("Rex", "Ann", rel="owner")
        .add_edge("Kit", "Ann", rel="owner")
    )
    # Tom has no owner, so the constraint is null for him, not false
    assert found(graph, ontology, "node", "message") == [
        ("Rex", "is false: Pet.age is 40, Pet.owner.age is 34")
    ]


@pytest.mark.parametrize("ages", [False, True])
def test_a_value_type_with_no_values(ages):
    # A function of strings holds of a value type no node has a value of, linked or not
    ontology = """
version: 0.3.0.dev0
name: pets
concepts:
  - {name: Name, type: ValueType, extends: [String], requires: [LENGTH(Name) <= 4]}
  - name: Pet
    type: EntityType
    relationships:
      - {name: age, roles: [{concept: Integer}], multiplicity: ManyToOne,
         verbalizes: ["{Pet} is {Integer} years old"]}
"""
    if ages:
        ontology += """      - {name: name, roles: [{concept: Name}], multiplicity: ManyToOne,
         verbalizes: ["{Pet} is named {Name}"]}
"""
    graph = ec.Graph(directed=True).add_node("Rex", type="Pet", age=4)
    assert graph.validate(ontology, closed=True).height == 0


# =============================================================================
# Errors
# =============================================================================


def test_errors(tmp_path):
    graph = flights(20)
    with pytest.raises(ValueError, match="must be directed"):
        ec.Graph(directed=False).validate(ONTOLOGY)
    with pytest.raises(TypeError, match="closed= must be True or False; got str"):
        graph.validate(ONTOLOGY, closed="yes")
    with pytest.raises(TypeError, match="got int"):
        graph.validate(3)
    with pytest.raises(OssieError, match="needs verbalizes"):
        graph.validate(
            "version: 0.3.0.dev0\nname: x\nconcepts:\n"
            "  - {name: A, type: EntityType, relationships: [{name: r}]}\n"
        )
    with pytest.raises(FileNotFoundError):
        graph.validate(tmp_path / "missing.yaml")
