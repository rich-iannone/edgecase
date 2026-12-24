"""Tests for the methods of an ontology's concept graph, as from_ossie() makes one: supertypes(),
subtypes(), concept_hierarchy() and audit_ontology(), on small ontologies made to show one thing
at a time and on the ontologies vendored from Apache Ossie (tests/data/ossie)."""

import edgecase as ec
import polars as pl
import pytest
from edgecase.ossie import _graph_concepts, _verbalization_problems

from tests.test_ossie import ONTOLOGY_FILES

PARTIES = """
version: 0.3.0.dev0
name: shop
concepts:
  - {name: PartyId, type: ValueType, extends: [Integer]}
  - name: Party
    type: EntityType
    identify_by: [id]
    relationships:
      - name: id
        verbalizes: ["{Party} has {PartyId}"]
        roles: [{concept: PartyId}]
  - {name: Person, type: EntityType, extends: [Party]}
  - {name: Company, type: EntityType, extends: [Party]}
  - {name: Customer, type: EntityType, extends: [Person]}
  - {name: Member, type: EntityType, extends: [Person]}
  - {name: VIP, type: EntityType, extends: [Customer, Member]}
"""


def ontology(*concepts: str) -> ec.Graph:
    """The graph of an ontology of the concepts given, each a line of YAML flow mapping."""
    lines = "\n".join(f"  - {c}" for c in concepts)
    return ec.from_ossie(f"version: 0.3.0.dev0\nname: test\nconcepts:\n{lines}\n")


def hand_built(*edges: tuple[str, str]) -> ec.Graph:
    graph = ec.Graph(directed=True).add_nodes(list(dict.fromkeys(n for e in edges for n in e)))
    for source, target in edges:
        graph.add_edge(source, target, rel="EXTENDS")
    return graph


def findings(graph: ec.Graph) -> list[tuple]:
    return graph.audit_ontology().select("kind", "concepts").rows()


@pytest.fixture(scope="module")
def parties():
    return ec.from_ossie(PARTIES)


# --- supertypes() and subtypes() ---------------------------------------------------------


def test_supertypes_nearest_first(parties):
    assert parties.supertypes("VIP") == ["Customer", "Member", "Person", "Party"]
    assert parties.supertypes("VIP", direct=True) == ["Customer", "Member"]
    assert parties.supertypes("Customer") == ["Person", "Party"]
    assert parties.supertypes("Party") == []
    assert parties.supertypes("PartyId") == ["Integer"]


def test_subtypes_nearest_first(parties):
    assert parties.subtypes("Party") == ["Person", "Company", "Customer", "Member", "VIP"]
    assert parties.subtypes("Party", direct=True) == ["Person", "Company"]
    assert parties.subtypes("Member") == ["VIP"]
    assert parties.subtypes("VIP") == []
    assert parties.subtypes("Integer") == ["PartyId"]


def test_lineage_by_node_id(parties):
    vip = parties.get_id_from_label("VIP")
    assert parties.supertypes(vip) == parties.supertypes("VIP")
    assert parties.subtypes(parties.get_id_from_label("Person")) == ["Customer", "Member", "VIP"]


def test_lineage_has_no_implicit_any():
    graph = ontology(
        "{name: Thing, type: EntityType}", "{name: Item, type: EntityType, extends: [Any]}"
    )
    assert graph.supertypes("Thing") == []
    assert graph.supertypes("Item") == ["Any"]
    assert graph.subtypes("Any") == ["Item"]


def test_lineage_follows_only_extends_edges():
    graph = ontology(
        "{name: Shop, type: EntityType}",
        "{name: Order, type: EntityType, relationships: [{name: at, "
        "verbalizes: ['{Order} is at {Shop}'], roles: [{concept: Shop}]}]}",
    )
    assert graph.has_edge("Order", "Shop")
    assert graph.supertypes("Order") == []
    assert graph.subtypes("Shop") == []


def test_lineage_on_a_hand_built_graph_with_a_cycle():
    graph = hand_built(("A", "B"), ("B", "C"), ("C", "A"), ("A", "B"))
    graph.add_node("D").add_edge("A", "D", rel="KNOWS")
    assert graph.supertypes("A") == ["B", "C"]
    assert graph.subtypes("A") == ["C", "B"]
    assert graph.supertypes("D") == []


def test_lineage_errors(parties):
    with pytest.raises(ec.NodeNotFoundError):
        parties.supertypes("Nobody")
    with pytest.raises(ec.NodeNotFoundError):
        parties.subtypes(999)
    undirected = ec.Graph().add_nodes(["A", "B"]).add_edge("A", "B", rel="EXTENDS")
    for method in (undirected.supertypes, undirected.subtypes):
        with pytest.raises(ValueError, match="needs a directed graph"):
            method("A")


# --- concept_hierarchy() -------------------------------------------------------------------


def test_concept_hierarchy(parties):
    table = parties.concept_hierarchy()
    assert table.schema == pl.Schema(
        {
            "concept": pl.String,
            "type": pl.String,
            "depth": pl.Int64,
            "parents": pl.List(pl.String),
            "children": pl.List(pl.String),
        }
    )
    assert table.rows() == [
        ("Party", "EntityType", 0, [], ["Person", "Company"]),
        ("Integer", "ValueType", 0, [], ["PartyId"]),
        ("PartyId", "ValueType", 1, ["Integer"], []),
        ("Person", "EntityType", 1, ["Party"], ["Customer", "Member"]),
        ("Company", "EntityType", 1, ["Party"], []),
        ("Customer", "EntityType", 2, ["Person"], ["VIP"]),
        ("Member", "EntityType", 2, ["Person"], ["VIP"]),
        ("VIP", "EntityType", 3, ["Customer", "Member"], []),
    ]


def test_concept_hierarchy_depth_is_the_longest_path_up():
    graph = ontology(
        "{name: A, type: EntityType}",
        "{name: B, type: EntityType, extends: [A]}",
        "{name: C, type: EntityType, extends: [B]}",
        "{name: D, type: EntityType, extends: [A, C]}",
    )
    depths = dict(graph.concept_hierarchy().select("concept", "depth").rows())
    assert depths == {"A": 0, "B": 1, "C": 2, "D": 3}


def test_concept_hierarchy_leaves_out_relationship_nodes():
    graph = ontology(
        "{name: Product, type: EntityType}",
        "{name: Customer, type: EntityType}",
        "{name: Order, type: EntityType, relationships: [{name: sold, "
        "verbalizes: ['{Order} sold {Product} to {Customer}'], "
        "roles: [{concept: Product}, {concept: Customer}]}]}",
    )
    assert graph.has_node("Order.sold")
    assert graph.concept_hierarchy()["concept"].to_list() == ["Product", "Customer", "Order"]


def test_concept_hierarchy_of_a_hand_built_graph():
    graph = hand_built(("B", "A"), ("C", "B"), ("C", "B"))
    graph.add_node("Z")
    table = graph.concept_hierarchy()
    assert table.rows() == [
        ("A", None, 0, [], ["B"]),
        ("B", None, 1, ["A"], ["C"]),
        ("C", None, 2, ["B"], []),
    ]


def test_concept_hierarchy_errors():
    with pytest.raises(ValueError, match=r"from A back to itself \(A → B → A\)"):
        hand_built(("A", "B"), ("B", "A")).concept_hierarchy()
    with pytest.raises(ValueError, match="needs a directed graph"):
        ec.Graph().add_nodes(["A", "B"]).add_edge("A", "B", rel="EXTENDS").concept_hierarchy()


@pytest.mark.parametrize("path", ONTOLOGY_FILES, ids=lambda p: p.name)
def test_concept_hierarchy_of_the_vendored_ontologies(path):
    graph = ec.from_ossie(path)
    table = graph.concept_hierarchy()
    concepts = graph.match("MATCH (c:Concept) RETURN c.name AS name")["name"].to_list()
    assert sorted(table["concept"].to_list()) == sorted(concepts)
    depth = dict(table.select("concept", "depth").rows())
    for concept, parents in table.select("concept", "parents").rows():
        assert depth[concept] == max((depth[p] + 1 for p in parents), default=0)
        assert set(parents) == set(graph.supertypes(concept, direct=True))


# --- audit_ontology() ----------------------------------------------------------------------


def test_audit_of_a_sound_ontology_is_empty(parties):
    audit = parties.audit_ontology()
    assert audit.height == 0
    assert audit.schema == pl.Schema(
        {
            "kind": pl.String,
            "severity": pl.String,
            "concepts": pl.List(pl.String),
            "relationships": pl.List(pl.String),
            "message": pl.String,
        }
    )


HAZARDS = """
version: 0.3.0.dev0
name: shop
concepts:
  - {name: PartyId, type: ValueType, extends: [Integer]}
  - {name: Email, type: ValueType, extends: [String]}
  - {name: MemberNr, type: ValueType, extends: [Integer]}
  - name: Party
    type: EntityType
    identify_by: [id]
    relationships:
      - {name: id, verbalizes: ["{Party} has {PartyId}"], roles: [{concept: PartyId}]}
      - {name: rated, verbalizes: ["{Party} is rated {Integer}"], roles: [{concept: Integer}]}
  - {name: Person, type: EntityType, extends: [Party]}
  - name: Member
    type: EntityType
    extends: [Person]
    identify_by: [nr]
    relationships:
      - {name: nr, verbalizes: ["{Member} has {MemberNr}"], roles: [{concept: MemberNr}]}
  - name: Customer
    type: EntityType
    extends: [Person, Party]
    relationships:
      - {name: rated, verbalizes: ["{Customer} is rated {String}"], roles: [{concept: String}]}
  - {name: VIP, type: EntityType, extends: [Customer, Member]}
  - {name: Gold, type: EntityType, extends: [VIP]}
  - {name: Product, type: EntityType, extends: [Any]}
  - name: Order
    type: EntityType
    identify_by: [nr]
    relationships:
      - {name: nr, verbalizes: ["{Order} has {Integer}"], roles: [{concept: Integer}]}
      - name: sold
        verbalizes: ["{Order} sold {Product} to {Customer:buyer}"]
        roles: [{concept: Product}, {concept: Customer, name: buyer}]
"""


@pytest.fixture(scope="module")
def hazards():
    return ec.from_ossie(HAZARDS).audit_ontology()


def test_audit_finds_each_hazard_in_order(hazards):
    assert hazards.select("kind", "severity", "concepts", "relationships").rows() == [
        ("no_identifier", "warning", ["Product"], []),
        ("identifier_conflict", "warning", ["VIP", "Party", "Member"], ["Party.id", "Member.nr"]),
        (
            "shadowed_relationship",
            "warning",
            ["Customer", "Party"],
            ["Customer.rated", "Party.rated"],
        ),
        ("redundant_extends", "info", ["Customer", "Party", "Person"], []),
        ("redundant_extends", "info", ["Product", "Any"], []),
        ("unused_value_type", "info", ["Email"], []),
    ]


def test_audit_messages(hazards):
    messages = dict(zip(hazards["kind"], hazards["message"]))
    assert messages["no_identifier"] == (
        "Product declares no identify_by and inherits none, so nothing identifies its objects, "
        "and a mapping can't map it by an expression alone"
    )
    assert messages["identifier_conflict"] == (
        "VIP declares no identify_by and inherits 2 that differ, Party's (id) and Member's (nr), "
        "so which one identifies a VIP depends on the order of extends (Party's comes first)"
    )
    assert messages["shadowed_relationship"] == (
        "Customer declares rated, which it also inherits from Party, so for Customer the name "
        "means Customer.rated, and Party.rated is hidden; the two relate Customer to String and "
        "Party to Integer"
    )
    assert messages["unused_value_type"] == (
        "Email plays no role in a relationship, nor does a value type that extends it"
    )
    redundant = hazards.filter(pl.col("kind") == "redundant_extends")["message"].to_list()
    assert redundant == [
        "Customer extends Party both directly and through Person, which extends Party already",
        "Product extends Any, which every entity type extends without saying so",
    ]


def test_identifier_conflict_needs_identifiers_that_differ():
    # Two paths up to one identifier, a diamond, is no conflict
    graph = ontology(
        "{name: Nr, type: ValueType, extends: [Integer]}",
        "{name: A, type: EntityType, identify_by: [nr], relationships: [{name: nr, "
        "verbalizes: ['{A} has {Nr}'], roles: [{concept: Nr}]}]}",
        "{name: B, type: EntityType, extends: [A]}",
        "{name: C, type: EntityType, extends: [A]}",
        "{name: D, type: EntityType, extends: [B, C]}",
    )
    assert findings(graph) == []


def test_identifier_conflict_is_not_reported_again_below():
    graph = ec.from_ossie(HAZARDS)
    conflicts = graph.audit_ontology().filter(pl.col("kind") == "identifier_conflict")
    assert conflicts["concepts"].to_list() == [["VIP", "Party", "Member"]]
    assert "Gold" in graph.subtypes("VIP")


def test_a_declared_identifier_settles_a_conflict():
    graph = ec.from_ossie(
        HAZARDS.replace(
            "{name: VIP, type: EntityType, extends: [Customer, Member]}",
            "{name: VIP, type: EntityType, extends: [Customer, Member], identify_by: [id]}",
        )
    )
    assert "identifier_conflict" not in graph.audit_ontology()["kind"].to_list()


def test_a_shadowed_relationship_with_the_same_roles():
    graph = ontology(
        "{name: A, type: EntityType, identify_by: [r], relationships: [{name: r, "
        "verbalizes: ['{A} r {Integer}'], roles: [{concept: Integer}]}]}",
        "{name: B, type: EntityType, extends: [A], relationships: [{name: r, "
        "verbalizes: ['{B} r {Integer}'], roles: [{concept: Integer}]}]}",
    )
    (message,) = graph.audit_ontology()["message"].to_list()
    assert message == (
        "B declares r, which it also inherits from A, so for B the name means B.r, and A.r is "
        "hidden"
    )


def test_unused_value_type_counts_a_subtype_that_plays_a_role():
    graph = ontology(
        "{name: Code, type: ValueType, extends: [String]}",
        "{name: ShortCode, type: ValueType, extends: [Code]}",
        "{name: Tag, type: ValueType, extends: [String]}",
        "{name: A, type: EntityType, identify_by: [code], relationships: [{name: code, "
        "verbalizes: ['{A} has {ShortCode}'], roles: [{concept: ShortCode}]}]}",
    )
    assert findings(graph) == [("unused_value_type", ["Tag"])]


def test_islands():
    graph = ontology(
        "{name: Nr, type: ValueType, extends: [Integer]}",
        "{name: Shop, type: EntityType, identify_by: [nr], relationships: [{name: nr, "
        "verbalizes: ['{Shop} has {Nr}'], roles: [{concept: Nr}]}]}",
        "{name: Order, type: EntityType, identify_by: [nr], relationships: [{name: nr, "
        "verbalizes: ['{Order} has {Nr}'], roles: [{concept: Nr}]}, {name: at, "
        "verbalizes: ['{Order} is at {Shop}'], roles: [{concept: Shop}]}]}",
        "{name: Planet, type: EntityType, identify_by: [nr], relationships: [{name: nr, "
        "verbalizes: ['{Planet} has {Nr}'], roles: [{concept: Nr}]}]}",
    )
    audit = graph.audit_ontology()
    assert audit.select("kind", "severity", "concepts", "relationships").rows() == [
        ("island", "info", ["Shop", "Order"], ["Shop.nr", "Order.nr", "Order.at"]),
        ("island", "info", ["Planet"], ["Planet.nr"]),
    ]
    assert audit["message"][1] == (
        "The entity types fall into 2 parts that no relationship or extends joins; this one has "
        "Planet"
    )


def test_islands_are_not_joined_by_any_or_a_value_type():
    graph = ontology(
        "{name: A, type: EntityType, extends: [Any], identify_by: [n], relationships: "
        "[{name: n, verbalizes: ['{A} has {Integer}'], roles: [{concept: Integer}]}]}",
        "{name: B, type: EntityType, extends: [Any], identify_by: [n], relationships: "
        "[{name: n, verbalizes: ['{B} has {Integer}'], roles: [{concept: Integer}]}]}",
    )
    assert [kind for kind, _ in findings(graph)] == [
        "redundant_extends",
        "redundant_extends",
        "island",
        "island",
    ]


def test_verbalization_mismatches():
    graph = ontology(
        "{name: Customer, type: EntityType, identify_by: [n], relationships: [{name: n, "
        "verbalizes: ['{Customer} has {Integer}'], roles: [{concept: Integer}]}]}",
        "{name: Product, type: EntityType, identify_by: [n], relationships: [{name: n, "
        "verbalizes: ['{Product} has {Integer}'], roles: [{concept: Integer}]}]}",
        "{name: Order, type: EntityType, identify_by: [n], relationships: ["
        "{name: n, verbalizes: ['{Order} has {Integer}'], roles: [{concept: Integer}]}, "
        "{name: by, verbalizes: ['{Order} was placed by {Client}', '{Customer} placed'], "
        "roles: [{concept: Customer}]}, "
        "{name: sold, verbalizes: ['{Order} sold {Product} to {Customer}', "
        "'{Order} sold {Product:item} to {Person:buyer}'], "
        "roles: [{concept: Product, name: item}, {concept: Customer, name: buyer}]}]}",
    )
    audit = graph.audit_ontology().filter(pl.col("kind") == "verbalization_mismatch")
    assert audit.select("concepts", "relationships").rows() == [
        (["Order", "Customer"], ["Order.by"]),
        (["Order", "Customer"], ["Order.by"]),
        (["Order", "Product", "Customer"], ["Order.sold"]),
        (["Order", "Product", "Customer"], ["Order.sold"]),
    ]
    assert audit["message"].to_list() == [
        "Order.by verbalizes '{Order} was placed by {Client}': {Client} names no role of the "
        "relationship (its roles go by Order and Customer); it has no {Customer}",
        "Order.by verbalizes '{Customer} placed': it has no {Order}",
        "Order.sold verbalizes '{Order} sold {Product} to {Customer}': {Product} should be "
        "{Product:item}, the role Product plays; {Customer} should be {Customer:buyer}, the "
        "role Customer plays",
        "Order.sold verbalizes '{Order} sold {Product:item} to {Person:buyer}': "
        "{Person:buyer} should be {Customer:buyer}, as Customer plays buyer",
    ]


@pytest.mark.parametrize(
    ("pattern", "roles", "problems"),
    [
        ("{A} r {B}", [("A", "A"), ("B", "B")], []),
        ("{A} r {B:x}", [("A", "A"), ("B", "x")], []),
        ("{B:x} is r by {A}", [("A", "A"), ("B", "x")], []),
        ("{A} r", [("A", "A"), ("B", "B")], ["it has no {B}"]),
        ("r", [("A", "A"), ("B", "x")], ["it has no {A} and {B:x}"]),
        ("{A} r {A:other}", [("A", "A"), ("A", "other")], []),
        ("{A} r {A}", [("A", "A"), ("A", "other")], ["it has no {A:other}"]),
        (
            "{A} r {C}",
            [("A", "A"), ("B", "B")],
            ["{C} names no role of the relationship (its roles go by A and B)", "it has no {B}"],
        ),
        ("{A} r {B:y}", [("A", "A"), ("B", "x")], ["{B:y} should be {B:x}, the role B plays"]),
        ("{A} r {C:x}", [("A", "A"), ("B", "x")], ["{C:x} should be {B:x}, as B plays x"]),
    ],
)
def test_verbalization_problems(pattern, roles, problems):
    assert _verbalization_problems(pattern, roles) == problems


@pytest.mark.parametrize(
    "kinds",
    [
        [],
        ["no_identifier"],
        ["unused_value_type", "redundant_extends"],
        ["island", "shadowed_relationship", "identifier_conflict"],
    ],
)
def test_audit_looks_for_the_kinds_given(hazards, kinds):
    # In the order of the kinds, not of `kinds`
    audit = ec.from_ossie(HAZARDS).audit_ontology(kinds=kinds)
    assert audit.rows() == hazards.filter(pl.col("kind").is_in(kinds)).rows()
    assert audit.schema == hazards.schema


def test_audit_errors():
    with pytest.raises(ValueError, match="has no concepts"):
        ec.Graph(directed=True).add_nodes(["A", "B"]).add_edge("A", "B").audit_ontology()
    with pytest.raises(ValueError, match="needs a directed graph"):
        ec.Graph().add_node("A", type=["Concept", "EntityType"]).audit_ontology()
    graph = ec.from_ossie(PARTIES)
    with pytest.raises(ValueError, match="'islands', which is not a kind of finding; the kinds"):
        graph.audit_ontology(kinds=["island", "islands"])
    with pytest.raises(ValueError, match="'a' and 'b', which are not kinds"):
        graph.audit_ontology(kinds=["a", "b"])
    with pytest.raises(TypeError, match=r"such as \['island'\], not a string"):
        graph.audit_ontology(kinds="island")


@pytest.mark.parametrize("path", ONTOLOGY_FILES, ids=lambda p: p.name)
def test_graph_concepts_read_the_ontology_back(path):
    ontology = ec.read_ossie(path)
    concepts = {c["name"]: c for c in _graph_concepts(ec.from_ossie(path))}
    for concept in ontology["concepts"]:
        got = concepts[concept["name"]]
        assert got["type"] == concept["type"]
        assert got["extends"] == concept.get("extends", [])
        assert got["identify_by"] == concept.get("identify_by", [])
        by_name = sorted(concept.get("relationships", []), key=lambda r: r["name"])
        assert sorted(got["relationships"], key=lambda r: r["name"]) == by_name
        assert not got["built_in"]


VENDORED_FINDINGS = {
    "flights.ontology.yaml": [("unused_value_type", ["AirportId"])],
    "flights.yaml": [("unused_value_type", ["AirportId"])],
    "foaf_owl_import.yaml": [("no_identifier", ["Person"])],
    "people.ontology.yaml": [],
    "sap_business_partner.ontology.yaml": [],
    "sales.ontology.yaml": [("no_identifier", ["Orders"]), ("no_identifier", ["Customers"])],
    "tpcds.ontology.yaml": [],
}


@pytest.mark.parametrize("path", ONTOLOGY_FILES, ids=lambda p: p.name)
def test_audit_of_the_vendored_ontologies(path):
    assert findings(ec.from_ossie(path)) == VENDORED_FINDINGS[path.name]
