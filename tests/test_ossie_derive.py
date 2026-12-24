"""Tests of `Graph.derive()`, which adds what an Apache Ossie ontology's rules derive."""

import warnings
from pathlib import Path

import polars as pl
import pytest

import edgecase as ec
from edgecase import ossie_derive
from edgecase.errors import OssieError

EXAMPLES = Path(__file__).parent / "data" / "ossie" / "examples"

FAMILY = """
version: 0.3.0.dev0
name: family
concepts:
  - {name: Name, type: ValueType, extends: [String]}
  - {name: Salary, type: ValueType, extends: [Decimal]}
  - {name: TaxRate, type: ValueType, extends: [Decimal]}
  - name: Person
    type: EntityType
    identify_by: [name]
    relationships:
      - {name: name, roles: [{concept: Name}], multiplicity: OneToOne,
         verbalizes: ["{Person} is named {Name}"]}
      - {name: earns, roles: [{concept: Salary}], multiplicity: ManyToOne,
         verbalizes: ["{Person} earns {Salary}"]}
      - {name: files_single, verbalizes: ["{Person} files single"]}
      - {name: files_married_joint, verbalizes: ["{Person} files married joint"]}
      - name: parent_of
        roles: [{concept: Person, name: child}]
        verbalizes: ["{Person} is a parent of {Person:child}"]
      - name: ancestor_of
        roles: [{concept: Person, name: descendant}]
        verbalizes: ["{Person} is an ancestor of {Person:descendant}"]
        derived_by:
          - "Person.parent_of(descendant)"
          - "Person.ancestor_of.parent_of(descendant)"
      - name: taxed_at
        roles: [{concept: TaxRate}]
        multiplicity: ManyToOne
        verbalizes: ["{Person} is taxed at {TaxRate}"]
        derived_by:
          - "Person.files_single AND Person.earns <= 11925 AND TaxRate == 10.0"
          - "Person.files_married_joint AND Person.earns <= 23850 AND TaxRate == 10.0"
          - "Person.files_single AND Person.earns > 11925 AND TaxRate == 12.0"
  - name: Employee
    type: EntityType
    extends: [Person]
    derived_by: ["EXISTS ( Person.earns )"]
"""


def family() -> ec.Graph:
    return (
        ec.Graph(directed=True)
        .add_node("Person:Ann", type="Person", name="Ann", earns=9000.0, files_single=True)
        .add_node("Person:Bo", type="Person", name="Bo", earns=20000.0, files_married_joint=True)
        .add_node("Person:Cy", type="Person", name="Cy", earns=50000.0, files_single=True)
        .add_node("Person:Di", type="Person", name="Di")
        .add_edges(
            [("Person:Ann", "Person:Bo"), ("Person:Bo", "Person:Cy"), ("Person:Cy", "Person:Di")],
            rel="parent_of",
        )
    )


def derived(graph: ec.Graph, ontology) -> tuple[ec.Graph, list[str]]:
    """The derived graph and the messages of the warnings derive() gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = graph.derive(ontology)
    return result, [str(w.message) for w in caught]


def links(graph: ec.Graph, rel: str) -> list[tuple[str, str]]:
    edges = graph.get_edge_df(labels=True).filter(pl.col("rel") == rel)
    return edges.select("source", "target").rows()


def ancestors() -> list[tuple[str, str]]:
    names = ["Ann", "Bo", "Cy", "Di"]
    return sorted(
        (f"Person:{a}", f"Person:{b}") for i, a in enumerate(names) for b in names[i + 1 :]
    )


@pytest.fixture
def generic(monkeypatch):
    """derive() without the closure's single step, evaluating its rules round by round."""
    monkeypatch.setattr(ossie_derive._Deriver, "closed_over", lambda *args: None)


# =============================================================================
# The rules of the specification
# =============================================================================


def test_family():
    graph = family()
    result, messages = derived(graph, FAMILY)
    assert messages == []
    assert sorted(links(result, "ancestor_of")) == ancestors()
    nodes = result.get_node_df().select("label", "type", "taxed_at", "derived").rows()
    assert nodes == [
        ("Person:Ann", ["Employee", "Person"], 10.0, ["Employee", "taxed_at"]),
        ("Person:Bo", ["Employee", "Person"], 10.0, ["Employee", "taxed_at"]),
        ("Person:Cy", ["Employee", "Person"], 12.0, ["Employee", "taxed_at"]),
        ("Person:Di", ["Person"], None, None),
    ]
    edges = result.get_edge_df()
    assert edges.filter(pl.col("rel") == "ancestor_of")["derived"].to_list() == [True] * 6
    assert edges.filter(pl.col("rel") == "parent_of")["derived"].to_list() == [None] * 3
    assert result.validate(FAMILY, closed=True).height == 0


def test_the_graph_is_unchanged():
    graph = family()
    before = graph.get_node_df(), graph.get_edge_df()
    graph.derive(FAMILY)
    assert graph.get_node_df().equals(before[0]) and graph.get_edge_df().equals(before[1])
    assert graph.steps[-1].code == "G.derive(ontology)"


@pytest.mark.usefixtures("generic")
def test_family_round_by_round():
    result, messages = derived(family(), FAMILY)
    assert messages == []
    assert sorted(links(result, "ancestor_of")) == ancestors()


@pytest.mark.parametrize("fast", [True, False])
def test_a_closure_recursive_on_its_right(monkeypatch, fast):
    if not fast:
        monkeypatch.setattr(ossie_derive._Deriver, "closed_over", lambda *args: None)
    ontology = FAMILY.replace(
        "Person.ancestor_of.parent_of(descendant)", "Person.parent_of.ancestor_of(descendant)"
    )
    result, _ = derived(family(), ontology)
    assert sorted(links(result, "ancestor_of")) == ancestors()


def test_a_closure_over_links_already_there():
    # An ancestor_of link in the graph is a step of the recursive rule too
    graph = family().add_node("Person:Ed", type="Person", name="Ed")
    graph.add_edge("Person:Ed", "Person:Ann", rel="ancestor_of")
    result, _ = derived(graph, FAMILY)
    found = links(result, "ancestor_of")
    assert sorted(found) == sorted(
        [
            ("Person:Ed", "Person:Ann"),
            *ancestors(),
            *[("Person:Ed", f"Person:{n}") for n in "Bo Cy Di".split()],
        ]
    )
    assert len(found) == len(set(found))


def test_derive_is_idempotent():
    once = family().derive(FAMILY)
    twice, messages = derived(once, FAMILY)
    assert messages == []
    assert twice.get_edge_df().equals(once.get_edge_df())
    assert twice.get_node_df().equals(once.get_node_df())


def test_ontology_inputs(tmp_path):
    path = tmp_path / "family.ontology.yaml"
    path.write_text(FAMILY)
    expected = family().derive(FAMILY).get_edge_df()
    for ontology in (path, str(path), ec.read_ossie(path), ec.from_ossie(path)):
        assert family().derive(ontology).get_edge_df().equals(expected)


# =============================================================================
# The examples of Apache Ossie
# =============================================================================


def people_tables() -> dict[str, pl.DataFrame]:
    return {
        "EMPLOYEE": pl.DataFrame(
            {
                "EMPLOYEE_ID": ["e1", "e2", "e3", "e4"],
                "STATUS": ["ACTIVE", "ACTIVE", "ACTIVE", "TERMINATED"],
                "DEPARTMENT_CODE": ["ENG", "ENG", "OPS", "OPS"],
                "MANAGER_ID": [None, "e1", "e1", "e2"],
            }
        ),
        "DEPARTMENT": pl.DataFrame(
            {"DEPARTMENT_CODE": ["ENG", "OPS"], "DEPARTMENT_NAME": ["Eng", "Ops"]}
        ),
        "EMPLOYEE_EXIT": pl.DataFrame(
            schema={"EMPLOYEE_ID": pl.String, "EXIT_DATE": pl.Date, "REGRETTABLE": pl.Boolean}
        ),
    }


@pytest.mark.parametrize("fast", [True, False])
def test_people(monkeypatch, fast):
    if not fast:
        monkeypatch.setattr(ossie_derive._Deriver, "closed_over", lambda *args: None)
    ontology = EXAMPLES / "people.ontology.yaml"
    graph = ec.materialize(EXAMPLES / "people.mapping.yaml", people_tables())
    result, messages = derived(graph, ontology)
    assert messages == []
    assert sorted(links(result, "reports_up_to")) == [
        ("Employee:e2", "Employee:e1"),
        ("Employee:e3", "Employee:e1"),
        ("Employee:e4", "Employee:e1"),
        ("Employee:e4", "Employee:e2"),
    ]
    assert result.validate(ontology, closed=True).height == 0


def test_sap_customers():
    # Customer is derived, as the business partners with a customer number
    ontology = EXAMPLES / "sap_business_partner.ontology.yaml"
    tables = {
        "BUSINESS_PARTNER": pl.DataFrame(
            {
                "BP_NUMBER": ["1000", "1001", "1002"],
                "BP_CATEGORY": ["1", "2", "2"],
                "BP_FULL_NAME": ["Ann Lee", "Acme", "Globex"],
                "COUNTRY": ["DE", "US", "FR"],
            }
        ),
        "CUSTOMER": pl.DataFrame({"BUSINESS_PARTNER": ["1001", "1002"], "CUSTOMER": ["C1", "C2"]}),
        "CUSTOMER_SALES_AREA": pl.DataFrame(
            schema=dict.fromkeys(
                ["BUSINESS_PARTNER", "SALES_ORG", "DISTR_CHANNEL", "DIVISION", "DELIVERY_BLOCK"],
                pl.String,
            )
        ),
    }
    graph = ec.materialize(EXAMPLES / "sap_business_partner.mapping.yaml", tables)
    result, messages = derived(graph, ontology)
    assert messages == []
    assert result.get_node_df().select("label", "type", "derived").rows() == [
        ("BusinessPartner:1000", ["BusinessPartner"], None),
        ("BusinessPartner:1001", ["Customer", "BusinessPartner"], ["Customer"]),
        ("BusinessPartner:1002", ["Customer", "BusinessPartner"], ["Customer"]),
    ]
    assert result.match("MATCH (c:Customer) RETURN c.nr AS nr")["nr"].to_list() == [
        "1001",
        "1002",
    ]
    assert result.validate(ontology, closed=True).height == 0


def test_flights_aggregates():
    graph = ec.materialize(ec.ossie_example("flights.mapping"), ec.flights_tables(50))
    result, messages = derived(graph, ec.ossie_example("flights.ontology"))
    assert len(messages) == 1
    lines = messages[0].splitlines()
    assert lines[0] == "derive() can't evaluate these rules of derived_by, which derive nothing:"
    assert [line.split(":")[0] for line in lines[1:]] == [
        "- Airport.average_departure_delay",
        "- Airport.average_arrival_delay",
        "- Route.average_departure_delay",
        "- Route.average_arrival_delay",
    ]
    assert all(
        line.endswith("aggregates with AVG[...], which derive() doesn't evaluate")
        for line in lines[1:]
    )
    assert result.get_node_df().equals(graph.get_node_df())
    assert result.get_edge_df().equals(graph.get_edge_df())


# =============================================================================
# The forms of links
# =============================================================================

TEAMS = """
version: 0.3.0.dev0
name: teams
concepts:
  - {name: Code, type: ValueType, extends: [String]}
  - {name: Tag, type: ValueType, extends: [String]}
  - {name: Grade, type: ValueType, extends: [Integer]}
  - name: Team
    type: EntityType
    identify_by: [code]
    relationships:
      - {name: code, roles: [{concept: Code}], multiplicity: OneToOne,
         verbalizes: ["{Team} has {Code}"]}
  - name: Person
    type: EntityType
    identify_by: [code]
    relationships:
      - {name: code, roles: [{concept: Code}], multiplicity: OneToOne,
         verbalizes: ["{Person} has {Code}"]}
      - {name: grade, roles: [{concept: Grade}], multiplicity: ManyToOne,
         verbalizes: ["{Person} has {Grade}"]}
      - {name: team_code, roles: [{concept: Code}], multiplicity: ManyToOne,
         verbalizes: ["{Person} is in {Code}"]}
      - {name: tags, roles: [{concept: Tag}], verbalizes: ["{Person} is tagged {Tag}"]}
      - name: member_of
        roles: [{concept: Team}]
        multiplicity: ManyToOne
        verbalizes: ["{Person} is a member of {Team}"]
        derived_by: [RULE]
      - name: senior
        verbalizes: ["{Person} is senior"]
        derived_by: ["Person.grade >= 5"]
      - name: labels
        roles: [{concept: Tag}]
        verbalizes: ["{Person} is labeled {Tag}"]
        derived_by: ["Person.tags(Tag)", "Person.senior AND Tag == 'lead'"]
      - name: rated
        roles: [{concept: Team}, {concept: Grade}]
        verbalizes: ["{Person} rates {Team} at {Grade}"]
        derived_by: ["Person.member_of(Team) AND Grade == Person.grade"]
      - name: graded
        roles: [{concept: Grade}, {concept: Tag}]
        verbalizes: ["{Person} has {Grade} and {Tag}"]
        derived_by: ["Grade == Person.grade AND Tag == 'g'"]
      - name: pair
        roles: [{concept: Team}, {concept: Team, name: other}]
        verbalizes: ["{Person} pairs {Team} with {Team:other}"]
        derived_by: ["Person.member_of(Team) AND Person.member_of(other)"]
"""


def teams() -> ec.Graph:
    return (
        ec.Graph(directed=True)
        .add_node("Team:A", type="Team", code="A")
        .add_node("Person:p1", type="Person", code="p1", grade=7, team_code="A", tags=["x", "y"])
        .add_node("Person:p2", type="Person", code="p2", grade=2, team_code="B")
    )


@pytest.mark.parametrize("rule", ["Person.team_code", "Team == Person.team_code"])
def test_links_of_each_form(rule):
    # The team a value identifies, by the value of a rule or by Role == value
    ontology = TEAMS.replace("RULE", repr(rule))
    result, messages = derived(teams(), ontology)
    assert messages == []
    edges = result.get_edge_df(labels=True)
    assert edges.select("source", "target", "rel", "Grade", "derived").rows() == [
        ("Person:p1", "Team:A", "member_of", None, True),
        ("Person:p1", "Team:A", "rated", 7, True),
        ("Person.pair:(p1, A, A)", "Person:p1", "Person", None, True),
        ("Person.pair:(p1, A, A)", "Team:A", "Team", None, True),
        ("Person.pair:(p1, A, A)", "Team:A", "other", None, True),
    ]
    nodes = result.get_node_df().select("label", "type", "senior", "labels", "graded", "derived")
    assert nodes.rows() == [
        ("Team:A", ["Team"], None, None, None, None),
        (
            "Person:p1",
            ["Person"],
            True,
            ["x", "y", "lead"],
            [{"Grade": 7, "Tag": "g"}],
            ["senior", "labels", "graded"],
        ),
        ("Person:p2", ["Person"], None, None, [{"Grade": 2, "Tag": "g"}], ["graded"]),
        ("Person.pair:(p1, A, A)", ["Person.pair"], None, None, None, ["Person.pair"]),
    ]
    assert result.validate(ontology, closed=True).height == 0


def test_a_value_kept_and_a_conflict():
    ontology = (
        TEAMS.replace("RULE", "Person.team_code")
        + """
      - {name: level, roles: [{concept: Grade}], multiplicity: ManyToOne,
         verbalizes: ["{Person} is at {Grade}"], derived_by: [Person.grade, Person.grade + 1]}
"""
    )
    graph = teams().set_node_attrs("level", 1, nodes=["Person:p2"])
    result, messages = derived(graph, ontology)
    # A node's own value is kept, and a node given two keeps the first
    assert result.get_node_attrs("level") == {
        result.get_id_from_label("Person:p1"): 7,
        result.get_id_from_label("Person:p2"): 1,
    }
    assert messages == [
        "Person.level is ManyToOne, but its rules derive more than one value of it for 1 node "
        "(Person:p1); each keeps the first derived"
    ]


def test_a_derived_list_is_extended():
    graph = family().set_node_attrs("derived", [["earns"]], nodes=["Person:Ann"])
    result = graph.derive(FAMILY)
    assert result.get_node_attrs("derived", nodes=["Person:Ann"]) == {
        result.get_id_from_label("Person:Ann"): ["earns", "Employee", "taxed_at"]
    }


def test_an_empty_graph():
    result, messages = derived(ec.Graph(directed=True), FAMILY)
    assert messages == [] and result.count_nodes() == 0


# =============================================================================
# Rules it can't evaluate
# =============================================================================

UNSUPPORTED = (
    TEAMS.replace("RULE", "Person.team_code")
    + """
      - name: odd
        roles: [{concept: Tag}]
        verbalizes: ["{Person} is odd at {Tag}"]
        derived_by:
          - "Person.senior OR Tag == 'x'"
          - "NOT Person.tags(Tag)"
          - "Person.grade > 1"
          - "Person.nope(Tag)"
          - "Tag || 'x' == 'y'"
          - "Tag == SUM[Person.grade]"
          - "Tag == ("
          - "Person.grade"
          - "Tag == 'x'"
  - {name: Big, type: EntityType, derived_by: ["COUNT[Person] > 1"]}
  - {name: Low, type: ValueType, extends: [Grade], derived_by: ["Grade < 3"]}
  - name: Lead
    type: EntityType
    extends: [Person]
    derived_by: ["Lead.grade > 5", "EXISTS ( Person.nope )"]
"""
)


def test_unsupported_rules():
    result, messages = derived(teams(), UNSUPPORTED)
    assert len(messages) == 1
    odd = "- Person.odd: "
    assert messages[0].splitlines() == [
        "derive() can't evaluate these rules of derived_by, which derive nothing:",
        "- Big: extends no concept, whose objects its rules would classify",
        "- Low: derives the values of a value type, which derive() doesn't",
        "- Lead: 'EXISTS ( Person.nope )' names Person.nope, which isn't a relationship of Person",
        odd + "\"Person.senior OR Tag == 'x'\" binds a role inside OR, where derive() binds none",
        odd + "'NOT Person.tags(Tag)' binds a role, or follows a relationship of many values, "
        "inside NOT, where derive() does neither",
        odd + "'Person.grade > 1' doesn't bind the role Tag: a rule binds each role but the last "
        "by name, and the last by name or by being a value",
        odd + "'Person.nope(Tag)' names Person.nope, which isn't a relationship of Person",
        odd + "\"Tag || 'x' == 'y'\" reads Tag before binding it (a role is bound by the "
        "membership that names it, Concept.relationship(Tag), or by Tag == value)",
        odd + "'Tag == SUM[Person.grade]' aggregates with SUM[...], which derive() doesn't "
        "evaluate",
        odd + "'Tag == (' can't be read: expected a value, but found the end",
        odd + "'Person.grade' gives Tag a value of Int64, which isn't a String",
    ]
    # The rules it can evaluate derive what they would without the others
    nodes = result.get_node_df().filter(pl.col("type").list.contains("Person"))
    assert nodes.select("label", "type", "odd").rows() == [
        ("Person:p1", ["Lead", "Person"], ["x"]),
        ("Person:p2", ["Person"], ["x"]),
    ]


def test_rules_that_dont_end(monkeypatch):
    monkeypatch.setattr(ossie_derive, "_ROUNDS", 5)
    ontology = """
version: 0.3.0.dev0
name: counter
concepts:
  - {name: N, type: ValueType, extends: [Integer]}
  - name: C
    type: EntityType
    relationships:
      - {name: n, roles: [{concept: N}], verbalizes: ["{C} has {N}"],
         derived_by: ["N == 1", "C.n + 1"]}
"""
    result, messages = derived(ec.Graph(directed=True).add_node("c", type="C"), ontology)
    assert result.get_node_attrs("n") == {1: [1, 2, 3, 4, 5]}
    assert messages == [
        "the rules of C.n still derive more after 5 rounds of evaluation, so derive() stops "
        "there, with what they've derived so far"
    ]


# =============================================================================
# Errors
# =============================================================================


def test_errors(tmp_path):
    with pytest.raises(ValueError, match="must be directed"):
        ec.Graph(directed=False).derive(FAMILY)
    with pytest.raises(TypeError, match="got int"):
        family().derive(3)
    with pytest.raises(OssieError, match="needs verbalizes"):
        family().derive(
            "version: 0.3.0.dev0\nname: x\nconcepts:\n"
            "  - {name: A, type: EntityType, relationships: [{name: r}]}\n"
        )
    with pytest.raises(FileNotFoundError):
        family().derive(tmp_path / "missing.yaml")
