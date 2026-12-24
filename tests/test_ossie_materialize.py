"""Tests for materialize(), the instance graph a mapping makes of tables: its nodes, labels,
types and edges, how it merges what it reads, the expressions it reads, and its errors, on small
documents made to show one rule at a time and on the mappings vendored from Apache Ossie
(tests/data/ossie)."""

import datetime as dt
from decimal import Decimal

import edgecase as ec
import polars as pl
import pytest
from edgecase.errors import OssieError
from edgecase.ossie import _normal_name, _references

from tests.test_ossie import EXAMPLES, MAPPING_FILES

HR = """
version: 0.3.0.dev0
name: hr
concepts:
  - {name: EmployeeNr, type: ValueType, extends: [Integer]}
  - name: Department
    type: EntityType
    identify_by: [code]
    relationships:
      - {name: code, roles: [{concept: String}], multiplicity: OneToOne,
         verbalizes: ["{Department} has code {String}"]}
  - name: Employee
    type: EntityType
    identify_by: [nr]
    relationships:
      - {name: nr, roles: [{concept: EmployeeNr}], multiplicity: OneToOne,
         verbalizes: ["{Employee} has {EmployeeNr}"]}
      - {name: works_in, roles: [{concept: Department}], multiplicity: ManyToOne,
         verbalizes: ["{Employee} works in {Department}"]}
      - {name: reports_to, roles: [{concept: Employee, name: manager}], multiplicity: ManyToOne,
         verbalizes: ["{Employee} reports to {Employee:manager}"]}
  - {name: Manager, type: EntityType, extends: [Employee]}
  - {name: Director, type: EntityType, extends: [Manager]}
"""


def mapping(*concept_mappings: str, name: str = "hr_mapping", ref: str = "{name: hr}") -> str:
    """A mapping of the concept mappings given, each a block of YAML at the list's indent."""
    body = "\n".join(concept_mappings)
    return (
        f"version: 0.3.0.dev0\nname: {name}\nontology_ref: {ref}\n"
        f"semantic_model_ref: {{name: hr_tables}}\nconcept_mappings:\n{body}\n"
    )


def objects(concept: str, *expressions: str) -> str:
    lines = "\n".join(f"      - expression: {e}" for e in expressions)
    return f"  - concept: {concept}\n    object_mappings:\n{lines}"


EMPLOYEES = """  - concept: Employee
    link_mappings:
      - object_mapping: {expression: EMPLOYEE.NR}
        children:
          - relationship: works_in
            object_mapping: {expression: EMPLOYEE.DEPT}
          - relationship: reports_to
            object_mapping: {expression: EMPLOYEE.MANAGER}"""

HR_MAPPING = mapping(
    objects("Department", "DEPARTMENT.CODE"),
    EMPLOYEES,
    objects("Manager", "\"EMPLOYEE.NR WHERE ( EMPLOYEE.TITLE = 'Manager' )\""),
)


def hr_tables() -> dict[str, pl.DataFrame]:
    return {
        "DEPARTMENT": pl.DataFrame({"CODE": ["ENG", "OPS", "LAB"]}),
        "EMPLOYEE": pl.DataFrame(
            {
                "NR": [1, 2, 3, 4],
                "TITLE": ["Manager", "Engineer", "Manager", "Clerk"],
                "DEPT": ["ENG", "ENG", "OPS", "OPS"],
                "MANAGER": [None, 1, 1, 3],
            }
        ),
    }


def nodes(graph: ec.Graph, *columns: str) -> dict[str, tuple]:
    df = graph.get_node_df()
    return {row[0]: row[1:] for row in df.select("label", *columns).rows()}


def edges(graph: ec.Graph, *columns: str) -> list[tuple]:
    df = graph.get_edge_df(labels=True)
    return sorted(df.select("source", "target", "rel", *columns).rows())


# =============================================================================
# Nodes, labels and types
# =============================================================================


def test_hr_nodes():
    g = ec.materialize(HR_MAPPING, hr_tables(), ontology=HR)
    assert g.is_directed()
    assert nodes(g, "type", "code", "nr", "sources") == {
        # The departments the employees work in are read from their table too
        "Department:ENG": (["Department"], "ENG", None, ["DEPARTMENT", "EMPLOYEE"]),
        "Department:OPS": (["Department"], "OPS", None, ["DEPARTMENT", "EMPLOYEE"]),
        "Department:LAB": (["Department"], "LAB", None, ["DEPARTMENT"]),
        # Employee 1 and 3 are mapped as managers too, and a Manager is an Employee
        "Employee:1": (["Manager", "Employee"], None, 1, ["EMPLOYEE"]),
        "Employee:2": (["Employee"], None, 2, ["EMPLOYEE"]),
        "Employee:3": (["Manager", "Employee"], None, 3, ["EMPLOYEE"]),
        "Employee:4": (["Employee"], None, 4, ["EMPLOYEE"]),
    }


def test_hr_edges():
    g = ec.materialize(HR_MAPPING, hr_tables(), ontology=HR)
    assert edges(g, "sources") == [
        ("Employee:1", "Department:ENG", "works_in", ["EMPLOYEE"]),
        ("Employee:2", "Department:ENG", "works_in", ["EMPLOYEE"]),
        ("Employee:2", "Employee:1", "reports_to", ["EMPLOYEE"]),
        ("Employee:3", "Department:OPS", "works_in", ["EMPLOYEE"]),
        ("Employee:3", "Employee:1", "reports_to", ["EMPLOYEE"]),
        ("Employee:4", "Department:OPS", "works_in", ["EMPLOYEE"]),
        ("Employee:4", "Employee:3", "reports_to", ["EMPLOYEE"]),
    ]


def test_hr_match():
    g = ec.materialize(HR_MAPPING, hr_tables(), ontology=HR)
    got = g.match(
        "MATCH (e:Employee)-[:reports_to]->(m:Manager) "
        "RETURN m.nr AS manager, count(e) AS reports ORDER BY manager"
    )
    assert got.rows() == [(1, 2), (3, 1)]


def test_types_are_deepest_first():
    # A director is mapped as one, and as an employee; the types hold every supertype once
    g = ec.materialize(
        mapping(objects("Employee", "EMPLOYEE.NR"), objects("Director", "EMPLOYEE.NR")),
        {"EMPLOYEE": pl.DataFrame({"NR": [7]})},
        ontology=HR,
    )
    assert nodes(g, "type") == {"Employee:7": (["Director", "Manager", "Employee"],)}


def test_a_subtype_is_keyed_by_its_supertypes_identifier():
    g = ec.materialize(
        mapping(objects("Director", "EMPLOYEE.NR")),
        {"EMPLOYEE": pl.DataFrame({"NR": [7]})},
        ontology=HR,
    )
    assert list(nodes(g)) == ["Employee:7"]


def test_value_types_make_no_nodes():
    g = ec.materialize(
        mapping(objects("EmployeeNr", "EMPLOYEE.NR"), objects("Employee", "EMPLOYEE.NR")),
        {"EMPLOYEE": pl.DataFrame({"NR": [7]})},
        ontology=HR,
    )
    assert list(nodes(g)) == ["Employee:7"]


def test_nulls_make_no_nodes_or_edges():
    tables = hr_tables()
    tables["EMPLOYEE"] = pl.DataFrame(
        {"NR": [1, None, 3], "DEPT": [None, "ENG", "OPS"], "MANAGER": [None, 1, None]}
    )
    g = ec.materialize(mapping(EMPLOYEES), tables, ontology=HR)
    # Each object is read where it's whole, and each edge where both its ends are
    assert list(nodes(g)) == ["Employee:1", "Employee:3", "Department:ENG", "Department:OPS"]
    assert edges(g) == [("Employee:3", "Department:OPS", "works_in")]


def test_graph_name_and_code():
    g = ec.materialize(HR_MAPPING, hr_tables(), ontology=HR)
    assert g.get_graph_name() == "hr_mapping"
    assert g.steps[-1].code == "materialize(<str>)"
    g = ec.materialize(HR_MAPPING, hr_tables(), ontology=HR, graph_name="staff")
    assert g.get_graph_name() == "staff"


# =============================================================================
# Compound identifiers
# =============================================================================

CAMPUS = """
version: 0.3.0.dev0
name: campus
concepts:
  - name: Building
    type: EntityType
    identify_by: [code]
    relationships:
      - {name: code, roles: [{concept: String}], multiplicity: OneToOne,
         verbalizes: ["{Building} has code {String}"]}
  - name: Room
    type: EntityType
    identify_by: [number, building]
    relationships:
      - {name: number, roles: [{concept: Integer}], multiplicity: ManyToOne,
         verbalizes: ["{Room} has number {Integer}"]}
      - {name: building, roles: [{concept: Building}], multiplicity: ManyToOne,
         verbalizes: ["{Room} is in {Building}"]}
"""

ROOMS = """
version: 0.3.0.dev0
name: rooms
ontology_ref: {name: campus}
semantic_model_ref: {name: facilities}
concept_mappings:
  - concept: Room
    object_mappings:
      - referent_mappings:
          - relationship: building
            referent_mappings:
              - {relationship: code, expression: ROOM.BUILDING}
          - {relationship: Room.number, expression: ROOM.NUMBER}
"""


def test_compound_identifiers():
    room = pl.DataFrame({"NUMBER": [101, 102, 101, 103], "BUILDING": ["A", "A", "B", None]})
    g = ec.materialize(ROOMS, {"ROOM": room}, ontology=CAMPUS)
    # The parts follow identify_by, not the order they're mapped in, and room 103, with no
    # building, isn't identified
    assert nodes(g, "type", "number", "code") == {
        "Room:(101, A)": (["Room"], 101, None),
        "Building:A": (["Building"], None, "A"),
        "Room:(102, A)": (["Room"], 102, None),
        "Room:(101, B)": (["Room"], 101, None),
        "Building:B": (["Building"], None, "B"),
    }
    assert edges(g) == [
        ("Room:(101, A)", "Building:A", "building"),
        ("Room:(101, B)", "Building:B", "building"),
        ("Room:(102, A)", "Building:A", "building"),
    ]


def test_a_referent_mapping_must_follow_identify_by():
    rooms = ROOMS.split("      - referent_mappings:")[0] + (
        "      - referent_mappings:\n          - {relationship: number, expression: ROOM.NUMBER}\n"
    )
    with pytest.raises(OssieError, match="maps Room by number, but Room is identified by"):
        ec.materialize(rooms, {"ROOM": pl.DataFrame({"NUMBER": [1]})}, ontology=CAMPUS)


@pytest.mark.parametrize("name", ["label", "type", "sources"])
def test_reserved_identifiers(name):
    ontology = HR.replace("identify_by: [code]", f"identify_by: [{name}]").replace(
        "{name: code,", f"{{name: {name},"
    )
    with pytest.raises(ValueError, match=f"identifies Department by {name}, which would be"):
        ec.materialize(
            mapping(objects("Department", "DEPARTMENT.CODE")),
            {"DEPARTMENT": pl.DataFrame({"CODE": ["ENG"]})},
            ontology=ontology,
        )


# =============================================================================
# Merging and sources
# =============================================================================


def test_merging_across_tables():
    # Departments are read from their table and from the employees', and the edges twice
    g = ec.materialize(
        mapping(
            objects("Department", "DEPARTMENT.CODE"),
            EMPLOYEES,
            EMPLOYEES.replace("EMPLOYEE.", "CONTRACTOR."),
        ),
        {
            "DEPARTMENT": pl.DataFrame({"CODE": ["ENG"]}),
            "EMPLOYEE": pl.DataFrame({"NR": [1, 2], "DEPT": ["ENG", "OPS"], "MANAGER": [None, 1]}),
            "CONTRACTOR": pl.DataFrame({"NR": [2, 3], "DEPT": ["OPS", "OPS"], "MANAGER": [1, 1]}),
        },
        ontology=HR,
    )
    assert nodes(g, "sources") == {
        "Department:ENG": (["DEPARTMENT", "EMPLOYEE"],),
        "Employee:1": (["EMPLOYEE", "CONTRACTOR"],),
        "Employee:2": (["EMPLOYEE", "CONTRACTOR"],),
        "Department:OPS": (["EMPLOYEE", "CONTRACTOR"],),
        "Employee:3": (["CONTRACTOR"],),
    }
    assert edges(g, "sources") == [
        ("Employee:1", "Department:ENG", "works_in", ["EMPLOYEE"]),
        ("Employee:2", "Department:OPS", "works_in", ["EMPLOYEE", "CONTRACTOR"]),
        ("Employee:2", "Employee:1", "reports_to", ["EMPLOYEE", "CONTRACTOR"]),
        ("Employee:3", "Department:OPS", "works_in", ["CONTRACTOR"]),
        ("Employee:3", "Employee:1", "reports_to", ["CONTRACTOR"]),
    ]


def test_the_first_value_read_is_kept():
    # The identifying value is the label's, so a second read of it only differs in its type
    g = ec.materialize(
        mapping(objects("Employee", "EMPLOYEE.NR", "STAFF.NR")),
        {
            "EMPLOYEE": pl.DataFrame({"NR": [1]}),
            "STAFF": pl.DataFrame({"NR": ["1"]}),
        },
        ontology=HR,
    )
    assert nodes(g, "nr", "sources") == {"Employee:1": (1, ["EMPLOYEE", "STAFF"])}


def test_repeated_rows_are_read_once():
    g = ec.materialize(
        mapping(EMPLOYEES),
        {"EMPLOYEE": pl.DataFrame({"NR": [2, 2], "DEPT": ["ENG", "ENG"], "MANAGER": [1, 1]})},
        ontology=HR,
    )
    assert len(g.get_edge_df()) == 2


# =============================================================================
# Links to values, and n-ary links
# =============================================================================

SHOP = """
version: 0.3.0.dev0
name: shop
concepts:
  - name: Product
    type: EntityType
    identify_by: [sku]
    relationships:
      - {name: sku, roles: [{concept: String}], multiplicity: OneToOne,
         verbalizes: ["{Product} has sku {String}"]}
  - name: Store
    type: EntityType
    identify_by: [code]
    relationships:
      - {name: code, roles: [{concept: String}], multiplicity: OneToOne,
         verbalizes: ["{Store} has code {String}"]}
  - name: Customer
    type: EntityType
    identify_by: [nr]
    relationships:
      - {name: nr, roles: [{concept: Integer}], multiplicity: OneToOne,
         verbalizes: ["{Customer} has number {Integer}"]}
      - {name: email, roles: [{concept: String}], verbalizes: ["{Customer} has email {String}"]}
      - {name: joined, roles: [{concept: Date}], multiplicity: ManyToOne,
         verbalizes: ["{Customer} joined on {Date}"]}
      - {name: credit, roles: [{concept: Decimal}], multiplicity: ManyToOne,
         verbalizes: ["{Customer} has credit {Decimal}"]}
      - {name: vip, verbalizes: ["{Customer} is a VIP"]}
      - name: lives_at
        roles: [{concept: String, name: city}, {concept: String, name: zip}]
        verbalizes: ["{Customer} lives at {String:zip} {String:city}"]
      - name: bought
        roles: [{concept: Product}, {concept: Integer, name: quantity}]
        verbalizes: ["{Customer} bought {Integer:quantity} of {Product}"]
      - name: rated
        roles: [{concept: Product}, {concept: Store}, {concept: Integer, name: stars}]
        verbalizes: ["{Customer} rated {Product} bought at {Store} with {Integer:stars}"]
"""

CUSTOMERS = """  - concept: Customer
    link_mappings:
      - object_mapping: {expression: CUSTOMER.NR}
        children:
          - {relationship: email, object_mapping: {concept: String, expression: CUSTOMER.EMAIL}}
          - {relationship: joined, object_mapping: {concept: Date, expression: CUSTOMER.JOINED}}
          - {relationship: credit, object_mapping: {concept: Decimal, expression: CUSTOMER.CREDIT}}
          - object_mapping: {expression: CUSTOMER.CITY}
            children:
              - {relationship: lives_at, object_mapping: {expression: CUSTOMER.ZIP}}
      - relationship: vip
        object_mapping: {expression: "CUSTOMER.NR WHERE ( CUSTOMER.TIER = 'gold' )"}"""

ORDERS = """  - concept: Customer
    link_mappings:
      - object_mapping: {expression: ORDERS.CUSTOMER}
        children:
          - object_mapping: {expression: ORDERS.SKU}
            children:
              - {relationship: bought, object_mapping: {expression: ORDERS.QTY}}
              - object_mapping: {expression: ORDERS.STORE}
                children:
                  - {relationship: rated, object_mapping: {expression: ORDERS.STARS}}"""


def shop_mapping(*concept_mappings: str) -> str:
    return mapping(*concept_mappings, name="shop_mapping", ref="{name: shop}")


def customers(**columns: list) -> pl.DataFrame:
    table = {
        "NR": [1, 1, 2],
        "EMAIL": ["a@x.org", "b@x.org", "c@x.org"],
        "JOINED": [dt.date(2026, 1, 1), dt.date(2026, 1, 1), None],
        "CREDIT": [Decimal("1.50"), Decimal("1.50"), Decimal("2.25")],
        "CITY": ["Oslo", "Oslo", "Rome"],
        "ZIP": ["0150", "0151", None],
        "TIER": ["gold", "gold", "silver"],
    }
    return pl.DataFrame({**table, **columns})


def orders() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "CUSTOMER": [1, 1, 1, 2],
            "SKU": ["p1", "p1", "p1", "p2"],
            "QTY": [2, 3, 2, 1],
            "STORE": ["s1", "s1", "s1", "s2"],
            "STARS": [5, 4, 5, None],
        }
    )


def test_value_links():
    g = ec.materialize(shop_mapping(CUSTOMERS), {"CUSTOMER": customers()}, ontology=SHOP)
    assert nodes(g, "joined", "credit", "email", "lives_at", "vip") == {
        # A single-valued relationship is a value, another the list of its distinct values, in
        # the order read, a relationship of more than one value role a list of structs, and a
        # unary relationship True where it's linked
        "Customer:1": (
            dt.date(2026, 1, 1),
            Decimal("1.50"),
            ["a@x.org", "b@x.org"],
            [{"city": "Oslo", "zip": "0150"}, {"city": "Oslo", "zip": "0151"}],
            True,
        ),
        # A link is read only where all its objects are
        "Customer:2": (None, Decimal("2.25"), ["c@x.org"], None, None),
    }
    schema = g.get_node_df().schema
    # Polars 1.30 infers no precision for a column of Decimals, and later versions infer 38
    assert schema["joined"] == pl.Date
    assert isinstance(schema["credit"], pl.Decimal) and schema["credit"].scale == 2
    assert edges(g) == []


def test_values_merge_across_tables():
    staff = CUSTOMERS.replace("CUSTOMER.", "STAFF.")
    g = ec.materialize(
        shop_mapping(CUSTOMERS, staff),
        {
            "CUSTOMER": customers(),
            "STAFF": customers(EMAIL=["b@x.org", "d@x.org", "c@x.org"], TIER=["", "", "gold"]),
        },
        ontology=SHOP,
    )
    assert nodes(g, "email", "vip", "sources") == {
        "Customer:1": (["a@x.org", "b@x.org", "d@x.org"], True, ["CUSTOMER", "STAFF"]),
        "Customer:2": (["c@x.org"], True, ["CUSTOMER", "STAFF"]),
    }


def test_a_single_valued_link_keeps_the_first_value():
    table = customers(JOINED=[dt.date(2026, 1, 1), dt.date(2026, 2, 1), dt.date(2026, 3, 1)])
    with pytest.warns(
        UserWarning,
        match=r"^Customer\.joined is ManyToOne, but 1 node was read with more than one value of "
        r"it \(Customer:1\); each keeps the first value read$",
    ):
        g = ec.materialize(shop_mapping(CUSTOMERS), {"CUSTOMER": table}, ontology=SHOP)
    assert nodes(g, "joined")["Customer:1"] == (dt.date(2026, 1, 1),)
    # One warning for each relationship, with the first few nodes
    table = pl.DataFrame({"NR": [1, 2, 3, 4] * 2, "CREDIT": [1.0] * 4 + [2.0] * 4})
    credits = """  - concept: Customer
    link_mappings:
      - object_mapping: {expression: CUSTOMER.NR}
        children:
          - relationship: credit
            object_mapping: {concept: Decimal, expression: CUSTOMER.CREDIT}"""
    with pytest.warns(UserWarning, match=r"4 nodes were .* \(Customer:1, .*, Customer:3, \.\.\.\)"):
        ec.materialize(shop_mapping(credits), {"CUSTOMER": table}, ontology=SHOP)


def test_an_nary_link_of_one_more_entity_is_an_edge():
    g = ec.materialize(shop_mapping(ORDERS), {"ORDERS": orders()}, ontology=SHOP)
    # An edge for each distinct link, with its value roles as attributes, so the two
    # quantities customer 1 bought of p1 are two edges
    bought = [e for e in edges(g, "quantity", "sources") if e[2] == "bought"]
    assert bought == [
        ("Customer:1", "Product:p1", "bought", 2, ["ORDERS"]),
        ("Customer:1", "Product:p1", "bought", 3, ["ORDERS"]),
        ("Customer:2", "Product:p2", "bought", 1, ["ORDERS"]),
    ]


def test_an_nary_link_of_more_entities_is_a_node():
    g = ec.materialize(shop_mapping(ORDERS), {"ORDERS": orders()}, ontology=SHOP)
    # A node for each link, labeled with its objects, holding its value roles, with an edge to
    # each entity named by its role
    got = {k: v for k, v in nodes(g, "type", "stars").items() if k.startswith("Customer.")}
    assert got == {
        "Customer.rated:(1, p1, s1, 5)": (["Customer.rated"], 5),
        "Customer.rated:(1, p1, s1, 4)": (["Customer.rated"], 4),
    }
    assert [e for e in edges(g) if e[0] == "Customer.rated:(1, p1, s1, 5)"] == [
        ("Customer.rated:(1, p1, s1, 5)", "Customer:1", "Customer"),
        ("Customer.rated:(1, p1, s1, 5)", "Product:p1", "Product"),
        ("Customer.rated:(1, p1, s1, 5)", "Store:s1", "Store"),
    ]
    got = g.match(
        "MATCH (c:Customer)<-[:Customer]-(r:`Customer.rated`)-[:Store]->(s:Store) "
        "RETURN c.nr AS customer, s.code AS store, r.stars AS stars ORDER BY stars"
    )
    assert got.rows() == [(1, "s1", 4), (1, "s1", 5)]


def test_computed_expressions():
    computed = CUSTOMERS.replace("CUSTOMER.EMAIL", '"LOWER(CUSTOMER.EMAIL)"').replace(
        "CUSTOMER.NR}", "CUSTOMER.NR * 10}"
    )
    table = customers(EMAIL=["A@X.org", "a@x.org", "C@x.org"])
    g = ec.materialize(shop_mapping(computed), {"CUSTOMER": table}, ontology=SHOP)
    assert nodes(g, "nr", "email") == {
        "Customer:10": (10, ["a@x.org"]),
        "Customer:20": (20, ["c@x.org"]),
        # The unary link's own mapping reads the number as it is
        "Customer:1": (1, None),
    }


@pytest.mark.parametrize(
    "old, new, match",
    [
        ("vip", "label", "maps Customer.label, which would be the node attribute 'label', where"),
        ("email", "type", "maps Customer.type, which would be the node attribute 'type'"),
        ("lives_at", "sources", "maps Customer.sources, which would be the node attribute"),
        ("quantity", "rel", "maps the role rel of Customer.bought, which would be the edge"),
        ("quantity", "target", "maps the role target of Customer.bought, which would be the"),
        ("stars", "label", "maps the role label of Customer.rated, which would be the node"),
    ],
)
def test_reserved_link_names(old, new, match):
    # A relationship or role renamed to an attribute that materialize() sets itself
    ontology = SHOP.replace(f"name: {old}", f"name: {new}").replace(f":{old}}}", f":{new}}}")
    concept_mappings = (CUSTOMERS + "\n" + ORDERS).replace(
        f"relationship: {old}", f"relationship: {new}"
    )
    with pytest.raises(ValueError, match=match):
        ec.materialize(
            shop_mapping(concept_mappings),
            {"CUSTOMER": customers(), "ORDERS": orders()},
            ontology=ontology,
        )


# =============================================================================
# Expressions
# =============================================================================


def test_where_filters():
    managers = objects(
        "Manager", "\"EMPLOYEE.NR WHERE (EMPLOYEE.TITLE = 'Manager' AND EMPLOYEE.NR > 1)\""
    )
    g = ec.materialize(mapping(managers), hr_tables(), ontology=HR)
    assert list(nodes(g)) == ["Employee:3"]
    # The keyword is read in any case
    managers = objects("Manager", "\"EMPLOYEE.NR where EMPLOYEE.TITLE IN ('Clerk')\"")
    g = ec.materialize(mapping(managers), hr_tables(), ontology=HR)
    assert list(nodes(g)) == ["Employee:4"]
    # And ==, which the specification's examples write, is =
    managers = objects("Manager", "\"EMPLOYEE.NR WHERE ( EMPLOYEE.TITLE == 'Engineer' )\"")
    g = ec.materialize(mapping(managers), hr_tables(), ontology=HR)
    assert list(nodes(g)) == ["Employee:2"]


def test_names_are_read_in_any_case():
    g = ec.materialize(
        mapping(objects("Employee", "employee.nr WHERE ( Employee.Title = 'Manager' )")),
        {"Employee": pl.DataFrame({"nr": [1, 2], "title": ["Manager", "Clerk"]})},
        ontology=HR,
    )
    assert nodes(g, "sources") == {"Employee:1": (["Employee"],)}


def test_quoted_identifiers():
    # A quoted identifier is read as it's written, and a regular one in upper case
    g = ec.materialize(
        mapping(objects("Employee", '\'"STAFF LIST"."NR"\'')),
        {"STAFF LIST": pl.DataFrame({"nr": [5]})},
        ontology=HR,
    )
    assert list(nodes(g)) == ["Employee:5"]
    with pytest.raises(ValueError, match='has no column "nr"'):
        ec.materialize(
            mapping(objects("Employee", '\'"STAFF LIST"."nr"\'')),
            {"STAFF LIST": pl.DataFrame({"nr": [5]})},
            ontology=HR,
        )


MODEL = """
version: 0.3.0.dev0
name: hr_tables
datasets:
  - name: EMPLOYEE
    source: db.hr.employee
    fields:
      - {name: NR, expression: {sql: emp_no}}
      - {name: TITLE, expression: {sql: job_title}}
      - {name: DEPT, expression: {sql: "UPPER(dept)"}}
"""


def test_fields_fall_back_to_the_column_their_sql_names(tmp_path):
    managers = objects("Manager", "\"EMPLOYEE.NR WHERE ( EMPLOYEE.TITLE = 'Manager' )\"")
    table = pl.DataFrame({"emp_no": [1, 2], "job_title": ["Manager", "Clerk"]})
    g = ec.materialize(mapping(managers), {"EMPLOYEE": table}, ontology=HR, model=MODEL)
    assert list(nodes(g)) == ["Employee:1"]
    # A model can be followed from the mapping too
    (tmp_path / "hr.yaml").write_text(HR)
    (tmp_path / "model.yaml").write_text(MODEL)
    path = tmp_path / "mapping.yaml"
    path.write_text(
        mapping(managers, ref="{name: hr, iri: ./hr.yaml}").replace(
            "{name: hr_tables}", "{name: hr_tables, iri: ./model.yaml}"
        )
    )
    assert list(nodes(ec.materialize(path, {"EMPLOYEE": table}))) == ["Employee:1"]
    # A column of the field's own name comes first, and an sql that's more than a column is
    # no column at all
    table = pl.DataFrame({"NR": [3], "emp_no": [1]})
    g = ec.materialize(
        mapping(objects("Employee", "EMPLOYEE.NR")), {"EMPLOYEE": table}, ontology=HR, model=MODEL
    )
    assert list(nodes(g)) == ["Employee:3"]
    with pytest.raises(ValueError, match="has no column DEPT$"):
        ec.materialize(
            mapping(objects("Department", "EMPLOYEE.DEPT")),
            {"EMPLOYEE": pl.DataFrame({"department": ["eng"]})},
            ontology=HR,
            model=MODEL,
        )
    with pytest.raises(ValueError, match="has no column NR, nor emp_no, the column its"):
        ec.materialize(
            mapping(objects("Employee", "EMPLOYEE.NR")),
            {"EMPLOYEE": pl.DataFrame({"x": [1]})},
            ontology=HR,
            model=MODEL,
        )


@pytest.mark.parametrize(
    "expression, match",
    [
        ("STAFF.NR", "reads the dataset STAFF, which tables= has no table for \\(it has "),
        ("EMPLOYEE.ID", "the table 'EMPLOYEE' has no column ID"),
        (
            "\"EMPLOYEE.NR WHERE ( DEPARTMENT.CODE = 'ENG' )\"",
            "reads the datasets EMPLOYEE and DEPARTMENT, but an expression reads the fields of one",
        ),
        ('"EMPLOYEE.NR WHERE ( EMPLOYEE.ID = 1 )"', "has no column ID"),
        ('"EMPLOYEE.NR WHERE ( EMPLOYEE.TITLE = = 1 )"', "can't be read: expected a value, but"),
        ("NR", "reads NR, which isn't a field written as DATASET.FIELD"),
        ("DB.EMPLOYEE.NR", "reads DB.EMPLOYEE.NR, which isn't a field"),
        ("SUM(EMPLOYEE.NR)", "SUM\\(\\) is an aggregate function"),
        ("EMPLOYEE.NR +", "can't be read: expected a value, but found the end"),
        ("UPPER(EMPLOYEE.NR)", "can't be read from the table 'EMPLOYEE'"),
        ("\"'E' || '1'\"", "reads no table"),
    ],
)
def test_expressions_it_cant_read(expression, match):
    with pytest.raises(ValueError, match=match):
        ec.materialize(mapping(objects("Employee", expression)), hr_tables(), ontology=HR)


def test_an_ambiguous_column():
    with pytest.raises(ValueError, match="which the table 'EMPLOYEE' has 2 columns for: nr and"):
        ec.materialize(
            mapping(objects("Employee", "EMPLOYEE.NR")),
            {"EMPLOYEE": pl.DataFrame({"nr": [1], "NR": [2]})},
            ontology=HR,
        )


def test_a_unit_reads_one_table():
    employees = EMPLOYEES.replace("{expression: EMPLOYEE.DEPT}", "{expression: DEPARTMENT.CODE}")
    with pytest.raises(ValueError, match="reads the tables 'EMPLOYEE' and 'DEPARTMENT', but"):
        ec.materialize(mapping(employees), hr_tables(), ontology=HR)


def test_a_column_of_the_wrong_type():
    with pytest.raises(ValueError, match="can't be read from the table 'EMPLOYEE'"):
        ec.materialize(
            mapping(objects("Manager", '"EMPLOYEE.NR WHERE ( EMPLOYEE.TITLE > 1 )"')),
            {"EMPLOYEE": pl.DataFrame({"NR": [1], "TITLE": [[1, 2]]})},
            ontology=HR,
        )


# =============================================================================
# The ontology and model it's given
# =============================================================================


def test_each_kind_of_ontology(tmp_path):
    want = nodes(ec.materialize(HR_MAPPING, hr_tables(), ontology=HR), "type")
    path = tmp_path / "hr.yaml"
    path.write_text(HR)
    for ontology in (path, str(path), ec.read_ossie(HR), ec.from_ossie(HR)):
        assert nodes(ec.materialize(HR_MAPPING, hr_tables(), ontology=ontology), "type") == want
    # And followed from the mapping, which can be a path or a dict too
    mapping_path = tmp_path / "mapping.yaml"
    mapping_path.write_text(HR_MAPPING.replace("{name: hr}", "{name: hr, iri: ./hr.yaml}"))
    assert nodes(ec.materialize(mapping_path, hr_tables()), "type") == want
    assert (
        nodes(ec.materialize(ec.read_ossie(mapping_path), hr_tables(), ontology=HR), "type") == want
    )


def test_an_ontology_it_cant_follow():
    with pytest.raises(ValueError, match="pass the ontology as ontology=$"):
        ec.materialize(HR_MAPPING, hr_tables())


def test_documents_that_arent_valid_mappings():
    with pytest.raises(OssieError, match="not a mapping"):
        ec.materialize(HR, hr_tables(), ontology=HR)
    with pytest.raises(OssieError, match="concept_mappings"):
        ec.materialize(
            "version: 0.3.0.dev0\nname: m\nontology_ref: {name: hr}\n"
            "semantic_model_ref: {name: m}\n",
            hr_tables(),
            ontology=HR,
        )
    # A mapping of a concept the ontology doesn't have
    with pytest.raises(OssieError, match="Contractor"):
        ec.materialize(mapping(objects("Contractor", "EMPLOYEE.NR")), hr_tables(), ontology=HR)


def test_argument_errors():
    with pytest.raises(TypeError, match="tables= must be a dict of Polars DataFrames"):
        ec.materialize(HR_MAPPING, [hr_tables()["EMPLOYEE"]], ontology=HR)
    with pytest.raises(TypeError, match="tables= must be keyed by dataset name"):
        ec.materialize(HR_MAPPING, {1: hr_tables()["EMPLOYEE"]}, ontology=HR)
    with pytest.raises(TypeError, match="'EMPLOYEE' is dict"):
        ec.materialize(HR_MAPPING, {"EMPLOYEE": {"NR": [1]}}, ontology=HR)
    with pytest.raises(ValueError, match="'EMPLOYEE' and 'employee', which name the same"):
        tables = {"EMPLOYEE": pl.DataFrame(), "employee": pl.DataFrame()}
        ec.materialize(HR_MAPPING, tables, ontology=HR)
    with pytest.raises(TypeError, match="ontology= must be an ontology"):
        ec.materialize(HR_MAPPING, hr_tables(), ontology=5)
    with pytest.raises(TypeError, match="model= must be a semantic model"):
        ec.materialize(HR_MAPPING, hr_tables(), ontology=HR, model=5)
    with pytest.raises(FileNotFoundError):
        ec.materialize("missing.yaml", hr_tables(), ontology=HR)
    with pytest.raises(FileNotFoundError):
        ec.materialize(HR_MAPPING, hr_tables(), ontology="missing.yaml")


# =============================================================================
# The vendored mappings
# =============================================================================


def test_people():
    tables = {
        "EMPLOYEE": pl.DataFrame(
            {
                "EMPLOYEE_ID": ["e1", "e2", "e3"],
                "STATUS": ["ACTIVE", "ACTIVE", "TERMINATED"],
                "DEPARTMENT_CODE": ["ENG", "ENG", "OPS"],
                "MANAGER_ID": [None, "e1", "e1"],
            }
        ),
        "DEPARTMENT": pl.DataFrame(
            {"DEPARTMENT_CODE": ["ENG", "OPS", "HR"], "DEPARTMENT_NAME": ["Eng", "Ops", "HR"]}
        ),
        "EMPLOYEE_EXIT": pl.DataFrame(
            {"EMPLOYEE_ID": ["e3"], "EXIT_DATE": [dt.date(2026, 3, 1)], "REGRETTABLE": [True]}
        ),
    }
    g = ec.materialize(EXAMPLES / "people.mapping.yaml", tables)
    got = nodes(g, "type", "name", "status")
    assert {label.split(":")[0] for label in got} == {"Department", "Employee", "ExitEvent"}
    assert got["Department:OPS"] == (["Department"], "Ops", None)
    assert got["Employee:e3"] == (["Employee"], None, "TERMINATED")
    assert nodes(g, "exit_date", "regrettable")["ExitEvent:(e3, 2026-03-01)"] == (
        dt.date(2026, 3, 1),
        True,
    )
    assert ("ExitEvent:(e3, 2026-03-01)", "Employee:e3") in [e[:2] for e in edges(g)]


def at(hour: int) -> dt.datetime:
    return dt.datetime(2026, 1, 5, hour)


def test_flights():
    tables = {
        "RUNWAY": pl.DataFrame(
            {
                "designator": ["25L", "07R"],
                "airport_code": ["LAX", "LAX"],
                "length": [3382, 3685],
                "shape": ["LINESTRING(...)", None],
            }
        ),
        "AIRCRAFT": pl.DataFrame(
            {
                "manufacturer": ["Boeing"],
                "model": ["737"],
                "tail_nr": ["N1"],
                "carrier_code": ["AA"],
                "serial_nr": ["S1"],
                "name": ["Spirit"],
                "nr_seats": [160],
                "year": [2015],
                "capacity": [160],
            }
        ),
        "AIRPORT": pl.DataFrame(
            {
                "state_code": ["CA", "NY"],
                "state_nm": ["California", "New York"],
                "city_nm": ["Los Angeles", "New York"],
                "market_nm": ["LA", "NYC"],
                "code": ["LAX", "JFK"],
                "name": ["Los Angeles Intl", "John F Kennedy Intl"],
                "latitude": [33.94, 40.64],
                "longitude": [-118.41, -73.78],
            }
        ),
        "FLIGHT": pl.DataFrame(
            {
                "id": [1, 2],
                "nr": [100, 102],
                "diverted": [False, True],
                "cancelled": [False, False],
                "cancel_code": [None, None],
                "route_id": [10, 10],
                "tail_nr": ["N1", "N1"],
                "carrier_code": ["AA", "AA"],
                "arr_delay": [5, None],
                "dep_delay": [0, 12],
                "distance": [2475, 2475],
                "date": [dt.date(2026, 1, 5)] * 2,
                "scheduled_departure": [at(8), at(14)],
                "scheduled_arrival": [at(16), at(22)],
                "departure": [at(8), at(14)],
                "arrival": [at(16), None],
            }
        ),
        "CARRIER": pl.DataFrame({"code": ["AA"], "name": ["American"]}),
        "ROUTE": pl.DataFrame(
            {
                "id": [10],
                "dest_airport_code": ["JFK"],
                "orig_airport_code": ["LAX"],
                "distance": [2475],
                "dist_grp": [10],
                "name": ["LAX-JFK"],
            }
        ),
    }
    g = ec.materialize(EXAMPLES / "flights.mapping.yaml", tables)
    assert (len(g.get_node_df()), len(g.get_edge_df())) == (17, 19)
    labels = set(nodes(g))
    for source, target, _ in edges(g):
        assert source in labels and target in labels
    # The links to value types are attributes, and a unary link (a flight was diverted) True
    # where the rows link it, and unset elsewhere: no flight was canceled
    assert nodes(g, "length", "geometry")["Runway:(25L, LAX)"] == (3382, "LINESTRING(...)")
    assert nodes(g, "name", "latitude", "longitude")["Airport:JFK"] == (
        "John F Kennedy Intl",
        40.64,
        -73.78,
    )
    assert "canceled" not in g.get_node_df().columns
    got = nodes(g, "diverted", "arrives_at", "departure_delay")
    assert got["Flight:1"] == (None, at(16), 0)
    assert got["Flight:2"] == (True, None, 12)
    got = nodes(g, "serial_number", "name", "number_of_seats", "year_manufactured", "capacity")
    assert got["Aircraft:N1"] == ("S1", "Spirit", 160, 2015, 160)
    assert nodes(g, "distance", "lies_in", "route_name")["Route:10"] == (2475, 10, "LAX-JFK")


VALUES = {
    "Boolean": [True, False, None],
    "Integer": [1, 2, None],
    "Date": [dt.date(2026, 1, 1), dt.date(2026, 1, 2), None],
}


def expressions(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from [value] if key == "expression" else expressions(value)
    elif isinstance(node, list):
        for value in node:
            yield from expressions(value)


@pytest.mark.parametrize("path", MAPPING_FILES, ids=lambda p: p.name)
def test_the_vendored_mappings(path):
    # A table for each dataset the mapping reads, of the columns it reads, with values of the
    # field's datatype
    doc = ec.read_ossie(path)
    iri = doc["semantic_model_ref"].get("iri", "")
    model = ec.read_ossie(path.parent / iri) if iri.startswith(".") else {"datasets": []}
    datatypes = {
        (_normal_name(d["name"]), _normal_name(f["name"])): f.get("datatype")
        for d in model["datasets"]
        for f in d.get("fields", [])
    }
    columns: dict[str, dict[str, list]] = {}
    for expression in expressions(doc["concept_mappings"]):
        for dataset, field in (p for p in _references(expression) if len(p) == 2):
            datatype = datatypes.get((_normal_name(dataset), _normal_name(field)))
            columns.setdefault(dataset, {})[field] = VALUES.get(
                datatype, [f"{field}1", f"{field}2", None]
            )
    g = ec.materialize(path, {d: pl.DataFrame(c) for d, c in columns.items()})
    assert g.get_graph_name() == doc["name"]
    labels = set(nodes(g))
    assert bool(labels) == bool(doc["concept_mappings"])
    if not labels:
        return
    for label, (types, sources) in nodes(g, "type", "sources").items():
        assert label.split(":")[0] in types and set(sources) <= set(columns)
    for source, target, _ in edges(g):
        assert source in labels and target in labels
