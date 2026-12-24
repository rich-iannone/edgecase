"""Tests for the text an ontology's concept graph gives: verbalize(), its sentences, and
schema_text(ontology=), the schema the ontology declares, on small ontologies made to show one
rule at a time and on the ontologies vendored from Apache Ossie (tests/data/ossie)."""

import re

import edgecase as ec
import pytest
from edgecase.errors import OssieError

from tests.test_ossie import ONTOLOGY_FILES

PETS = """
version: 0.3.0.dev0
name: pets
concepts:
  - name: Pet
    type: EntityType
    identify_by: [name]
    relationships:
      - {name: name, roles: [{concept: String}], multiplicity: ManyToOne,
         verbalizes: ["{Pet} has name- {String}"]}
      - {name: owner, roles: [{concept: Person}], multiplicity: ManyToOne,
         verbalizes: ["{Pet} has owner- {Person}", "{Person} owns {Pet}"]}
  - {name: Cat, type: EntityType, extends: [Pet]}
  - {name: Dog, type: EntityType, extends: [Pet]}
  - {name: Person, type: EntityType}
"""


def document(*concepts: str) -> str:
    """An ontology of the concepts given, each a line of YAML flow mapping."""
    lines = "\n".join(f"  - {c}" for c in concepts)
    return f"version: 0.3.0.dev0\nname: test\nconcepts:\n{lines}\n"


def ontology(*concepts: str) -> ec.Graph:
    return ec.from_ossie(document(*concepts))


def sentences(graph: ec.Graph, kind: str = None) -> list[str]:
    table = graph.verbalize()
    return [s for k, s in table.select("kind", "sentence").rows() if kind in (None, k)]


def relationship(name: str, roles: str = "", multiplicity: str = "", *patterns: str) -> str:
    """A relationship as YAML flow mapping, its roles and multiplicity left out if empty."""
    parts = [f"name: {name}"]
    if roles:
        parts.append(f"roles: [{roles}]")
    if multiplicity:
        parts.append(f"multiplicity: {multiplicity}")
    parts.append("verbalizes: [" + ", ".join(f"'{p}'" for p in patterns) + "]")
    return "{" + ", ".join(parts) + "}"


def entity(name: str, *relationships: str, extra: str = "") -> str:
    rels = f", relationships: [{', '.join(relationships)}]" if relationships else ""
    return f"{{name: {name}, type: EntityType{extra}{rels}}}"


# =============================================================================
# verbalize()
# =============================================================================


def test_verbalize_pets():
    table = ec.from_ossie(PETS).verbalize()
    assert table.columns == ["concept", "relationship", "kind", "sentence"]
    assert table.rows() == [
        ("Pet", None, "identifier", "Each Pet is identified by its name."),
        ("Pet", "Pet.name", "reading", "Pet has name String."),
        ("Pet", "Pet.name", "multiplicity", "Each Pet has at most one name String."),
        ("Pet", "Pet.owner", "reading", "Pet has owner Person."),
        ("Pet", "Pet.owner", "reading", "Person owns Pet."),
        ("Pet", "Pet.owner", "multiplicity", "Each Pet has at most one owner Person."),
        ("Cat", None, "extends", "Each Cat is a Pet."),
        ("Dog", None, "extends", "Each Dog is a Pet."),
    ]


def test_verbalize_extends():
    g = ontology(
        "{name: Quantity, type: ValueType, extends: [Integer]}",
        "{name: Code, type: ValueType, extends: [String]}",
        entity("Party", extra=", extends: [Any]"),
        entity("Agent", extra=", extends: [Party]"),
        entity("Owner", extra=", extends: [Agent, Party]"),
    )
    assert sentences(g) == [
        "Each Quantity is an Integer.",
        "Each Code is a String.",
        "Each Agent is a Party.",
        "Each Owner is an Agent.",
        "Each Owner is a Party.",
    ]


def test_verbalize_identifiers():
    g = ontology(
        "{name: CityName, type: ValueType, extends: [String]}",
        entity("State"),
        entity(
            "City",
            relationship("name", "{concept: CityName}", "ManyToOne", "{City} has {CityName}"),
            relationship("state", "{concept: State}", "ManyToOne", "{City} is in {State}"),
            extra=", identify_by: [name, state]",
        ),
        entity(
            "Route",
            relationship("code", "{concept: String}", "ManyToOne", "{Route} has {String}"),
            relationship(
                "from", "{concept: City, name: origin}", "ManyToOne", "{Route} from {City}"
            ),
            extra=", identify_by: [code, from]",
        ),
    )
    assert sentences(g, "identifier") == [
        "Each City is identified by its CityName and State.",
        "Each Route is identified by its code and origin City.",
    ]


@pytest.mark.parametrize(
    "pattern, reading, multiplicity",
    [
        # The hyphen binds the words after it to the role, so the quantifier goes before them
        (
            "{A} has average- delay {B}",
            "A has average delay B.",
            "Each A has at most one average delay B.",
        ),
        (
            "{A} has average delay {B}",
            "A has average delay B.",
            "Each A has average delay at most one B.",
        ),
        # A hyphen inside a word is no binding
        (
            "{A} is well-known for {B}",
            "A is well-known for B.",
            "Each A is well-known for at most one B.",
        ),
        # Punctuation that ends a pattern is kept
        ("{A} likes {B}!", "A likes B!", "Each A likes at most one B!"),
    ],
)
def test_verbalize_patterns(pattern, reading, multiplicity):
    g = ontology(entity("B"), entity("A", relationship("r", "{concept: B}", "ManyToOne", pattern)))
    got = sentences(g)
    assert got[0] == reading
    assert got[1:] == ([multiplicity] if multiplicity else [])


def test_named_roles_and_capitals():
    g = ontology(
        entity(
            "Person",
            relationship(
                "parent_of",
                "{concept: Person, name: child}",
                "",
                "{Person} is a parent of {Person:child}",
                "{Person:child} is a child of {Person}",
            ),
        )
    )
    assert sentences(g) == [
        "Person is a parent of child Person.",
        "Child Person is a child of Person.",
    ]


def test_one_to_one_says_it_both_ways():
    g = ontology(
        entity(
            "Person",
            relationship(
                "spouse",
                "{concept: Person, name: partner}",
                "OneToOne",
                "{Person:partner} is married to {Person}",
            ),
        )
    )
    assert sentences(g, "multiplicity") == [
        "For each Person, at most one partner Person is married to that Person.",
        "Each partner Person is married to at most one Person.",
    ]


def test_more_roles_say_for_each():
    g = ontology(
        "{name: NrDays, type: ValueType, extends: [Integer]}",
        entity(
            "Store",
            relationship(
                "ships_to",
                "{concept: Store, name: destination}, {concept: NrDays}",
                "ManyToOne",
                "{Store} ships to {Store:destination} in {NrDays}",
            ),
        ),
    )
    assert sentences(g, "multiplicity") == [
        "For each Store and destination Store, that Store ships to that destination Store in "
        "at most one NrDays."
    ]


def test_each_needs_a_reading_that_starts_with_the_role():
    g = ontology(
        entity("Store"),
        entity(
            "Item",
            relationship(
                "offered_in",
                "{concept: Store}",
                "ManyToOne",
                "{Store} offers {Item}",
                "{Item} is offered in {Store}",
            ),
        ),
    )
    assert sentences(g, "multiplicity") == ["Each Item is offered in at most one Store."]
    # With no reading that starts with the item, the first with both roles says it
    g = ontology(
        entity("Store"),
        entity(
            "Item",
            relationship("offered_in", "{concept: Store}", "ManyToOne", "{Store} offers {Item}"),
        ),
    )
    assert sentences(g, "multiplicity") == ["For each Item, at most one Store offers that Item."]


def test_no_multiplicity_says_nothing_more():
    g = ontology(entity("B"), entity("A", relationship("r", "{concept: B}", "", "{A} r {B}")))
    assert sentences(g) == ["A r B."]


def test_unresolved_placeholders_are_written_as_they_read():
    g = ontology(
        entity("B"),
        entity("A", relationship("r", "{concept: B}", "ManyToOne", "{A} r {C} and {D:role}")),
    )
    # No reading has the role of B, so there's no multiplicity sentence
    assert sentences(g) == ["A r C and role D."]


def test_relationships_without_roles():
    g = ontology(entity("Order", relationship("gift", "", "", "{Order} is a gift")))
    assert g.verbalize().rows() == [("Order", "Order.gift", "reading", "Order is a gift.")]


def test_relationship_order_is_held_then_edges_then_reified():
    g = ontology(
        entity("Product"),
        entity(
            "Order",
            relationship(
                "sold",
                "{concept: Product}, {concept: Customer}",
                "",
                "{Order} sold {Product} to {Customer}",
            ),
            relationship(
                "quantity",
                "{concept: Product}, {concept: Integer}",
                "ManyToOne",
                "{Order} has {Integer} of {Product}",
            ),
            relationship("gift", "", "", "{Order} is a gift"),
        ),
        entity("Customer"),
    )
    table = g.verbalize()
    assert list(dict.fromkeys(table["relationship"])) == [
        "Order.gift",
        "Order.quantity",
        "Order.sold",
    ]


def test_verbalize_errors():
    with pytest.raises(ValueError, match="has no concepts"):
        ec.Graph(directed=True).add_nodes(["A", "B"]).add_edge("A", "B").verbalize()
    with pytest.raises(ValueError, match="needs a directed graph"):
        ec.Graph().add_node("A", type=["Concept", "EntityType"]).verbalize()


@pytest.mark.parametrize("path", ONTOLOGY_FILES, ids=lambda p: p.name)
def test_verbalize_the_vendored_ontologies(path):
    table = ec.from_ossie(path).verbalize()
    doc = ec.read_ossie(path)
    patterns = sum(
        len(r.get("verbalizes", [])) for c in doc["concepts"] for r in c.get("relationships", [])
    )
    assert table.filter(kind="reading").height == patterns
    for sentence in table["sentence"]:
        assert sentence[:1].isupper() or not sentence[:1].isalpha()
        assert sentence.endswith((".", "!", "?"))
        assert "{" not in sentence and "  " not in sentence
        assert not re.search(r"\S- ", sentence)


# =============================================================================
# schema_text(ontology=)
# =============================================================================

SHOP = document(
    "{name: Amount, type: ValueType, extends: [Decimal], description: Money in dollars}",
    "{name: Day, type: ValueType, extends: [Date]}",
    "{name: Stamp, type: ValueType, extends: [DateTime]}",
    "{name: Score, type: ValueType, extends: [Float]}",
    entity(
        "Customer",
        relationship("name", "{concept: String}", "ManyToOne", "{Customer} has name- {String}"),
        relationship("age", "{concept: Integer}", "OneToOne", "{Customer} is {Integer} old"),
        relationship("tags", "{concept: String}", "", "{Customer} is tagged {String}"),
        relationship("vip", "", "", "{Customer} is a VIP"),
        relationship("joined", "{concept: Day}", "ManyToOne", "{Customer} joined on {Day}"),
        relationship("seen", "{concept: Stamp}", "ManyToOne", "{Customer} was seen at {Stamp}"),
        relationship("score", "{concept: Score}", "ManyToOne", "{Customer} scores {Score}"),
        relationship("ok", "{concept: Boolean}", "ManyToOne", "{Customer} is ok {Boolean}"),
        extra=", description: Someone with an account",
    ),
    entity("Member", extra=", extends: [Customer]"),
    entity(
        "Order",
        relationship("total", "{concept: Amount}", "ManyToOne", "{Order} totals {Amount}"),
        relationship(
            "placed_by",
            "{concept: Customer}, {concept: Stamp, name: at}",
            "ManyToOne",
            "{Order} is placed by {Customer} at {Stamp:at}",
        ),
        relationship("about", "{concept: Any}", "", "{Order} is about {Any}"),
        relationship(
            "between",
            "{concept: Customer}, {concept: Member}",
            "",
            "{Order} is between {Customer} and {Member}",
        ),
        relationship(
            "window",
            "{concept: Day}, {concept: Day, name: until}",
            "",
            "{Order} runs from {Day} to {Day:until}",
        ),
    ),
)


def test_declared_schema():
    text = ec.Graph(directed=True).schema_text(ontology=SHOP)
    head, sentences_part = text.split("The ontology, in sentences:\n")
    assert head == (
        "Node properties:\n"
        "Customer {name: STRING, age: INTEGER, tags: LIST, vip: BOOLEAN, joined: DATE, "
        "seen: DATE_TIME, score: FLOAT, ok: BOOLEAN}\n"
        "Order {total: FLOAT, window: LIST}\n"
        "Relationship properties:\n"
        "placed_by {at: DATE_TIME}\n"
        "The relationships:\n"
        "(:Order)-[:placed_by]->(:Customer)\n"
        "(:Order)-[:about]->()\n"
        "(:`Order.between`)-[:Order]->(:Order)\n"
        "(:`Order.between`)-[:Customer]->(:Customer)\n"
        "(:`Order.between`)-[:Member]->(:Member)\n"
        "The concepts:\n"
        "Amount: Money in dollars\n"
        "Customer: Someone with an account\n"
        "Member (also Customer)\n"
    )
    # A relationship of only value roles is a list on its concept's nodes, and one of more than
    # one entity role a node of its own, with an edge to each role's entity
    assert sentences_part.splitlines() == sentences(ec.from_ossie(SHOP))
    assert "Order is between Customer and Member." in sentences_part
    assert "Order runs from Day to until Day." in sentences_part


def test_declared_schema_of_a_relationships_node():
    text = ec.Graph(directed=True).schema_text(
        ontology=document(
            entity("Product"),
            entity("Store"),
            entity(
                "Customer",
                relationship(
                    "rated",
                    "{concept: Product, name: item}, {concept: Store}, "
                    "{concept: Integer, name: stars}",
                    "",
                    "{Customer} rated {Product:item} at {Store} with {Integer:stars}",
                ),
            ),
        )
    )
    # The value roles are the node's properties, and its edges are named by the roles
    assert text.split("The ontology, in sentences:")[0] == (
        "Node properties:\n"
        "`Customer.rated` {stars: INTEGER}\n"
        "Relationship properties:\n"
        "The relationships:\n"
        "(:`Customer.rated`)-[:Customer]->(:Customer)\n"
        "(:`Customer.rated`)-[:item]->(:Product)\n"
        "(:`Customer.rated`)-[:Store]->(:Store)\n"
    )


def test_declared_schema_reads_each_kind_of_ontology(tmp_path):
    path = tmp_path / "shop.yaml"
    path.write_text(SHOP)
    g = ec.Graph(directed=True)
    want = g.schema_text(ontology=SHOP)
    assert g.schema_text(ontology=path) == want
    assert g.schema_text(ontology=str(path)) == want
    assert g.schema_text(ontology=ec.read_ossie(SHOP)) == want
    assert g.schema_text(ontology=ec.from_ossie(SHOP)) == want


def test_declared_schema_of_a_bare_ontology():
    # Without descriptions, supertypes or relationships, the last two sections are left out
    text = ec.Graph(directed=True).schema_text(ontology=document(entity("A"), entity("B")))
    assert text == "Node properties:\nRelationship properties:\nThe relationships:"


def test_declared_schema_with_samples():
    g = ec.Graph(directed=True).add_nodes(
        [
            ("Ada", {"type": "Customer", "age": 36}),
            ("Bo", {"type": "Customer", "age": 41, "extra": 1}),
            ("o1", {"type": "Order", "total": 25.0}),
        ]
    )
    g.add_edge("o1", "Ada", rel="placed_by", at="2026-01-02")
    text = g.schema_text(samples=True, ontology=SHOP)
    lines = text.split("The relationships:")[0].splitlines()
    assert lines[:4] == [
        "Node properties:",
        "- **Customer**",
        "  - `name`: STRING Available options: ['Ada', 'Bo']",
        "  - `age`: INTEGER Min: 36, Max: 41",
    ]
    # A property the graph doesn't have gets no example, and one it has that the ontology
    # doesn't declare isn't listed
    assert "  - `tags`: LIST" in lines
    assert not any("extra" in line for line in lines)
    assert "- **Order**" in lines and "  - `total`: FLOAT Min: 25.0, Max: 25.0" in lines
    assert "- **placed_by**" in lines
    # Without a label_key, the names aren't read from the labels
    text = g.schema_text(samples=True, label_key=None, ontology=SHOP)
    assert "  - `name`: STRING" in text.splitlines()


def test_declared_schema_names_in_backticks():
    text = ec.Graph(directed=True).schema_text(
        ontology=document(
            entity("B"),
            entity(
                "A",
                relationship("is-at", "{concept: B}", "ManyToOne", "{A} is at {B}"),
                relationship("has-x", "{concept: String}", "ManyToOne", "{A} has {String}"),
            ),
        )
    )
    assert "A {`has-x`: STRING}" in text
    assert "(:A)-[:`is-at`]->(:B)" in text


def test_schema_text_errors():
    g = ec.Graph(directed=True)
    with pytest.raises(TypeError, match="ontology= must be an ontology"):
        g.schema_text(ontology=5)
    with pytest.raises(TypeError, match="label_key= must be"):
        g.schema_text(label_key=5, ontology=SHOP)
    with pytest.raises(TypeError, match="label_key= must be"):
        g.schema_text(label_key=5)
    with pytest.raises(OssieError, match="needs concepts"):
        g.schema_text(ontology={"version": "0.3.0.dev0", "name": "x"})
    with pytest.raises(ValueError, match="has no concepts"):
        g.schema_text(ontology=ec.Graph(directed=True).add_node("A"))
    with pytest.raises(FileNotFoundError):
        g.schema_text(ontology="missing.yaml")


@pytest.mark.parametrize("path", ONTOLOGY_FILES, ids=lambda p: p.name)
def test_declared_schema_of_the_vendored_ontologies(path):
    text = ec.Graph(directed=True).schema_text(ontology=path)
    lines = text.splitlines()
    assert lines[0] == "Node properties:"
    assert "Relationship properties:" in lines and "The relationships:" in lines
    doc = ec.read_ossie(path)
    labels = {
        c["name"] for c in doc["concepts"] if c["type"] == "EntityType" and c["name"] != "Any"
    }
    patterns = lines[lines.index("The relationships:") + 1 :]
    for line in patterns:
        if not line.startswith("("):
            break
        source = re.match(r"\(:`?([^`)]+)`?\)", line).group(1)
        assert source in labels
