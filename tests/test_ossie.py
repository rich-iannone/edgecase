"""Tests for read_ossie(), write_ossie(), from_ossie() and to_ossie(), on the documents vendored
from Apache Ossie (tests/data/ossie) and on small documents made to break one rule at a time."""

import copy
import datetime
import json
import math
import warnings
from pathlib import Path

import edgecase as ec
import pytest
import yaml12
from edgecase.ossie import _structure_problems

OSSIE = Path(__file__).parent / "data" / "ossie"
EXAMPLES = OSSIE / "examples"
COMPLIANCE = OSSIE / "compliance" / "wide_table"
NVIDIA = OSSIE / "converters" / "nvidia"

# The semantic models among the vendored files; the others are ontologies and mappings
MODEL_FILES = [
    EXAMPLES / "dataset_sources.yaml",
    EXAMPLES / "flights.semantic_model.yaml",
    EXAMPLES / "minimal.json",
    EXAMPLES / "minimal.yaml",
    EXAMPLES / "people.semantic_model.yaml",
    EXAMPLES / "renamed_fields.yaml",
    EXAMPLES / "sap_business_partner.semantic_model.yaml",
    EXAMPLES / "tpcds_semantic_model.yaml",
    COMPLIANCE / "retail" / "retail_model.ossie.yaml",
    COMPLIANCE / "stores" / "stores_model.ossie.yaml",
    COMPLIANCE / "stores" / "stores_ambiguous_model.ossie.yaml",
    NVIDIA / "sales.semantic_model.yaml",
    NVIDIA / "tpcds.semantic_model.yaml",
]
ONTOLOGY_FILES = [
    EXAMPLES / "flights.ontology.yaml",
    EXAMPLES / "flights.yaml",
    EXAMPLES / "foaf_owl_import.yaml",
    EXAMPLES / "people.ontology.yaml",
    EXAMPLES / "sap_business_partner.ontology.yaml",
    NVIDIA / "sales.ontology.yaml",
    NVIDIA / "tpcds.ontology.yaml",
]
MAPPING_FILES = [
    EXAMPLES / "flights.mapping.yaml",
    EXAMPLES / "people.mapping.yaml",
    EXAMPLES / "sap_business_partner.mapping.yaml",
    NVIDIA / "sales.mapping.yaml",
    NVIDIA / "tpcds.mapping.yaml",
]


def embedded_models():
    """The semantic models inside the ontology mappings of flights.yaml."""
    document = yaml12.read_yaml(str(EXAMPLES / "flights.yaml"))
    return [mapping["semantic_model"] for mapping in document["ontology_mappings"]]


@pytest.fixture(scope="module")
def validator():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((OSSIE / "core-spec" / "ossie-schema.json").read_text(encoding="utf-8"))
    return jsonschema.Draft202012Validator(schema)


@pytest.fixture(scope="module")
def validators():
    """Validators of ontologies and mappings, whose schemas reference each other's and the core
    schema by their URLs, here read from the vendored copies."""
    jsonschema = pytest.importorskip("jsonschema")
    referencing = pytest.importorskip("referencing")
    from referencing.jsonschema import DRAFT202012

    def schema(path):
        return json.loads((OSSIE / path).read_text(encoding="utf-8"))

    def retrieve(uri):
        for prefix in ("https://raw.githubusercontent.com/apache/ossie/main/",
                       "https://github.com/apache/ossie/"):
            if uri.startswith(prefix):
                return DRAFT202012.create_resource(schema(uri.removeprefix(prefix)))
        raise referencing.exceptions.NoSuchResource(uri)

    registry = referencing.Registry(retrieve=retrieve)
    return {
        kind: jsonschema.Draft202012Validator(schema(f"ontology/{kind}.json"), registry=registry)
        for kind in ("ontology", "mapping")
    }


def field(name, sql=None):
    return {"name": name, "expression": {"sql": sql or name}}


def dataset(name, *fields, key=None):
    return {
        "name": name,
        "source": f"shop.public.{name}",
        "primary_key": [key or fields[0]],
        "fields": [field(f) for f in fields],
    }


def relationship(source, target, column, **rest):
    return {
        "name": f"{source}_to_{target}",
        "from": source,
        "to": target,
        "from_columns": [column],
        "to_columns": [column],
        **rest,
    }


def shop():
    """Orders, each made by one customer and each line of one product."""
    return {
        "version": "0.3.0.dev0",
        "name": "shop",
        "datasets": [
            dataset("order_lines", "line_id", "order_id", "product_id"),
            dataset("orders", "order_id", "customer_id"),
            dataset("products", "product_id"),
            dataset("customers", "customer_id", "region"),
        ],
        "relationships": [
            relationship("order_lines", "orders", "order_id"),
            relationship("order_lines", "products", "product_id"),
            relationship("orders", "customers", "customer_id"),
        ],
        "metrics": [{"name": "order_count", "expression": {"sql": "COUNT(orders.order_id)"}}],
    }


def problems(document, kind=None):
    with pytest.raises(ec.OssieError) as info:
        ec.read_ossie(document, kind=kind)
    return info.value.problems


def notes(document, kind="semantic model"):
    with pytest.warns(UserWarning, match=f"The Ossie {kind} is valid, but") as record:
        ec.read_ossie(document)
    return str(record[0].message)


def normalized(model):
    """A model with each relationship's cardinality written out, as to_ossie() writes it."""
    model = copy.deepcopy(model)
    for rel in model.get("relationships", []):
        rel.setdefault("cardinality", "ManyToOne")
    return model


# =============================================================================
# The vendored documents
# =============================================================================


@pytest.mark.parametrize("path", MODEL_FILES, ids=lambda p: p.name)
def test_vendored_models_are_valid(path, validator):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = ec.read_ossie(path)
    assert validator.is_valid(model)
    assert model == ec.read_ossie(path.read_text(encoding="utf-8"))


def test_embedded_models_are_valid(validator):
    models = embedded_models()
    assert models
    for model in models:
        assert validator.is_valid(model)
        assert ec.read_ossie(model) is model


def test_minimal_json_and_yaml_agree():
    assert ec.read_ossie(EXAMPLES / "minimal.json") == ec.read_ossie(EXAMPLES / "minimal.yaml")


@pytest.mark.parametrize("path", ONTOLOGY_FILES + MAPPING_FILES, ids=lambda p: p.name)
def test_vendored_ontologies_and_mappings_are_valid(path, validators):
    kind = "ontology" if path in ONTOLOGY_FILES else "mapping"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        document = ec.read_ossie(path)
        assert ec.read_ossie(path, kind=kind) == document
    assert validators[kind].is_valid(document)
    if kind == "ontology":
        assert ec.read_ossie(path.read_text(encoding="utf-8")) == document


@pytest.mark.parametrize("path", ONTOLOGY_FILES + MAPPING_FILES, ids=lambda p: p.name)
def test_other_kinds_are_turned_down(path):
    kind = "ontology" if path in ONTOLOGY_FILES else "mapping"
    for wanted, name in (("model", "semantic model"), ("ontology", "ontology"),
                         ("mapping", "mapping")):
        if wanted == kind:
            continue
        with pytest.raises(ec.OssieError, match=f"is an Ossie {kind} .* not an? {name}") as info:
            ec.read_ossie(path, kind=wanted)
        assert str(info.value).startswith("The document is")
        assert info.value.problems[0][0] == ""
    if kind == "mapping":
        with pytest.raises(ec.OssieError, match="not a semantic model or an ontology"):
            ec.from_ossie(path)


def test_the_kind_argument():
    with pytest.raises(ValueError, match="kind must be 'model', 'ontology' or 'mapping', not 'x'"):
        ec.read_ossie(shop(), kind="x")
    with pytest.raises(ValueError, match="not 1"):
        ec.read_ossie(shop(), kind=1)
    assert ec.read_ossie(shop(), kind="model") == shop()
    # A document with none of the root keys is checked as the kind asked for
    assert ("", "needs concepts") in problems({"version": "0.3.0.dev0", "name": "x"}, "ontology")
    assert ("", "needs datasets") in problems({"version": "0.3.0.dev0", "name": "x"})
    assert ("", "needs concept_mappings") in problems(
        {"version": "0.3.0.dev0", "name": "x", "ontology_ref": {"name": "o"}}
    )


# =============================================================================
# Structure: agreement with the JSON Schema
# =============================================================================

REPLACEMENTS = [
    1, 1.5, "", [], {}, None, True, "x", ["x", "x"], ["x"], {"kind": "table"}, {"sql": "x"},
    float("nan"), "ManyToOne", "0.3.0.dev0",
]


def _paths(node, at=()):
    yield at
    if isinstance(node, dict):
        for key, entry in node.items():
            yield from _paths(entry, (*at, key))
    elif isinstance(node, list):
        for index, entry in enumerate(node):
            yield from _paths(entry, (*at, index))


def _at(document, path):
    for step in path:
        document = document[step]
    return document


def mutants(document):
    """Each document one change away from `document`: a property deleted or added, a list item
    repeated, or a value replaced by one of REPLACEMENTS."""
    for path in list(_paths(document)):
        node = _at(document, path)
        if isinstance(node, dict):
            for key in node:
                mutant = copy.deepcopy(document)
                del _at(mutant, path)[key]
                yield mutant
            mutant = copy.deepcopy(document)
            _at(mutant, path)["zzz"] = 1
            yield mutant
        if isinstance(node, list) and node:
            mutant = copy.deepcopy(document)
            _at(mutant, path).append(copy.deepcopy(node[0]))
            yield mutant
        if path:
            for value in REPLACEMENTS:
                mutant = copy.deepcopy(document)
                _at(mutant, path[:-1])[path[-1]] = copy.deepcopy(value)
                yield mutant


@pytest.mark.parametrize(
    "path",
    [EXAMPLES / name for name in ("minimal.yaml", "dataset_sources.yaml", "renamed_fields.yaml")],
    ids=lambda p: p.name,
)
def test_structure_agrees_with_the_schema(path, validator):
    document = yaml12.read_yaml(str(path))
    disagreements = []
    count = 0
    for mutant in mutants(document):
        count += 1
        if bool(_structure_problems(mutant)) == validator.is_valid(mutant):
            disagreements.append((mutant, _structure_problems(mutant)))
    assert count > 300
    assert disagreements == []


# An ontology and a mapping with every property of their schemas, for the agreement below
ONTOLOGY = {
    "version": "0.3.0.dev0",
    "name": "o",
    "description": "d",
    "ai_context": {"instructions": "x"},
    "requires": ["A.x > 0"],
    "prefixes": {"ex": "https://example.org/"},
    "annotations": {"k": 1},
    "concepts": [
        {"name": "Id", "type": "ValueType", "extends": ["String"], "requires": ["Id <> ''"]},
        {
            "name": "A",
            "type": "EntityType",
            "description": "a",
            "iri": "ex:A",
            "identify_by": ["id"],
            "annotations": {"k": "v"},
            "derived_by": ["x"],
            "relationships": [
                {
                    "name": "id",
                    "verbalizes": ["{A} has {Id}"],
                    "description": "r",
                    "roles": [{"concept": "Id", "name": "ident", "annotations": {}}],
                    "multiplicity": "OneToOne",
                    "derived_by": ["y"],
                    "requires": ["z"],
                    "annotations": {},
                    "iri": "ex:id",
                }
            ],
        },
    ],
    "ontology_mappings": [
        {
            "name": "m",
            "description": "d",
            "semantic_model": {
                "version": "0.3.0.dev0",
                "name": "s",
                "datasets": [{"name": "T", "source": "db.t", "fields": [field("c")]}],
            },
            "concept_mappings": [
                {
                    "concept": "A",
                    "object_mappings": [
                        {"referent_mappings": [{"relationship": "id", "expression": "T.c"}]}
                    ],
                }
            ],
        }
    ],
}
MAPPING = {
    "version": "0.3.0.dev0",
    "name": "m",
    "description": "d",
    "ontology_ref": {"name": "o", "iri": "./o.yaml"},
    "semantic_model_ref": {"name": "s", "iri": "./s.yaml"},
    "concept_mappings": [
        {
            "concept": "A",
            "object_mappings": [
                {
                    "concept": "A",
                    "referent_mappings": [
                        {
                            "relationship": "id",
                            "referent_mappings": [{"relationship": "x", "expression": "T.c"}],
                        }
                    ],
                }
            ],
            "link_mappings": [
                {
                    "object_mapping": {"expression": "T.c"},
                    "relationship": "r",
                    "children": [
                        {
                            "relationship": "id",
                            "object_mapping": {"concept": "Id", "expression": "T.c"},
                        }
                    ],
                }
            ],
        }
    ],
    "nonportable_extensions": [{"vendor_name": "acme", "data": {"x": 1}}],
}


@pytest.mark.parametrize("kind", ["ontology", "mapping"])
def test_ontology_and_mapping_structure_agrees_with_the_schema(kind, validators):
    document = {"ontology": ONTOLOGY, "mapping": MAPPING}[kind]
    assert validators[kind].is_valid(document)
    disagreements = []
    count = 0
    for mutant in mutants(document):
        count += 1
        found = _structure_problems(mutant, kind)
        # Extension data must also be what JSON can represent, which the schema leaves open
        if any("isn't a JSON number" in message for _, message in found):
            continue
        if bool(found) == validators[kind].is_valid(mutant):
            disagreements.append((mutant, found))
    assert count > 500
    assert disagreements == []


def test_extension_data_and_ai_context_hold_only_json():
    model = shop()
    for value in (float("nan"), float("inf")):
        model["nonportable_extensions"] = [{"vendor_name": "acme", "data": {"x": [1, value]}}]
        assert problems(model) == [
            ("nonportable_extensions[0].data.x[1]", f"{value} isn't a JSON number")
        ]
    model["nonportable_extensions"] = [{"vendor_name": "acme", "data": {"when": math.pi, 1: 2}}]
    assert problems(model) == [
        ("nonportable_extensions[0].data.1", "has a key that isn't a string")
    ]
    circular: dict = {}
    circular["self"] = circular
    model["nonportable_extensions"] = [{"vendor_name": "acme", "data": circular}]
    assert problems(model) == [
        ("nonportable_extensions[0].data.self", "contains itself, which JSON can't represent")
    ]
    del model["nonportable_extensions"]
    model["ai_context"] = {"instructions": "x", "weight": float("inf")}
    assert problems(model) == [("ai_context.weight", "inf isn't a JSON number")]


def test_dates_in_extension_data_are_turned_down():
    model = shop()
    model["nonportable_extensions"] = [
        {"vendor_name": "acme", "data": {"since": datetime.date(2024, 1, 1)}}
    ]
    assert problems(model) == [
        ("nonportable_extensions[0].data.since", "is a date, which isn't a JSON value")
    ]


def test_yaml_tags_are_reported():
    text = "version: 0.3.0.dev0\nname: !custom shop\ndatasets: []\n"
    assert problems(text) == [
        ("name", "must be a string, not a value tagged !custom"),
        ("datasets", "must not be empty"),
    ]


# =============================================================================
# Hints for the properties of earlier versions
# =============================================================================


def test_hints_for_earlier_versions():
    model = shop()
    model["semantic_model"] = []
    model["dialects"] = ["ANSI_SQL"]
    model["datasets"][0]["custom_extensions"] = []
    model["datasets"][1]["fields"][0]["expression"] = {"dialects": [{"dialect": "ANSI_SQL"}]}
    found = dict(problems(model))
    assert found["semantic_model"].startswith("was removed in Ossie 0.3.0.dev0: a document holds")
    assert found["dialects"] == "was removed from the root in Ossie 0.3.0.dev0"
    assert found["datasets[0] (order_lines).custom_extensions"] == (
        "was renamed nonportable_extensions in Ossie 0.3.0.dev0"
    )
    path = "datasets[1] (orders).fields[0] (order_id).expression"
    assert found[f"{path}.dialects"] == "was renamed nonportable_dialects in Ossie 0.3.0.dev0"
    assert found[path] == "needs sql or nonportable_dialects"


@pytest.mark.parametrize(
    "version, hint",
    [
        ("0.2.0.dev0", "there's no 0.2.0 release"),
        ("0.1.1", "see the specification's version history"),
        ("1.0", ""),
    ],
)
def test_hints_for_versions(version, hint):
    model = {**shop(), "version": version}
    [(path, message)] = problems(model)
    assert path == "version"
    assert message.startswith(f"must be 0.3.0.dev0, the version read here, not '{version}'")
    assert hint in message


def test_json_encoded_extension_data():
    model = shop()
    model["nonportable_extensions"] = [{"vendor_name": "acme", "data": '{"x": 1}'}]
    assert problems(model) == [
        ("nonportable_extensions[0].data",
         "must be an object, not a JSON-encoded string as in Ossie 0.1.1")
    ]


def test_source_kinds():
    model = shop()
    model["datasets"][0]["source"] = {"kind": "view", "identifier": ["v"]}
    model["datasets"][1]["source"] = {"identifier": ["orders"]}
    assert problems(model) == [
        ("datasets[0] (order_lines).source.kind",
         "must be table, the one kind of source Ossie has, not 'view'"),
        ("datasets[1] (orders).source", "needs kind"),
    ]


# =============================================================================
# The rules the schema can't express
# =============================================================================


def test_every_structural_problem_at_once():
    model = shop()
    del model["datasets"][0]["source"]
    model["datasets"][1]["primary_key"] = []
    model["relationships"][0]["cardinality"] = "ManyToMany"
    assert problems(model) == [
        ("datasets[0] (order_lines)", "needs source"),
        ("datasets[1] (orders).primary_key", "must not be empty"),
        ("relationships[0] (order_lines_to_orders).cardinality",
         "must be one of ManyToOne, OneToOne, OneToMany, not 'ManyToMany'"),
    ]


def test_rules_wait_for_a_valid_structure():
    model = shop()
    model["datasets"].append(copy.deepcopy(model["datasets"][0]))
    del model["datasets"][1]["source"]
    assert problems(model) == [("datasets[1] (orders)", "needs source")]


def test_unique_names():
    model = shop()
    model["datasets"].append(dataset("orders", "order_id"))
    model["relationships"].append(relationship("orders", "customers", "customer_id"))
    model["metrics"].append(copy.deepcopy(model["metrics"][0]))
    model["datasets"][3]["fields"].append(field("region"))
    model["datasets"][3]["metrics"] = [
        {"name": "region", "expression": {"sql": "COUNT(*)"}},
        {"name": "count", "expression": {"sql": "COUNT(*)"}},
        {"name": "count", "expression": {"sql": "COUNT(*)"}},
    ]
    assert problems(model) == [
        ("datasets[4] (orders)", "has the same name as datasets[1]"),
        ("relationships[3] (orders_to_customers)", "has the same name as relationships[2]"),
        ("metrics[1] (order_count)", "has the same name as metrics[0]"),
        ("datasets[3] (customers).fields[2] (region)", "has the same name as fields[1]"),
        ("datasets[3] (customers).metrics[2] (count)", "has the same name as metrics[1]"),
        ("datasets[3] (customers).metrics[0] (region)",
         "has the name of fields[1]; a dataset's fields and metrics share one namespace"),
    ]


def test_names_are_compared_as_written():
    model = shop()
    model["datasets"].append(dataset("Orders", "order_id"))
    model["datasets"][3]["fields"].append(field("Region"))
    assert ec.read_ossie(model) is model


def test_keys_name_fields():
    model = shop()
    model["datasets"][1]["primary_key"] = ["ORDER_ID"]
    model["datasets"][1]["unique_keys"] = [["customer_id", "id"]]
    model["datasets"][2]["primary_key"] = ["product_id", "PRODUCT_ID"]
    assert problems(model) == [
        ("datasets[1] (orders).unique_keys[0][1]", "'id' isn't a field of orders"),
        ("datasets[2] (products).primary_key", "names field 'product_id' more than once"),
    ]


def test_relationships_name_datasets_and_fields():
    model = shop()
    model["relationships"][0]["to"] = "order"
    model["relationships"][1]["from_columns"] = ["Product_ID"]
    model["relationships"][1]["to_columns"] = ["sku"]
    model["relationships"][2]["from_columns"] = ["customer_id", "order_id"]
    assert problems(model) == [
        ("relationships[0] (order_lines_to_orders).to", "'order' isn't a dataset of the model"),
        ("relationships[1] (order_lines_to_products).to_columns[0]",
         "'sku' isn't a field of products"),
        ("relationships[2] (orders_to_customers)",
         "has 2 from_columns and 1 to_columns, which must pair up one to one"),
    ]


def test_repeated_unique_key_warns():
    model = shop()
    model["datasets"][1]["unique_keys"] = [["order_id"], ["customer_id", "order_id"],
                                           ["ORDER_ID", "customer_id"]]
    assert notes(model).splitlines()[1:] == [
        "datasets[1] (orders).unique_keys[2]: declares the same key as unique_keys[1]"
    ]


def test_one_side_without_a_key_warns():
    model = shop()
    model["datasets"][3]["fields"].append(field("email"))
    model["datasets"][3]["unique_keys"] = [["email"]]
    model["relationships"][2]["to_columns"] = ["region"]
    message = notes(model)
    assert message.endswith(
        "relationships[2] (orders_to_customers).to_columns: don't include a whole key of "
        "customers, the one side of a ManyToOne relationship"
    )
    model["relationships"][2]["to_columns"] = ["email"]
    assert ec.read_ossie(model) is model
    model["relationships"][2]["cardinality"] = "OneToMany"
    message = notes(model)
    assert "from_columns: don't include a whole key of orders" in message


def test_one_side_of_a_dataset_without_keys_is_fine():
    model = shop()
    del model["datasets"][3]["primary_key"]
    model["relationships"][2]["to_columns"] = ["region"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ec.read_ossie(model) is model


# =============================================================================
# Ontologies
# =============================================================================

SHOP_ONTOLOGY = """
version: 0.3.0.dev0
name: shop_concepts
prefixes: {ex: "https://example.org/shop#"}
concepts:
  - name: CustomerId
    type: ValueType
    extends: [Integer]
  - name: Customer
    type: EntityType
    identify_by: [id]
    iri: ex:Customer
    relationships:
      - name: id
        verbalizes: ["{Customer} has {CustomerId}"]
        roles: [{concept: CustomerId}]
        multiplicity: OneToOne
  - name: VIP
    type: EntityType
    extends: [Customer]
  - name: Product
    type: EntityType
    identify_by: [sku, maker]
    relationships:
      - name: sku
        verbalizes: ["{Product} has {String}"]
        roles: [{concept: String}]
      - name: maker
        verbalizes: ["{Product} is made by {Customer}"]
        roles: [{concept: Customer}]
  - name: Order
    type: EntityType
    identify_by: [number]
    requires: ["Order.number > 0"]
    relationships:
      - name: number
        verbalizes: ["{Order} has number {Integer}"]
        roles: [{concept: Integer}]
      - name: placed_by
        verbalizes: ["{Order} was placed by {Customer}"]
        roles: [{concept: Customer}]
        multiplicity: ManyToOne
      - name: shipped
        verbalizes: ["{Order} was shipped to {Customer} on {Date}"]
        roles: [{concept: Customer}, {concept: Date}]
      - name: delivered
        verbalizes: ["{Order} delivered {Product} on {Date}"]
        roles: [{concept: Product}, {concept: Date}]
"""

ORDER = "concepts[4] (Order)"
CUSTOMER_ID = "concepts[0] (CustomerId)"
ROOTLESS = (
    "is a value type that doesn't extend a built-in one (Boolean, Date, DateTime, Decimal, "
    "Float, Integer, String), directly or through the value types it extends"
)
UNKNOWN = "isn't a concept of the ontology, nor a built-in one"


def concepts(*changes):
    """The shop's ontology, with each `(old, new)` text replaced."""
    text = SHOP_ONTOLOGY
    for old, new in changes:
        assert old in text
        text = text.replace(old, new, 1)
    return text


def test_the_shop_ontology_is_valid():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ontology = ec.read_ossie(SHOP_ONTOLOGY)
    assert [concept["name"] for concept in ontology["concepts"]] == [
        "CustomerId", "Customer", "VIP", "Product", "Order"
    ]


ONTOLOGY_CASES = [
    # Names
    (
        [("name: VIP\n    type: EntityType\n    extends: [Customer]",
          "name: Customer\n    type: EntityType")],
        [("concepts[2] (Customer)", "has the same name as concepts[1]")],
    ),
    (
        [("name: shipped\n", "name: placed_by\n")],
        [(f"{ORDER}.relationships[2] (placed_by)", "has the same name as relationships[1]")],
    ),
    (
        [("roles: [{concept: Customer}, {concept: Date}]",
          "roles: [{concept: Customer}, {concept: Customer}]")],
        [(f"{ORDER}.relationships[2] (shipped).roles[1] (Customer)",
          "goes by 'Customer', as roles[0] does; the roles of a relationship need distinct names "
          "(a role without a name goes by its concept's)")],
    ),
    (
        [("roles: [{concept: Customer}]\n        multiplicity: ManyToOne",
          "roles: [{concept: Customer, name: Order}]\n        multiplicity: ManyToOne")],
        [(f"{ORDER}.relationships[1] (placed_by).roles[0] (Order)",
          "goes by 'Order', as the first role, Order's, does; the roles of a relationship need "
          "distinct names (a role without a name goes by its concept's)")],
    ),
    # Concepts that must be declared
    (
        [("extends: [Customer]", "extends: [Client]")],
        [("concepts[2] (VIP).extends[0]", f"'Client' {UNKNOWN}")],
    ),
    (
        [("roles: [{concept: Customer}, {concept: Date}]",
          "roles: [{concept: Customer}, {concept: Day}]")],
        [(f"{ORDER}.relationships[2] (shipped).roles[1] (Day).concept", f"'Day' {UNKNOWN}")],
    ),
    # Types and extends
    (
        [("extends: [Integer]", "extends: [Customer]")],
        [(f"{CUSTOMER_ID}.extends[0]", "'Customer' is an entity type, which a value type can't "
          "extend"),
         (CUSTOMER_ID, ROOTLESS)],
    ),
    (
        [("extends: [Customer]", "extends: [CustomerId]")],
        [("concepts[2] (VIP).extends[0]", "'CustomerId' is a value type, which an entity type "
          "can't extend")],
    ),
    (
        [("    extends: [Integer]\n", "")],
        [(CUSTOMER_ID, ROOTLESS)],
    ),
    (
        [("concepts:\n", "concepts:\n  - {name: String, type: EntityType}\n")],
        [("concepts[0] (String).type", "must be ValueType, the type of the built-in concept "
          "String")],
    ),
    (
        [("concepts:\n", "concepts:\n  - {name: String, type: ValueType}\n")],
        [],
    ),
    (
        [("identify_by: [id]\n", "identify_by: [id]\n    extends: [VIP]\n")],
        [("concepts[1] (Customer).extends", "leads from Customer back to itself: Customer → VIP "
          "→ Customer")],
    ),
    # Identifiers
    (
        [("extends: [Integer]", "extends: [Integer]\n    identify_by: [x]")],
        [(f"{CUSTOMER_ID}.identify_by", "can't be declared by a value type, as only an entity "
          "type is identified by its relationships")],
    ),
    (
        [("identify_by: [number]", "identify_by: [shipped]")],
        [(f"{ORDER}.identify_by[0]", "names shipped, a relationship of arity 3; an identifying "
          "relationship must be binary (one role)")],
    ),
    (
        [("identify_by: [number]", "identify_by: [code]")],
        [(f"{ORDER}.identify_by[0]", "'code' isn't a relationship of Order, nor of a concept it "
          "extends")],
    ),
    # An identifier inherited through extends
    (
        [("extends: [Customer]", "extends: [Customer]\n    identify_by: [id]")],
        [],
    ),
    # Multiplicities
    (
        [("roles: [{concept: Customer}, {concept: Date}]",
          "roles: [{concept: Customer}, {concept: Date}]\n        multiplicity: OneToOne")],
        [(f"{ORDER}.relationships[2] (shipped).multiplicity", "is OneToOne, which needs a binary "
          "relationship (one role), but this one has arity 3")],
    ),
    (
        [("        roles: [{concept: Customer}]\n        multiplicity: ManyToOne",
          "        multiplicity: ManyToOne")],
        [(f"{ORDER}.relationships[1] (placed_by).multiplicity", "is ManyToOne, which needs at "
          "least one role, but the relationship has none")],
    ),
    # Prefixes and IRIs
    (
        [('{ex: "https://example.org/shop#"}', '{ex: "https://example.org/shop#", x: "no"}')],
        [("prefixes.x", "'no' isn't an absolute IRI, which starts with a scheme (such as https:) "
          "and has no whitespace")],
    ),
    (
        [("iri: ex:Customer", "iri: shop:Customer")],
        [("concepts[1] (Customer).iri", "uses the prefix 'shop', which prefixes doesn't "
          "declare")],
    ),
    (
        [("iri: ex:Customer", "iri: https://example.org/Customer")],
        [],
    ),
    (
        [("iri: ex:Customer", "iri: urn:isbn:0451450523")],
        [],
    ),
    (
        [("iri: ex:Customer", "iri: mailto:shop")],
        [],
    ),
    (
        [("multiplicity: OneToOne", "multiplicity: OneToOne\n        iri: foaf:id")],
        [("concepts[1] (Customer).relationships[0] (id).iri", "uses the prefix 'foaf', which "
          "prefixes doesn't declare")],
    ),
    # Expressions
    (
        [('requires: ["Order.number > 0"]', 'requires: ["-- none", "Order.number > 0"]')],
        [(f"{ORDER}.requires[0]", "holds no expression, only whitespace, comments or "
          "semicolons")],
    ),
    (
        [("concepts:\n", 'requires: [" /* none */ ;"]\nconcepts:\n')],
        [("requires[0]", "holds no expression, only whitespace, comments or semicolons")],
    ),
]


@pytest.mark.parametrize("changes, expected", ONTOLOGY_CASES)
def test_ontology_rules(changes, expected):
    if expected:
        assert problems(concepts(*changes)) == expected
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ec.read_ossie(concepts(*changes))


def test_ontology_rules_wait_for_a_valid_structure():
    text = concepts(("extends: [Customer]", "extends: [Client]"), ("type: ValueType", "type: x"))
    assert problems(text) == [
        (f"{CUSTOMER_ID}.type", "must be one of EntityType, ValueType, not 'x'")
    ]


def test_embedded_mappings_are_checked():
    document = yaml12.read_yaml(str(EXAMPLES / "flights.yaml"))
    mapping = document["ontology_mappings"][0]
    model = mapping["semantic_model"]
    model["datasets"].append(copy.deepcopy(model["datasets"][0]))
    mapping["concept_mappings"][0]["concept"] = "Plane"
    at = "ontology_mappings[0] (flights_mapping)"
    found = problems(document)
    assert found[0] == (
        f"{at}.semantic_model.datasets[{len(model['datasets']) - 1}] "
        f"({model['datasets'][0]['name']})",
        "has the same name as datasets[0]",
    )
    assert found[1] == (f"{at}.concept_mappings[0] (Plane).concept", f"'Plane' {UNKNOWN}")
    assert len(found) == 2


def test_embedded_model_notes_are_warned_of():
    document = yaml12.read_yaml(str(EXAMPLES / "flights.yaml"))
    dataset = document["ontology_mappings"][0]["semantic_model"]["datasets"][0]
    first = dataset["fields"][0]["name"]
    dataset["unique_keys"] = [[first], [first]]
    assert notes(document, "ontology").splitlines()[1:] == [
        f"ontology_mappings[0] (flights_mapping).semantic_model.datasets[0] ({dataset['name']})"
        ".unique_keys[1]: declares the same key as unique_keys[0]"
    ]


# =============================================================================
# Mappings
# =============================================================================

SHOP_MODEL = """
version: 0.3.0.dev0
name: shop
datasets:
  - name: orders
    source: shop.public.orders
    fields:
      - {name: order_id, expression: {sql: id}}
      - {name: customer_id, expression: {sql: customer_id}}
      - {name: shipped_on, expression: {sql: shipped_on}}
  - name: customers
    source: shop.public.customers
    fields:
      - {name: customer_id, expression: {sql: id}}
  - name: line_items
    source: shop.public.line_items
    fields:
      - {name: sku, expression: {sql: sku}}
      - {name: maker_id, expression: {sql: maker_id}}
      - {name: Qty, expression: {sql: qty}}
      - {name: odd name, expression: {sql: odd}}
"""

SHOP_MAPPING = """
version: 0.3.0.dev0
name: shop_mapping
ontology_ref: {name: shop_concepts, iri: shop_concepts.yaml}
semantic_model_ref: {name: shop, iri: shop.yaml}
concept_mappings:
  - concept: Customer
    object_mappings:
      - expression: customers.customer_id
  - concept: Product
    object_mappings:
      - referent_mappings:
          - {relationship: sku, expression: line_items.sku}
          - relationship: maker
            referent_mappings: [{relationship: id, expression: line_items.maker_id}]
  - concept: Order
    object_mappings:
      - expression: orders.order_id
    link_mappings:
      - object_mapping: {expression: orders.order_id}
        children:
          - relationship: placed_by
            object_mapping: {concept: Customer, expression: orders.customer_id}
            children:
              - relationship: shipped
                object_mapping: {concept: Date, expression: orders.shipped_on}
"""

PRODUCT_SKU = "concept_mappings[1] (Product).object_mappings[0].referent_mappings[0] (sku)"
PLACED_BY = "concept_mappings[2] (Order).link_mappings[0].children[0] (placed_by)"


@pytest.fixture
def shop_files(tmp_path):
    """A folder with the shop's ontology and model, and a function that writes the mapping, with
    each `(old, new)` text replaced, and returns its path."""
    (tmp_path / "shop_concepts.yaml").write_text(SHOP_ONTOLOGY, encoding="utf-8")
    (tmp_path / "shop.yaml").write_text(SHOP_MODEL, encoding="utf-8")

    def mapping(*changes):
        text = SHOP_MAPPING
        for old, new in changes:
            assert old in text
            text = text.replace(old, new, 1)
        path = tmp_path / "shop_mapping.yaml"
        path.write_text(text, encoding="utf-8")
        return path

    return mapping


def test_the_shop_mapping_is_valid(shop_files):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mapping = ec.read_ossie(shop_files(), kind="mapping")
    assert mapping["semantic_model_ref"] == {"name": "shop", "iri": "shop.yaml"}


MAPPING_CASES = [
    # Concepts and relationships
    (
        [("concept: Customer\n    object", "concept: Client\n    object")],
        [("concept_mappings[0] (Client).concept", f"'Client' {UNKNOWN}")],
    ),
    (
        [("placed_by", "made_by")],
        [("concept_mappings[2] (Order).link_mappings[0].children[0] (made_by).relationship",
          "'made_by' isn't a relationship of Order, nor of a concept it extends")],
    ),
    (
        [("placed_by", "Order.placed_by")],
        [],
    ),
    (
        [("placed_by", "Customer.placed_by")],
        [("concept_mappings[2] (Order).link_mappings[0].children[0] (Customer.placed_by)"
          ".relationship", "names the concept 'Customer', but the mapping maps Order, which isn't "
          "Customer and doesn't extend it")],
    ),
    (
        [("placed_by", "Client.placed_by")],
        [("concept_mappings[2] (Order).link_mappings[0].children[0] (Client.placed_by)"
          ".relationship", "names the concept 'Client', which isn't a concept of the ontology")],
    ),
    # Identifiers
    (
        [("      - referent_mappings:\n          - {relationship: sku, expression: line_items.sku}"
          "\n          - relationship: maker\n            referent_mappings: [{relationship: id, "
          "expression: line_items.maker_id}]", "      - expression: line_items.sku")],
        [("concept_mappings[1] (Product).object_mappings[0].expression", "maps Product by an "
          "expression alone, but Product has no simple identifier (one identify_by relationship "
          "to a value type), so it needs referent_mappings")],
    ),
    (
        [("      - expression: orders.order_id\n",
          "      - referent_mappings: [{relationship: shipped, expression: orders.order_id}]\n")],
        [("concept_mappings[2] (Order).object_mappings[0].referent_mappings[0] (shipped)"
          ".relationship", "names shipped, a relationship of arity 3; a referent mapping needs a "
          "binary one")],
    ),
    (
        [("{concept: Date, expression: orders.shipped_on}",
          "{concept: Date, referent_mappings: [{relationship: id, expression: orders.order_id}]}")],
        [(f"{PLACED_BY}.children[0] (shipped).object_mapping.referent_mappings", "can't map Date, "
          "a value type, which an expression maps")],
    ),
    (
        [("{concept: Customer, expression", "{concept: Any, expression")],
        [(f"{PLACED_BY}.object_mapping.expression", "maps Any by an expression alone, but Any "
          "has no simple identifier (one identify_by relationship to a value type), so it needs "
          "referent_mappings")],
    ),
    # Link mappings
    (
        [("      - object_mapping: {expression: orders.order_id}\n",
          "      - relationship: placed_by\n        object_mapping: {expression: orders.order_id}"
          "\n")],
        [("concept_mappings[2] (Order).link_mappings[0] (placed_by).relationship", "names "
          "placed_by, a relationship of arity 2, at level 1 of the link mapping; it belongs at "
          "level 2")],
    ),
    (
        [("relationship: shipped", "relationship: number")],
        [(f"{PLACED_BY}.children[0] (number).relationship", "names number, a relationship of "
          "arity 2, at level 3 of the link mapping; it belongs at level 2")],
    ),
    (
        [("{concept: Customer, expression", "{concept: Order, expression")],
        [(f"{PLACED_BY}.object_mapping.concept", "is Order, which neither is Customer, the "
          "concept of the role it fills, nor extends it or is extended by it")],
    ),
    (
        [("{concept: Customer, expression", "{concept: VIP, expression")],
        [],
    ),
    (
        [("relationship: shipped", "relationship: delivered")],
        [(f"{PLACED_BY}.children[0] (delivered).relationship", "names delivered, whose roles "
          "(Order, Product, Date) don't extend those of the link mapping above it (Order, "
          "Customer)")],
    ),
    # Fields
    (
        [("orders.customer_id}", "orders.customer}")],
        [(f"{PLACED_BY}.object_mapping.expression", "names orders.customer, but orders has no "
          "field customer")],
    ),
    (
        [("line_items.sku}", "stores.sku}")],
        [(f"{PRODUCT_SKU}.expression", "names stores.sku, but the semantic model has no dataset "
          "stores")],
    ),
    (
        [("orders.customer_id}", "ORDERS.CUSTOMER_ID}"), ("line_items.sku}", "line_items.qty}"),
         ("line_items.maker_id}", "'\"LINE_ITEMS\".\"odd name\"'}")],
        [],
    ),
    (
        [("orders.customer_id}", "'\"orders\".customer_id'}")],
        [(f"{PLACED_BY}.object_mapping.expression", 'names "orders".customer_id, but the '
          'semantic model has no dataset "orders"')],
    ),
    (
        [("line_items.sku}", "'line_items.\"Qty\"'}")],
        [(f"{PRODUCT_SKU}.expression", 'names line_items."Qty", but line_items has no field '
          '"Qty"')],
    ),
    (
        [("line_items.sku}", "\"line_items.sku || 'a.b' /* c.d */\"}"),
         ("line_items.maker_id}", "'(SELECT MAX(x.y) FROM other x)'}")],
        [],
    ),
    (
        [("line_items.sku}", "'-- nothing'}")],
        [(f"{PRODUCT_SKU}.expression", "holds no expression, only whitespace, comments or "
          "semicolons")],
    ),
]


@pytest.mark.parametrize("changes, expected", MAPPING_CASES)
def test_mapping_rules(changes, expected, shop_files):
    path = shop_files(*changes)
    if expected:
        assert problems(path) == expected
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ec.read_ossie(path)


def test_mapping_references_that_lead_nowhere(shop_files, tmp_path):
    path = shop_files(("iri: shop.yaml", "iri: missing.yaml"))
    assert problems(path) == [
        ("semantic_model_ref.iri", f"names {tmp_path / 'missing.yaml'}, which doesn't exist")
    ]
    (tmp_path / "folder").mkdir()
    path = shop_files(("iri: shop.yaml", "iri: folder"))
    assert problems(path) == [
        ("semantic_model_ref.iri", f"names {tmp_path / 'folder'}, which isn't a file")
    ]
    (tmp_path / "bad.yaml").write_text("name: [unclosed\n", encoding="utf-8")
    path = shop_files(("iri: shop.yaml", "iri: bad.yaml"))
    [(at, message)] = problems(path)
    assert at == "semantic_model_ref.iri"
    assert message.startswith(f"names {tmp_path / 'bad.yaml'}, which can't be read: ")
    # A path with a Windows drive is a path, not a URL with a one-letter scheme
    for iri in ("C:/nowhere/shop.yaml", "C:\\nowhere\\shop.yaml"):
        [(at, message)] = problems(shop_files(("iri: shop.yaml", f"iri: '{iri}'")))
        assert at == "semantic_model_ref.iri"
        assert message.endswith("which doesn't exist")


def test_mapping_references_to_the_wrong_document(shop_files, tmp_path):
    path = shop_files(("name: shop, iri: shop.yaml", "name: shop, iri: shop_concepts.yaml"))
    assert problems(path) == [
        ("semantic_model_ref.name", "is 'shop', but the document at shop_concepts.yaml is named "
         "'shop_concepts'"),
        ("semantic_model_ref.iri", f"names {tmp_path / 'shop_concepts.yaml'}, which holds an Ossie "
         "ontology, not a semantic model, so the fields the mapping's expressions name aren't "
         "checked against a semantic model"),
    ]
    path = shop_files(("name: shop_concepts", "name: concepts"))
    assert problems(path) == [
        ("ontology_ref.name", "is 'concepts', but the document at shop_concepts.yaml is named "
         "'shop_concepts'")
    ]
    (tmp_path / "shop.yaml").write_text(SHOP_MODEL.replace("    source: shop.public.orders\n", ""),
                                        encoding="utf-8")
    [(at, message)] = problems(shop_files())
    assert at == "semantic_model_ref.iri"
    assert message == (
        f"names {tmp_path / 'shop.yaml'}, which isn't a valid semantic model (1 problem, the first "
        "datasets[0] (orders): needs source), so the fields the mapping's expressions name aren't "
        "checked against a semantic model"
    )


def test_mapping_references_by_absolute_and_encoded_paths(shop_files, tmp_path):
    (tmp_path / "the shop.yaml").write_text(SHOP_MODEL, encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ec.read_ossie(shop_files(("iri: shop.yaml", "iri: the%20shop.yaml")))
        ec.read_ossie(shop_files(("iri: shop.yaml", f"iri: '{tmp_path / 'shop.yaml'}'")))


def test_mapping_references_that_cant_be_followed(shop_files):
    path = shop_files(("{name: shop_concepts, iri: shop_concepts.yaml}", "{name: shop_concepts}"),
                      ("iri: shop.yaml", "iri: 'https://example.org/shop.yaml'"),
                      ("placed_by", "made_by"), ("orders.customer_id}", "orders.customer}"))
    message = notes(path, "mapping")
    assert message == (
        "The Ossie mapping is valid, but:\n"
        "ontology_ref: has no iri, so the concepts and relationships the mapping names aren't "
        "checked against an ontology\n"
        "semantic_model_ref.iri: is a URL, which isn't followed, so the fields the mapping's "
        "expressions name aren't checked against a semantic model"
    )
    # A mapping read from text has no folder to follow a relative path from
    text = path.read_text(encoding="utf-8").replace("{name: shop_concepts}",
                                                    "{name: shop_concepts, iri: o.yaml}")
    assert "ontology_ref.iri: is a relative path, and the mapping wasn't read from a file to " \
        "resolve it against" in notes(text, "mapping")
    # The checks that need neither document still run
    assert problems(text.replace("expression: customers.customer_id", "expression: ' '")) == [
        ("concept_mappings[0] (Customer).object_mappings[0].expression",
         "holds no expression, only whitespace, comments or semicolons")
    ]


# =============================================================================
# Reading
# =============================================================================


def test_yaml_is_read_as_yaml_1_2(tmp_path):
    model = shop()
    model["datasets"][3]["fields"][1]["description"] = "x"
    text = (
        json.dumps(model)
        .replace('"description": "x"', '"description": no, "label": 2024-01-01')
    )
    path = tmp_path / "shop.yaml"
    path.write_text(text, encoding="utf-8")
    region = ec.read_ossie(path)["datasets"][3]["fields"][1]
    assert region["description"] == "no"
    assert region["label"] == "2024-01-01"


def test_json_files(tmp_path):
    path = tmp_path / "shop.json"
    path.write_text("\ufeff" + json.dumps(shop()), encoding="utf-8")
    assert ec.read_ossie(path) == shop()
    path.write_text('{"name": "a", "name": "b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="has the key 'name' twice"):
        ec.read_ossie(path)
    path.write_text('{"name": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="NaN, which isn't a JSON number"):
        ec.read_ossie(str(path))


def test_bad_sources(tmp_path):
    with pytest.raises(TypeError, match="must be a dict or a string or a path; got list"):
        ec.read_ossie([shop()])
    with pytest.raises(FileNotFoundError):
        ec.read_ossie(tmp_path / "missing.yaml")
    with pytest.raises(ValueError):
        ec.read_ossie("name: [unclosed\n")
    assert problems("- a list\n") == [("", "must be an object, not a list")]


# =============================================================================
# The graph
# =============================================================================


def test_from_ossie_graph():
    model = shop()
    model["relationships"][2]["cardinality"] = "OneToOne"
    graph = ec.from_ossie(model)
    assert graph.is_directed()
    assert graph.get_graph_name() == "shop"
    assert ec.from_ossie(model, graph_name="other").get_graph_name() == "other"
    assert graph.count_nodes() == 4 and graph.count_edges() == 3
    orders = graph.get_node("orders").attributes
    assert orders["source"] == "shop.public.orders"
    assert orders["primary_key"] == ["order_id"]
    assert orders["fields"] == model["datasets"][1]["fields"]
    edges = graph.get_edge_df(labels=True)
    assert edges["source"].to_list() == ["order_lines", "order_lines", "orders"]
    assert edges["target"].to_list() == ["orders", "products", "customers"]
    assert edges["name"].to_list() == [r["name"] for r in model["relationships"]]
    assert edges["cardinality"].to_list() == ["ManyToOne", "ManyToOne", "OneToOne"]


def test_from_ossie_table_sources():
    model = ec.read_ossie(EXAMPLES / "dataset_sources.yaml")
    graph = ec.from_ossie(EXAMPLES / "dataset_sources.yaml")
    for ds in model["datasets"]:
        attrs = graph.get_node(ds["name"]).attributes
        if isinstance(ds["source"], dict):
            assert attrs["source_identifier"] == ds["source"]["identifier"]
            assert "source" not in attrs
        else:
            assert attrs["source"] == ds["source"]
            assert "source_identifier" not in attrs
    assert ec.to_ossie(graph, model=model) == model


def test_from_ossie_checks():
    model = shop()
    model["relationships"][0]["to"] = "nowhere"
    with pytest.raises(ec.OssieError, match="'nowhere' isn't a dataset of the model"):
        ec.from_ossie(model)


# =============================================================================
# The ontology graph
# =============================================================================


def links(graph):
    """Each edge of a graph, as its ends' labels and its attributes."""
    label = graph.get_label_from_id
    out = []
    for edge_id in graph.get_edge_ids(limit=None):
        edge = graph.get_edge(edge_id)
        out.append((label(edge.source), label(edge.target), edge.attributes))
    return out


def test_ontology_graph():
    graph = ec.from_ossie(SHOP_ONTOLOGY)
    assert graph.is_directed()
    assert graph.get_graph_name() == "shop_concepts"
    assert ec.from_ossie(SHOP_ONTOLOGY, graph_name="other").get_graph_name() == "other"
    nodes = graph.get_node_df()
    assert nodes["label"].to_list() == [
        "CustomerId", "Customer", "VIP", "Product", "Order", "Integer"
    ]
    assert nodes["type"].to_list() == [
        ["Concept", "ValueType"], *[["Concept", "EntityType"]] * 4, ["Concept", "ValueType"]
    ]
    # Only the built-in concept an edge leads to is a node
    assert nodes["built_in"].to_list() == [None] * 5 + [True]
    assert [(source, target, attrs["rel"]) for source, target, attrs in links(graph)] == [
        ("CustomerId", "Integer", "EXTENDS"),
        ("VIP", "Customer", "EXTENDS"),
        ("Product", "Customer", "maker"),
        ("Order", "Customer", "placed_by"),
        ("Order", "Customer", "shipped"),
        ("Order", "Product", "delivered"),
    ]


def test_ontology_graph_attributes():
    ontology = ec.read_ossie(SHOP_ONTOLOGY)
    graph = ec.from_ossie(ontology)
    order = graph.get_node("Order").attributes
    assert order == {
        "type": ["Concept", "EntityType"],
        "identify_by": ["number"],
        "requires": ["Order.number > 0"],
        "relationships": [ontology["concepts"][4]["relationships"][0]],
    }
    assert graph.get_node("Customer").attributes["iri"] == "ex:Customer"
    assert [r["name"] for r in graph.get_node("Product").attributes["relationships"]] == ["sku"]
    assert "relationships" not in graph.get_node("VIP").attributes
    assert graph.get_node("Integer").attributes == {
        "type": ["Concept", "ValueType"], "built_in": True
    }
    edges = {attrs["rel"]: attrs for _, _, attrs in links(graph)}
    assert edges["placed_by"] == {
        "rel": "placed_by",
        "verbalizes": ["{Order} was placed by {Customer}"],
        "roles": [{"concept": "Customer"}],
        "multiplicity": "ManyToOne",
    }
    assert edges["shipped"]["roles"] == [{"concept": "Customer"}, {"concept": "Date"}]
    assert edges["EXTENDS"] == {"rel": "EXTENDS"}


def test_ontology_graph_reified_relationships():
    text = concepts((
        "  - name: Order\n",
        "  - name: Store\n"
        "    type: EntityType\n"
        "    relationships:\n"
        "      - name: sold\n"
        "        verbalizes: ['{Store} sold {Product} to {Customer} on {Date}']\n"
        "        roles:\n"
        "          - {concept: Product}\n"
        "          - {concept: Customer, name: buyer, annotations: {k: v}}\n"
        "          - {concept: Date}\n"
        "        multiplicity: ManyToOne\n"
        "  - name: Order\n",
    ))
    ontology = ec.read_ossie(text)
    graph = ec.from_ossie(text)
    sold = ontology["concepts"][4]["relationships"][0]
    assert graph.get_node_df()["label"].to_list()[-1] == "Store.sold"
    assert graph.get_node("Store.sold").attributes == {
        "type": ["Relationship"],
        "concept": "Store",
        "name": "sold",
        "verbalizes": sold["verbalizes"],
        "roles": sold["roles"],
        "multiplicity": "ManyToOne",
    }
    assert "relationships" not in graph.get_node("Store").attributes
    roles = [(s, t, a) for s, t, a in links(graph) if a["rel"] == "ROLE"]
    assert roles == [
        ("Store.sold", "Store", {"rel": "ROLE", "position": 0}),
        ("Store.sold", "Product", {"rel": "ROLE", "position": 1}),
        ("Store.sold", "Customer",
         {"rel": "ROLE", "position": 2, "name": "buyer", "annotations": {"k": "v"}}),
    ]
    found = graph.match(
        "MATCH (r:Relationship)-[e:ROLE]->(c:EntityType) WHERE e.position > 0 "
        "RETURN c.name AS concept ORDER BY e.position"
    )
    assert found["concept"].to_list() == ["Product", "Customer"]


def test_ontology_graph_edge_cases():
    text = concepts(
        # A unary relationship and one whose roles are all value types stay on the node
        ("        multiplicity: ManyToOne",
         "        multiplicity: ManyToOne\n"
         "      - {name: late, verbalizes: ['{Order} is late']}\n"
         "      - name: weighed\n"
         "        verbalizes: ['{Order} weighed {Float} on {Date}']\n"
         "        roles: [{concept: Float}, {concept: Date}]\n"
         "      - {name: for_anyone, verbalizes: ['{Order} is for {Any}'], "
         "roles: [{concept: Any}]}\n"
         "      - {name: replaces, verbalizes: ['{Order} replaces {Order}'], "
         "roles: [{concept: Order, name: original}]}"),
        # A value type with an entity role, and a built-in declared again
        ("    extends: [Integer]\n",
         "    extends: [Integer]\n"
         "    relationships:\n"
         "      - {name: issued_by, verbalizes: ['{CustomerId} is issued by {VIP}'], "
         "roles: [{concept: VIP}]}\n"
         "  - {name: Integer, type: ValueType}\n"),
    )
    graph = ec.from_ossie(text)
    order = graph.get_node("Order").attributes
    assert [r["name"] for r in order["relationships"]] == ["number", "late", "weighed"]
    edges = [(s, t, a["rel"]) for s, t, a in links(graph)]
    assert ("CustomerId", "VIP", "issued_by") in edges
    assert ("Order", "Any", "for_anyone") in edges
    assert ("Order", "Order", "replaces") in edges
    labels = graph.get_node_df()["label"].to_list()
    assert labels.count("Integer") == 1
    assert labels[-1] == "Any"
    assert graph.get_node("Any").attributes == {"type": ["Concept", "EntityType"],
                                                "built_in": True}
    assert graph.get_node("Integer").attributes == {"type": ["Concept", "ValueType"],
                                                    "built_in": True}


@pytest.mark.parametrize("path", ONTOLOGY_FILES, ids=lambda p: p.name)
def test_ontology_graph_holds_every_concept_and_relationship(path):
    ontology = ec.read_ossie(path)
    graph = ec.from_ossie(path)
    names = {concept["name"] for concept in ontology["concepts"]}
    nodes = {row["label"]: row for row in graph.get_node_df().to_dicts()}
    assert names <= set(nodes)
    held, edges = [], []
    for label, row in nodes.items():
        if label not in names:
            assert row.get("built_in") or row["type"] == ["Relationship"]
        held += [(label, r["name"]) for r in row.get("relationships") or []]
    for source, _, attrs in links(graph):
        if attrs["rel"] == "ROLE":
            if attrs["position"] == 0:
                edges.append(tuple(source.split(".", 1)))
        elif attrs["rel"] != "EXTENDS":
            edges.append((source, attrs["rel"]))
    declared = [(concept["name"], relationship["name"]) for concept in ontology["concepts"]
                for relationship in concept.get("relationships", [])]
    assert sorted(held + edges) == sorted(declared)
    extends = [(s, t) for s, t, a in links(graph) if a["rel"] == "EXTENDS"]
    assert extends == [(concept["name"], parent) for concept in ontology["concepts"]
                       for parent in concept.get("extends", [])]


def test_ontology_graph_of_an_ontology_with_mappings():
    graph = ec.from_ossie(EXAMPLES / "flights.yaml")
    assert graph.count_nodes() == ec.from_ossie(EXAMPLES / "flights.ontology.yaml").count_nodes()
    assert "ontology_mappings" not in graph.get_node_df().columns


def test_ontology_graph_checks():
    with pytest.raises(ec.OssieError, match=f"'Client' {UNKNOWN}"):
        ec.from_ossie(concepts(("extends: [Customer]", "extends: [Client]")))


@pytest.mark.parametrize("path", MODEL_FILES, ids=lambda p: p.name)
def test_round_trip(path):
    model = ec.read_ossie(path)
    graph = ec.from_ossie(path)
    assert ec.to_ossie(graph, model=model) == normalized(model)


def test_round_trip_embedded():
    for model in embedded_models():
        assert ec.to_ossie(ec.from_ossie(model), model=model) == normalized(model)


@pytest.mark.parametrize("suffix", [".yaml", ".json"])
def test_to_ossie_files(tmp_path, suffix, validator):
    model = ec.read_ossie(EXAMPLES / "tpcds_semantic_model.yaml")
    path = tmp_path / f"model{suffix}"
    written = ec.to_ossie(ec.from_ossie(model), model=model, filepath=path)
    assert validator.is_valid(written)
    assert ec.read_ossie(path) == written == normalized(model)


def test_to_ossie_yaml_reads_the_same_in_yaml_1_1(tmp_path):
    yaml = pytest.importorskip("yaml")
    hazards = ["no", "Yes", "on", "OFF", "y", "~", "null", "2024-01-01", "1_000", "1:20", "010",
               "0x1f", "1e3", ".inf", "-.Inf", ".nan", "=", "<<", "12:30:00", "+1"]
    model = shop()
    model["datasets"][3]["fields"] = [field("customer_id")] + [
        {**field(f"f{i}", text), "description": text, "label": text}
        for i, text in enumerate(hazards)
    ]
    model["nonportable_extensions"] = [
        {"vendor_name": "acme", "data": {text: text for text in hazards}}
    ]
    path = tmp_path / "shop.yaml"
    written = ec.to_ossie(ec.from_ossie(model), model=model, filepath=path)
    text = path.read_text(encoding="utf-8")
    assert "edgecase-" not in text
    assert yaml.safe_load(text) == written
    assert yaml12.parse_yaml(text) == written
    assert ec.read_ossie(path) == written


def test_to_ossie_from_a_new_graph():
    graph = ec.Graph(directed=True, graph_name="shop")
    graph.add_node("orders", source="orders", fields=[field("order_id"), field("customer_id")],
                   community=3)
    graph.add_node("customers", source_identifier=["shop", "customers"],
                   primary_key=["customer_id"], fields=[field("customer_id")])
    graph.add_edge("orders", "customers", name="placed_by", from_columns=["customer_id"],
                   to_columns=["customer_id"], weight_note="dropped")
    model = ec.to_ossie(graph)
    assert model == {
        "version": "0.3.0.dev0",
        "name": "shop",
        "datasets": [
            {"name": "orders", "source": "orders",
             "fields": [field("order_id"), field("customer_id")]},
            {"name": "customers", "source": {"kind": "table", "identifier": ["shop", "customers"]},
             "primary_key": ["customer_id"], "fields": [field("customer_id")]},
        ],
        "relationships": [
            {"name": "placed_by", "from": "orders", "to": "customers",
             "from_columns": ["customer_id"], "to_columns": ["customer_id"]},
        ],
    }
    assert list(model) == ["version", "name", "datasets", "relationships"]
    assert list(ec.to_ossie(graph, model={"name": "renamed"})) == list(model)
    assert ec.to_ossie(graph, model={"name": "renamed"})["name"] == "renamed"


def test_to_ossie_model_properties():
    model = shop()
    model["description"] = "A shop"
    model["ai_context"] = {"synonyms": ["store"]}
    model["nonportable_extensions"] = [{"vendor_name": "acme", "data": {"x": 1}}]
    graph = ec.from_ossie(model)
    out = ec.to_ossie(graph, model=model)
    assert list(out) == ["version", "name", "description", "ai_context", "datasets",
                         "relationships", "metrics", "nonportable_extensions"]
    assert out["metrics"] == model["metrics"]
    no_edges = ec.Graph(directed=True, graph_name="g")
    no_edges.add_node("orders", source="orders")
    assert "relationships" not in ec.to_ossie(no_edges)
    assert ec.to_ossie(no_edges, model={"relationships": []})["relationships"] == []


def test_to_ossie_needs_a_name_and_a_valid_graph():
    graph = ec.Graph(directed=True)
    graph.add_node("orders", source="orders")
    with pytest.raises(ValueError, match="The model needs a name"):
        ec.to_ossie(graph)
    graph.add_node("customers")
    with pytest.raises(ec.OssieError, match=r"datasets\[1\] \(customers\): needs source"):
        ec.to_ossie(graph, model={"name": "shop"})


def test_to_ossie_writes_nothing_when_invalid(tmp_path):
    graph = ec.from_ossie(shop())
    graph.add_edge("orders", "products", name="bad", from_columns=["sku"], to_columns=["sku"])
    path = tmp_path / "shop.yaml"
    with pytest.raises(ec.OssieError) as info:
        ec.to_ossie(graph, filepath=path)
    assert info.value.problems == [
        ("relationships[3] (bad).from_columns[0]", "'sku' isn't a field of orders"),
        ("relationships[3] (bad).to_columns[0]", "'sku' isn't a field of products"),
    ]
    assert not path.exists()


# =============================================================================
# Writing
# =============================================================================


@pytest.mark.parametrize("suffix", [".yaml", ".json"])
@pytest.mark.parametrize("name", ["minimal.yaml", "flights.ontology.yaml", "flights.yaml"])
def test_write_ossie_round_trips(tmp_path, name, suffix):
    document = yaml12.read_yaml(str(EXAMPLES / name))
    path = tmp_path / f"out{suffix}"
    assert ec.write_ossie(document, path) is None
    assert ec.read_ossie(path) == document
    if suffix == ".json":
        assert json.loads(path.read_text(encoding="utf-8")) == document


def test_write_ossie_writes_a_mapping_beside_its_documents(shop_files, tmp_path):
    mapping = ec.read_ossie(shop_files())
    ec.write_ossie(mapping, str(tmp_path / "copy.yaml"))
    assert ec.read_ossie(tmp_path / "copy.yaml") == mapping
    # Elsewhere, the paths the mapping names lead nowhere
    (tmp_path / "elsewhere").mkdir()
    path = tmp_path / "elsewhere" / "copy.yaml"
    with pytest.raises(ec.OssieError) as info:
        ec.write_ossie(mapping, path)
    assert [at for at, _ in info.value.problems] == ["ontology_ref.iri", "semantic_model_ref.iri"]
    assert not path.exists()


def test_write_ossie_writes_nothing_when_invalid(tmp_path):
    ontology = ec.read_ossie(SHOP_ONTOLOGY)
    ontology["concepts"][2]["extends"] = ["Client"]
    path = tmp_path / "shop_concepts.yaml"
    with pytest.raises(ec.OssieError) as info:
        ec.write_ossie(ontology, path)
    assert info.value.problems == [("concepts[2] (VIP).extends[0]", f"'Client' {UNKNOWN}")]
    assert not path.exists()
    with pytest.raises(ec.OssieError, match="needs datasets"):
        ec.write_ossie({"version": "0.3.0.dev0", "name": "x"}, path)


def test_ossie_error_is_a_value_error():
    error = ec.OssieError([("", "is wrong"), ("datasets", "must not be empty")])
    assert isinstance(error, ValueError)
    assert str(error) == "The document is wrong\ndatasets: must not be empty"
