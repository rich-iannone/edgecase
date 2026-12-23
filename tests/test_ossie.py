"""Tests for read_ossie(), from_ossie() and to_ossie(), on the models vendored from Apache Ossie
(tests/data/ossie) and on small models made to break one rule at a time."""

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


def problems(model):
    with pytest.raises(ec.OssieError) as info:
        ec.read_ossie(model)
    return info.value.problems


def notes(model):
    with pytest.warns(UserWarning, match="The Ossie semantic model is valid, but") as record:
        ec.read_ossie(model)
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
def test_ontologies_and_mappings_are_turned_down(path):
    kind = "ontology" if path in ONTOLOGY_FILES else "mapping"
    with pytest.raises(ec.OssieError, match=f"is an Ossie {kind} .* not a semantic model") as info:
        ec.read_ossie(path)
    assert str(info.value).startswith("The document is")
    assert info.value.problems[0][0] == ""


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


def test_ossie_error_is_a_value_error():
    error = ec.OssieError([("", "is wrong"), ("datasets", "must not be empty")])
    assert isinstance(error, ValueError)
    assert str(error) == "The document is wrong\ndatasets: must not be empty"
