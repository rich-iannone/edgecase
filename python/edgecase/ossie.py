"""
Apache Ossie documents: reading, checking and writing them, and going between semantic models and
graphs.

An Ossie semantic model describes the datasets of a database (tables, views or queries), the
fields and metrics defined on them, and the relationships that join them; an ontology describes
the concepts of a domain and the relationships among them, and a mapping how a model's datasets
hold an ontology's concepts. `read_ossie()` reads any of the three from YAML or JSON and checks
it against its specification, version 0.3.0.dev0: the structure its JSON Schema describes, then
the rules the schema can't express (for a model, unique names, keys and relationship columns
that name declared fields, matching column counts; for an ontology, declared concepts, sound
`extends` and identifiers; for a mapping, the concepts, relationships and fields it names, in the
ontology and the model it references). `write_ossie()` writes one out once it passes.
`from_ossie()` reads a model into a directed graph of its datasets and relationships, the graph a
query engine walks to join them, or an ontology into a graph of its concepts, and `to_ossie()`
writes a graph of datasets back out as a model. The model graph's `join_steps()`,
`join_paths()`, `join_path()`, `check_reachability()`, `join_tree()` and
`audit_semantic_model()` methods, which call the functions at the end of this module, follow the
paths of the specification's wide table interface (Layer 3). The ontology graph's
`supertypes()`, `subtypes()` and `concept_hierarchy()` follow its `EXTENDS` edges, and
`audit_ontology()` reads the ontology back from it to find the likely mistakes that its
specification allows. `materialize()` follows a mapping over the tables of a model's datasets to
build the instance graph: the objects of the ontology's concepts, and the links between them.

Expressions (a field's or metric's SQL, an ontology's rules) are kept as they are, and not parsed
or checked; `check_reachability()` and `join_tree()` only scan a filter's or a model-scoped
metric's for the `dataset.field` references that name the datasets it reads, and `read_ossie()`
a mapping's for the fields it names. `materialize()` evaluates a mapping's, as Polars expressions
that `edgecase.ossie_sql` compiles from their SQL.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import secrets
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Callable, Literal, NamedTuple, Optional, Union
from urllib.parse import unquote, urlsplit

import polars as pl
import yaml12

from edgecase._arguments import check_module, user_stacklevel
from edgecase.cypher import labels_of
from edgecase.errors import JoinPathError, NodeNotFoundError, OssieError
from edgecase.graph import Graph, _cypher_name, _schema_example
from edgecase.io import _build_graph, _code, _edges_of, _nodes_of
from edgecase.ossie_sql import compile_expression

__all__ = ["read_ossie", "write_ossie", "from_ossie", "to_ossie", "materialize"]

VERSION = "0.3.0.dev0"

_Check = Callable[[Any, str, list], None]


# =============================================================================
# Structure: what the JSON Schema of the core specification checks
# =============================================================================


def _what(value: Any) -> str:
    """How a problem names the type of a value that has the wrong one."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "a boolean"
    if isinstance(value, (int, float)):
        return "a number"
    if isinstance(value, str):
        return "a string"
    if isinstance(value, list):
        return "a list"
    if isinstance(value, dict):
        return "an object"
    if isinstance(value, yaml12.Yaml):
        return f"a value tagged {value.tag}"
    return f"a {type(value).__name__}"


def _short(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 40 else text[:37] + "..."


def _key(path: str, key: Any) -> str:
    key = key if isinstance(key, str) else repr(key)
    return f"{path}.{key}" if path else key


def _item(path: str, index: int, value: Any) -> str:
    """`datasets[2] (store_sales)`: a list item's path, with its name when it has one, or else
    the concept or the relationship it maps."""
    name = None
    if isinstance(value, dict):
        name = next(
            (value[key] for key in ("name", "concept", "relationship")
             if isinstance(value.get(key), str) and value[key]),
            None,
        )
    return f"{path}[{index}]" + (f" ({name})" if name else "")


def _string(min_length: int = 0) -> _Check:
    def check(value: Any, path: str, out: list) -> None:
        if not isinstance(value, str):
            out.append((path, f"must be a string, not {_what(value)}"))
        elif len(value) < min_length:
            out.append((path, "must not be empty"))

    return check


def _boolean(value: Any, path: str, out: list) -> None:
    if not isinstance(value, bool):
        out.append((path, f"must be true or false, not {_what(value)}"))


def _enum(*values: str) -> _Check:
    def check(value: Any, path: str, out: list) -> None:
        if not isinstance(value, str) or value not in values:
            out.append((path, f"must be one of {', '.join(values)}, not {_short(value)}"))

    return check


def _array(item: _Check, min_items: int = 0, unique: bool = False) -> _Check:
    def check(value: Any, path: str, out: list) -> None:
        if not isinstance(value, list):
            out.append((path, f"must be a list, not {_what(value)}"))
            return
        if len(value) < min_items:
            out.append((path, "must not be empty"))
        if unique:
            seen: list = []
            for entry in value:
                if entry in seen:
                    out.append((path, f"names {_short(entry)} more than once"))
                    break
                seen.append(entry)
        for index, entry in enumerate(value):
            item(entry, _item(path, index, value=entry), out)

    return check


def _object(
    properties: dict[str, _Check],
    required: tuple[str, ...] = (),
    extra: bool = False,
    hints: Optional[dict[str, str]] = None,
) -> _Check:
    """An object with these properties, these of them required, and others only if `extra`.
    `hints` explains a property that isn't allowed, as one an earlier version had."""

    def check(value: Any, path: str, out: list) -> None:
        if not isinstance(value, dict):
            out.append((path, f"must be an object, not {_what(value)}"))
            return
        for key in required:
            if key not in value:
                out.append((path, f"needs {key}"))
        for key, entry in value.items():
            if key in properties:
                properties[key](entry, _key(path, key), out)
            elif not extra:
                hint = (hints or {}).get(key) if isinstance(key, str) else None
                out.append((_key(path, key), hint or "isn't a property it can have"))

    return check


def _json_value(value: Any, path: str, out: list, active: tuple = ()) -> None:
    """A problem for each value under `value` that JSON can't represent."""
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            out.append((path, f"{value} isn't a JSON number"))
        return
    if isinstance(value, (dict, list)):
        if id(value) in active:
            out.append((path, "contains itself, which JSON can't represent"))
            return
        inner = (*active, id(value))
        if isinstance(value, dict):
            for key, entry in value.items():
                if not isinstance(key, str):
                    out.append((_key(path, key), "has a key that isn't a string"))
                _json_value(entry, _key(path, key), out, inner)
        else:
            for index, entry in enumerate(value):
                _json_value(entry, f"{path}[{index}]", out, inner)
        return
    out.append((path, f"is {_what(value)}, which isn't a JSON value"))


def _finite(value: Any, path: str, out: list, active: tuple = ()) -> None:
    """A problem for each non-finite float under `value` (an `ai_context`, which may hold other
    values JSON can't represent)."""
    if isinstance(value, float) and not math.isfinite(value):
        out.append((path, f"{value} isn't a JSON number"))
    elif isinstance(value, (dict, list)) and id(value) not in active:
        inner = (*active, id(value))
        entries = value.items() if isinstance(value, dict) else enumerate(value)
        for key, entry in entries:
            _finite(entry, _key(path, key) if isinstance(value, dict) else f"{path}[{key}]",
                    out, inner)


def _json_object(value: Any, path: str, out: list) -> None:
    if isinstance(value, str):
        out.append((path, "must be an object, not a JSON-encoded string as in Ossie 0.1.1"))
    elif not isinstance(value, dict):
        out.append((path, f"must be an object, not {_what(value)}"))
    else:
        _json_value(value, path, out)


_AI_CONTEXT_OBJECT = _object(
    {
        "instructions": _string(),
        "synonyms": _array(_string()),
        "examples": _array(_string()),
    },
    extra=True,
)


def _ai_context(value: Any, path: str, out: list) -> None:
    if isinstance(value, dict):
        _AI_CONTEXT_OBJECT(value, path, out)
        _finite(value, path, out)
    elif not isinstance(value, str):
        out.append((path, f"must be a string or an object, not {_what(value)}"))


_TABLE_SOURCE = _object(
    {"kind": _enum("table"), "identifier": _array(_string(1), min_items=1)},
    required=("kind", "identifier"),
)


def _source(value: Any, path: str, out: list) -> None:
    if isinstance(value, str):
        _string(1)(value, path, out)
    elif not isinstance(value, dict):
        out.append((path, f"must be a string or an object, not {_what(value)}"))
    elif "kind" not in value:
        out.append((path, "needs kind"))
    elif value["kind"] != "table":
        out.append((_key(path, "kind"), f"must be table, the one kind of source Ossie has, not "
                                       f"{_short(value['kind'])}"))
    else:
        _TABLE_SOURCE(value, path, out)


_EXTENSIONS = _array(
    _object({"vendor_name": _string(1), "data": _json_object}, required=("vendor_name", "data"))
)
_RENAMED = {"custom_extensions": "was renamed nonportable_extensions in Ossie 0.3.0.dev0"}
_DATATYPE = _enum(
    "String", "Integer", "Decimal", "Float", "Boolean", "Date", "Time", "DateTime", "DateTimeTz",
    "Opaque",
)
_EXPRESSION_OBJECT = _object(
    {
        "sql": _string(1),
        "nonportable_dialects": _array(
            _object(
                {"dialect": _string(1), "expression": _string(1)},
                required=("dialect", "expression"),
            ),
            min_items=1,
        ),
    },
    hints={"dialects": "was renamed nonportable_dialects in Ossie 0.3.0.dev0"},
)


def _expression(value: Any, path: str, out: list) -> None:
    _EXPRESSION_OBJECT(value, path, out)
    if isinstance(value, dict) and "sql" not in value and "nonportable_dialects" not in value:
        out.append((path, "needs sql or nonportable_dialects"))


_GROUP_LABELS = _array(_string())
_FIELD = _object(
    {
        "name": _string(1),
        "expression": _expression,
        "dimension": _object({"is_time": _boolean}),
        "label": _string(),
        "display_name": _string(),
        "description": _string(),
        "datatype": _DATATYPE,
        "ai_context": _ai_context,
        "extended_metadata": _object(
            {
                "default_aggregation": _enum(
                    "sum", "avg", "min", "max", "count", "count_distinct", "median", "stddev",
                    "variance", "none",
                ),
                "default_time_granularity": _enum(
                    "day", "week", "month", "quarter", "year", "auto"
                ),
                "hidden": _boolean,
                "group_labels": _GROUP_LABELS,
            }
        ),
        "nonportable_extensions": _EXTENSIONS,
    },
    required=("name", "expression"),
    hints=_RENAMED,
)
_METRIC = _object(
    {
        "name": _string(1),
        "expression": _expression,
        "display_name": _string(),
        "description": _string(),
        "datatype": _DATATYPE,
        "ai_context": _ai_context,
        "extended_metadata": _object(
            {
                "desired_direction": _enum("higher_is_better", "lower_is_better", "neutral"),
                "hidden": _boolean,
                "group_labels": _GROUP_LABELS,
            }
        ),
        "nonportable_extensions": _EXTENSIONS,
    },
    required=("name", "expression"),
    hints=_RENAMED,
)
_KEY = _array(_string(), min_items=1, unique=True)
_DATASET = _object(
    {
        "name": _string(1),
        "source": _source,
        "primary_key": _KEY,
        "unique_keys": _array(_KEY, min_items=1),
        "description": _string(),
        "ai_context": _ai_context,
        "fields": _array(_FIELD),
        "metrics": _array(_METRIC),
        "nonportable_extensions": _EXTENSIONS,
    },
    required=("name", "source"),
    hints=_RENAMED,
)
_RELATIONSHIP = _object(
    {
        "name": _string(1),
        "from": _string(1),
        "to": _string(1),
        "from_columns": _array(_string(), min_items=1),
        "to_columns": _array(_string(), min_items=1),
        "cardinality": _enum("ManyToOne", "OneToOne", "OneToMany"),
        "ai_context": _ai_context,
        "nonportable_extensions": _EXTENSIONS,
    },
    required=("name", "from", "to", "from_columns", "to_columns"),
    hints=_RENAMED,
)


def _version(value: Any, path: str, out: list) -> None:
    if value == VERSION and isinstance(value, str):
        return
    if value == "0.2.0.dev0":
        hint = f"; there's no 0.2.0 release, and its documents declare {VERSION}"
    elif isinstance(value, str) and value.startswith("0.1"):
        hint = f"; see the specification's version history for what changed in {VERSION}"
    else:
        hint = ""
    out.append((path, f"must be {VERSION}, the version read here, not {_short(value)}{hint}"))


_MODEL = _object(
    {
        "version": _version,
        "name": _string(1),
        "description": _string(),
        "ai_context": _ai_context,
        "datasets": _array(_DATASET, min_items=1),
        "relationships": _array(_RELATIONSHIP),
        "metrics": _array(_METRIC),
        "nonportable_extensions": _EXTENSIONS,
    },
    required=("version", "name", "datasets"),
    hints={
        **_RENAMED,
        "semantic_model": f"was removed in Ossie {VERSION}: a document holds one model, its "
        "properties at the root",
        "dialects": f"was removed from the root in Ossie {VERSION}",
        "vendors": f"was removed from the root in Ossie {VERSION}",
    },
)


def _any_of(check: _Check, *keys: str) -> _Check:
    """An object that `check` checks and that has at least one of `keys`."""

    def wrapped(value: Any, path: str, out: list) -> None:
        check(value, path, out)
        if isinstance(value, dict) and not any(key in value for key in keys):
            out.append((path, f"needs {' or '.join(keys)}"))

    return wrapped


def _values(item: _Check) -> _Check:
    """An object whose every value `item` checks, as `prefixes` is."""

    def check(value: Any, path: str, out: list) -> None:
        if not isinstance(value, dict):
            out.append((path, f"must be an object, not {_what(value)}"))
            return
        for key, entry in value.items():
            item(entry, _key(path, key), out)

    return check


# The ontology schema (ontology/ontology.json), and the mapping schema (ontology/mapping.json)
_EXPRESSIONS = _array(_string(1), unique=True)
_NAMES = _array(_string(1), unique=True)
_ANNOTATIONS = _object({}, extra=True)
_ROLE = _object(
    {"concept": _string(1), "name": _string(1), "annotations": _ANNOTATIONS},
    required=("concept",),
)
_ONTOLOGY_RELATIONSHIP = _object(
    {
        "name": _string(1),
        "description": _string(),
        "roles": _array(_ROLE),
        "multiplicity": _enum("ManyToOne", "OneToOne"),
        "derived_by": _EXPRESSIONS,
        "requires": _EXPRESSIONS,
        "verbalizes": _NAMES,
        "annotations": _ANNOTATIONS,
        "iri": _string(1),
    },
    required=("name", "verbalizes"),
)
_CONCEPT = _object(
    {
        "name": _string(1),
        "type": _enum("EntityType", "ValueType"),
        "description": _string(),
        "extends": _NAMES,
        "derived_by": _EXPRESSIONS,
        "identify_by": _NAMES,
        "requires": _EXPRESSIONS,
        "relationships": _array(_ONTOLOGY_RELATIONSHIP),
        "annotations": _ANNOTATIONS,
        "iri": _string(1),
    },
    required=("name", "type"),
)


def _referent_mapping(value: Any, path: str, out: list) -> None:
    _REFERENT_MAPPING(value, path, out)


def _link_mapping(value: Any, path: str, out: list) -> None:
    _LINK_MAPPING(value, path, out)


_REFERENT_MAPPINGS = _array(_referent_mapping, min_items=1)
_REFERENT_MAPPING = _any_of(
    _object(
        {
            "relationship": _string(1),
            "expression": _string(1),
            "referent_mappings": _REFERENT_MAPPINGS,
        },
        required=("relationship",),
    ),
    "expression", "referent_mappings",
)
_OBJECT_MAPPING = _any_of(
    _object(
        {"concept": _string(1), "referent_mappings": _REFERENT_MAPPINGS, "expression": _string(1)}
    ),
    "expression", "referent_mappings",
)
_LINK_MAPPING = _object(
    {
        "relationship": _string(1),
        "object_mapping": _OBJECT_MAPPING,
        "children": _array(_link_mapping),
    },
    required=("object_mapping",),
)
_CONCEPT_MAPPING = _any_of(
    _object(
        {
            "concept": _string(1),
            "object_mappings": _array(_OBJECT_MAPPING, min_items=1),
            "link_mappings": _array(_LINK_MAPPING, min_items=1),
        },
        required=("concept",),
    ),
    "object_mappings", "link_mappings",
)
_ONTOLOGY = _object(
    {
        "version": _version,
        "name": _string(1),
        "description": _string(),
        "ai_context": _ai_context,
        "requires": _EXPRESSIONS,
        "concepts": _array(_CONCEPT, min_items=1),
        "ontology_mappings": _array(
            _object(
                {
                    "name": _string(1),
                    "description": _string(),
                    "semantic_model": _MODEL,
                    "concept_mappings": _array(_CONCEPT_MAPPING),
                },
                required=("semantic_model", "concept_mappings"),
            )
        ),
        "annotations": _ANNOTATIONS,
        "prefixes": _values(_string(1)),
    },
    required=("version", "name", "concepts"),
)
_DOCUMENT_REFERENCE = _object({"name": _string(1), "iri": _string(1)}, required=("name",))
_MAPPING = _object(
    {
        "version": _version,
        "name": _string(1),
        "description": _string(),
        "ontology_ref": _DOCUMENT_REFERENCE,
        "semantic_model_ref": _DOCUMENT_REFERENCE,
        "concept_mappings": _array(_CONCEPT_MAPPING),
        "nonportable_extensions": _EXTENSIONS,
    },
    required=("version", "name", "ontology_ref", "semantic_model_ref", "concept_mappings"),
    hints=_RENAMED,
)

# The three kinds of document, each with its schema, the name it goes by and the root key that
# marks it
_DOCUMENTS = {
    "model": (_MODEL, "semantic model", "datasets"),
    "ontology": (_ONTOLOGY, "ontology", "concepts"),
    "mapping": (_MAPPING, "mapping", "concept_mappings"),
}


def _kind_of(document: Any) -> Optional[str]:
    """The kind of a document, told from its root keys as the reference validator tells it, or
    `None` if it has none of them."""
    if isinstance(document, dict):
        for kind, (_, _, key) in _DOCUMENTS.items():
            if key in document:
                return kind
        if "ontology_ref" in document or "semantic_model_ref" in document:
            return "mapping"
    return None


def _structure_problems(document: Any, kind: str = "model") -> list[tuple[str, str]]:
    """The problems the JSON Schema of the document's kind finds, as `(path, message)` pairs,
    with the values under `nonportable_extensions` data that JSON can't represent."""
    out: list[tuple[str, str]] = []
    _DOCUMENTS[kind][0](document, "", out)
    return out


# =============================================================================
# The rules that the schema can't express
# =============================================================================


def _repeats(items: list, path: str, what: str, out: list) -> None:
    """A problem for each named item that has the name of one before it."""
    first: dict[str, int] = {}
    for index, item in enumerate(items):
        earlier = first.setdefault(item["name"], index)
        if earlier != index:
            out.append((_item(path, index, item), f"has the same name as {what}[{earlier}]"))


def _fields_of(dataset: dict) -> dict[str, str]:
    """A dataset's field names by their case-folded forms (field names are matched without
    regard to case), the first spelling of each."""
    fields: dict[str, str] = {}
    for field in dataset.get("fields", []):
        fields.setdefault(field["name"].casefold(), field["name"])
    return fields


def _named_fields(names: list[str], dataset: dict, path: str, out: list) -> list[Optional[str]]:
    """The field each of `names` names in `dataset` (`None` for none, with a problem)."""
    fields = _fields_of(dataset)
    found = []
    for index, name in enumerate(names):
        field = fields.get(name.casefold())
        if field is None:
            out.append((f"{path}[{index}]", f"{name!r} isn't a field of {dataset['name']}"))
        found.append(field)
    return found


def _key_problems(dataset: dict, path: str, out: list, notes: list) -> None:
    keys = [(_key(path, "primary_key"), dataset["primary_key"])] if "primary_key" in dataset else []
    unique_keys = enumerate(dataset.get("unique_keys", []))
    keys += [(f"{path}.unique_keys[{i}]", key) for i, key in unique_keys]
    first: dict[frozenset, str] = {}
    for key_path, key in keys:
        fields = _named_fields(key, dataset, key_path, out)
        named = [field for field in fields if field is not None]
        repeated = sorted({field for field in named if named.count(field) > 1})
        for field in repeated:
            out.append((key_path, f"names field {field!r} more than once"))
        if repeated or len(named) < len(fields) or key_path.endswith("primary_key"):
            continue
        earlier = first.setdefault(frozenset(named), key_path)
        if earlier != key_path:
            notes.append((key_path, f"declares the same key as {earlier.rsplit('.', 1)[-1]}"))


# The sides of a relationship that are its "one" sides, by cardinality
_ONE_SIDES = {"ManyToOne": ("to",), "OneToMany": ("from",), "OneToOne": ("from", "to")}


def _covers_a_key(columns: list[str], dataset: dict) -> Optional[bool]:
    """Whether the fields `columns` name include all of a key of `dataset`; `None` when it
    declares no key that names only its fields."""
    fields = _fields_of(dataset)
    keys = [dataset.get("primary_key")] + list(dataset.get("unique_keys", []))
    usable = [
        {name.casefold() for name in key}
        for key in keys
        if key and all(name.casefold() in fields for name in key)
    ]
    if not usable:
        return None
    named = {name.casefold() for name in columns}
    return any(key <= named for key in usable)


def _relationship_problems(
    relationship: dict, path: str, datasets: dict[str, dict], out: list, notes: list
) -> None:
    ends = {}
    for side in ("from", "to"):
        name = relationship[side]
        if name not in datasets:
            out.append((_key(path, side), f"{name!r} isn't a dataset of the model"))
            continue
        columns = relationship[f"{side}_columns"]
        before = len(out)
        _named_fields(columns, datasets[name], _key(path, f"{side}_columns"), out)
        if len(out) == before:
            ends[side] = (name, columns)
    lengths = len(relationship["from_columns"]), len(relationship["to_columns"])
    if lengths[0] != lengths[1]:
        out.append((path, f"has {lengths[0]} from_columns and {lengths[1]} to_columns, which "
                          "must pair up one to one"))
    cardinality = relationship.get("cardinality", "ManyToOne")
    for side in _ONE_SIDES[cardinality]:
        if side in ends and _covers_a_key(ends[side][1], datasets[ends[side][0]]) is False:
            notes.append((_key(path, f"{side}_columns"), f"don't include a whole key of "
                          f"{ends[side][0]}, the one side of a {cardinality} relationship"))


def _rule_problems(model: dict) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """The problems and the notes (what's redundant or suspect, but valid) that the
    specification's rules give for a model whose structure is valid."""
    out: list[tuple[str, str]] = []
    notes: list[tuple[str, str]] = []
    _repeats(model["datasets"], "datasets", "datasets", out)
    _repeats(model.get("relationships", []), "relationships", "relationships", out)
    _repeats(model.get("metrics", []), "metrics", "metrics", out)
    for index, dataset in enumerate(model["datasets"]):
        path = _item("datasets", index, dataset)
        fields = dataset.get("fields", [])
        metrics = dataset.get("metrics", [])
        _repeats(fields, _key(path, "fields"), "fields", out)
        _repeats(metrics, _key(path, "metrics"), "metrics", out)
        field_at = {}
        for i, field in enumerate(fields):
            field_at.setdefault(field["name"], i)
        for i, metric in enumerate(metrics):
            if metric["name"] in field_at:
                out.append((_item(_key(path, "metrics"), i, metric),
                            f"has the name of fields[{field_at[metric['name']]}]; a dataset's "
                            "fields and metrics share one namespace"))
        _key_problems(dataset, path, out, notes)
    datasets = {}
    for dataset in model["datasets"]:
        datasets.setdefault(dataset["name"], dataset)
    for index, relationship in enumerate(model.get("relationships", [])):
        path = _item("relationships", index, relationship)
        _relationship_problems(relationship, path, datasets, out, notes)
    return out, notes


# =============================================================================
# The rules of ontologies and mappings
# =============================================================================

# The concepts every ontology has without declaring them, with their types
_BUILT_IN = {
    "Any": "EntityType",
    **dict.fromkeys(
        ("Boolean", "Date", "DateTime", "Decimal", "Float", "Integer", "String"), "ValueType"
    ),
}
_A_KIND = {"model": "a semantic model", "ontology": "an ontology", "mapping": "a mapping"}
_A_TYPE = {"EntityType": "an entity type", "ValueType": "a value type"}
_UNKNOWN_CONCEPT = "isn't a concept of the ontology, nor a built-in one"

# URI schemes whose IRIs have no `//` and may have a single colon (`mailto:a@b.org`), which
# would otherwise read as QNames
_URI_SCHEMES = frozenset({
    "http", "https", "urn", "mailto", "tel", "file", "ftp", "data", "did", "doi", "geo", "ldap",
    "news", "sms", "tag",
})
_IRI_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:")

# What an expression can hold and still hold nothing
_NOTHING = re.compile(r"--[^\n]*|/\*.*?\*/|;", re.S)
_EMPTY = "holds no expression, only whitespace, comments or semicolons"


def _is_empty(expression: str) -> bool:
    return not _NOTHING.sub("", expression).strip()


def _undeclared_prefix(iri: str, prefixes: dict) -> Optional[str]:
    """The prefix of a QName (`foaf:Person`) that `prefixes` doesn't declare. An IRI with `//`
    after its scheme, a second colon (`urn:isbn:...`) or a scheme of `_URI_SCHEMES` is a full
    IRI, and has none."""
    if ":" not in iri:
        return None
    prefix, local = iri.split(":", 1)
    if local.startswith("//") or ":" in local or prefix.lower() in _URI_SCHEMES:
        return None
    return None if prefix in prefixes else prefix


def _extends_cycles(supertypes: dict[str, list[str]]) -> list[list[str]]:
    """The cycles of `extends`, each once, as the concepts around it and the first again."""
    cycles = []
    state: dict[str, str] = {}
    for concept in supertypes:
        if concept in state:
            continue
        state[concept] = "active"
        path = [concept]
        pending = [(concept, iter(supertypes.get(concept, [])))]
        while pending:
            current, parents = pending[-1]
            parent = next(parents, None)
            if parent is None:
                pending.pop()
                path.pop()
                state[current] = "done"
            elif state.get(parent) == "active":
                cycles.append(path[path.index(parent):] + [parent])
            elif parent not in state:
                state[parent] = "active"
                path.append(parent)
                pending.append((parent, iter(supertypes.get(parent, []))))
    return cycles


class _Concepts:
    """The concepts of an ontology, with their types and relationships, looked up through
    `extends` as the reference validator looks them up."""

    def __init__(self, concepts: list[dict]):
        # A concept declared as both types has `None`
        self.types: dict[str, Optional[str]] = dict(_BUILT_IN)
        self.supertypes: dict[str, list[str]] = {}
        self.relationships: dict[str, dict[str, dict]] = {}
        self.identifiers: dict[str, list[str]] = {}
        for concept in concepts:
            name, kind = concept["name"], concept["type"]
            self.relationships.setdefault(name, {}).update(
                (relationship["name"], relationship)
                for relationship in concept.get("relationships", [])
            )
            self.supertypes.setdefault(name, []).extend(concept.get("extends", []))
            if self.types.setdefault(name, kind) != kind and name not in _BUILT_IN:
                self.types[name] = None
            if kind == "EntityType":
                self.identifiers[name] = concept.get("identify_by", [])
        self.names = set(self.supertypes) | set(_BUILT_IN)

    def ancestors(self, concept: str) -> list[str]:
        """The concept and each concept it extends, directly or not, depth first."""
        found, pending, seen = [], [concept], set()
        while pending:
            current = pending.pop()
            if current not in seen:
                seen.add(current)
                found.append(current)
                pending.extend(reversed(self.supertypes.get(current, [])))
        return found

    def related(self, one: str, other: str) -> bool:
        """Whether one concept is the other or extends it, either way (and every entity type
        extends `Any`)."""
        if "Any" in (one, other):
            return self.types.get(other if one == "Any" else one) == "EntityType"
        return one in self.ancestors(other) or other in self.ancestors(one)

    def declaring(self, concept: str, name: str) -> Optional[str]:
        """The concept that declares the relationship `name` of the concept: the concept or
        the first it extends that does."""
        return next((c for c in self.ancestors(concept)
                     if name in self.relationships.get(c, {})), None)

    def find(self, concept: str, name: str) -> Optional[dict]:
        """The relationship `name` of the concept or of a concept it extends."""
        declaring = self.declaring(concept, name)
        return None if declaring is None else self.relationships[declaring][name]

    def simply_identified(self, concept: str) -> bool:
        """Whether an expression alone can identify an object of the concept: a value type, or
        an entity type identified (its own `identify_by` or the nearest it inherits) by one
        binary relationship to a value type."""
        if self.types.get(concept) == "ValueType":
            return True
        declaring = next((c for c in self.ancestors(concept) if self.identifiers.get(c)), None)
        if declaring is None or len(self.identifiers[declaring]) != 1:
            return False
        relationship = self.find(declaring, self.identifiers[declaring][0])
        roles = relationship.get("roles", []) if relationship else []
        return len(roles) == 1 and self.types.get(roles[0]["concept"]) == "ValueType"


def _value_type_roots(known: _Concepts) -> set[str]:
    """The value types that reach no built-in value type through `extends`, but for those
    below another such value type (a cycle's are all kept)."""
    subtypes: dict[str, list[str]] = {}
    for name, parents in known.supertypes.items():
        for parent in parents:
            subtypes.setdefault(parent, []).append(name)
    # What extends an undeclared concept, or one of both types, is taken to reach a built-in
    reach = {name for name, kind in _BUILT_IN.items() if kind == "ValueType"}
    reach |= {n for n in subtypes.keys() | known.supertypes.keys() if known.types.get(n) is None}
    pending = list(reach)
    while pending:
        for child in subtypes.get(pending.pop(), ()):
            if child not in reach and known.types.get(child) == "ValueType":
                reach.add(child)
                pending.append(child)
    on_cycle = {name for cycle in _extends_cycles(known.supertypes) for name in cycle}

    def rootless(name: str) -> bool:
        return known.types.get(name) == "ValueType" and name not in reach

    return {
        name
        for name, parents in known.supertypes.items()
        if rootless(name) and (name in on_cycle or not any(rootless(p) for p in parents))
    }


def _ontology_relationship_problems(
    relationship: dict, concept: str, path: str, known: _Concepts, prefixes: dict, out: list
) -> None:
    roles = relationship.get("roles", [])
    arity = 1 + len(roles)
    multiplicity = relationship.get("multiplicity")
    if multiplicity == "ManyToOne" and arity < 2:
        out.append((_key(path, "multiplicity"), "is ManyToOne, which needs at least one role, "
                    "but the relationship has none"))
    elif multiplicity == "OneToOne" and arity != 2:
        out.append((_key(path, "multiplicity"), f"is OneToOne, which needs a binary "
                    f"relationship (one role), but this one has arity {arity}"))
    # The first role is the concept's, and goes by its name; a role without a name goes by its
    # concept's
    seen = {concept: f"the first role, {concept}'s,"}
    for index, role in enumerate(roles):
        at = _item(_key(path, "roles"), index, role)
        if role["concept"] not in known.names:
            out.append((_key(at, "concept"), f"{role['concept']!r} {_UNKNOWN_CONCEPT}"))
        name = role.get("name", role["concept"])
        if name in seen:
            out.append((at, f"goes by {name!r}, as {seen[name]} does; the roles of a "
                        "relationship need distinct names (a role without a name goes by its "
                        "concept's)"))
        else:
            seen[name] = f"roles[{index}]"
    if "iri" in relationship and (prefix := _undeclared_prefix(relationship["iri"], prefixes)):
        out.append((_key(path, "iri"), f"uses the prefix {prefix!r}, which prefixes doesn't "
                    "declare"))


def _ontology_problems(ontology: dict) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """The problems and the notes that the rules of the ontology specification give for an
    ontology whose structure is valid, and those of its embedded mappings."""
    out: list[tuple[str, str]] = []
    notes: list[tuple[str, str]] = []
    concepts = ontology["concepts"]
    prefixes = ontology.get("prefixes", {})
    for prefix, iri in prefixes.items():
        if not _IRI_SCHEME.match(iri) or any(character.isspace() for character in iri):
            out.append((_key("prefixes", prefix), f"{_short(iri)} isn't an absolute IRI, which "
                        "starts with a scheme (such as https:) and has no whitespace"))
    _repeats(concepts, "concepts", "concepts", out)
    known = _Concepts(concepts)
    paths = [_item("concepts", index, concept) for index, concept in enumerate(concepts)]
    for path, concept in zip(paths, concepts):
        name, kind = concept["name"], concept["type"]
        if _BUILT_IN.get(name, kind) != kind:
            out.append((_key(path, "type"), f"must be {_BUILT_IN[name]}, the type of the "
                        f"built-in concept {name}"))
        _repeats(concept.get("relationships", []), _key(path, "relationships"), "relationships",
                 out)

    roots = _value_type_roots(known)
    built_in_values = ", ".join(n for n, k in _BUILT_IN.items() if k == "ValueType")
    for path, concept in zip(paths, concepts):
        name, kind = concept["name"], concept["type"]
        for index, parent in enumerate(concept.get("extends", [])):
            at = f"{_key(path, 'extends')}[{index}]"
            if parent not in known.names:
                out.append((at, f"{parent!r} {_UNKNOWN_CONCEPT}"))
            elif known.types.get(parent) not in (None, kind):
                out.append((at, f"{parent!r} is {_A_TYPE[known.types[parent]]}, which "
                            f"{_A_TYPE[kind]} can't extend"))
        if name in roots:
            roots.remove(name)
            out.append((path, f"is a value type that doesn't extend a built-in one "
                        f"({built_in_values}), directly or through the value types it extends"))
        if kind == "ValueType":
            if "identify_by" in concept and known.types.get(name) == "ValueType":
                out.append((_key(path, "identify_by"), "can't be declared by a value type, as "
                            "only an entity type is identified by its relationships"))
        else:
            for index, identifier in enumerate(concept.get("identify_by", [])):
                at = f"{_key(path, 'identify_by')}[{index}]"
                relationship = known.find(name, identifier)
                if relationship is None:
                    out.append((at, f"{identifier!r} isn't a relationship of {name}, nor of a "
                                "concept it extends"))
                elif len(relationship.get("roles", [])) != 1:
                    out.append((at, f"names {identifier}, a relationship of arity "
                                f"{1 + len(relationship.get('roles', []))}; an identifying "
                                "relationship must be binary (one role)"))
        if "iri" in concept and (prefix := _undeclared_prefix(concept["iri"], prefixes)):
            out.append((_key(path, "iri"), f"uses the prefix {prefix!r}, which prefixes doesn't "
                        "declare"))
        for index, relationship in enumerate(concept.get("relationships", [])):
            at = _item(_key(path, "relationships"), index, relationship)
            _ontology_relationship_problems(relationship, name, at, known, prefixes, out)

    first = {}
    for path, concept in zip(paths, concepts):
        first.setdefault(concept["name"], path)
    for cycle in _extends_cycles(known.supertypes):
        out.append((_key(first[cycle[0]], "extends"), f"leads from {cycle[0]} back to itself: "
                    f"{' → '.join(cycle)}"))

    holders = [("", ontology, ("requires",))]
    for path, concept in zip(paths, concepts):
        holders.append((path, concept, ("derived_by", "requires")))
        for index, relationship in enumerate(concept.get("relationships", [])):
            at = _item(_key(path, "relationships"), index, relationship)
            holders.append((at, relationship, ("derived_by", "requires")))
    for path, holder, keys in holders:
        for key in keys:
            for index, expression in enumerate(holder.get(key, [])):
                if _is_empty(expression):
                    out.append((f"{_key(path, key)}[{index}]", _EMPTY))

    # The deprecated embedded mappings: each model is checked as a model, and its concept
    # mappings against this ontology and that model
    for index, mapping in enumerate(ontology.get("ontology_mappings", [])):
        path = _item("ontology_mappings", index, mapping)
        model = mapping["semantic_model"]
        at = _key(path, "semantic_model")
        problems, model_notes = _rule_problems(model)
        out += [(f"{at}.{p}", message) for p, message in problems]
        notes += [(f"{at}.{p}", message) for p, message in model_notes]
        out += _mapping_problems(mapping["concept_mappings"], ontology, model,
                                 _key(path, "concept_mappings"))
    return out, notes


def _expression_problems(expression: str, path: str, datasets: Optional[dict]) -> list:
    """An empty mapping expression, or the `dataset.field` references in one that name no field
    of the model's `datasets`. An expression with a subquery, whose references may be to the
    subquery's own tables, isn't scanned."""
    if _is_empty(expression):
        return [(path, _EMPTY)]
    if datasets is None:
        return []
    found = [m.group("reference") for m in _SQL_TOKENS.finditer(expression) if m.group("reference")]
    if any(reference.upper() == "SELECT" for reference in found):
        return []
    out = []
    for parts in dict.fromkeys(tuple(p) for p in _references(expression) if len(p) == 2):
        text = ".".join(parts)
        dataset = datasets.get(_normal(parts[0]))
        if dataset is None:
            out.append((path, f"names {text}, but the semantic model has no dataset {parts[0]}"))
        elif _normal(parts[1]) not in dataset[1]:
            out.append((path, f"names {text}, but {dataset[0]} has no field {parts[1]}"))
    return out


def _mapping_problems(
    concept_mappings: list, ontology: Optional[dict], model: Optional[dict], root: str
) -> list[tuple[str, str]]:
    """The problems of concept mappings, checked against an ontology and a semantic model whose
    structures are valid (either `None` if it couldn't be read, which leaves its checks out)."""
    out: list[tuple[str, str]] = []
    known = None if ontology is None else _Concepts(ontology["concepts"])
    # The datasets by their normalized names, each its first name and its fields' normalized
    # names; datasets whose names differ only in case are one dataset to a regular identifier
    datasets = None
    if model is not None:
        datasets = {}
        for dataset in model["datasets"]:
            key = _normal_name(dataset["name"])
            name, fields = datasets.get(key, (dataset["name"], set()))
            datasets[key] = name, fields | {_normal_name(f["name"]) for f in
                                            dataset.get("fields", [])}

    def visit(node: Any, path: str) -> None:
        if isinstance(node, list):
            for index, item in enumerate(node):
                visit(item, _item(path, index, item))
        elif isinstance(node, dict):
            concept = node.get("concept")
            if known is not None and isinstance(concept, str) and concept not in known.names:
                out.append((_key(path, "concept"), f"{concept!r} {_UNKNOWN_CONCEPT}"))
            if isinstance(node.get("expression"), str):
                out.extend(_expression_problems(node["expression"], _key(path, "expression"),
                                                datasets))
            for key, value in node.items():
                visit(value, _key(path, key))

    visit(concept_mappings, root)
    paths = [_item(root, index, mapping) for index, mapping in enumerate(concept_mappings)]
    if known is not None:
        for path, mapping in zip(paths, concept_mappings):
            if mapping["concept"] in known.names:
                _mapping_relationship_problems(mapping, path, known, out)
    return out


def _mapping_relationship_problems(mapping: dict, path: str, known: _Concepts, out: list) -> None:
    """The relationships and identifiers of a concept mapping that don't fit the ontology, as
    the reference validator finds them: a referent mapping names a binary relationship of the
    entity type it maps, its nested referent mappings ones of the concept of that relationship's
    role, and a link mapping one of the mapped concept at the level of its arity (1 at the root
    and one more for each level of `children`), the concept its object mapping names playing the
    role it fills."""

    def last_role(relationship: Optional[dict]) -> Optional[str]:
        roles = relationship.get("roles", []) if relationship else []
        return roles[-1]["concept"] if roles else None

    def resolve(concept: Optional[str], node: dict, at: str) -> Optional[dict]:
        name = node.get("relationship")
        if concept is None or name is None:
            return None
        written, at = name, _key(at, "relationship")
        if "." in name:
            # `Concept.name`, a relationship of the mapped concept or one it extends
            prefix, name = name.split(".", 1)
            if prefix not in known.names:
                out.append((at, f"names the concept {prefix!r}, which isn't a concept of the "
                            "ontology"))
                return None
            if prefix not in known.ancestors(concept):
                out.append((at, f"names the concept {prefix!r}, but the mapping maps {concept}, "
                            f"which isn't {prefix} and doesn't extend it"))
                return None
            concept = prefix
        relationship = known.find(concept, name)
        if relationship is None:
            out.append((at, f"{written!r} isn't a relationship of {concept}, nor of a concept "
                        "it extends"))
        return relationship

    def identifier(node: dict, concept: Optional[str], at: str) -> None:
        if "referent_mappings" not in node:
            if ("expression" in node and concept in known.names
                    and not known.simply_identified(concept)):
                out.append((_key(at, "expression"), f"maps {concept} by an expression alone, "
                            f"but {concept} has no simple identifier (one identify_by "
                            "relationship to a value type), so it needs referent_mappings"))
            return
        if concept in known.names and known.types.get(concept) == "ValueType":
            out.append((_key(at, "referent_mappings"), f"can't map {concept}, a value type, "
                        "which an expression maps"))
            return
        for index, referent in enumerate(node["referent_mappings"]):
            here = _item(_key(at, "referent_mappings"), index, referent)
            relationship = resolve(concept, referent, here)
            if relationship is None:
                continue
            arity = 1 + len(relationship.get("roles", []))
            if arity != 2:
                out.append((_key(here, "relationship"), f"names {referent['relationship']}, a "
                            f"relationship of arity {arity}; a referent mapping needs a binary "
                            "one"))
                continue
            identifier(referent, last_role(relationship), here)

    def object_mapping(node: dict, concept: Optional[str], at: str) -> None:
        named = node.get("concept")
        if named is not None:
            if named not in known.names:
                return  # reported as an unknown concept
            concept = named
        identifier(node, concept, at)

    def link(node: dict, concept: str, at: str, level: int, above: tuple = ()) -> None:
        relationship = resolve(concept, node, at)
        tuple_here = above
        fits = False
        if relationship is not None:
            arity = 1 + len(relationship.get("roles", []))
            if arity != level:
                out.append((_key(at, "relationship"), f"names {node['relationship']}, a "
                            f"relationship of arity {arity}, at level {level} of the link "
                            f"mapping; it belongs at level {arity}"))
            else:
                fits = True
                tuple_here = (concept, *(role["concept"] for role in relationship.get("roles", [])))
                if above and not all(known.related(a, b) for a, b in zip(above, tuple_here)):
                    out.append((_key(at, "relationship"), f"names {node['relationship']}, whose "
                                f"roles ({', '.join(tuple_here)}) don't extend those of the link "
                                f"mapping above it ({', '.join(above)})"))
        expected = concept if level == 1 else last_role(relationship)
        mapped = node["object_mapping"]
        named = mapped.get("concept")
        at_object = _key(at, "object_mapping")
        if ((level == 1 or fits) and named in known.names and expected
                and not known.related(named, expected)):
            out.append((_key(at_object, "concept"), f"is {named}, which neither is {expected}, "
                        f"the concept of the role it fills, nor extends it or is extended by "
                        "it"))
        object_mapping(mapped, expected, at_object)
        for index, child in enumerate(node.get("children", [])):
            link(child, concept, _item(_key(at, "children"), index, child), level + 1,
                 tuple_here)

    concept = mapping["concept"]
    for index, node in enumerate(mapping.get("object_mappings", [])):
        object_mapping(node, concept, _item(_key(path, "object_mappings"), index, node))
    for index, node in enumerate(mapping.get("link_mappings", [])):
        link(node, concept, _item(_key(path, "link_mappings"), index, node), 1)


# A Windows path that starts with a drive (`C:\shop\model.yaml`), which would otherwise read as a
# URL with the scheme `c`
_WINDOWS_DRIVE = re.compile(r"[A-Za-z]:[\\/]")


def _referenced(
    reference: dict, base: Optional[Path], label: str, kind: str, out: list, notes: list
) -> Optional[dict]:
    """The document a mapping's `ontology_ref` or `semantic_model_ref` (`label`) refers to, if
    it can be followed and holds a valid structure of its `kind`. Its `iri` is followed if it's
    a path, relative to `base`, the mapping's directory; one that isn't, or is relative to a
    mapping read from no file, is a note, and one that leads nowhere valid is a problem."""
    checks = {"ontology": "the concepts and relationships the mapping names",
              "model": "the fields the mapping's expressions name"}[kind]
    unchecked = f"so {checks} aren't checked against {_A_KIND[kind]}"
    iri = reference.get("iri")
    if not iri:
        notes.append((label, f"has no iri, {unchecked}"))
        return None
    at = _key(label, "iri")
    if _WINDOWS_DRIVE.match(iri):
        path = Path(iri)
    else:
        try:
            parts = urlsplit(iri)
        except ValueError as error:
            out.append((at, f"isn't a valid IRI: {error}"))
            return None
        if parts.scheme or parts.netloc:
            notes.append((at, f"is a URL, which isn't followed, {unchecked}"))
            return None
        path = Path(unquote(parts.path))
    if not path.is_absolute():
        if base is None:
            notes.append((at, f"is a relative path, and the mapping wasn't read from a file to "
                          f"resolve it against, {unchecked}"))
            return None
        path = base / path
    try:
        if not path.is_file():
            out.append((at, f"names {path}, which {'isn' if path.exists() else 'doesn'}'t "
                        f"{'a file' if path.exists() else 'exist'}"))
            return None
        document, _ = _parse(path)
    except (OSError, ValueError, RecursionError) as error:
        out.append((at, f"names {path}, which can't be read: {error}"))
        return None
    if not isinstance(document, dict):
        out.append((at, f"names {path}, which holds {_what(document)}, not {_A_KIND[kind]}"))
        return None
    if document.get("name") != reference["name"]:
        out.append((_key(label, "name"), f"is {reference['name']!r}, but the document at {iri} "
                    f"is named {_short(document.get('name'))}"))
    found = _kind_of(document)
    if found not in (None, kind):
        out.append((at, f"names {path}, which holds an Ossie {_DOCUMENTS[found][1]}, not "
                    f"{_A_KIND[kind]}, {unchecked}"))
        return None
    problems = _structure_problems(document, kind)
    if problems:
        first = ": ".join(problems[0]) if problems[0][0] else problems[0][1]
        out.append((at, f"names {path}, which isn't a valid {_DOCUMENTS[kind][1]} ({len(problems)} "
                    f"problem{'s' * (len(problems) > 1)}, the first {first}), {unchecked}"))
        return None
    return document


def _mapping_document_problems(
    mapping: dict, base: Optional[Path]
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    out: list[tuple[str, str]] = []
    notes: list[tuple[str, str]] = []
    ontology = _referenced(mapping["ontology_ref"], base, "ontology_ref", "ontology", out, notes)
    model = _referenced(mapping["semantic_model_ref"], base, "semantic_model_ref", "model", out,
                        notes)
    out += _mapping_problems(mapping["concept_mappings"], ontology, model, "concept_mappings")
    return out, notes


def _check(document: Any, kind: Optional[str] = None, base: Optional[Path] = None) -> str:
    """Raise `OssieError` for a document that isn't valid, or isn't of `kind` if given; warn of
    its notes, if it has any. Returns its kind. A mapping's references are followed from `base`,
    the directory it was read from."""
    found = _kind_of(document)
    if kind is not None and found not in (None, kind):
        key = next(k for k in (_DOCUMENTS[found][2], "ontology_ref", "semantic_model_ref")
                   if k in document)
        raise OssieError([("", f"is an Ossie {_DOCUMENTS[found][1]} (it has {key}), not "
                               f"{_A_KIND[kind]}")])
    kind = found or kind or "model"
    problems = _structure_problems(document, kind)
    if problems:
        raise OssieError(problems)
    if kind == "model":
        problems, notes = _rule_problems(document)
    elif kind == "ontology":
        problems, notes = _ontology_problems(document)
    else:
        problems, notes = _mapping_document_problems(document, base)
    if problems:
        raise OssieError(problems)
    if notes:
        lines = "\n".join(f"{path}: {message}" for path, message in notes)
        warnings.warn(f"The Ossie {_DOCUMENTS[kind][1]} is valid, but:\n{lines}",
                      stacklevel=user_stacklevel())
    return kind


# =============================================================================
# Reading and writing
# =============================================================================


def _unique_pairs(pairs: list) -> dict:
    keys = [key for key, _ in pairs]
    for key in keys:
        if keys.count(key) > 1:
            raise ValueError(f"The JSON has the key {key!r} twice in one object")
    return dict(pairs)


def _reject_constant(name: str) -> None:
    raise ValueError(f"The JSON has {name}, which isn't a JSON number")


def _parse(source: Union[dict, str, Path]) -> tuple[Any, Optional[Path]]:
    """The document a source holds, with the directory of the file it was read from (`None` for
    a dict or text), which a mapping's relative references are followed from."""
    if isinstance(source, dict):
        return source, None
    if isinstance(source, str) and ("\n" in source or source.lstrip().startswith("{")):
        return yaml12.parse_yaml(source), None
    path = Path(source)
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        document = json.loads(text, object_pairs_hook=_unique_pairs,
                              parse_constant=_reject_constant)
    else:
        document = yaml12.parse_yaml(text)
    return document, path.parent


def _kind_argument(kind: Optional[str]) -> None:
    if kind is not None and kind not in _DOCUMENTS:
        raise ValueError(f"kind must be 'model', 'ontology' or 'mapping', not {kind!r}")


def _write(document: dict, filepath: Union[str, Path]) -> None:
    """Write a document as JSON to a `.json` file, otherwise as YAML."""
    path = Path(filepath)
    if path.suffix.lower() == ".json":
        text = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
    else:
        text = _yaml(document)
    path.write_text(text, encoding="utf-8")


def read_ossie(
    source: Union[dict, str, Path],
    kind: Optional[Literal["model", "ontology", "mapping"]] = None,
) -> dict:
    """
    Read an Apache Ossie document and check it against the specification.

    Apache Ossie is an open format for semantic models: the datasets of a database (tables, views
    or queries), the fields and metrics defined on them, and the relationships that join them,
    written as YAML or JSON so that BI tools, semantic layers and AI agents can share one model.
    Besides the semantic model, Ossie has two other kinds of document: an ontology, of the
    concepts of a domain (the entity types, such as customers, and the value types, such as
    their IDs) and the relationships among them, and a mapping, of how a semantic model's
    datasets hold an ontology's concepts. `read_ossie()` reads any of the three and checks it
    against version 0.3.0.dev0 of its specification, so that whatever reads it next can trust
    it:

    - its structure, as the specification's JSON Schema describes it: the properties each
      object needs and can have, and the type of each, and that a list that can't be empty
      isn't, and a key doesn't name a field twice. Values under a `nonportable_extensions`
      entry's `data` must be ones JSON can represent.
    - for a semantic model, the rules the schema can't express: the datasets, the relationships
      and the metrics of the model each have unique names, as do a dataset's fields and metrics,
      which share one namespace. A relationship joins two datasets of the model, on as many
      fields of one as of the other. Its `from_columns` and `to_columns`, and a dataset's
      `primary_key` and `unique_keys`, name fields the dataset declares, matched without regard
      to case, and a key names each of its fields once.
    - for an ontology, its rules: the concepts have unique names, as do a concept's
      relationships and a relationship's roles (a role without a name goes by its concept's).
      The concepts a concept extends, and those that play a relationship's roles, are declared
      or built in (`Any`, and the value types `Boolean`, `Date`, `DateTime`, `Decimal`, `Float`,
      `Integer` and `String`). An entity type extends only entity types and a value type only
      value types, each value type comes down from a built-in one, and no concept extends
      itself, through any chain. Only an entity type has an `identify_by`, which names binary
      relationships (of one role) of it or of a concept it extends. A `ManyToOne` relationship
      has a role and a `OneToOne` one exactly one, a prefix is an absolute IRI, an `iri` uses
      only declared prefixes, and no `derived_by` or `requires` expression is empty.
    - for a mapping, the documents its `ontology_ref` and `semantic_model_ref` reference, whose
      `iri` is followed if it's a path, relative to the mapping's own file. Each must be valid,
      and have the name the reference gives it. Every concept the mapping names is declared in
      the ontology, or built in, and every relationship a referent or a link mapping names is
      one of the concept it maps or of one that concept extends: a binary one for a referent
      mapping, and for a link mapping one whose arity is the level it's at (1 at the top, and one
      more for each level of `children`), played by the concept the object mapping maps. An
      expression alone maps only a value type, or an entity type identified by one relationship
      to a value type, and each `dataset.field` an expression names is a field of the semantic
      model.

    Every problem is reported at once, each with the path to the value that has it. A document
    that passes gets a warning if it's likely not what was meant, or if it couldn't be checked in
    full: a model that declares one unique key twice, or has a relationship whose "one" side (the
    `to` side of a `ManyToOne`, the default) doesn't join on a whole key of its dataset, and a
    mapping whose reference has no `iri`, or one that is a URL, or a relative path in a mapping
    read from text or a dict, which has no file to follow it from. Those checks are left out.

    Parameters
    ----------
    source
        The document: a path to a YAML or JSON file (a `.json` file is read as JSON), a string of
        YAML or JSON (a string with a line break, or starting with `{`, is read as text, any
        other as a path), or a dict, which is checked as it is.
    kind
        The kind of document to require: `"model"`, `"ontology"` or `"mapping"`. By default, any
        is read, its kind told by its keys: a model has `datasets`, an ontology `concepts` and a
        mapping `concept_mappings`.

    Returns
    -------
    dict
        The document, as YAML 1.2 reads it: `no` and `2024-01-01` are strings, as JSON would have
        them.

    Raises
    ------
    OssieError
        If the document isn't valid, or isn't of `kind`. The error is a `ValueError`, and its
        `problems` hold a `(path, message)` pair for each problem.
    ValueError
        If the YAML or JSON can't be parsed, or the JSON has a key twice in an object, or `kind`
        isn't one of the three.
    FileNotFoundError
        If `source` is a path to a file that doesn't exist.

    See Also
    --------
    write_ossie : Check a document and write it to a file.
    from_ossie : Read a model or an ontology into a graph.
    to_ossie : Write a graph of datasets and relationships as a model.

    Notes
    -----
    Expressions are kept as they are, so a field's or metric's SQL isn't checked, nor is an
    ontology's `derived_by` or `requires` expression, past its having something in it. A
    mapping's expressions are scanned for the `dataset.field` names in them, outside string
    literals and comments, rather than parsed, and one with a subquery (a `SELECT`), whose
    names may be its own tables', isn't scanned.

    An ontology's `ontology_mappings`, which the specification deprecates in favor of mapping
    documents, are checked in full: each `semantic_model` as a semantic model, and its
    `concept_mappings` as a mapping of the ontology to that model.

    A YAML mapping with a key written twice keeps the last value, as YAML 1.2 parsers commonly
    do; a JSON file with one is an error. The comments of a YAML file aren't kept.

    Examples
    --------
    A model of a shop's orders and its customers, each order made by one customer:

    ```{python}
    import edgecase as ec

    shop = '''
    version: 0.3.0.dev0
    name: shop
    datasets:
      - name: orders
        source: shop.public.orders
        primary_key: [order_id]
        fields:
          - name: order_id
            expression: {sql: id}
          - name: customer_id
            expression: {sql: customer_id}
          - name: amount
            expression: {sql: amount}
            datatype: Decimal
      - name: customers
        source: shop.public.customers
        primary_key: [customer_id]
        fields:
          - name: customer_id
            expression: {sql: id}
          - name: region
            expression: {sql: region}
    relationships:
      - name: orders_to_customers
        from: orders
        to: customers
        from_columns: [customer_id]
        to_columns: [customer_id]
    metrics:
      - name: revenue
        expression: {sql: SUM(orders.amount)}
    '''
    model = ec.read_ossie(shop)

    [dataset["name"] for dataset in model["datasets"]], model["relationships"][0]["to"]
    ```

    ### Every problem at once

    Here a dataset has lost its `source`, and a field's expression uses `dialects`, the name an
    earlier version gave `nonportable_dialects`. The error lists every problem, each at its path:

    ```{python}
    broken = shop.replace("    source: shop.public.customers\\n", "").replace(
        "expression: {sql: region}", "expression: {dialects: []}"
    )

    try:
        ec.read_ossie(broken)
    except ec.OssieError as e:
        print(e)
    ```

    The rules the schema can't express are checked once the structure is valid. A relationship
    that joins on a field `customers` doesn't declare is an error too, and the error's `problems`
    hold each problem as a path and a message:

    ```{python}
    try:
        ec.read_ossie(shop.replace("to_columns: [customer_id]", "to_columns: [id]"))
    except ValueError as e:
        problems = e.problems

    problems
    ```

    ### Ontologies

    The concepts behind the shop's data: customers, each identified by a customer ID, and
    orders, each identified by its number and placed by a customer. `kind="ontology"` turns down
    any other kind of document:

    ```{python}
    concepts = '''
    version: 0.3.0.dev0
    name: shop_concepts
    concepts:
      - name: CustomerId
        type: ValueType
        extends: [Integer]
      - name: Customer
        type: EntityType
        identify_by: [id]
        relationships:
          - name: id
            verbalizes: ["{Customer} has {CustomerId}"]
            roles: [{concept: CustomerId}]
            multiplicity: OneToOne
      - name: Order
        type: EntityType
        identify_by: [number]
        relationships:
          - name: number
            verbalizes: ["{Order} has number {Integer}"]
            roles: [{concept: Integer}]
            multiplicity: OneToOne
          - name: placed_by
            verbalizes: ["{Order} was placed by {Customer}"]
            roles: [{concept: Customer}]
            multiplicity: ManyToOne
    '''
    ontology = ec.read_ossie(concepts, kind="ontology")

    [concept["name"] for concept in ontology["concepts"]]
    ```

    A value type that extends an entity type is an error, and so is each value type that, as a
    result, comes down from no built-in one:

    ```{python}
    try:
        ec.read_ossie(concepts.replace("extends: [Integer]", "extends: [Customer]"))
    except ec.OssieError as e:
        print(e)
    ```

    ### Mappings

    A mapping says which values of the model's datasets are the objects of each concept, and
    which pairs of them the relationships hold between. It references the ontology and the model
    by name and, here, by the files they're in, which `write_ossie()` writes:

    ```{python}
    import tempfile
    from pathlib import Path

    folder = Path(tempfile.mkdtemp())
    ec.write_ossie(model, folder / "shop.yaml")
    ec.write_ossie(ontology, folder / "shop_concepts.yaml")

    mapping = '''
    version: 0.3.0.dev0
    name: shop_mapping
    ontology_ref: {name: shop_concepts, iri: shop_concepts.yaml}
    semantic_model_ref: {name: shop, iri: shop.yaml}
    concept_mappings:
      - concept: Customer
        object_mappings:
          - expression: customers.customer_id
      - concept: Order
        object_mappings:
          - expression: orders.order_id
        link_mappings:
          - object_mapping: {expression: orders.order_id}
            children:
              - relationship: placed_by
                object_mapping: {concept: Customer, expression: orders.customer_id}
    '''
    (folder / "shop_mapping.yaml").write_text(mapping)

    ec.read_ossie(folder / "shop_mapping.yaml")["ontology_ref"]
    ```

    The mapping is checked against both documents. Here it names a relationship the ontology
    doesn't declare, and a field the model doesn't:

    ```{python}
    (folder / "shop_mapping.yaml").write_text(
        mapping.replace("placed_by", "made_by").replace("orders.customer_id", "orders.customer")
    )

    try:
        ec.read_ossie(folder / "shop_mapping.yaml")
    except ec.OssieError as e:
        print(e)
    ```
    """
    _kind_argument(kind)
    document, base = _parse(source)
    _check(document, kind, base)
    return document


def write_ossie(document: dict, filepath: Union[str, Path]) -> None:
    """
    Check an Apache Ossie document and write it to a YAML or JSON file.

    The counterpart of `read_ossie()`: a semantic model, an ontology or a mapping, as a dict, is
    checked as `read_ossie()` checks one, and written only if it passes, so that what
    `write_ossie()` writes reads back. Its kind is told by its keys, as `read_ossie()` tells it. A
    mapping's references are followed from the directory it's written to, so the ontology and
    the semantic model it references should be written first.

    Parameters
    ----------
    document
        The document, as a dict: one that `read_ossie()` returns, say, or one built in code.
    filepath
        The file to write: as JSON for a `.json` file, otherwise as YAML.

    Returns
    -------
    None
        The document is written to `filepath`.

    Raises
    ------
    OssieError
        If the document isn't valid, in which case nothing is written.

    See Also
    --------
    read_ossie : Read and check a document.
    to_ossie : Write a graph of datasets and relationships as a model.

    Notes
    -----
    The keys are written in the dict's order. The YAML has the strings that older YAML parsers
    read as something else (`yes`, `off`, `2024-01-01`) in double quotes, so that it reads the
    same in any parser. A document read from YAML loses its comments, as the dict has none.

    A mapping is checked against the documents it references as they are on disk when it's
    written, and written with a warning if a reference can't be followed (one without an `iri`,
    say), as `read_ossie()` reads one.

    Examples
    --------
    An ontology of a library's books, each identified by its ISBN, written as YAML:

    ```{python}
    import tempfile
    from pathlib import Path

    import edgecase as ec

    library = {
        "version": "0.3.0.dev0",
        "name": "library",
        "concepts": [
            {"name": "Isbn", "type": "ValueType", "extends": ["String"]},
            {
                "name": "Book",
                "type": "EntityType",
                "identify_by": ["isbn"],
                "relationships": [
                    {
                        "name": "isbn",
                        "verbalizes": ["{Book} has {Isbn}"],
                        "roles": [{"concept": "Isbn"}],
                        "multiplicity": "OneToOne",
                    }
                ],
            },
        ],
    }

    folder = Path(tempfile.mkdtemp())
    ec.write_ossie(library, folder / "library.yaml")

    print((folder / "library.yaml").read_text())
    ```

    It reads back as it was written:

    ```{python}
    ec.read_ossie(folder / "library.yaml") == library
    ```

    A document that isn't valid isn't written. Here a relationship of books to their authors
    has a role played by a concept the ontology doesn't declare:

    ```{python}
    library["concepts"][1]["relationships"].append(
        {"name": "written_by", "verbalizes": ["{Book} is written by {Author}"],
         "roles": [{"concept": "Author"}]}
    )

    try:
        ec.write_ossie(library, folder / "library.json")
    except ec.OssieError as e:
        print(e)

    (folder / "library.json").exists()
    ```
    """
    path = Path(filepath)
    _check(document, base=path.parent)
    _write(document, path)


def from_ossie(source: Union[dict, str, Path], graph_name: Optional[str] = None) -> Graph:
    """
    Create a graph of an Apache Ossie semantic model's datasets, or of an ontology's concepts,
    and the relationships between them.

    ![Read an Ossie model](../assets/graphs/from-ossie.light.svg){.lightbox fig-alt="Before: the relationships of a shop's Ossie semantic model, as a table: order_lines to orders on order_id, order_lines to products on product_id, and orders to customers on customer_id, that row in the accent color. After from_ossie(), a directed graph of the four datasets, with an edge for each relationship, from order_lines to orders and to products and from orders to customers, each labeled with the field it joins on; the orders to customers edge is in the accent color." width="100%"}

    A semantic model's relationships say how its datasets join: `orders` to `customers` on
    `customer_id`, say. Together they make a graph, the one a query engine walks to join the
    datasets a query needs, and in which a model's problems are problems of the graph: a dataset
    no path reaches, or two paths between a pair of datasets, each a different way to join them.
    `from_ossie()` reads a model, checking it as `read_ossie()` does, into a directed graph:

    - each dataset becomes a node, labeled with its name, with its other properties as
      attributes: `source`, `primary_key`, `unique_keys`, `description`, `ai_context`, `fields`
      and `metrics` (each a list of dicts, as in the model) and `nonportable_extensions`. A
      source given as a table, `{kind: table, identifier: [...]}`, is kept as its list of name
      parts in `source_identifier`, so that `source` is always a string.
    - each relationship becomes an edge from its `from` dataset to its `to` dataset, with its
      `name`, `from_columns`, `to_columns`, `cardinality` (`ManyToOne` when the model leaves it
      out, as the specification has it), `ai_context` and `nonportable_extensions` as
      attributes. In a `ManyToOne` relationship, the default, the edge leads from the many side
      to the one side: from each order to the one customer who made it.

    The model's own `description`, `ai_context`, `metrics` and `nonportable_extensions` aren't
    the graph's; pass the model to `to_ossie()`, as `model=`, to write them back out.

    An ontology's concepts make a graph too: the entity types of a domain (customers, orders),
    the value types that describe them (a customer's ID, a date) and the relationships among
    them. From an ontology, `from_ossie()` gives a directed graph of its concepts, with the
    labels in `type` and the relationship types in `rel`, as `match()` reads them:

    - each concept becomes a node, labeled with its name, of type `["Concept", "EntityType"]` or
      `["Concept", "ValueType"]`, with its other properties as attributes: `description`,
      `identify_by`, `requires`, `derived_by`, `annotations` and `iri`. A built-in concept
      (`Any`, `String`, `Integer` and the other value types) becomes a node when an edge leads
      to it, with `built_in` set to `True`.
    - each concept a concept extends gets an `EXTENDS` edge, from the concept to it.
    - a relationship with no roles, or whose roles are all value types (an order's number, an
      `Integer`), describes its concept, and is kept in the node's `relationships` attribute, as
      a dict, the way a dataset's fields are kept.
    - a relationship with one role an entity type becomes an edge from its concept to that
      entity type, its name in `rel` and its other properties as attributes: `roles` (the value
      roles among them, such as the date an order was shipped on), `multiplicity`, `verbalizes`
      and the rest.
    - a relationship with two roles or more that are entity types becomes a node of its own, of
      type `["Relationship"]`, labeled `Concept.name`, with its properties and its `concept` as
      attributes. It has a `ROLE` edge to its concept, at `position` 0, and one to each entity
      type among its roles, at the role's position in the relationship and with the role's
      `name`, if it has one.

    A relationship leads from the concept that declares it, not from those that extend it. The
    ontology's own `prefixes`, rules and `ontology_mappings` aren't the graph's.

    Parameters
    ----------
    source
        The model or ontology: a path to a YAML or JSON file, a string of YAML or JSON, or a
        dict, as for `read_ossie()`.
    graph_name
        Name for the graph. If `None`, the document's `name`.

    Returns
    -------
    Graph
        A directed graph of the datasets and relationships, or of the concepts and
        relationships, built as a single step.

    Raises
    ------
    OssieError
        If the document isn't valid, as `read_ossie()` raises, or is a mapping.
    ValueError
        If the YAML or JSON can't be parsed.
    FileNotFoundError
        If `source` is a path to a file that doesn't exist.

    See Also
    --------
    read_ossie : Read and check a model, as a dict.
    to_ossie : Write a graph of datasets and relationships as a model.
    from_triples : Create a graph from subject, predicate, object triples.
    match : Find the matches of a Cypher `MATCH` pattern, as a table.

    Examples
    --------
    A model of a shop: each order line is of one product, in one order, and each order is made
    by one customer:

    ```{python}
    import edgecase as ec

    def dataset(name, *fields):
        return {
            "name": name,
            "source": f"shop.public.{name}",
            "primary_key": [fields[0]],
            "fields": [{"name": f, "expression": {"sql": f}} for f in fields],
        }

    def relationship(source, target, field):
        return {
            "name": f"{source}_to_{target}",
            "from": source,
            "to": target,
            "from_columns": [field],
            "to_columns": [field],
        }

    shop = {
        "version": "0.3.0.dev0",
        "name": "shop",
        "datasets": [
            dataset("order_lines", "line_id", "order_id", "product_id"),
            dataset("orders", "order_id", "customer_id"),
            dataset("products", "product_id"),
            dataset("customers", "customer_id"),
        ],
        "relationships": [
            relationship("order_lines", "orders", "order_id"),
            relationship("order_lines", "products", "product_id"),
            relationship("orders", "customers", "customer_id"),
        ],
    }
    graph = ec.from_ossie(shop)

    graph.get_edge_df(labels=True).select("source", "target", "from_columns", "cardinality")
    ```

    The datasets keep their properties, the fields among them:

    ```{python}
    graph.get_node("orders").attributes["fields"]
    ```

    ### Paths between datasets

    A query for each customer's spend on each product joins order lines to customers, and the
    graph shows how: by the one path from `order_lines` to `customers`, through `orders`. A
    relationship straight from `order_lines` to `customers` (for the customer each line is
    shipped to, say) would make a second path, and leave the join ambiguous:

    ```{python}
    label = graph.get_label_from_id

    def paths(graph):
        return [[label(n) for n in p] for p in graph.all_simple_paths("order_lines", "customers")]

    shipped = {**shop, "datasets": [*shop["datasets"]], "relationships": [*shop["relationships"]]}
    shipped["datasets"][0] = dataset(
        "order_lines", "line_id", "order_id", "product_id", "customer_id"
    )
    shipped["relationships"].append(relationship("order_lines", "customers", "customer_id"))

    paths(graph), paths(ec.from_ossie(shipped))
    ```

    ### Ontologies

    The shop's concepts: customers, who may be VIPs, identified by an ID; products; orders,
    each placed by one customer and shipped to a customer on a date; and stores, each of which
    sells products to customers:

    ```{python}
    concepts = ec.from_ossie('''
    version: 0.3.0.dev0
    name: shop_concepts
    concepts:
      - name: CustomerId
        type: ValueType
        extends: [Integer]
      - name: Customer
        type: EntityType
        identify_by: [id]
        relationships:
          - {name: id, verbalizes: ["{Customer} has {CustomerId}"], roles: [{concept: CustomerId}]}
      - name: VIP
        type: EntityType
        extends: [Customer]
      - name: Product
        type: EntityType
      - name: Order
        type: EntityType
        relationships:
          - {name: number, verbalizes: ["{Order} has {Integer}"], roles: [{concept: Integer}]}
          - name: placed_by
            verbalizes: ["{Order} was placed by {Customer}"]
            roles: [{concept: Customer}]
            multiplicity: ManyToOne
          - name: shipped
            verbalizes: ["{Order} was shipped to {Customer} on {Date}"]
            roles: [{concept: Customer}, {concept: Date}]
      - name: Store
        type: EntityType
        relationships:
          - name: sold
            verbalizes: ["{Store} sold {Product} to {Customer:buyer}"]
            roles: [{concept: Product}, {concept: Customer, name: buyer}]
    ''')

    concepts.get_edge_df(labels=True).select("source", "target", "rel", "position", "name")
    ```

    `VIP` extends `Customer`, and `CustomerId` the built-in `Integer`. An order's `placed_by`
    and `shipped` lead to the customer, the date it was shipped on among the latter's `roles`,
    while its `number`, whose role is a value type, stays on the order's node:

    ```{python}
    [r["name"] for r in concepts.get_node("Order").attributes["relationships"]]
    ```

    A store's sale involves a product and a customer, and so is a node, `Store.sold`, with an
    edge to each of the three concepts it relates. The concepts' labels and the relationships'
    types make Cypher patterns, here for the relationships that lead from one entity type to
    another:

    ```{python}
    concepts.match(
        "MATCH (a:EntityType)-[r]->(b:EntityType) WHERE type(r) <> 'EXTENDS' "
        "RETURN a.name AS concept, type(r) AS relationship, b.name AS other"
    )
    ```
    """
    model, _ = _parse(source)
    if _kind_of(model) == "mapping":
        raise OssieError([("", "is an Ossie mapping (it has concept_mappings), not a semantic "
                               "model or an ontology, the two kinds that make a graph")])
    if _check(model, "ontology" if _kind_of(model) == "ontology" else "model") == "ontology":
        return _ontology_graph(
            model,
            graph_name=model["name"] if graph_name is None else graph_name,
            code=_code("from_ossie", source),
        )
    nodes = []
    for dataset in model["datasets"]:
        attrs = {key: value for key, value in dataset.items() if key not in ("name", "source")}
        if isinstance(dataset["source"], dict):
            attrs = {"source_identifier": list(dataset["source"]["identifier"]), **attrs}
        else:
            attrs = {"source": dataset["source"], **attrs}
        nodes.append((dataset["name"], dataset["name"], attrs))
    edges = []
    for relationship in model.get("relationships", []):
        attrs = {key: value for key, value in relationship.items() if key not in ("from", "to")}
        attrs.setdefault("cardinality", "ManyToOne")
        edges.append((relationship["from"], relationship["to"], None, attrs))
    return _build_graph(
        nodes,
        edges,
        directed=True,
        weighted=False,
        graph_name=model["name"] if graph_name is None else graph_name,
        code=_code("from_ossie", source),
    )


def _ontology_graph(ontology: dict, graph_name: Optional[str], code: str) -> Graph:
    """The graph of an ontology's concepts, as `from_ossie()` describes it: a node per concept,
    an `EXTENDS` edge per supertype, and each relationship on its concept's node, as an edge or
    as a node of its own, by the entity types among its roles."""
    types = dict(_BUILT_IN)
    types.update((concept["name"], concept["type"]) for concept in ontology["concepts"])
    declared = {concept["name"] for concept in ontology["concepts"]}
    nodes: list[tuple[Any, Optional[str], dict]] = []
    edges: list[tuple[Any, Any, Optional[float], dict]] = []
    reified: list[tuple[Any, Optional[str], dict]] = []
    built_in: list[str] = []

    def node(name: str) -> tuple[str, str]:
        if name not in declared and name not in built_in:
            built_in.append(name)
        return ("concept", name)

    for concept in ontology["concepts"]:
        name = concept["name"]
        attrs: dict[str, Any] = {"type": ["Concept", concept["type"]]}
        if name in _BUILT_IN:
            attrs["built_in"] = True
        for supertype in concept.get("extends", []):
            edges.append((("concept", name), node(supertype), None, {"rel": "EXTENDS"}))
        held = []
        for relationship in concept.get("relationships", []):
            roles = relationship.get("roles", [])
            entities = [i for i, role in enumerate(roles)
                        if types[role["concept"]] == "EntityType"]
            rest = {key: value for key, value in relationship.items() if key != "name"}
            if not entities:
                held.append(relationship)
            elif len(entities) == 1:
                target = node(roles[entities[0]]["concept"])
                edges.append((("concept", name), target, None,
                              {"rel": relationship["name"], **rest}))
            else:
                key = ("relationship", name, relationship["name"])
                reified.append((key, f"{name}.{relationship['name']}",
                                {"type": ["Relationship"], "concept": name,
                                 "name": relationship["name"], **rest}))
                edges.append((key, ("concept", name), None, {"rel": "ROLE", "position": 0}))
                for i in entities:
                    role = {k: v for k, v in roles[i].items() if k != "concept"}
                    edges.append((key, node(roles[i]["concept"]), None,
                                  {"rel": "ROLE", "position": i + 1, **role}))
        for key, value in concept.items():
            if key == "relationships":
                if held:
                    attrs["relationships"] = held
            elif key not in ("name", "type", "extends"):
                attrs[key] = value
        nodes.append((("concept", name), name, attrs))
    for name in built_in:
        nodes.append((("concept", name), name,
                      {"type": ["Concept", _BUILT_IN[name]], "built_in": True}))
    return _build_graph(
        nodes + reified,
        edges,
        directed=True,
        weighted=False,
        graph_name=graph_name,
        code=code,
    )


# The properties of a dataset and of a relationship, in the order the specification gives them
_DATASET_KEYS = (
    "name", "source", "primary_key", "unique_keys", "description", "ai_context", "fields",
    "metrics", "nonportable_extensions",
)
_RELATIONSHIP_KEYS = (
    "name", "from", "to", "from_columns", "to_columns", "cardinality", "ai_context",
    "nonportable_extensions",
)
_MODEL_KEYS = ("description", "ai_context", "datasets", "relationships", "metrics",
               "nonportable_extensions")

# Plain scalars that a YAML 1.1 parser (PyYAML's, say) reads as something other than a string:
# booleans, nulls, numbers in its forms (`010`, `1_000`, `1:30`) and timestamps
_YAML_11 = re.compile(
    r"y|Y|yes|Yes|YES|n|N|no|No|NO|true|True|TRUE|false|False|FALSE|on|On|ON|off|Off|OFF"
    r"|null|Null|NULL|~|=|<<|[-+]?\.?[0-9][-+0-9a-fA-FxXoObB_:.tTzZ ]*"
    r"|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN)"
)


def _yaml(model: dict) -> str:
    """The model as YAML, with the strings that a YAML 1.1 parser would read otherwise
    double-quoted, so that it reads back the same in any parser."""
    quoted: dict[str, str] = {}
    nonce = secrets.token_hex(8)

    def protect(value: Any) -> Any:
        if isinstance(value, str) and _YAML_11.fullmatch(value):
            token = f"edgecase-{nonce}-{len(quoted)}"
            quoted[token] = json.dumps(value, ensure_ascii=False)
            return token
        if isinstance(value, dict):
            return {protect(key): protect(entry) for key, entry in value.items()}
        if isinstance(value, list):
            return [protect(entry) for entry in value]
        return value

    text = yaml12.format_yaml(protect(model))
    if quoted:
        text = re.sub(rf"edgecase-{nonce}-[0-9]+", lambda m: quoted[m.group(0)], text)
    return text if text.endswith("\n") else text + "\n"


def to_ossie(
    graph: Graph,
    model: Optional[dict] = None,
    filepath: Union[str, Path, None] = None,
) -> dict:
    """
    Convert a graph of datasets and relationships to an Apache Ossie semantic model.

    ![Write an Ossie model](../assets/graphs/to-ossie.light.svg){.lightbox fig-alt="Before: a directed graph of the datasets of a shop, order_lines joined to orders on order_id and to products on product_id, and orders to customers on customer_id, with a new edge from customers to regions on region_id in the accent color. After to_ossie(), the relationships of the Ossie semantic model the graph holds, as a table, one row for each edge, the new customers to regions row in the accent color." width="100%"}

    The reverse of `from_ossie()`. Each node becomes a dataset, named by its label, and each edge
    a relationship from its source's dataset to its target's, their properties read from the
    attributes `from_ossie()` gives them. Any other attributes (a `community`, say) are left out,
    as Ossie has no place for them. The model is checked as `read_ossie()` checks one, so a graph
    that has been changed gives a valid model, or an error saying what's wrong.

    Parameters
    ----------
    graph
        The graph: one node for each dataset, with a `source` (a string) or a
        `source_identifier` (a table's name parts) and, optionally, the dataset's other
        properties, and one edge for each relationship, with a `name`, `from_columns` and
        `to_columns` and, optionally, a `cardinality`, an `ai_context` and
        `nonportable_extensions`.
    model
        The model the graph was read from, or any dict of the model's own properties: its
        `name`, `description`, `ai_context`, `metrics` and `nonportable_extensions` are written
        out, and its `datasets` and `relationships`, which the graph holds, are not. A `name` here
        is used over the graph's name.
    filepath
        If given, the model is also written to this file: as JSON for a `.json` file, otherwise
        as YAML.

    Returns
    -------
    dict
        The model, with `version` 0.3.0.dev0.

    Raises
    ------
    OssieError
        If the model isn't valid: a node lacks its `source`, say, or an edge names a field its
        dataset doesn't have.
    ValueError
        If neither `model` nor the graph gives the model a name.

    See Also
    --------
    from_ossie : Read a model into a graph of its datasets and relationships.
    read_ossie : Read and check a model, as a dict.

    Notes
    -----
    A relationship without a `cardinality` attribute is written without one, which means
    `ManyToOne`. One that `from_ossie()` read comes back with its cardinality written out, so
    reading a model into a graph and writing it back gives the model, but with each relationship's
    `cardinality` stated and the datasets' and relationships' properties in the specification's
    order.

    The YAML has the strings that older YAML parsers read as something else (`yes`, `off`,
    `2024-01-01`) in double quotes, so that it reads the same in any parser.

    Examples
    --------
    A model of a shop's orders and its customers, read into a graph:

    ```{python}
    import edgecase as ec

    shop = '''
    version: 0.3.0.dev0
    name: shop
    description: Orders and the customers who made them
    datasets:
      - name: orders
        source: shop.public.orders
        primary_key: [order_id]
        fields:
          - name: order_id
            expression: {sql: id}
          - name: customer_id
            expression: {sql: customer_id}
      - name: customers
        source: shop.public.customers
        primary_key: [customer_id]
        fields:
          - name: customer_id
            expression: {sql: id}
          - name: region_id
            expression: {sql: region_id}
    relationships:
      - name: orders_to_customers
        from: orders
        to: customers
        from_columns: [customer_id]
        to_columns: [customer_id]
    '''
    model = ec.read_ossie(shop)
    graph = ec.from_ossie(model)
    ```

    A dataset of regions joins the graph, with an edge from `customers`, and the model is written
    back out, with its description from the model it came from:

    ```{python}
    graph.add_node(
        "regions",
        source="shop.public.regions",
        primary_key=["region_id"],
        fields=[{"name": "region_id", "expression": {"sql": "id"}}],
    )
    graph.add_edge(
        "customers",
        "regions",
        name="customers_to_regions",
        from_columns=["region_id"],
        to_columns=["region_id"],
    )

    new_model = ec.to_ossie(graph, model=model)

    print(new_model["description"])
    [(r["from"], r["to"]) for r in new_model["relationships"]]
    ```

    An edge that joins on a field its dataset doesn't have is caught before the model is
    written:

    ```{python}
    graph.add_edge(
        "orders", "regions", name="orders_to_regions", from_columns=["region"],
        to_columns=["region_id"],
    )

    try:
        ec.to_ossie(graph, model=model)
    except ec.OssieError as e:
        print(e)
    ```
    """
    model = dict(model or {})
    name = model.get("name", graph.get_graph_name())
    if not name:
        raise ValueError("The model needs a name: give the graph one, or pass model={'name': ...}")
    node_rows = _nodes_of(graph)
    labels = {nid: label for nid, label, _ in node_rows}
    datasets = []
    for _, label, attrs in node_rows:
        if "source_identifier" in attrs:
            attrs["source"] = {"kind": "table", "identifier": attrs["source_identifier"]}
        datasets.append({"name": label, **{k: attrs[k] for k in _DATASET_KEYS[1:] if k in attrs}})
    relationships = []
    for source, target, _, attrs in _edges_of(graph):
        attrs = {**attrs, "from": labels[source], "to": labels[target]}
        relationships.append({k: attrs[k] for k in _RELATIONSHIP_KEYS if k in attrs})

    out: dict = {"version": VERSION, "name": name}
    parts = {**model, "datasets": datasets}
    if relationships or "relationships" in model:
        parts["relationships"] = relationships
    out.update((key, parts[key]) for key in _MODEL_KEYS if key in parts)
    _check(out, "model")
    if filepath is not None:
        _write(out, filepath)
    return out


# =============================================================================
# Join paths: the steps of the wide table interface (Layer 3, Section 4) and the paths they make
# =============================================================================

# The ways a step crosses a relationship of each cardinality: forward, from its `from` dataset to
# its `to` dataset, and back, always towards the one side
_CROSSINGS = {"ManyToOne": (True,), "OneToMany": (False,), "OneToOne": (True, False)}

_STEP_SCHEMA = {
    "step": pl.Int64,
    "source": pl.String,
    "target": pl.String,
    "relationship": pl.String,
    "source_columns": pl.List(pl.String),
    "target_columns": pl.List(pl.String),
    "edge": pl.Int64,
}


def _steps(graph: Graph) -> list[dict]:
    """The steps of the graph's join paths, in the order of the edges they cross (a OneToOne
    relationship's forward step first), each with the node IDs it goes between."""
    if not graph.is_directed():
        raise ValueError(
            "Join paths need a directed graph, with an edge from each relationship's `from` "
            "dataset to its `to` dataset, as from_ossie() gives"
        )
    steps = []
    for eid, _, _ in sorted(graph._graph.edges()):
        edge = graph.get_edge(eid)
        attrs = edge.attributes or {}
        cardinality = attrs.get("cardinality", "ManyToOne")
        if cardinality not in _CROSSINGS:
            raise ValueError(
                f"Edge {eid} has the cardinality {cardinality!r}; a relationship's is "
                "'ManyToOne', 'OneToMany' or 'OneToOne'"
            )
        if edge.source == edge.target:
            continue
        for forward in _CROSSINGS[cardinality]:
            ends = [
                (edge.source, attrs.get("from_columns")),
                (edge.target, attrs.get("to_columns")),
            ]
            (source, source_columns), (target, target_columns) = ends if forward else ends[::-1]
            steps.append({
                "source": source,
                "target": target,
                "relationship": attrs.get("name"),
                "source_columns": source_columns,
                "target_columns": target_columns,
                "cardinality": cardinality,
                "edge": eid,
            })
    return steps


def _paths(steps: list[dict], source: int, target: int) -> Iterator[list[int]]:
    """Each path from `source` to `target`, as the indices of its steps, depth first in the order
    of the steps. A path repeats no dataset, so that from a dataset to itself is empty."""
    if source == target:
        yield []
        return
    out: dict[int, list[int]] = {}
    into: dict[int, list[int]] = {}
    for i, step in enumerate(steps):
        out.setdefault(step["source"], []).append(i)
        into.setdefault(step["target"], []).append(step["source"])
    # Only the datasets that reach the target can be on a path to it
    useful, stack = {target}, [target]
    while stack:
        for node in into.get(stack.pop(), ()):
            if node not in useful:
                useful.add(node)
                stack.append(node)
    if source not in useful:
        return
    path: list[int] = []
    seen = {source}
    branches = [iter(out.get(source, ()))]
    while branches:
        i = next(branches[-1], None)
        if i is None:
            branches.pop()
            if path:
                seen.discard(steps[path.pop()]["target"])
            continue
        node = steps[i]["target"]
        if node in seen or node not in useful:
            continue
        if node == target:
            yield [*path, i]
            continue
        path.append(i)
        seen.add(node)
        branches.append(iter(out.get(node, ())))


def _step_rows(graph: Graph, steps: list[dict], path: list[int]) -> list[dict]:
    label = graph.get_label_from_id
    return [
        {
            "step": n,
            "source": label(steps[i]["source"]),
            "target": label(steps[i]["target"]),
            **{key: steps[i][key] for key in ("relationship", "source_columns", "target_columns",
                                              "edge")},
        }
        for n, i in enumerate(path, 1)
    ]


def _join_steps(graph: Graph) -> Graph:
    keys = ("relationship", "source_columns", "target_columns", "cardinality", "edge")
    return _build_graph(
        _nodes_of(graph),
        [(step["source"], step["target"], None, {key: step[key] for key in keys})
         for step in _steps(graph)],
        directed=True,
        weighted=False,
        graph_name=graph.get_graph_name(),
        code="G.join_steps()",
        keys_are_ids=True,
    )


def _join_paths(graph: Graph, source: int, target: int) -> pl.DataFrame:
    steps = _steps(graph)
    rows = [{"path": n, **row} for n, path in enumerate(_paths(steps, source, target), 1)
            for row in _step_rows(graph, steps, path)]
    return pl.DataFrame(rows, schema={"path": pl.Int64, **_STEP_SCHEMA})


def _describe(steps: list[dict], path: list[int]) -> str:
    """A path in a message, by the names of its relationships."""
    names = [steps[i]["relationship"] or f"edge {steps[i]['edge']}" for i in path]
    return ", then ".join(names)


def _join_path(graph: Graph, source: int, target: int) -> pl.DataFrame:
    steps = _steps(graph)
    found = list(itertools.islice(_paths(steps, source, target), 2))
    if len(found) == 1:
        return pl.DataFrame(_step_rows(graph, steps, found[0]), schema=_STEP_SCHEMA)
    label = graph.get_label_from_id
    ends = f"from {label(source)} to {label(target)}"
    if not found:
        message = f"no path leads {ends}"
        if next(_paths(steps, target, source), None) is not None:
            message += (
                f"; one leads from {label(target)} to {label(source)}, but a step crosses a "
                "relationship only towards its one side"
            )
    else:
        message = (
            f"two or more paths lead {ends}, so a join of the two is ambiguous: "
            f"{_describe(steps, found[0])}; or {_describe(steps, found[1])}"
        )
    raise JoinPathError(
        "E_AMBIGUOUS_PATH" if found else "E_NO_PATH",
        message,
        source=label(source),
        target=label(target),
        paths=[[steps[i]["relationship"] for i in path] for path in found],
    )


# =============================================================================
# Reachability: which datasets a query's metrics, or its anchor, reach (Layer 3, Sections 5.3
# and 5.6)
# =============================================================================

# An identifier of Layer 1: regular, or in double quotes, in which "" is a quote
_REGULAR = r"[A-Za-z_][A-Za-z0-9_$]*"
_IDENTIFIER = rf'{_REGULAR}|"(?:[^"]|"")+"'
_REFERENCE = re.compile(rf"(?:{_IDENTIFIER})(?:\.(?:{_IDENTIFIER}))*")

# The parts of an expression to look for references in: string literals, comments and numbers
# are matched only to be skipped, so that `'a.b'` and `1.5e3` aren't read as references
_SQL_TOKENS = re.compile(
    rf"'(?:[^']|'')*'|--[^\n]*|/\*.*?\*/|[0-9][0-9A-Za-z_.]*"
    rf"|(?P<reference>(?:{_IDENTIFIER})(?:\s*\.\s*(?:{_IDENTIFIER}))*)",
    re.S,
)

_REACHABILITY_SCHEMA = {
    "metric": pl.String,
    "home": pl.String,
    "part": pl.String,
    "entry": pl.String,
    "target": pl.String,
    "reaches": pl.Boolean,
    "code": pl.String,
}


def _normal(identifier: str) -> str:
    """An identifier in its normalized form (Layer 1): a regular one upper-cased, a quoted one
    without its quotes."""
    if identifier.startswith('"'):
        return identifier[1:-1].replace('""', '"')
    return identifier.upper()


def _normal_name(name: str) -> str:
    """A name of the model, as the normalized form of the identifier that would write it."""
    return name.upper() if re.fullmatch(_REGULAR, name) else name


def _references(sql: str) -> list[list[str]]:
    """The qualified references of an expression (`dataset.field`, say), each as its parts."""
    return [
        parts
        for found in _SQL_TOKENS.finditer(sql)
        if found.group("reference") and len(parts := re.findall(_IDENTIFIER, found.group(0))) > 1
    ]


def _entries(value: Any, key: str, part: str) -> list[str]:
    """The references of a query's `dimensions` or `metrics`, each a string or, as in a query's
    JSON, an object with the reference under `key` and an alias."""
    if value is None:
        return []
    items = [value] if isinstance(value, (str, dict)) else list(value)
    out = []
    for item in items:
        reference = item.get(key) if isinstance(item, dict) else item
        if not isinstance(reference, str) or not _REFERENCE.fullmatch(reference):
            raise ValueError(
                f"Each entry of `{part}=` must be a reference such as 'orders.amount', or an "
                f"object with the reference as {key!r}; got {item!r}"
            )
        out.append(reference)
    return out


class _Resolver:
    """The datasets of a graph, and the fields and metrics they declare, by their normalized
    names, to resolve a query's references against, with the model's own metrics if given."""

    def __init__(self, graph: Graph, model: Optional[dict]):
        self.graph = graph
        self.datasets: dict[str, int] = {}
        for node in sorted(graph.get_node_ids(limit=None)):
            label = graph.get_label_from_id(node)
            if isinstance(label, str):
                self.datasets.setdefault(_normal_name(label), node)
        self.model = model
        self.metrics = {_normal_name(m["name"]): m for m in (model or {}).get("metrics", [])}

    def dataset(self, identifier: str, reference: str) -> int:
        node = self.datasets.get(_normal(identifier))
        if node is None:
            raise NodeNotFoundError(
                f"{reference} does not resolve: the graph has no dataset {identifier}"
            )
        return node

    def member(self, parts: list[str], reference: str) -> tuple[int, Optional[str]]:
        """The dataset of a `dataset.member` reference, and whether the member is a "field" or a
        "metric" (None for a dataset without `fields` or `metrics` attributes to say)."""
        if len(parts) != 2:
            raise ValueError(
                f"{reference} is not a reference to a field or metric, as dataset.name"
            )
        node = self.dataset(parts[0], reference)
        attrs = self.graph.get_node(node).attributes or {}
        if "fields" not in attrs and "metrics" not in attrs:
            return node, None
        name = _normal(parts[1])
        for kind in ("field", "metric"):
            for item in attrs.get(kind + "s") or []:
                if isinstance(item, dict) and _normal_name(str(item.get("name"))) == name:
                    return node, kind
        raise ValueError(
            f"{reference} does not resolve: the dataset {self.graph.get_label_from_id(node)} "
            f"has no field or metric {parts[1]}"
        )

    def dimension(self, reference: str) -> int:
        node, kind = self.member(re.findall(_IDENTIFIER, reference), reference)
        if kind == "metric":
            raise ValueError(f"The dimension {reference} is a metric; a dimension names a field")
        return node

    def homes(self, reference: str) -> list[int]:
        """The home datasets of a metric: its own dataset, for a dataset-scoped metric, or the
        datasets its expression reads, for a model-scoped one (Section 5.2)."""
        parts = re.findall(_IDENTIFIER, reference)
        if len(parts) > 1:
            node, kind = self.member(parts, reference)
            if kind == "field":
                raise ValueError(f"The metric {reference} is a field; a metric names a metric")
            return [node]
        if self.model is None:
            raise ValueError(
                f"{reference} is a model-scoped metric, which the graph doesn't hold; pass the "
                "model as `model=` to resolve it"
            )
        metric = self.metrics.get(_normal(parts[0]))
        if metric is None:
            raise ValueError(f"{reference} does not resolve: the model has no metric {parts[0]}")
        sql = metric["expression"].get("sql")
        if sql is None:
            raise ValueError(
                f"The metric {reference} has no `sql` expression, only nonportable dialects, so "
                "the datasets it reads aren't known"
            )
        homes = list(dict.fromkeys(self.dataset(p[0], f"{reference} ({sql})")
                                   for p in _references(sql)))
        if not homes:
            raise ValueError(
                f"The metric {reference} reads no dataset ({sql}), so it has no home dataset"
            )
        return homes

    def filter_dataset(self, sql: str) -> Optional[int]:
        """The dataset whose fields a filter reads, or None for a filter that reads none."""
        datasets: dict[int, None] = {}
        for parts in _references(sql):
            node, kind = self.member(parts[:2], ".".join(parts))
            if kind == "metric":
                raise ValueError(
                    f"The filter reads the metric {'.'.join(parts)}; a filter reads fields only: "
                    f"{sql}"
                )
            datasets[node] = None
        if len(datasets) > 1:
            names = ", ".join(self.graph.get_label_from_id(n) for n in datasets)
            raise ValueError(
                f"The filter reads the datasets {names}; a filter reads the fields of one: {sql}"
            )
        return next(iter(datasets), None)


class _Query:
    """A query of the wide table interface, its references resolved: the dataset of each
    dimension, the home datasets of each metric and the filter's dataset, with the steps that
    lead between datasets."""

    def __init__(self, graph: Graph, dimensions: Any, metrics: Any, filters: Any, model: Any):
        if filters is None:
            filters = []
        elif isinstance(filters, str):
            filters = [filters]
        else:
            filters = list(filters)
        if len(filters) > 1:
            raise ValueError(
                f"The query has {len(filters)} filters; the wide table interface takes at most "
                "one"
            )
        dimensions = _entries(dimensions, "field", "dimensions")
        metrics = _entries(metrics, "metric", "metrics")
        if not dimensions and not metrics:
            raise ValueError("A query needs a dimension or a metric")

        names = _Resolver(graph, None if model is None else read_ossie(model, kind="model"))
        self.graph = graph
        self.dims = [(reference, names.dimension(reference)) for reference in dimensions]
        self.homes = [(reference, names.homes(reference)) for reference in metrics]
        self.filter = filters[0] if filters else None
        self.target = names.filter_dataset(self.filter) if filters else None
        self.steps = _steps(graph)
        self.out: dict[int, set[int]] = {}
        for step in self.steps:
            self.out.setdefault(step["source"], set()).add(step["target"])
        self.reached: dict[int, set[int]] = {}

    def reaches(self, source: int, dataset: int) -> bool:
        if source not in self.reached:
            seen, stack = {source}, [source]
            while stack:
                for node in self.out.get(stack.pop(), ()):
                    if node not in seen:
                        seen.add(node)
                        stack.append(node)
            self.reached[source] = seen
        return dataset in self.reached[source]

    def anchors(self) -> tuple[list[int], list[int]]:
        """The datasets of the dimensions, and those of them that reach the others (Section
        5.6)."""
        datasets = list(dict.fromkeys(d for _, d in self.dims))
        return datasets, [a for a in datasets if all(self.reaches(a, d) for d in datasets)]


def _check_reachability(
    graph: Graph, dimensions: Any, metrics: Any, filters: Any, model: Any
) -> pl.DataFrame:
    query = _Query(graph, dimensions, metrics, filters, model)
    dims, homes, target, reaches = query.dims, query.homes, query.target, query.reaches
    label = graph.get_label_from_id
    rows = []

    def row(metric, home, part, entry, dataset, code):
        """A row for a home dataset and a dataset it must reach, with `code` if it doesn't."""
        ok = reaches(home, dataset)
        rows.append((metric, label(home), part, entry, label(dataset), ok, None if ok else code))

    if homes:
        # A metric reaches a dataset only if each of its home datasets does
        some = {d for _, d in dims if any(all(reaches(h, d) for h in hs) for _, hs in homes)}
        for metric, hs in homes:
            for home in hs:
                for entry, d in dims:
                    row(metric, home, "dimension", entry, d,
                        "E_PARTIAL_DIMENSION_REACHABILITY" if d in some else "E_NO_PATH")
                if target is not None:
                    row(metric, home, "filter", query.filter, target, "E_UNSUPPORTED_FILTER_PATH")
    else:
        # The anchor is the dimension dataset that reaches the others. Failing one, the rows of
        # every dimension dataset show why none does; with several, each reaches the others
        datasets, anchors = query.anchors()
        for home in anchors or datasets:
            for entry, d in dims:
                if len(anchors) > 1 and d != home and d in anchors:
                    rows.append((None, label(home), "dimension", entry, label(d), True,
                                 "E_AMBIGUOUS_PATH"))
                else:
                    row(None, home, "dimension", entry, d, "E_NO_ANCHOR")
            if target is not None and len(anchors) == 1:
                row(None, home, "filter", query.filter, target, "E_UNSUPPORTED_FILTER_PATH")
    return pl.DataFrame(rows, schema=_REACHABILITY_SCHEMA, orient="row")


# =============================================================================
# Join trees: the joins of each branch of a query's lowering (Layer 3, Sections 5.4 to 5.6)
# =============================================================================

_TREE_SCHEMA = {"home": pl.String, **{k: v for k, v in _STEP_SCHEMA.items() if k != "step"}}


def _reachability_error(query: _Query) -> Optional[JoinPathError]:
    """The first error of rows 13 to 17 of Section 8 that the query's reachability raises, with
    the message of the reference lowering, or None."""
    label = query.graph.get_label_from_id
    dims, homes, reaches = query.dims, query.homes, query.reaches

    def miss(hs: list[int], dataset: int) -> Optional[int]:
        """The first home dataset of a metric that doesn't reach `dataset`, or None."""
        return next((h for h in hs if not reaches(h, dataset)), None)

    def error(code, message, source=None, target=None):
        return JoinPathError(code, message, source=source, target=target)

    target = query.target
    if homes:
        for entry, d in dims:
            if all(miss(hs, d) is not None for _, hs in homes):
                metric, hs = homes[0]
                return error(
                    "E_NO_PATH",
                    f"metric {metric} does not reach {label(d)}, the dataset of dimension "
                    f"{entry}, and nor does any other metric",
                    label(miss(hs, d)), label(d),
                )
        for entry, d in dims:
            for metric, hs in homes:
                if (home := miss(hs, d)) is not None:
                    return error(
                        "E_PARTIAL_DIMENSION_REACHABILITY",
                        f"metric {metric} does not reach {label(d)}, the dataset of dimension "
                        f"{entry}",
                        label(home), label(d),
                    )
        if target is not None:
            for metric, hs in homes:
                if (home := miss(hs, target)) is not None:
                    return error(
                        "E_UNSUPPORTED_FILTER_PATH",
                        f"metric {metric} does not reach {label(target)}, the dataset of the "
                        "filter",
                        label(home), label(target),
                    )
        return None
    datasets, anchors = query.anchors()
    if not anchors:
        names = ", ".join(label(d) for d in datasets)
        return error("E_NO_ANCHOR", f"none of the datasets {names} reaches the others")
    if len(anchors) > 1:
        names = ", ".join(label(d) for d in anchors)
        return error(
            "E_AMBIGUOUS_PATH",
            f"each of the datasets {names} reaches the others, so the query's anchor is "
            "ambiguous",
            label(anchors[0]), label(anchors[1]),
        )
    if target is not None and not reaches(anchors[0], target):
        return error(
            "E_UNSUPPORTED_FILTER_PATH",
            f"the anchor {label(anchors[0])} does not reach {label(target)}, the dataset of the "
            "filter",
            label(anchors[0]), label(target),
        )
    return None


def _join_tree(
    graph: Graph, dimensions: Any, metrics: Any, filters: Any, model: Any
) -> pl.DataFrame:
    query = _Query(graph, dimensions, metrics, filters, model)
    if (error := _reachability_error(query)) is not None:
        raise error
    label = graph.get_label_from_id
    steps = query.steps
    # A branch for each home dataset, in the order of the metrics, or one from the anchor
    if query.homes:
        homes = list(dict.fromkeys(h for _, hs in query.homes for h in hs))
    else:
        homes = query.anchors()[1]
    needed = [d for _, d in query.dims]
    if query.target is not None:
        needed.append(query.target)
    needed = list(dict.fromkeys(needed))

    trees = []
    for home in homes:
        paths = []
        for dataset in needed:
            found = list(_paths(steps, home, dataset))
            if len(found) > 1:
                raise JoinPathError(
                    "E_AMBIGUOUS_PATH",
                    f"{len(found)} paths lead from {label(home)} to {label(dataset)}",
                    source=label(home),
                    target=label(dataset),
                    paths=[[steps[i]["relationship"] for i in path] for path in found],
                )
            paths.append(found[0])
        trees.append((home, paths))

    rows = []
    for home, paths in trees:
        rows.append({"home": label(home), "target": label(home)})
        # The one path to each dataset makes the branch a tree, so each dataset it reads is
        # joined once, by the first path that crosses to it
        joined = {home}
        for path in paths:
            for i in path:
                if steps[i]["target"] not in joined:
                    joined.add(steps[i]["target"])
                    row = _step_rows(graph, steps, [i])[0]
                    del row["step"]
                    rows.append({"home": label(home), **row})
    return pl.DataFrame(rows, schema=_TREE_SCHEMA)


# =============================================================================
# The audit of a model's relationships
# =============================================================================

_AUDIT_SCHEMA = {
    "kind": pl.String,
    "severity": pl.String,
    "datasets": pl.List(pl.String),
    "relationships": pl.List(pl.String),
    "message": pl.String,
}

# The order of the findings, each kind with its severity
_KINDS = {
    "ambiguous_path": "warning",
    "duplicate_relationships": "warning",
    "cycle": "warning",
    "island": "warning",
    "search_stopped": "warning",
    "self_relationship": "info",
    "bridge": "info",
    "unreached": "info",
}


def _names(labels: list) -> str:
    return ", ".join(str(x) for x in labels)


def _search(steps: list[dict], out: dict[int, list[int]], source: int, budget: int,
            back: bool) -> tuple[dict[int, list[list[int]]], int, bool]:
    """Each path from `source`, depth first, as the indices of its steps, by the dataset it ends
    at; or, if `back`, each cycle through `source` and datasets after it in node order. Stops
    after `budget` paths, and says whether it did."""
    found: dict[int, list[list[int]]] = {}
    count = 0
    path: list[int] = []
    seen = {source}
    branches = [iter(out.get(source, ()))]
    while branches:
        i = next(branches[-1], None)
        if i is None:
            branches.pop()
            if path:
                seen.discard(steps[path.pop()]["target"])
            continue
        node = steps[i]["target"]
        if back:
            if node == source:
                found.setdefault(node, []).append([*path, i])
                continue
            if node < source or node in seen:
                continue
        elif node in seen:
            continue
        count += 1
        if count > budget:
            return found, count - 1, True
        if not back:
            found.setdefault(node, []).append([*path, i])
        path.append(i)
        seen.add(node)
        branches.append(iter(out.get(node, ())))
    return found, count, False


def _parts(nodes: list[int], links: list[tuple[int, int]]) -> list[list[int]]:
    """The connected parts of an undirected graph, each in node order, in the order of their
    first nodes."""
    parent = {n: n for n in nodes}

    def root(n: int) -> int:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for a, b in links:
        parent[root(a)] = root(b)
    parts: dict[int, list[int]] = {}
    for n in nodes:
        parts.setdefault(root(n), []).append(n)
    return list(parts.values())


def _bridges(nodes: list[int], links: list[tuple[int, int]]) -> list[int]:
    """The articulation points of an undirected graph (Tarjan's lowpoints, without recursion)."""
    adjacent: dict[int, set[int]] = {n: set() for n in nodes}
    for a, b in links:
        adjacent[a].add(b)
        adjacent[b].add(a)
    depth: dict[int, int] = {}
    low: dict[int, int] = {}
    cut = set()
    for start in nodes:
        if start in depth:
            continue
        depth[start] = low[start] = 0
        children = 0
        stack = [(start, None, iter(sorted(adjacent[start])))]
        while stack:
            node, parent, rest = stack[-1]
            nxt = next(rest, None)
            if nxt is None:
                stack.pop()
                if parent is not None:
                    low[parent] = min(low[parent], low[node])
                    if parent != start and low[node] >= depth[parent]:
                        cut.add(parent)
                continue
            if nxt == parent:
                continue
            if nxt in depth:
                low[node] = min(low[node], depth[nxt])
            else:
                depth[nxt] = low[nxt] = depth[node] + 1
                if node == start:
                    children += 1
                stack.append((nxt, node, iter(sorted(adjacent[nxt]))))
        if children > 1:
            cut.add(start)
    return [n for n in nodes if n in cut]


def _audit(graph: Graph, max_paths: int) -> pl.DataFrame:
    if max_paths < 1:
        raise ValueError(f"`max_paths=` must be at least 1; got {max_paths}")
    steps = _steps(graph)
    label = graph.get_label_from_id
    nodes = sorted(graph.get_node_ids(limit=None))
    edges = [graph.get_edge(eid) for eid, _, _ in sorted(graph._graph.edges())]

    def name(edge) -> str:
        return (edge.attributes or {}).get("name") or f"edge {edge.id}"

    def step_names(path: list[int]) -> list[str]:
        return [steps[i]["relationship"] or f"edge {steps[i]['edge']}" for i in path]

    findings: dict[str, list[tuple[list, list, str]]] = {kind: [] for kind in _KINDS}

    def add(kind: str, datasets: list[int], relationships: list[str], message: str) -> None:
        findings[kind].append(([label(d) for d in datasets], relationships, message))

    out: dict[int, list[int]] = {}
    for i, step in enumerate(steps):
        out.setdefault(step["source"], []).append(i)

    for source in nodes:
        found, _, stopped = _search(steps, out, source, max_paths, back=False)
        for target in sorted(found, key=nodes.index):
            paths = found[target]
            if len(paths) < 2:
                continue
            n = f"{'at least ' if stopped else ''}{len(paths)}"
            message = (
                f"{n} paths lead from {label(source)} to {label(target)}, so a query that joins "
                f"them raises E_AMBIGUOUS_PATH: {_describe(steps, paths[0])}; or "
                f"{_describe(steps, paths[1])}"
            )
            if len(paths) > 2:
                message += f"; and {len(paths) - 2} more"
            used = list(dict.fromkeys(r for path in paths for r in step_names(path)))
            add("ambiguous_path", [source, target], used, message)
        if stopped:
            add("search_stopped", [source], [],
                f"The search for paths from {label(source)} stopped after {max_paths} paths "
                f"(`max_paths=`), so the paths it reports from {label(source)} may not be all")

    pairs: dict[frozenset, list] = {}
    for edge in edges:
        if edge.source != edge.target:
            pairs.setdefault(frozenset((edge.source, edge.target)), []).append(edge)
    for joining in pairs.values():
        if len(joining) > 1:
            ends = sorted({joining[0].source, joining[0].target}, key=nodes.index)
            add("duplicate_relationships", ends, [name(e) for e in joining],
                f"{len(joining)} relationships join {label(ends[0])} and {label(ends[1])}: "
                f"{_names(name(e) for e in joining)}")

    order = {n: k for k, n in enumerate(nodes)}
    ranked = [{**step, "source": order[step["source"]], "target": order[step["target"]]}
              for step in steps]
    ranked_out: dict[int, list[int]] = {}
    for i, step in enumerate(ranked):
        ranked_out.setdefault(step["source"], []).append(i)
    for source in range(len(nodes)):
        found, _, stopped = _search(ranked, ranked_out, source, max_paths, back=True)
        for cycle in found.get(source, []):
            # A OneToOne relationship's two steps go there and back, which is no cycle
            if len(cycle) == 2 and steps[cycle[0]]["edge"] == steps[cycle[1]]["edge"]:
                continue
            route = " → ".join(label(nodes[ranked[i]["source"]]) for i in cycle)
            add("cycle", [nodes[ranked[i]["source"]] for i in cycle], step_names(cycle),
                f"The steps {_describe(steps, cycle)} lead from {label(nodes[source])} back to "
                f"itself ({route} → {label(nodes[source])})")
        if stopped:
            add("search_stopped", [nodes[source]], [],
                f"The search for cycles through {label(nodes[source])} stopped after "
                f"{max_paths} paths (`max_paths=`), so the cycles it reports may not be all")

    links = [(e.source, e.target) for e in edges if e.source != e.target]
    parts = _parts(nodes, links)
    if len(parts) > 1:
        for part in parts:
            add("island", part, [name(e) for e in edges if e.source in part],
                f"The model falls into {len(parts)} parts that no relationship joins; this one "
                f"has {_names(label(d) for d in part)}")

    for edge in edges:
        if edge.source == edge.target:
            add("self_relationship", [edge.source], [name(edge)],
                f"{name(edge)} joins {label(edge.source)} to itself, so it takes no part in join "
                "paths")

    for bridge in _bridges(nodes, links):
        rest = [n for n in nodes if n != bridge]
        around = [p for p in _parts(rest, [(a, b) for a, b in links if bridge not in (a, b)])
                  if any((a == bridge and b in p) or (b == bridge and a in p) for a, b in links)]
        add("bridge", [bridge], [],
            f"{label(bridge)} is the one link between {len(around)} parts of the model: "
            + "; ".join(_names(label(d) for d in p) for p in around))

    into = {step["target"] for step in steps}
    for node in nodes:
        if node not in into:
            add("unreached", [node], [],
                f"No other dataset reaches {label(node)}, so a query groups by its fields only "
                f"if {label(node)} is the home of its metrics, or its anchor")

    rows = [(kind, severity, *finding) for kind, severity in _KINDS.items()
            for finding in findings[kind]]
    return pl.DataFrame(rows, schema=_AUDIT_SCHEMA, orient="row")


# =============================================================================
# The hierarchy and audit of an ontology graph
# =============================================================================


def _extends(graph: Graph) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """The supertypes and the subtypes of each node, by the graph's `EXTENDS` edges, in the
    order of the edges."""
    if not graph.is_directed():
        raise ValueError(
            "A concept hierarchy needs a directed graph, with an EXTENDS edge from each concept "
            "to each of its supertypes, as from_ossie() gives for an ontology"
        )
    parents: dict[int, list[int]] = {}
    children: dict[int, list[int]] = {}
    for eid, source, target in sorted(graph._graph.edges()):
        if (graph.get_edge(eid).attributes or {}).get("rel") == "EXTENDS":
            parents.setdefault(source, []).append(target)
            children.setdefault(target, []).append(source)
    return parents, children


def _lineage(graph: Graph, node: int, up: bool, direct: bool) -> list[str]:
    """The supertypes (`up`) or the subtypes of a node, breadth first, without the node."""
    parents, children = _extends(graph)
    step = parents if up else children
    found: list[int] = []
    seen = {node}
    frontier = [node]
    while frontier:
        reached = []
        for current in frontier:
            for other in step.get(current, ()):
                if other not in seen:
                    seen.add(other)
                    found.append(other)
                    reached.append(other)
        frontier = [] if direct else reached
    return [graph.get_label_from_id(n) for n in found]


def _concept_type(attrs: dict) -> Optional[str]:
    labels = labels_of(attrs.get("type")) or []
    return next((label for label in labels if label in _A_TYPE), None)


_HIERARCHY_SCHEMA = {
    "concept": pl.String,
    "type": pl.String,
    "depth": pl.Int64,
    "parents": pl.List(pl.String),
    "children": pl.List(pl.String),
}


def _hierarchy(graph: Graph) -> pl.DataFrame:
    parents, children = _extends(graph)
    label = graph.get_label_from_id
    nodes = []
    types = {}
    for node in sorted(graph.get_node_ids(limit=None)):
        attrs = graph.get_node(node).attributes or {}
        if "Concept" in (labels_of(attrs.get("type")) or []) or node in parents or node in children:
            nodes.append(node)
            types[node] = _concept_type(attrs)
    cycles = _extends_cycles({n: parents.get(n, []) for n in nodes})
    if cycles:
        route = " → ".join(str(label(n)) for n in cycles[0])
        raise ValueError(f"The EXTENDS edges lead from {label(cycles[0][0])} back to itself "
                         f"({route}), so its concepts have no depth")
    # The longest path up to a concept that extends none, each concept after its supertypes
    depth: dict[int, int] = {}
    waiting = {n: len(set(parents.get(n, []))) for n in nodes}
    ready = [n for n in nodes if not waiting[n]]
    while ready:
        node = ready.pop()
        depth[node] = max((depth[p] + 1 for p in parents.get(node, [])), default=0)
        for child in dict.fromkeys(children.get(node, [])):
            waiting[child] -= 1
            if not waiting[child]:
                ready.append(child)
    rows = [
        (label(n), types[n], depth[n], [label(p) for p in dict.fromkeys(parents.get(n, []))],
         [label(c) for c in dict.fromkeys(children.get(n, []))])
        for n in sorted(nodes, key=lambda n: depth[n])
    ]
    return pl.DataFrame(rows, schema=_HIERARCHY_SCHEMA, orient="row")


def _graph_concepts(graph: Graph) -> list[dict]:
    """The concepts of an ontology graph, as from_ossie() makes one, each as a concept of the
    ontology (its `relationships` the held ones, then those of its edges, then its reified
    ones), with `built_in` for a built-in concept and its `description`, `requires` and
    `derived_by` if it has them."""
    parents, _ = _extends(graph)
    label = graph.get_label_from_id
    concepts: dict[int, dict] = {}
    reified = []
    for node in sorted(graph.get_node_ids(limit=None)):
        attrs = graph.get_node(node).attributes or {}
        labels = labels_of(attrs.get("type")) or []
        if "Concept" in labels:
            concepts[node] = {
                "name": label(node),
                "type": _concept_type(attrs) or "EntityType",
                "extends": [label(p) for p in parents.get(node, [])],
                "identify_by": list(attrs.get("identify_by", [])),
                "relationships": list(attrs.get("relationships", [])),
                "built_in": bool(attrs.get("built_in")),
            }
            for key in ("description", "requires", "derived_by"):
                if key in attrs:
                    concepts[node][key] = attrs[key]
        elif "Relationship" in labels:
            reified.append(attrs)
    if not concepts:
        raise ValueError(
            "The graph has no concepts (nodes labeled Concept), as from_ossie() gives for an "
            "ontology"
        )
    for eid, source, target in sorted(graph._graph.edges()):
        attrs = graph.get_edge(eid).attributes or {}
        if source in concepts and attrs.get("rel") not in (None, "EXTENDS", "ROLE"):
            relationship = {"name": attrs["rel"], "roles": [{"concept": label(target)}]}
            relationship.update((k, v) for k, v in attrs.items() if k != "rel")
            concepts[source]["relationships"].append(relationship)
    by_name = {concept["name"]: concept for concept in concepts.values()}
    for attrs in reified:
        if attrs.get("concept") in by_name:
            by_name[attrs["concept"]]["relationships"].append(
                {k: v for k, v in attrs.items() if k not in ("type", "concept")})
    return list(concepts.values())


_ONTOLOGY_AUDIT_SCHEMA = {
    "kind": pl.String,
    "severity": pl.String,
    "concepts": pl.List(pl.String),
    "relationships": pl.List(pl.String),
    "message": pl.String,
}

# The order of the findings, each kind with its severity
_ONTOLOGY_KINDS = {
    "no_identifier": "warning",
    "identifier_conflict": "warning",
    "verbalization_mismatch": "warning",
    "shadowed_relationship": "warning",
    "redundant_extends": "info",
    "unused_value_type": "info",
    "island": "info",
}

_PLACEHOLDER = re.compile(r"\{([^{}]*)\}")


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _verbalization_problems(pattern: str, roles: list[tuple[str, str]]) -> list[str]:
    """What doesn't fit in a `verbalizes` pattern of a relationship whose roles are `roles`,
    each (concept, the name it goes by): a placeholder is `{Concept}` for a role that goes by
    its concept's name, `{Concept:name}` for a named one, and each role needs one."""

    def placeholder(concept: str, name: str) -> str:
        return f"{{{concept}}}" if name == concept else f"{{{concept}:{name}}}"

    by_name = {name: concept for concept, name in roles}
    mentioned = set()
    problems = []
    for written in _PLACEHOLDER.findall(pattern):
        concept, _, role = written.partition(":")
        name = role or concept
        played = [n for c, n in roles if c == concept]
        if name in by_name and (not role or by_name[name] == concept):
            mentioned.add(name)
        elif name in by_name:
            problems.append(f"{{{written}}} should be {placeholder(by_name[name], name)}, as "
                            f"{by_name[name]} plays {name}")
            mentioned.add(name)
        elif len(played) == 1:
            problems.append(f"{{{written}}} should be {placeholder(concept, played[0])}, the "
                            f"role {concept} plays")
            mentioned.add(played[0])
        else:
            problems.append(f"{{{written}}} names no role of the relationship (its roles go by "
                            f"{_and(list(by_name))})")
    missing = [placeholder(c, n) for c, n in roles if n not in mentioned]
    if missing:
        problems.append(f"it has no {_and(missing)}")
    return problems


def _ontology_audit(graph: Graph, kinds: Optional[list[str]] = None) -> pl.DataFrame:
    if isinstance(kinds, str):
        raise TypeError(f"kinds= should be a list of kinds, such as [{kinds!r}], not a string")
    unknown = [kind for kind in kinds or [] if kind not in _ONTOLOGY_KINDS]
    if unknown:
        raise ValueError(f"kinds= has {_and([repr(k) for k in unknown])}, "
                         f"{'which is not a kind' if len(unknown) == 1 else 'which are not kinds'} "
                         f"of finding; the kinds are {_and(list(_ONTOLOGY_KINDS))}")
    wanted = set(_ONTOLOGY_KINDS if kinds is None else kinds)
    concepts = _graph_concepts(graph)
    known = _Concepts(concepts)
    declared = [c for c in concepts if not c["built_in"]]
    entities = [c["name"] for c in declared if c["type"] == "EntityType"]
    findings: dict[str, list[tuple[list, list, str]]] = {kind: [] for kind in _ONTOLOGY_KINDS}

    def add(kind: str, names: list[str], relationships: list[str], message: str) -> None:
        findings[kind].append((list(dict.fromkeys(names)), relationships, message))

    for name in entities if "no_identifier" in wanted else []:
        if not any(known.identifiers.get(a) for a in known.ancestors(name)):
            add("no_identifier", [name], [],
                f"{name} declares no identify_by and inherits none, so nothing identifies its "
                "objects, and a mapping can't map it by an expression alone")

    inherited: dict[str, dict[tuple, None]] = {}

    def identifiers(name: str, active: tuple = ()) -> dict[tuple, None]:
        """The nearest identify_by on each path up from the concept, as (declaring concept,
        relationships), in the order of `extends`."""
        if known.identifiers.get(name):
            return {(name, tuple(known.identifiers[name])): None}
        if name in inherited or name in active:
            return inherited.get(name, {})
        found: dict[tuple, None] = {}
        for parent in known.supertypes.get(name, []):
            found.update(identifiers(parent, (*active, name)))
        inherited[name] = found
        return found

    for name in entities if "identifier_conflict" in wanted else []:
        if known.identifiers.get(name):
            continue
        union = identifiers(name)
        # Reported where the paths meet, not again below
        each = [identifiers(parent) for parent in known.supertypes.get(name, [])]
        if len(union) > 1 and all(len(found) < len(union) for found in each):
            ways = [f"{d}'s ({', '.join(ids)})" for d, ids in union]
            first = next(a for a in known.ancestors(name) if known.identifiers.get(a))
            add("identifier_conflict", [name, *(d for d, _ in union)],
                [f"{d}.{i}" for d, ids in union for i in ids],
                f"{name} declares no identify_by and inherits {len(union)} that differ, "
                f"{_and(ways)}, so which one identifies a {name} depends on the order of "
                f"extends ({first}'s comes first)")

    for concept in concepts if "verbalization_mismatch" in wanted else []:
        owner = concept["name"]
        for relationship in concept["relationships"]:
            roles = [(owner, owner)] + [(r["concept"], r.get("name", r["concept"]))
                                        for r in relationship.get("roles", [])]
            full = f"{owner}.{relationship['name']}"
            for pattern in relationship.get("verbalizes", []):
                problems = _verbalization_problems(pattern, roles)
                if problems:
                    add("verbalization_mismatch", [owner, *(c for c, _ in roles[1:])], [full],
                        f"{full} verbalizes {pattern!r}: {'; '.join(problems)}")

    for concept in declared if "shadowed_relationship" in wanted else []:
        name = concept["name"]
        for relationship in concept["relationships"]:
            rel = relationship["name"]
            above = next((a for a in known.ancestors(name)[1:]
                          if rel in known.relationships.get(a, {})), None)
            if above is None:
                continue
            message = (f"{name} declares {rel}, which it also inherits from {above}, so for "
                       f"{name} the name means {name}.{rel}, and {above}.{rel} is hidden")
            mine = [r["concept"] for r in relationship.get("roles", [])]
            theirs = [r["concept"] for r in known.relationships[above][rel].get("roles", [])]
            if mine != theirs:
                message += (f"; the two relate {name} to {_and(mine) if mine else 'nothing'} "
                            f"and {above} to {_and(theirs) if theirs else 'nothing'}")
            add("shadowed_relationship", [name, above], [f"{name}.{rel}", f"{above}.{rel}"],
                message)

    for concept in declared if "redundant_extends" in wanted else []:
        name, parents = concept["name"], concept["extends"]
        for parent in parents:
            if parent == "Any" and concept["type"] == "EntityType":
                add("redundant_extends", [name, parent], [],
                    f"{name} extends Any, which every entity type extends without saying so")
                continue
            through = next((p for p in parents
                            if p != parent and parent in known.ancestors(p)[1:]), None)
            if through is not None:
                add("redundant_extends", [name, parent, through], [],
                    f"{name} extends {parent} both directly and through {through}, which "
                    f"extends {parent} already")

    used = set()
    for concept in concepts:
        if concept["relationships"]:
            used.add(concept["name"])
        for relationship in concept["relationships"]:
            used.update(r["concept"] for r in relationship.get("roles", []))
    pending = list(used)
    while pending:
        for parent in known.supertypes.get(pending.pop(), []):
            if parent not in used:
                used.add(parent)
                pending.append(parent)
    for concept in declared if "unused_value_type" in wanted else []:
        if concept["type"] == "ValueType" and concept["name"] not in used:
            add("unused_value_type", [concept["name"]], [],
                f"{concept['name']} plays no role in a relationship, nor does a value type that "
                "extends it")

    # The entity types that extends and relationships join, but for Any, which joins them all
    nodes = [c["name"] for c in concepts if c["type"] == "EntityType" and c["name"] != "Any"]
    index = {name: i for i, name in enumerate(nodes)}
    links = []
    owned: dict[str, list[str]] = {}
    for concept in concepts:
        name = concept["name"]
        if name not in index:
            continue
        links += [(index[name], index[p]) for p in concept["extends"] if p in index]
        for relationship in concept["relationships"]:
            owned.setdefault(name, []).append(f"{name}.{relationship['name']}")
            links += [(index[name], index[r["concept"]])
                      for r in relationship.get("roles", []) if r["concept"] in index]
    parts = _parts(list(range(len(nodes))), links) if "island" in wanted else []
    if len(parts) > 1:
        for part in parts:
            names = [nodes[i] for i in part]
            add("island", names, [r for n in names for r in owned.get(n, [])],
                f"The entity types fall into {len(parts)} parts that no relationship or extends "
                f"joins; this one has {_names(names)}")

    rows = [(kind, severity, *finding) for kind, severity in _ONTOLOGY_KINDS.items()
            for finding in findings[kind]]
    return pl.DataFrame(rows, schema=_ONTOLOGY_AUDIT_SCHEMA, orient="row")


# =============================================================================
# The sentences and the schema of an ontology
# =============================================================================

_SENTENCE_SCHEMA = {
    "concept": pl.String,
    "relationship": pl.String,
    "kind": pl.String,
    "sentence": pl.String,
}

# A word ending in a hyphen binds the words after it to the role that follows (`has average-
# departure {Delay}`), so that a quantifier goes before them all
_BOUND = re.compile(r"(?<!\S)(\S+)-(?=\s)")


def _a(name: str) -> str:
    return f"an {name}" if name[:1].lower() in "aeiou" else f"a {name}"


def _shown(role: tuple[str, str]) -> str:
    """A role as a sentence writes it: its concept, after the role's name if it has one."""
    concept, name = role
    return concept if name == concept else f"{name} {concept}"


def _role_of(written: str, roles: list[tuple[str, str]]) -> Optional[int]:
    """The role a placeholder's text names, as `_verbalization_problems()` reads it, if any."""
    concept, _, role = written.partition(":")
    name = role or concept
    named = [i for i, (c, n) in enumerate(roles) if n == name]
    exact = [i for i in named if not role or roles[i][0] == concept]
    played = [i for i, (c, _) in enumerate(roles) if c == concept]
    if exact or named:
        return (exact or named)[0]
    return played[0] if len(played) == 1 else None


class _Reading:
    """A `verbalizes` pattern of a relationship whose roles are `roles`, each (concept, the
    name it goes by), as its text between placeholders and the role of each placeholder."""

    def __init__(self, pattern: str, roles: list[tuple[str, str]]):
        pieces = _PLACEHOLDER.split(pattern)
        self.roles = roles
        self.texts = pieces[0::2]
        self.written = pieces[1::2]
        self.order = [_role_of(written, roles) for written in self.written]

    def write(self, before: Optional[dict[int, str]] = None, start: str = "") -> str:
        """The sentence after the words `start`, with the words in `before` put before each
        placeholder of a role (the first of the role that `before` maps to `""` gets none, and
        the others `"that"`)."""
        before = dict(before or {})
        out = [start]
        for i, text in enumerate(self.texts):
            if i < len(self.order):
                role = self.order[i]
                word = before.get(role, "") if role is not None else ""
                if role in before and before[role] == "":
                    before[role] = "that"
                if word:
                    bound = _BOUND.search(text)
                    at = bound.start() if bound else len(text)
                    text = f"{text[:at]}{word} {text[at:]}"
            out.append(_BOUND.sub(r"\1", text))
            if i < len(self.order):
                role = self.order[i]
                if role is None:
                    concept, _, name = self.written[i].partition(":")
                    out.append(_shown((concept, name or concept)))
                else:
                    out.append(_shown(self.roles[role]))
        return _sentence(" ".join("".join(out).split()))


def _sentence(text: str) -> str:
    text = text[:1].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else f"{text}."


def _at_most_one(readings: list[_Reading], given: list[int], one: int) -> Optional[str]:
    """The sentence that says the roles `given` determine at most one `one`: "Each A ... at
    most one B" from the first reading that starts with the one given role, or else "For each
    A and B, that A ... at most one C" from the first that has every role in it."""
    roles = readings[0].roles if readings else []
    usable = [r for r in readings if one in r.order and all(g in r.order for g in given)]
    for reading in usable:
        if len(given) == 1 and reading.order[0] == given[0] and not reading.texts[0].strip():
            return reading.write({given[0]: "", one: "at most one"}, "Each ")
    if not usable:
        return None
    return usable[0].write({**{g: "that" for g in given}, one: "at most one"},
                           f"For each {_and([_shown(roles[g]) for g in given])}, ")


def _verbalize(graph: Graph) -> pl.DataFrame:
    concepts = _graph_concepts(graph)
    known = _Concepts(concepts)
    rows = []
    for concept in concepts:
        if concept["built_in"]:
            continue
        name = concept["name"]
        for parent in concept["extends"]:
            if parent != "Any":
                rows.append((name, None, "extends", f"Each {name} is {_a(parent)}."))
        if concept["identify_by"]:
            # Each by the concept its relationship leads to, or by its name where that's a
            # built-in concept ("its name", not "its String")
            parts = []
            for rel in concept["identify_by"]:
                relationship = known.find(name, rel)
                roles = (relationship or {}).get("roles", [])
                if len(roles) == 1 and roles[0]["concept"] not in _BUILT_IN:
                    parts.append(_shown((roles[0]["concept"],
                                         roles[0].get("name", roles[0]["concept"]))))
                else:
                    parts.append(rel)
            rows.append((name, None, "identifier",
                         f"Each {name} is identified by its {_and(parts)}."))
        for relationship in concept["relationships"]:
            full = f"{name}.{relationship['name']}"
            roles = [(name, name)] + [(r["concept"], r.get("name", r["concept"]))
                                      for r in relationship.get("roles", [])]
            readings = [_Reading(p, roles) for p in relationship.get("verbalizes", [])]
            rows += [(name, full, "reading", reading.write()) for reading in readings]
            multiplicity = relationship.get("multiplicity")
            if multiplicity not in ("ManyToOne", "OneToOne") or len(roles) < 2:
                continue
            last = len(roles) - 1
            ways = [(list(range(last)), last)]
            if multiplicity == "OneToOne" and len(roles) == 2:
                ways.append(([1], 0))
            for given, one in ways:
                sentence = _at_most_one(readings, given, one)
                if sentence is not None:
                    rows.append((name, full, "multiplicity", sentence))
    return pl.DataFrame(rows, schema=_SENTENCE_SCHEMA, orient="row")


# The property types of the built-in value types, by the names `get_schema()` gives them
_PROPERTY_TYPES = {
    "String": "STRING", "Integer": "INTEGER", "Decimal": "FLOAT", "Float": "FLOAT",
    "Boolean": "BOOLEAN", "Date": "DATE", "DateTime": "DATE_TIME",
}


def _ontology_of(ontology: Any) -> Graph:
    """The graph `from_ossie()` makes of an ontology, given as a document (read and checked) or
    as that graph."""
    if isinstance(ontology, (dict, str, Path)):
        return _ontology_graph(read_ossie(ontology, kind="ontology"), None,
                               _code("from_ossie", ontology))
    if not isinstance(ontology, Graph):
        raise TypeError(
            "ontology= must be an ontology (a dict, YAML or JSON text, or a path) or the graph "
            f"from_ossie() makes of one; got {type(ontology).__name__}"
        )
    return ontology


def _declared(ontology: Graph) -> dict[str, Any]:
    """The parts of the schema an ontology (its graph) declares: `labels` and `types`, the
    properties of each label and relationship type with their types, `patterns`, each a
    `(label, type, label)` with `None` for `Any`, `described`, the lines of its concepts'
    supertypes and descriptions, and `sentences`, each with its concept."""
    concepts = [c for c in _graph_concepts(ontology) if not c["built_in"]]
    known = _Concepts(concepts)

    def property_type(concept: str) -> str:
        return next((_PROPERTY_TYPES[a] for a in known.ancestors(concept)
                     if a in _PROPERTY_TYPES), "ANY")

    # The properties of each label and relationship type, and the patterns, as materialize()
    # makes them: value relationships on the nodes, a relationship with one entity role beyond
    # its concept's as an edge (and its value roles on the edge), and one with more as a node
    # of its own, with an edge to each entity
    labels: dict[str, dict[str, str]] = {}
    types: dict[str, dict[str, str]] = {}
    patterns: dict[tuple[str, str, Optional[str]], None] = {}
    entities = [c for c in concepts if c["type"] == "EntityType" and c["name"] != "Any"]
    for concept in entities:
        name = concept["name"]
        own = labels.setdefault(name, {})
        for relationship in concept["relationships"]:
            rel, roles = relationship["name"], relationship.get("roles", [])
            entity = [r for r in roles if known.types.get(r["concept"]) == "EntityType"]
            if not roles:
                own.setdefault(rel, "BOOLEAN")
            elif not entity:
                functional = len(roles) == 1 and relationship.get("multiplicity") in _SINGLE
                own.setdefault(rel, property_type(roles[0]["concept"]) if functional else "LIST")
            elif len(entity) > 1:
                link = f"{name}.{rel}"
                on_node = labels.setdefault(link, {})
                for role in roles:
                    if role not in entity:
                        on_node.setdefault(role.get("name") or role["concept"],
                                           property_type(role["concept"]))
                for role, target in [(name, name), *((r.get("name") or r["concept"],
                                                      r["concept"]) for r in entity)]:
                    types.setdefault(role, {})
                    patterns[(link, role, None if target == "Any" else target)] = None
            else:
                on_edge = types.setdefault(rel, {})
                for role in roles:
                    if role is not entity[0]:
                        on_edge.setdefault(role.get("name", role["concept"]),
                                           property_type(role["concept"]))
                target = entity[0]["concept"]
                patterns[(name, rel, None if target == "Any" else target)] = None

    described = []
    for concept in concepts:
        name = concept["name"]
        above = [a for a in known.ancestors(name)[1:] if a != "Any"]
        head = f"{name} (also {_and(above)})" if above and concept["type"] == "EntityType" \
            else name
        description = " ".join(str(concept.get("description") or "").split())
        if description or head != name:
            described.append((name, f"{head}: {description}" if description else head))
        for relationship in concept["relationships"]:
            description = " ".join(str(relationship.get("description") or "").split())
            if description:
                described.append((name, f"{name}.{relationship['name']}: {description}"))
    sentences = _verbalize(ontology).select("concept", "sentence").rows()
    return {"labels": labels, "types": types, "patterns": list(patterns),
            "described": described, "sentences": sentences}


def _declared_schema(graph: Graph, ontology: Any, samples: bool,
                     label_key: Optional[str]) -> str:
    """The text of `schema_text(ontology=)`: the schema of the instance graph the ontology
    declares, its concepts' supertypes and descriptions, and its sentences."""
    declared = _declared(_ontology_of(ontology))
    found = graph.get_schema(sample=10, label_key=label_key) if samples else None

    def section(groups: dict[str, dict[str, str]], key: str) -> list[str]:
        lines = []
        for group, props in groups.items():
            if not props:
                continue
            if samples:
                seen = found[key].get(group, {}).get("properties", {})
                lines.append(f"- **{group}**")
                for prop, kind in props.items():
                    example = _schema_example(seen[prop]) if prop in seen else ""
                    lines.append(f"  - `{prop}`: {kind} {example}".rstrip())
            else:
                listed = ", ".join(f"{_cypher_name(p)}: {kind}" for p, kind in props.items())
                lines.append(f"{_cypher_name(group)} {{{listed}}}")
        return lines

    def pattern(start: str, rel: str, end: Optional[str]) -> str:
        return (f"(:{_cypher_name(start)})-[:{_cypher_name(rel)}]->"
                + ("()" if end is None else f"(:{_cypher_name(end)})"))

    described = [line for _, line in declared["described"]]
    sentences = [sentence for _, sentence in declared["sentences"]]
    return "\n".join([
        "Node properties:",
        *section(declared["labels"], "nodes"),
        "Relationship properties:",
        *section(declared["types"], "relationships"),
        "The relationships:",
        *(pattern(*p) for p in declared["patterns"]),
        *(["The concepts:", *described] if described else []),
        *(["The ontology, in sentences:", *sentences] if sentences else []),
    ])


# =============================================================================
# Materializing an instance graph
# =============================================================================

# The attributes materialize() sets itself, which no relationship or role it makes an attribute
# of can be named, each with what it holds
_NODE_ATTRIBUTES = {"label": "label", "type": "concepts", "sources": "tables"}
_EDGE_ATTRIBUTES = {"source": "source", "target": "target", "rel": "relationship",
                    "sources": "tables"}

# The multiplicities of a relationship that's single-valued, whose value is an attribute's
_SINGLE = ("ManyToOne", "OneToOne")


def _written(name: str) -> str:
    """A normalized identifier as it's written: as it is if it's regular, else quoted."""
    if re.fullmatch(_REGULAR, name) and name == name.upper():
        return name
    return '"' + name.replace('"', '""') + '"'


def _check_attribute(name: str, at: str, what: str, edge: bool = False) -> None:
    """Raise if what a mapping maps (`what`) would be an attribute materialize() sets itself."""
    reserved = _EDGE_ATTRIBUTES if edge else _NODE_ATTRIBUTES
    if name in reserved:
        kind = "edge" if edge else "node"
        raise ValueError(f"{at}: {what}, which would be the {kind} attribute {name!r}, where "
                         f"materialize() keeps the {kind}'s {reserved[name]}")


class _Unread(ValueError):
    """An expression's reference that names no column, raised as it is, not as a parse error."""


class _Tables:
    """The tables `materialize()` reads, looked up as a mapping's expressions name them: a
    dataset by its normalized name, and a field by the column of that name, or else by the
    column its `sql` in the semantic model names, if that's a column alone."""

    def __init__(self, tables: Any, model: Optional[dict]):
        if not isinstance(tables, dict):
            raise TypeError("tables= must be a dict of Polars DataFrames keyed by dataset name; "
                            f"got {type(tables).__name__}")
        self.tables: dict[str, tuple[str, pl.DataFrame, dict[str, list[str]]]] = {}
        for key, table in tables.items():
            if not isinstance(key, str):
                raise TypeError(f"tables= must be keyed by dataset name; got the key {key!r}")
            if not isinstance(table, pl.DataFrame):
                raise TypeError(f"tables= must hold Polars DataFrames; {key!r} is "
                                f"{type(table).__name__}")
            normal = _normal_name(key)
            if normal in self.tables:
                raise ValueError(f"tables= has {self.tables[normal][0]!r} and {key!r}, which "
                                 "name the same dataset")
            columns: dict[str, list[str]] = {}
            for column in table.columns:
                columns.setdefault(_normal_name(column), []).append(column)
            self.tables[normal] = key, table, columns
        # The column each field's `sql` names, by dataset and field
        self.sql: dict[str, dict[str, str]] = {}
        for dataset in (model or {}).get("datasets", []):
            fields = self.sql.setdefault(_normal_name(dataset["name"]), {})
            for field in dataset.get("fields", []):
                sql = field.get("expression", {}).get("sql", "").strip()
                if re.fullmatch(_IDENTIFIER, sql):
                    fields.setdefault(_normal_name(field["name"]), sql)

    def table(self, key: str) -> pl.DataFrame:
        return self.tables[_normal_name(key)][1]

    def read(self, expression: str) -> tuple[Optional[str], pl.Expr]:
        """The key of the table an expression reads (`None` if it reads none), and the Polars
        expression of its values, null in the rows its filter (`WHERE`) leaves out."""
        bound: list[str] = []  # the dataset the expression reads, once a reference names it

        def reference(parts: list[str]) -> pl.Expr:
            written = ".".join(_written(part) for part in parts)
            if len(parts) != 2:
                raise _Unread(f"The expression {expression!r} reads {written}, which isn't a "
                              "field written as DATASET.FIELD")
            dataset, field = parts
            if dataset not in self.tables:
                have = ", ".join(repr(key) for key, *_ in self.tables.values()) or "none"
                raise _Unread(f"The expression {expression!r} reads the dataset "
                              f"{_written(dataset)}, which tables= has no table for (it has "
                              f"{have})")
            if bound and bound[0] != dataset:
                raise _Unread(f"The expression {expression!r} reads the datasets "
                              f"{_written(bound[0])} and {_written(dataset)}, but an "
                              "expression reads the fields of one")
            bound[:] = [dataset]
            key, _, columns = self.tables[dataset]
            names = columns.get(field)
            sql = self.sql.get(dataset, {}).get(field)
            if not names and sql is not None:
                names = columns.get(_normal(sql))
            if not names:
                also = f", nor {sql}, the column its field's sql names" if sql else ""
                raise _Unread(f"The expression {expression!r} reads {written}, but the table "
                              f"{key!r} has no column {_written(field)}{also}")
            if len(names) > 1:
                raise _Unread(f"The expression {expression!r} reads {written}, which the table "
                              f"{key!r} has {len(names)} columns for: {_and(names)}")
            return pl.col(names[0])

        def dtype(value: pl.Expr) -> pl.DataType:
            table = self.tables[bound[0]][1] if bound else pl.DataFrame()
            return table.lazy().select(value).collect_schema().dtypes()[0]

        try:
            value = compile_expression(expression, reference, dtype)
        except _Unread as error:
            raise ValueError(str(error)) from None
        except (ValueError, pl.exceptions.PolarsError) as error:
            raise ValueError(f"The expression {expression!r} can't be read: {error}") from error
        return (self.tables[bound[0]][0] if bound else None), value


class _Object:
    """An object mapping of an entity type, resolved against the ontology: the concept it maps,
    the concept whose `identify_by` keys it, and its identifier's parts, in their order, each the
    relationship's name and the expression of its value, or the object of its entity."""

    def __init__(self, concept: str, key: str, parts: list[tuple[str, Any]]):
        self.concept, self.key, self.parts = concept, key, parts

    def expressions(self) -> Iterator[str]:
        for _, part in self.parts:
            if isinstance(part, str):
                yield part
            else:
                yield from part.expressions()


class _Value:
    """An object mapping of a value type, whose objects are values: the concept and the
    expression of its values."""

    def __init__(self, concept: str, expression: str):
        self.concept, self.expression = concept, expression

    def expressions(self) -> Iterator[str]:
        yield self.expression


class _Link(NamedTuple):
    """A link that a link mapping maps: the positions, among its unit's objects, of those that
    play the relationship's roles (the mapped concept's first), the relationship's name, the
    relationship, the concept that declares it, and the name each role goes by."""

    positions: list[int]
    name: str
    relationship: dict
    declared_by: str
    roles: list[str]


def _relationship_named(written: str, concept: str, known: _Concepts) -> tuple[str, dict, str]:
    """The name of the relationship a mapping names, `name` or `Concept.name`, the relationship
    and the concept that declares it (the checks have found it)."""
    owner, name = written.split(".", 1) if "." in written else (concept, written)
    declared_by = known.declaring(owner, name)
    return name, known.relationships[declared_by][name], declared_by


def _resolve(node: dict, concept: Optional[str], known: _Concepts,
             at: str) -> Union[_Object, _Value, None]:
    """The objects an object or referent mapping maps, of `concept` unless it names its own:
    an entity type's, a value type's, or `None` for a concept that's neither."""
    concept = node.get("concept", concept)
    kind = None if concept is None else known.types.get(concept)
    if kind == "ValueType":
        return _Value(concept, node["expression"])
    if kind != "EntityType":
        return None
    key = next((c for c in known.ancestors(concept) if known.identifiers.get(c)), concept)
    identify_by = known.identifiers.get(key, [])
    if "referent_mappings" not in node:
        # An expression alone, which the checks allow only for a simple identifier
        parts = [(identify_by[0], node["expression"])]
    else:
        parts = []
        for index, referent in enumerate(node["referent_mappings"]):
            here = _item(_key(at, "referent_mappings"), index, referent)
            name, relationship, _ = _relationship_named(referent["relationship"], concept, known)
            role = relationship["roles"][0]["concept"]
            if known.types.get(role) == "EntityType":
                inner = {k: v for k, v in referent.items() if k != "relationship"}
                parts.append((name, _resolve(inner, role, known, here)))
            else:
                parts.append((name, referent["expression"]))
        names = [name for name, _ in parts]
        if identify_by and sorted(names) != sorted(identify_by):
            raise OssieError([(_key(at, "referent_mappings"), f"maps {concept} by {_and(names)}, "
                               f"but {key} is identified by {_and(identify_by)}")])
        if identify_by:
            parts.sort(key=lambda part: identify_by.index(part[0]))
    for name, part in parts:
        if isinstance(part, str):
            _check_attribute(name, at, f"identifies {concept} by {name}")
    return _Object(concept, key, parts)


def _check_link(link: _Link, objects: list, at: str) -> None:
    """Raise if a link would set an attribute materialize() sets itself: a value link's on its
    object's node, or a value role's on the link's edge or node."""
    players = [objects[p] for p in link.positions[1:]]
    values = [r for r, o in zip(link.roles[1:], players) if isinstance(o, _Value)]
    entities = len(players) - len(values)
    what = f"maps {link.declared_by}.{link.name}"
    if not entities:
        _check_attribute(link.name, at, what)
    for role in values if entities else []:
        _check_attribute(role, at, f"maps the role {role} of {link.declared_by}.{link.name}",
                         edge=entities == 1)


def _units(concept_mappings: list, known: _Concepts) -> Iterator[tuple[str, list, list[_Link]]]:
    """The objects of each object mapping and each link mapping, the units a table is read in,
    row by row: each with its path, its objects (`_Object`s, `_Value`s, and `None` for those of
    a concept that's neither) and the links between them that it maps."""
    for index, mapping in enumerate(concept_mappings):
        at = _item("concept_mappings", index, mapping)
        concept = mapping["concept"]
        for i, node in enumerate(mapping.get("object_mappings", [])):
            here = _item(_key(at, "object_mappings"), i, node)
            found = _resolve(node, concept, known, here)
            # A value type's objects aren't nodes
            if isinstance(found, _Object):
                yield here, [found], []
        for i, node in enumerate(mapping.get("link_mappings", [])):
            here = _item(_key(at, "link_mappings"), i, node)
            objects: list[Union[_Object, _Value, None]] = []
            links: list[_Link] = []

            def played(link: dict, level: int) -> Optional[str]:
                # The concept of the role a level's objects play, as the relationship of the
                # level declares it, or that of the first level below that names one
                if level == 1:
                    return concept
                pending = [link]
                while pending:
                    current = pending.pop(0)
                    if "relationship" in current:
                        roles = _relationship_named(current["relationship"], concept,
                                                    known)[1].get("roles", [])
                        if len(roles) >= level - 1:
                            return roles[level - 2]["concept"]
                    pending.extend(current.get("children", []))
                return None

            def walk(link: dict, at: str, path: list[int]) -> None:
                # A level's object plays a role of each relationship at its level or below, and
                # a relationship of arity n links the objects of levels 1 to n above it
                found = _resolve(link["object_mapping"], played(link, len(path) + 1), known,
                                 _key(at, "object_mapping"))
                path = [*path, len(objects)]
                objects.append(found)
                if "relationship" in link:
                    name, relationship, declared_by = _relationship_named(
                        link["relationship"], concept, known)
                    roles = relationship.get("roles", [])
                    # The objects of a link are all entities' or values', and the first an
                    # entity's: a value has no node to hold its links
                    if (len(roles) + 1 == len(path) and isinstance(objects[path[0]], _Object)
                            and all(objects[p] is not None for p in path)):
                        names = [declared_by, *(r.get("name") or r["concept"] for r in roles)]
                        links.append(_Link(path, name, relationship, declared_by, names))
                        _check_link(links[-1], objects, _key(at, "relationship"))
                for j, child in enumerate(link.get("children", [])):
                    walk(child, _item(_key(at, "children"), j, child), path)

            walk(node, here, [])
            if any(isinstance(found, _Object) for found in objects):
                yield here, objects, links


def _hashable(value: Any) -> Any:
    """A value as a key: a struct's dict or a list as a tuple."""
    if isinstance(value, dict):
        return tuple((key, _hashable(item)) for key, item in value.items())
    if isinstance(value, list):
        return tuple(_hashable(item) for item in value)
    return value


class _Many(dict):
    """The values of a node's attribute that isn't single-valued: the distinct ones, in the
    order they're read, each keyed by `_hashable()`."""


class _Instances:
    """The nodes and edges of an instance graph, merged as they're read: a node by its label,
    with the concepts it was mapped as, its attributes (the first value read of a single-valued
    one, every distinct value of another) and the tables it was read from, and an edge by its
    ends, relationship and attributes, with its tables."""

    def __init__(self):
        self.nodes: dict[str, tuple[dict, dict, dict]] = {}
        self.edges: dict[tuple, tuple[dict, dict]] = {}
        # The nodes read with two values of a single-valued relationship, by the relationship
        self.conflicts: dict[tuple[str, str, str], dict[str, None]] = {}

    def node(self, label: str, concept: str, values: dict, source: str) -> None:
        concepts, attrs, sources = self.nodes.setdefault(label, ({}, {}, {}))
        concepts[concept] = None
        sources[source] = None
        for name, value in values.items():
            attrs.setdefault(name, value)

    def value(self, label: str, value: Any, link: _Link) -> None:
        """Set a node's attribute of a value link: the first value of a single-valued one,
        else one more of the values."""
        attrs = self.nodes[label][1]
        multiplicity = link.relationship.get("multiplicity")
        if len(link.roles) == 1 or (len(link.roles) == 2 and multiplicity in _SINGLE):
            current = attrs.setdefault(link.name, value)
            if current is not value and current != value:
                key = link.declared_by, link.name, multiplicity
                self.conflicts.setdefault(key, {})[label] = None
        else:
            many = attrs.setdefault(link.name, _Many())
            if isinstance(many, _Many):
                many.setdefault(_hashable(value), value)

    def edge(self, source: str, target: str, rel: str, values: dict, table: str) -> None:
        key = source, target, rel, _hashable(values)
        self.edges.setdefault(key, (values, {}))[1][table] = None

    def read(self, at: str, objects: list, links: list[_Link], tables: _Tables) -> None:
        """Read the objects of a unit, and the links between them, from its table."""
        read = {e: tables.read(e) for o in objects if o is not None for e in o.expressions()}
        keys = list(dict.fromkeys(key for key, _ in read.values() if key is not None))
        if len(keys) > 1:
            raise ValueError(f"{at} reads the tables {_and([repr(k) for k in keys])}, but a "
                             "mapping's objects are read row by row, from one table")
        if not keys:
            raise ValueError(f"{at} reads no table: none of its expressions reads a field, "
                             "DATASET.FIELD")
        key = keys[0]
        columns: dict[str, pl.Expr] = {}
        # Each object (those its identifier holds too), with its label's column, the columns of
        # its identifying values and the object it was found in, the top one of the unit
        found: list[tuple[str, _Object, dict[str, str], int]] = []
        parts: list[tuple[str, str, str, int]] = []

        def text(obj: _Object) -> pl.Expr:
            texts = [read[p][1].cast(pl.String) if isinstance(p, str) else text(p)
                     for _, p in obj.parts]
            if len(texts) == 1:
                return texts[0]
            return pl.concat_str([pl.lit("("), pl.concat_str(texts, separator=", "),
                                  pl.lit(")")])

        def add(obj: _Object, top: int) -> str:
            alias, values = f"o{len(columns)}", {}
            columns[alias] = pl.concat_str([pl.lit(f"{obj.key}:"), text(obj)])
            found.append((alias, obj, values, top))
            for name, part in obj.parts:
                if isinstance(part, str):
                    values[name] = f"v{len(columns)}"
                    columns[values[name]] = read[part][1]
                else:
                    parts.append((alias, add(part, top), name, top))
            return alias

        # The column of each of the unit's objects: an entity's label, or a value
        tops: list[Optional[str]] = []
        for top, obj in enumerate(objects):
            if isinstance(obj, _Object):
                tops.append(add(obj, top))
            elif isinstance(obj, _Value):
                tops.append(f"x{len(columns)}")
                columns[tops[-1]] = read[obj.expression][1]
            else:
                tops.append(None)
        try:
            frame = tables.table(key).select(**columns)
        except pl.exceptions.PolarsError as error:
            raise ValueError(f"{at} can't be read from the table {key!r}: {error}") from error
        for top, label in enumerate(tops):
            if not isinstance(objects[top], _Object):
                continue
            # An object's identifier only holds where it's whole
            rows = frame.filter(pl.col(label).is_not_null())
            for alias, obj, values, at_top in found:
                if at_top == top:
                    for row in rows.select(alias, *values.values()).unique(
                            maintain_order=True).iter_rows():
                        self.node(row[0], obj.concept, dict(zip(values, row[1:])), key)
            for subject, part, name, at_top in parts:
                if at_top == top:
                    for pair in rows.select(subject, part).unique(maintain_order=True).iter_rows():
                        self.edge(*pair, name, {}, key)
        for link in links:
            self.link(link, objects, [tops[p] for p in link.positions], frame, key)

    def link(self, link: _Link, objects: list, ends: list[str], frame: pl.DataFrame,
             key: str) -> None:
        """Read the links of a relationship from a unit's rows in which all its objects are."""
        rows = frame.filter(pl.all_horizontal(pl.col(ends).is_not_null()))
        players = [objects[p] for p in link.positions]
        entities = [i for i, o in enumerate(players) if i and isinstance(o, _Object)]
        values = [i for i, o in enumerate(players) if isinstance(o, _Value)]
        if len(entities) >= 2:
            # A node of each link, labeled with the texts of its objects, with an edge to each
            # entity that plays a role in it, the mapped concept's included
            concept = f"{link.declared_by}.{link.name}"
            texts = [pl.col(end).str.slice(len(player.key) + 1)
                     if isinstance(player, _Object) else pl.col(end).cast(pl.String)
                     for end, player in zip(ends, players)]
            label = pl.concat_str([pl.lit(f"{concept}:("), pl.concat_str(texts, separator=", "),
                                   pl.lit(")")])
            rows = rows.select(label.alias("label"), *ends).unique(maintain_order=True)
            for row in rows.iter_rows():
                self.node(row[0], concept, {link.roles[i]: row[1 + i] for i in values}, key)
                for i in [0, *entities]:
                    self.edge(row[0], row[1 + i], link.roles[i], {}, key)
            return
        rows = rows.select(ends).unique(maintain_order=True)
        for row in rows.iter_rows():
            if entities:
                # An edge from the mapped concept's object to the other entity's, with the
                # values of the link
                self.edge(row[0], row[entities[0]], link.name,
                          {link.roles[i]: row[i] for i in values}, key)
            elif len(values) > 1:
                self.value(row[0], {link.roles[i]: row[i] for i in values}, link)
            else:
                # True for a unary link, which has no value
                self.value(row[0], row[1] if values else True, link)

    def warn(self) -> None:
        """Warn of the nodes read with two values of a single-valued relationship."""
        for (declared_by, name, multiplicity), labels in self.conflicts.items():
            shown = list(labels)[:3]
            more = ", ..." if len(labels) > 3 else ""
            count = "1 node was" if len(labels) == 1 else f"{len(labels)} nodes were"
            warnings.warn(f"{declared_by}.{name} is {multiplicity}, but {count} read with more "
                          f"than one value of it ({', '.join(shown)}{more}); each keeps the "
                          "first value read", stacklevel=user_stacklevel())

    def graph(self, known: _Concepts, graph_name: Optional[str], code: str) -> Graph:
        depths: dict[str, int] = {}

        def depth(concept: str) -> int:
            if concept not in depths:
                depths[concept] = 0  # for a cycle, which the checks rule out
                depths[concept] = 1 + max((depth(c) for c in known.supertypes.get(concept, [])
                                           if c != "Any"), default=-1)
            return depths[concept]

        # The concepts and all their supertypes, the most specific (deepest) first, for each set
        # of concepts a node was mapped as
        typings: dict[tuple, list[str]] = {}

        def types(concepts: tuple) -> list[str]:
            if concepts not in typings:
                found = dict.fromkeys(a for c in concepts for a in known.ancestors(c)
                                      if a != "Any")
                typings[concepts] = sorted(found, key=lambda c: -depth(c))
            return list(typings[concepts])

        nodes = []
        for label, (concepts, attrs, sources) in self.nodes.items():
            values = {name: list(value.values()) if isinstance(value, _Many) else value
                      for name, value in attrs.items()}
            nodes.append((label, label, {"type": types(tuple(concepts)), **values,
                                         "sources": list(sources)}))
        edges = [(source, target, None, {"rel": rel, **values, "sources": list(tables)})
                 for (source, target, rel, _), (values, tables) in self.edges.items()]
        return _build_graph(nodes, edges, directed=True, weighted=False, graph_name=graph_name,
                            code=code)


def _materialized_ontology(ontology: Any) -> dict:
    """The ontology `materialize()` is given, as a document: read and checked, or read back from
    the graph `from_ossie()` makes of one."""
    if isinstance(ontology, Graph):
        return {"concepts": [c for c in _graph_concepts(ontology) if not c["built_in"]]}
    if isinstance(ontology, (dict, str, Path)):
        return read_ossie(ontology, kind="ontology")
    raise TypeError(
        "ontology= must be an ontology (a dict, YAML or JSON text, or a path) or the graph "
        f"from_ossie() makes of one; got {type(ontology).__name__}"
    )


def materialize(
    mapping: Union[dict, str, Path],
    tables: dict[str, pl.DataFrame],
    ontology: Any = None,
    model: Union[dict, str, Path, None] = None,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create the graph of the objects an Apache Ossie mapping finds in a semantic model's tables,
    typed by the concepts of an ontology.

    ![Materialize an ontology](../assets/graphs/materialize.light.svg){.lightbox fig-alt="Before: a table of employees, EMPLOYEE, with the columns NR, DEPT and MANAGER: employee 1 in ENG with no manager, employee 2 in ENG reporting to 1, that row in the accent color, and employee 3 in OPS reporting to 1. After materialize(), with a mapping of the columns onto an ontology of employees and departments, a directed graph of the objects: the nodes Employee:1, Employee:2, Employee:3, Department:ENG and Department:OPS, a works_in edge from each employee to their department and a reports_to edge from employees 2 and 3 to employee 1; employee 2's two edges are in the accent color." width="100%"}

    An ontology says what a domain holds (employees, the departments they work in, who reports
    to whom) and a semantic model where the data is: the datasets of a database and their
    fields. A mapping joins the two, saying which fields hold the objects of each concept and
    which rows link them. `materialize()` follows a mapping over the tables of the datasets, as
    Polars DataFrames, and builds the graph of the objects they hold, a knowledge graph whose
    labels are the ontology's concepts:

    - each object that a mapping maps of an entity type, in its `object_mappings` or its
      `link_mappings`, becomes a node, labeled with the concept that identifies it and its
      identifier: `Employee:17`, or, for an identifier of more than one part, its parts in
      parentheses, in the order of the concept's `identify_by`: `Model:(737, Boeing)`. That
      concept is the nearest that declares `identify_by`, the object's own or one it extends, so
      an object mapped as a `Manager` and as an `Employee`, identified as employees are, is one
      node, `Employee:17`.
    - a node's `type` lists the concepts it was mapped as and all those they extend (but `Any`),
      the most specific first, so that `match("MATCH (e:Employee) ...")` finds the managers
      too. Its identifying values are attributes, named by their relationships (an employee's
      `nr`), and `sources` lists the tables it was read from, by their keys in `tables`.
    - an identifier's part that's an entity (the building a room is in) becomes a node, and an
      edge from the object to it.
    - a binary link between entities (an employee works in a department) becomes an edge from
      the first role's object to the second's, with the relationship's name in `rel` and the
      tables it was read from in `sources`.
    - a link to a value (an employee's status) becomes an attribute of the node, named by the
      relationship: the value, if the relationship is `ManyToOne` or `OneToOne`, or else the
      list of the distinct values read, in the order they're read.
    - a unary link (an employee is remote) becomes an attribute that's `True` where a row links
      it, and unset elsewhere.
    - a link of more roles becomes what its roles of entity types, beyond the mapped concept's,
      make of it. With one, it's an edge to that entity, like a binary link's, whose attributes
      are the values of the other roles, named by their roles (or else their concepts), so that
      two links that differ only in their values are two edges. With more, it's a node of its
      own, of the type `Order.between` (the concept that declares the relationship, and its
      name), labeled by its objects, `Order.between:(17, c1, m1)`, whose attributes are the
      values, with an edge to each entity named by its role, the mapped concept's by the
      concept's name. With none, it's an attribute of the node: a list of structs, a field for
      each role.

    An object that several mappings, tables or rows map is one node, and a link they map is one
    edge: an ontology is one view over many systems, in which the department a table of
    departments lists and the one a table of employees names are the same department. A node
    keeps the first value read for each of its identifying attributes and single-valued
    relationships, with a warning that says how many nodes were read with more than one value
    of a relationship. The list of a relationship's values gathers them from every mapping.

    The mappings of value types make no nodes, as their objects are values, and a link mapping
    whose first object is a value maps no links. `materialize()` sets the attributes `label`,
    `type` and `sources` of a node and `source`, `target`, `rel` and `sources` of an edge, so a
    relationship or a role whose values would be one of them raises an error.

    The mapping is checked as `read_ossie()` checks it, against the ontology and the semantic
    model its `ontology_ref` and `semantic_model_ref` name (their `iri`s followed as
    `read_ossie()` follows them, relative to the mapping's file) or those passed as `ontology=`
    and `model=`. The ontology is needed; the model only to find the columns of fields whose
    `sql` names another column.

    ### Expressions

    A mapping's expressions are OSSIE_SQL_2026, the SQL that the specification defines, which
    `materialize()` evaluates as Polars expressions of its own making, with the specification's
    semantics, over the tables. `DATASET.FIELD` reads a column of the table keyed by the
    dataset's name: the column named like the field or, failing that, the column the field's
    `sql` names in the semantic model, if it's a column alone. Names match as the
    specification's identifiers do, case aside unless written in double quotes. An expression
    can compute a value of a row, `LOWER(EMPLOYEE.EMAIL)` or `ORDERS.PRICE * ORDERS.QTY`, with
    the specification's operators and functions, and `DATASET.FIELD WHERE ( predicate )`, the
    form the specification's examples write, is the value only in the rows where the predicate
    holds. An expression reads the fields of one dataset, and must read one. Aggregate and
    window functions, `EXISTS_IN()`, and the experimental forms with a format string
    (`TO_CHAR()`, and `TO_DATE()` and `TO_TIMESTAMP()` with two arguments) raise an error.

    Polars' own SQL differs from the specification in places, where `materialize()` follows the
    specification: `/` is true division (`5 / 2` is `2.5`), `%` and `MOD()` take the sign of the
    dividend, `ROUND()` breaks ties away from zero, `LOG(base, x)` takes the base first,
    `GREATEST()` and `LEAST()` are null if an argument is, `DAYOFWEEK` is ISO 8601's (Monday is
    `1`), and `DATEDIFF()` counts the boundaries crossed (a year from 31 December to 1
    January). Where the specification leaves a result to the engine:

    - a number with a fraction or an exponent (`2.5`, `1e3`) is a double, not a decimal.
    - dividing by zero, or taking a modulo of zero, gives null.
    - `CONCAT()` and `||` give null if an argument is.
    - `LIKE` and `ILIKE` take a literal pattern, and `REGEXP_LIKE()` is true if the pattern
      matches a part of the text. Regular expressions are those of Rust's `regex` crate, and a
      replacement refers to a group as `\\1`.
    - `SPLIT_PART()` is `''` for a part that isn't there, and counts a negative part from the
      end.
    - `CAST()` to an integer rounds a fraction half away from zero, and to a boolean reads
      `'true'` and `'false'` (in any case) and a number as true unless it's zero.
    - `CURRENT_DATE`, `CURRENT_TIME` and `CURRENT_TIMESTAMP` are the local date and time.
    - `==`, which the specification's example mappings write, is `=`.

    The objects of one mapping (a link mapping's, and an identifier's parts) are read row by
    row, so from one table. A row in which a part of an object's identifier is null, or which a
    filter leaves out, has no object, and a link joins only the objects of one row, where all
    of them are.

    Parameters
    ----------
    mapping
        The mapping: a path to a YAML or JSON file, a string of YAML or JSON, or a dict, as for
        `read_ossie()`.
    tables
        The tables of the datasets the mapping reads, as Polars DataFrames keyed by dataset
        name.
    ontology
        The ontology the mapping maps: a document, as for `read_ossie()`, or the graph
        `from_ossie()` makes of one. If `None`, the one the mapping's `ontology_ref` names.
    model
        The semantic model whose datasets the mapping reads, a document as for `read_ossie()`.
        If `None`, the one the mapping's `semantic_model_ref` names, if its `iri` can be
        followed; without a model, each field is read from the column of its name.
    graph_name
        Name for the graph. If `None`, the mapping's `name`.

    Returns
    -------
    Graph
        A directed graph of the objects and the links between them, built as a single step.

    Raises
    ------
    OssieError
        If the mapping isn't valid, or doesn't fit its ontology and model, as `read_ossie()`
        raises; or if a referent mapping identifies an object by other relationships than its
        concept's `identify_by`.
    ValueError
        If there's no ontology; if an expression isn't OSSIE_SQL_2026 or a part of it that
        `materialize()` evaluates, names a table or a column `tables` doesn't have, reads more
        than one dataset or none, or can't be evaluated over its table; if the objects of one
        mapping are read from more than one table; if a relationship or a role would be an
        attribute that `materialize()` sets; or if the YAML or JSON can't be parsed.
    TypeError
        If `tables` isn't a dict of Polars DataFrames, or `ontology=` or `model=` isn't a
        document.
    FileNotFoundError
        If `mapping` is a path to a file that doesn't exist.

    See Also
    --------
    read_ossie : Read and check a mapping, an ontology or a model, as a dict.
    from_ossie : Create a graph of an ontology's concepts.
    schema_text : Describe a graph's schema, or the one an ontology declares.
    match : Find the matches of a Cypher `MATCH` pattern, as a table.
    Graph.validate : Check the graph against the ontology.
    Graph.derive : Add the objects and links the ontology's rules derive.

    Examples
    --------
    An ontology of a company: departments, identified by a code; employees, identified by a
    number, each working in a department and reporting to another employee; and managers, who
    are employees:

    ```{python}
    import edgecase as ec
    import polars as pl

    hr = '''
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
          - {name: reports_to, roles: [{concept: Employee, name: manager}],
             multiplicity: ManyToOne, verbalizes: ["{Employee} reports to {Employee:manager}"]}
      - {name: Manager, type: EntityType, extends: [Employee]}
    '''
    ```

    A mapping of it onto two tables: the departments in `DEPARTMENT`, and the employees in
    `EMPLOYEE`, a row each, with the department each works in and the number of their
    manager. The employees whose title is `Manager` are managers:

    ```{python}
    mapping = '''
    version: 0.3.0.dev0
    name: hr_mapping
    ontology_ref: {name: hr}
    semantic_model_ref: {name: hr_tables}
    concept_mappings:
      - concept: Department
        object_mappings:
          - expression: DEPARTMENT.CODE
      - concept: Employee
        link_mappings:
          - object_mapping: {expression: EMPLOYEE.NR}
            children:
              - relationship: works_in
                object_mapping: {expression: EMPLOYEE.DEPT}
              - relationship: reports_to
                object_mapping: {expression: EMPLOYEE.MANAGER}
      - concept: Manager
        object_mappings:
          - expression: EMPLOYEE.NR WHERE ( EMPLOYEE.TITLE = 'Manager' )
    '''

    tables = {
        "DEPARTMENT": pl.DataFrame({"CODE": ["ENG", "OPS", "LAB"]}),
        "EMPLOYEE": pl.DataFrame({
            "NR": [1, 2, 3, 4],
            "TITLE": ["Manager", "Engineer", "Manager", "Clerk"],
            "DEPT": ["ENG", "ENG", "OPS", "OPS"],
            "MANAGER": [None, 1, 1, 3],
        }),
    }
    graph = ec.materialize(mapping, tables, ontology=hr)

    graph.get_node_df().select("label", "type", "code", "nr", "sources")
    ```

    The departments the employees work in are those of the table of departments, read from
    both tables; the lab has no one yet. Employees 1 and 3 are managers as well as employees.
    The rows' links are the edges:

    ```{python}
    graph.get_edge_df(labels=True).select("source", "target", "rel", "sources")
    ```

    Employee 1, at the top, has no manager, and so no `reports_to` edge. The concepts are the
    labels of Cypher patterns, here for the number of employees reporting to each manager:

    ```{python}
    graph.match(
        "MATCH (e:Employee)-[:reports_to]->(m:Manager) "
        "RETURN m.nr AS manager, count(e) AS reports"
    )
    ```

    ### Compound identifiers

    A room is identified by its number and the building it's in, a building by its code. A
    referent mapping maps each part of the identifier, and a nested one the building's own:

    ```{python}
    campus = '''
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
    '''

    rooms = '''
    version: 0.3.0.dev0
    name: rooms
    ontology_ref: {name: campus}
    semantic_model_ref: {name: facilities}
    concept_mappings:
      - concept: Room
        object_mappings:
          - referent_mappings:
              - {relationship: number, expression: ROOM.NUMBER}
              - relationship: building
                referent_mappings:
                  - {relationship: code, expression: ROOM.BUILDING}
    '''

    room = pl.DataFrame({"NUMBER": [101, 102, 101, 103], "BUILDING": ["A", "A", "B", None]})
    graph = ec.materialize(rooms, {"ROOM": room}, ontology=campus)

    graph.get_edge_df(labels=True).select("source", "target", "rel")
    ```

    Each room's label holds its number and its building's code, and the building is a node of
    its own. Room 103, with no building, isn't identified, and so isn't a node:

    ```{python}
    graph.get_node_df().select("label", "type", "number", "code")
    ```

    ### Values, and links of more roles

    A shop's customers, identified by a number, with their emails, and the VIPs among them,
    and the products they buy, each purchase in a quantity:

    ```{python}
    shop = '''
    version: 0.3.0.dev0
    name: shop
    concepts:
      - name: Product
        type: EntityType
        identify_by: [sku]
        relationships:
          - {name: sku, roles: [{concept: String}], multiplicity: OneToOne,
             verbalizes: ["{Product} has sku {String}"]}
      - name: Customer
        type: EntityType
        identify_by: [nr]
        relationships:
          - {name: nr, roles: [{concept: Integer}], multiplicity: OneToOne,
             verbalizes: ["{Customer} has number {Integer}"]}
          - {name: email, roles: [{concept: String}],
             verbalizes: ["{Customer} has email {String}"]}
          - {name: vip, verbalizes: ["{Customer} is a VIP"]}
          - name: bought
            roles: [{concept: Product}, {concept: Integer, name: quantity}]
            verbalizes: ["{Customer} bought {Integer:quantity} of {Product}"]
    '''
    ```

    The mapping reads the emails in lower case, the VIPs as the customers who spent more than
    1000, and a purchase from each row of `ORDERS`, a link of three levels, one for each object:

    ```{python}
    sales = '''
    version: 0.3.0.dev0
    name: sales
    ontology_ref: {name: shop}
    semantic_model_ref: {name: shop_tables}
    concept_mappings:
      - concept: Customer
        link_mappings:
          - object_mapping: {expression: CUSTOMER.NR}
            children:
              - relationship: email
                object_mapping: {expression: LOWER(CUSTOMER.EMAIL)}
          - relationship: vip
            object_mapping: {expression: "CUSTOMER.NR WHERE ( CUSTOMER.SPENT > 1000 )"}
          - object_mapping: {expression: ORDERS.CUSTOMER}
            children:
              - object_mapping: {expression: ORDERS.SKU}
                children:
                  - relationship: bought
                    object_mapping: {expression: ORDERS.QTY}
    '''

    tables = {
        "CUSTOMER": pl.DataFrame({
            "NR": [1, 1, 2],
            "EMAIL": ["Ada@shop.org", "ada@home.org", "Bo@shop.org"],
            "SPENT": [1500, 1500, 300],
        }),
        "ORDERS": pl.DataFrame({
            "CUSTOMER": [1, 1, 2, 1],
            "SKU": ["tea", "tea", "mug", "tea"],
            "QTY": [2, 1, 1, 2],
        }),
    }
    graph = ec.materialize(sales, tables, ontology=shop)

    graph.get_node_df().select("label", "nr", "email", "vip", "sku")
    ```

    A customer can have many emails, as `email` has no `multiplicity`, so each has a list of
    them. Only Ada is a VIP; Bo's `vip` is unset. Each distinct purchase is an edge holding
    its quantity, so Ada's two of tea, bought twice, are one edge, and the one of tea another:

    ```{python}
    graph.get_edge_df(labels=True).select("source", "target", "rel", "quantity")
    ```

    The quantities are the edges' properties in Cypher. As the links are distinct, Ada's two
    purchases of two teas count once:

    ```{python}
    graph.match(
        "MATCH (c:Customer)-[b:bought]->(p:Product) "
        "RETURN c.nr AS customer, p.sku AS product, sum(b.quantity) AS units"
    )
    ```
    """
    document, base = _parse(mapping)
    kind = _kind_of(document)
    if kind not in (None, "mapping"):
        raise OssieError([("", f"is an Ossie {_DOCUMENTS[kind][1]}, not a mapping, which "
                               "materialize() reads")])
    problems = _structure_problems(document, "mapping")
    if problems:
        raise OssieError(problems)
    problems, notes = [], []
    if ontology is None:
        ontology = _referenced(document["ontology_ref"], base, "ontology_ref", "ontology",
                               problems, notes)
        if ontology is None and not problems:
            path, message = notes[0]
            raise ValueError(f"materialize() needs the ontology the mapping maps, but {path} "
                             f"{message.split(', so ')[0]}; pass the ontology as ontology=")
        if ontology is not None:
            _check(ontology, "ontology")
    else:
        ontology = _materialized_ontology(ontology)
    if model is None:
        # Without a model, the fields are read from the columns of the same names
        model = _referenced(document["semantic_model_ref"], base, "semantic_model_ref", "model",
                            problems, [])
        if model is not None:
            _check(model, "model")
    elif isinstance(model, (dict, str, Path)):
        model = read_ossie(model, kind="model")
    else:
        raise TypeError("model= must be a semantic model (a dict, YAML or JSON text, or a "
                        f"path); got {type(model).__name__}")
    if not problems:
        problems = _mapping_problems(document["concept_mappings"], ontology, model,
                                     "concept_mappings")
    if problems:
        raise OssieError(problems)
    known = _Concepts(ontology["concepts"])
    found = _Tables(tables, model)
    instances = _Instances()
    for at, objects, links in _units(document["concept_mappings"], known):
        instances.read(at, objects, links, found)
    instances.warn()
    return instances.graph(
        known,
        graph_name=document["name"] if graph_name is None else graph_name,
        code=_code("materialize", mapping),
    )


check_module(__name__)
