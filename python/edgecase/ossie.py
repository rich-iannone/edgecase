"""
Apache Ossie semantic models: reading and checking them, and going between them and graphs.

An Ossie semantic model describes the datasets of a database (tables, views or queries), the
fields and metrics defined on them, and the relationships that join them. `read_ossie()` reads
one from YAML or JSON and checks it against the core specification, version 0.3.0.dev0: the
structure its JSON Schema describes, then the rules the schema can't express (unique names, keys
and relationship columns that name declared fields, matching column counts). `from_ossie()` reads
a model into a directed graph of its datasets and relationships, the graph a query engine walks
to join them, and `to_ossie()` writes such a graph back out as a model. The graph's
`join_steps()`, `join_paths()`, `join_path()`, `check_reachability()`, `join_tree()` and
`audit_semantic_model()` methods, which call the functions at the end of this module, follow the
paths of the specification's wide table interface (Layer 3).

Expressions (a field's or metric's SQL) are kept as they are, and not parsed or checked;
`check_reachability()` and `join_tree()` only scan a filter's or a model-scoped metric's for the
`dataset.field` references that name the datasets it reads.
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
from typing import Any, Callable, Optional, Union

import polars as pl
import yaml12

from edgecase._arguments import check_module, user_stacklevel
from edgecase.errors import JoinPathError, NodeNotFoundError, OssieError
from edgecase.graph import Graph
from edgecase.io import _build_graph, _code, _edges_of, _nodes_of

__all__ = ["read_ossie", "from_ossie", "to_ossie"]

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
    """`datasets[2] (store_sales)`: a list item's path, with its name when it has one."""
    name = value.get("name") if isinstance(value, dict) else None
    return f"{path}[{index}]" + (f" ({name})" if isinstance(name, str) and name else "")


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


def _structure_problems(model: Any) -> list[tuple[str, str]]:
    """The problems the core specification's JSON Schema finds, as `(path, message)` pairs,
    with the values under `nonportable_extensions` data that JSON can't represent."""
    out: list[tuple[str, str]] = []
    _MODEL(model, "", out)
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


def _check(model: Any) -> None:
    """Raise `OssieError` for a model that isn't valid; warn of its notes, if it has any."""
    if isinstance(model, dict) and "datasets" not in model:
        kinds = (("concepts", "an Ossie ontology"), ("concept_mappings", "an Ossie mapping"))
        for key, kind in kinds:
            if key in model:
                message = f"is {kind} (it has {key}), not a semantic model, the only kind read here"
                raise OssieError([("", message)])
    problems = _structure_problems(model)
    if problems:
        raise OssieError(problems)
    problems, notes = _rule_problems(model)
    if problems:
        raise OssieError(problems)
    if notes:
        lines = "\n".join(f"{path}: {message}" for path, message in notes)
        warnings.warn(f"The Ossie semantic model is valid, but:\n{lines}",
                      stacklevel=user_stacklevel())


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


def _parse(source: Union[dict, str, Path]) -> Any:
    if isinstance(source, dict):
        return source
    if isinstance(source, str) and ("\n" in source or source.lstrip().startswith("{")):
        return yaml12.parse_yaml(source)
    path = Path(source)
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        return json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    return yaml12.parse_yaml(text)


def read_ossie(source: Union[dict, str, Path]) -> dict:
    """
    Read an Apache Ossie semantic model and check it against the specification.

    Apache Ossie is an open format for semantic models: the datasets of a database (tables, views
    or queries), the fields and metrics defined on them, and the relationships that join them,
    written as YAML or JSON so that BI tools, semantic layers and AI agents can share one model.
    `read_ossie()` reads a model and checks it against version 0.3.0.dev0 of the core
    specification, so that whatever reads the model next can trust it:

    - its structure, as the specification's JSON Schema describes it: the properties each
      object needs and can have, and the type of each, and that a list that can't be empty
      isn't, and a key doesn't name a field twice. Values under a `nonportable_extensions`
      entry's `data` must be ones JSON can represent.
    - the rules the schema can't express: the datasets, the relationships and the metrics of
      the model each have unique names, as do a dataset's fields and metrics, which share one
      namespace. A relationship joins two datasets of the model, on as many fields of one as of
      the other. Its `from_columns` and `to_columns`, and a dataset's `primary_key` and
      `unique_keys`, name fields the dataset declares, matched without regard to case, and a key
      names each of its fields once.

    Every problem is reported at once, each with the path to the value that has it. A model
    that passes but declares one unique key twice, or has a relationship whose "one" side (the
    `to` side of a `ManyToOne`, the default) doesn't join on a whole key of its dataset, gets a
    warning, as such a model is valid but likely not what was meant.

    Parameters
    ----------
    source
        The model: a path to a YAML or JSON file (a `.json` file is read as JSON), a string of
        YAML or JSON (a string with a line break, or starting with `{`, is read as text, any
        other as a path), or a dict, which is checked as it is.

    Returns
    -------
    dict
        The model, as YAML 1.2 reads it: `no` and `2024-01-01` are strings, as JSON would have
        them.

    Raises
    ------
    OssieError
        If the model isn't valid. The error is a `ValueError`, and its `problems` hold a
        `(path, message)` pair for each problem.
    ValueError
        If the YAML or JSON can't be parsed, or the JSON has a key twice in an object.
    FileNotFoundError
        If `source` is a path to a file that doesn't exist.

    See Also
    --------
    from_ossie : Read a model into a graph of its datasets and relationships.
    to_ossie : Write a graph of datasets and relationships as a model.

    Notes
    -----
    A field's or metric's expression is kept as it is, so its SQL isn't checked. A YAML mapping
    with a key written twice keeps the last value, as YAML 1.2 parsers commonly do; a JSON file
    with one is an error.

    Ontology and mapping documents, the other two kinds of Ossie document, aren't semantic models
    and are reported as such.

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
    """
    model = _parse(source)
    _check(model)
    return model


def from_ossie(source: Union[dict, str, Path], graph_name: Optional[str] = None) -> Graph:
    """
    Create a graph of an Apache Ossie semantic model's datasets and the relationships that join
    them.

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

    Parameters
    ----------
    source
        The model: a path to a YAML or JSON file, a string of YAML or JSON, or a dict, as for
        `read_ossie()`.
    graph_name
        Name for the graph. If `None`, the model's `name`.

    Returns
    -------
    Graph
        A directed graph of the datasets and relationships, built as a single step.

    Raises
    ------
    OssieError
        If the model isn't valid, as `read_ossie()` raises.
    ValueError
        If the YAML or JSON can't be parsed.
    FileNotFoundError
        If `source` is a path to a file that doesn't exist.

    See Also
    --------
    read_ossie : Read and check a model, as a dict.
    to_ossie : Write a graph of datasets and relationships as a model.
    from_triples : Create a graph from subject, predicate, object triples.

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
    """
    model = _parse(source)
    _check(model)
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
    _check(out)

    if filepath is not None:
        path = Path(filepath)
        if path.suffix.lower() == ".json":
            text = json.dumps(out, indent=2, ensure_ascii=False) + "\n"
        else:
            text = _yaml(out)
        path.write_text(text, encoding="utf-8")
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

        names = _Resolver(graph, None if model is None else read_ossie(model))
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


check_module(__name__)
