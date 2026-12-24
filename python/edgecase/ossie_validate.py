"""Checking a graph against an Apache Ossie ontology, for `Graph.validate()`.

The graph is read as `materialize()` builds an instance graph: a node's `type` lists its concepts,
a relationship to a value is an attribute of its node (a list of structs for two or more),
a relationship with one entity role beyond its concept's is an edge whose `rel` is its name, and
one with more is a node of the type `Concept.relationship` with an edge to each entity. Each
relationship's links are gathered into a table, a row a link and a column a role, which the rules
are checked over: the types of the entities at the ends of each link, multiplicities, identifiers,
the data types of values, and the constraints of `requires`.

A constraint is an expression of OSSIE_SQL_2026 over the roles of a relationship, a concept, or
the ontology as a whole. `Concept.relationship` follows a single-valued relationship from an
entity; `Concept.relationship(roles)` holds where that link is in the graph; `COUNT[Concept]` is
the number of the concept's objects; and a bare path where a condition is expected holds where it
leads somewhere. A constraint is violated where it's false, not where it's null (unknown, as with
a value that's missing). What can't be evaluated (a path along a relationship of many values, or
an expression that isn't OSSIE_SQL_2026) is reported as unsupported, once.
"""

from __future__ import annotations

import datetime as dt
import decimal
import re
from typing import Any, Optional

import polars as pl

from edgecase.ossie import _PROPERTY_TYPES, _SINGLE, _Concepts, _graph_concepts, read_ossie
from edgecase.ossie_sql import _TOKEN, _literal, _Parser, _Term, _Token, _tokens

# The tokens of a constraint: those of OSSIE_SQL_2026, and the brackets of `COUNT[Concept]`
_BRACKETED = re.compile(_TOKEN.pattern.replace(r"%(),.]", r"%(),.\[\]]"), _TOKEN.flags)

_VIOLATION_SCHEMA = {
    "rule": pl.String,
    "declared": pl.String,
    "constraint": pl.String,
    "node": pl.String,
    "source": pl.String,
    "target": pl.String,
    "rel": pl.String,
    "message": pl.String,
}

# The columns of a table of links that say where a link is in the graph: the node that holds it
# (its concept's object, or the node of a link of many entities), or its edge
_WHERE = ["__node", "__source", "__target", "__rel"]

# The attributes a node or an edge has that no relationship declares
_NODE_COLUMNS = {"id", "label", "type", "degree", "sources", "derived"}
_EDGE_COLUMNS = {"id", "source", "target", "rel", "sources", "derived"}

_SHOWN = 3

# The columns of get_node_df() that hold what the graph keeps of a node, not an attribute
_SHADOWED = {"id", "label", "degree"}


class _Unsupported(Exception):
    """A constraint that can't be evaluated, with the reason."""


def _ontology(ontology: Any) -> dict:
    """The ontology `validate()` is given, as a document: read and checked, or read back from the
    graph `from_ossie()` makes of one (which keeps no constraints of the ontology as a whole)."""
    from edgecase.graph import Graph

    if isinstance(ontology, Graph):
        return {"concepts": [c for c in _graph_concepts(ontology) if not c["built_in"]]}
    if isinstance(ontology, (dict, str)) or hasattr(ontology, "__fspath__"):
        return read_ossie(ontology, kind="ontology")
    raise TypeError(
        "ontology= must be an ontology (a dict, YAML or JSON text, or a path) or the graph "
        f"from_ossie() makes of one; got {type(ontology).__name__}"
    )


def _a(name: str) -> str:
    return f"an {name}" if name[:1].upper() in "AEIOU" else f"a {name}"


def _some(count: int, noun: str, one: str, many: str) -> str:
    """A count of things and the verb that agrees with it: `1 node has`, `2 nodes have`."""
    return f"{count} {noun} {one}" if count == 1 else f"{count} {noun}s {many}"


def _listed(labels: list, count: int) -> str:
    shown = ", ".join(str(label) for label in labels[:_SHOWN])
    return shown + (", ..." if count > _SHOWN else "")


def _builtin(known: _Concepts, concept: str) -> Optional[str]:
    """The built-in value type a value type extends, directly or not."""
    return next((a for a in known.ancestors(concept) if a in _PROPERTY_TYPES), None)


_DTYPES = {
    "String": pl.String,
    "Integer": pl.Int64,
    "Decimal": pl.Float64,
    "Float": pl.Float64,
    "Boolean": pl.Boolean,
    "Date": pl.Date,
    "DateTime": pl.Datetime("us"),
}


def _typed_values(known: _Concepts, concept: str, frame: pl.DataFrame) -> pl.DataFrame:
    """The values of a value type with `__v` of its built-in type if it holds none at all, a
    column of nulls, so that a function of strings (say) evaluates over it."""
    builtin = _builtin(known, concept)
    if frame.schema["__v"] != pl.Null or builtin is None:
        return frame
    return frame.with_columns(pl.col("__v").cast(_DTYPES[builtin]))


def _accepts(builtin: str, dtype: pl.DataType) -> bool:
    """Whether a column of the type holds values of the built-in value type: an integer type
    for an integer, any number for a decimal or a float."""
    if builtin == "Integer":
        return dtype.is_integer()
    if builtin in ("Decimal", "Float"):
        return dtype.is_numeric()
    if builtin == "String":
        return dtype == pl.String or isinstance(dtype, (pl.Categorical, pl.Enum))
    if builtin == "Boolean":
        return dtype == pl.Boolean
    if builtin == "Date":
        return dtype == pl.Date
    return isinstance(dtype, pl.Datetime)


def _python_accepts(builtin: str, value: Any) -> bool:
    """`_accepts()` for a value of a column of Python objects."""
    if builtin == "Integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if builtin in ("Decimal", "Float"):
        return isinstance(value, (int, float, decimal.Decimal)) and not isinstance(value, bool)
    if builtin == "String":
        return isinstance(value, str)
    if builtin == "Boolean":
        return isinstance(value, bool)
    if builtin == "Date":
        return isinstance(value, dt.date) and not isinstance(value, dt.datetime)
    return isinstance(value, dt.datetime)


def _text(expr: pl.Expr, dtype: pl.DataType) -> pl.Expr:
    """A value as it's shown in a message: a string quoted, `null` for a missing value."""
    if dtype == pl.String:
        shown = pl.lit("'") + expr + pl.lit("'")
    elif isinstance(dtype, pl.Datetime):
        shown = expr.cast(pl.String).str.replace(r"\.0+$", "")
    elif dtype.is_numeric() or dtype.is_temporal() or dtype in (pl.Boolean, pl.Null):
        shown = expr.cast(pl.String)
    else:
        shown = expr.map_elements(repr, return_dtype=pl.String)
    return shown.fill_null("null")


class _Relationship:
    """A relationship of the ontology and its links in the graph, as a table: a column a role
    (`__r0` for the concept's, then one for each role, in order) and the columns of `_WHERE`."""

    def __init__(self, concept: str, relationship: dict, known: _Concepts):
        self.concept, self.name, self.relationship = concept, relationship["name"], relationship
        self.declared = f"{concept}.{self.name}"
        self.multiplicity = relationship.get("multiplicity")
        roles = relationship.get("roles", [])
        # Each role's variable (its name, or else its concept's), concept, and whether it's an
        # entity's
        self.roles = [(concept, concept, True)] + [
            (
                r.get("name") or r["concept"],
                r["concept"],
                known.types.get(r["concept"]) != "ValueType",
            )
            for r in roles
        ]
        entities = [i for i, (_, _, entity) in enumerate(self.roles) if i and entity]
        if not roles:
            self.form = "unary"
        elif not entities:
            self.form = "attribute" if len(roles) == 1 else "structs"
        elif len(entities) == 1:
            self.form = "edge"
        else:
            self.form = "reified"
        self.entities = entities
        self.columns = [f"__r{i}" for i in range(len(self.roles))]
        self._frame: Optional[pl.DataFrame] = None
        self._raw: Optional[pl.DataFrame] = None
        self.problems: list[pl.DataFrame] = []

    def single(self) -> bool:
        """Whether a path can follow the relationship: a value or an entity, at most one."""
        if self.form == "unary":
            return True
        return (
            self.form in ("attribute", "edge")
            and len(self.roles) == 2
            and (self.multiplicity in _SINGLE)
        )


class _Population:
    """The graph's nodes and edges, as tables, typed by the ontology's concepts."""

    def __init__(self, graph: Any, known: _Concepts, relationships: dict):
        self.known = known
        self.relationships = relationships
        nodes = graph.get_node_df()
        nodes = nodes.with_columns(type=self._type_list(nodes))
        # An attribute named as a column of get_node_df() that it leaves out (such as the `id`
        # of a relationship named so), read apart into a column of its own
        self.shadowed: dict[str, str] = {}
        for name in sorted(_SHADOWED & self._attributes(relationships)):
            values = graph.get_node_attrs(name)
            if values:
                column = f"__a_{name}"
                found = pl.DataFrame(
                    {"id": list(values), column: list(values.values())}, strict=False
                )
                nodes = nodes.join(found.cast({"id": nodes.schema["id"]}), on="id", how="left")
                self.shadowed[name] = column
        self.reified = {r.declared for r in relationships.values() if r.form == "reified"}
        # Each distinct list of types: the concepts it names and all they extend, the concept
        # whose `identify_by` identifies its nodes, and the relationship of a node of a link
        key = pl.col("type").list.join("\x1f")
        nodes = nodes.with_columns(__key=key)
        rows = []
        for key_value, types in nodes.select("__key", "type").unique("__key").iter_rows():
            if key_value is None:
                continue
            named = [t for t in types or [] if t is not None]
            concepts = dict.fromkeys(
                a for t in named if t in known.names for a in known.ancestors(t)
            )
            keyed = next((c for c in concepts if known.identifiers.get(c)), None)
            reified = next((t for t in named if t in self.reified), None)
            rows.append((key_value, list(concepts), keyed, reified))
        typings = pl.DataFrame(
            rows,
            schema={
                "__key": pl.String,
                "__types": pl.List(pl.String),
                "__keyed": pl.String,
                "__reified": pl.String,
            },
            orient="row",
        )
        self.nodes = nodes.join(typings, on="__key", how="left").drop("__key")
        self.labels = self.nodes.select("id", "label")
        edges = graph.get_edge_df()
        if "rel" not in edges.columns:
            edges = edges.with_columns(rel=pl.lit(None, dtype=pl.String))
        self._edges = edges.with_columns(pl.col("rel").cast(pl.String).alias("__rel"))
        self.typed_ends()

    def typed_ends(self) -> None:
        """The edges, with the labels and the concepts of their ends, read again from the
        nodes."""
        ends = self.nodes.select("id", "label", "__types", "__reified")
        self.edges = self._edges.join(
            ends.rename(
                {
                    "id": "source",
                    "label": "__source",
                    "__types": "__stypes",
                    "__reified": "__sreified",
                }
            ),
            on="source",
            how="left",
        ).join(
            ends.select("id", "label", "__types").rename(
                {"id": "target", "label": "__target", "__types": "__ttypes"}
            ),
            on="target",
            how="left",
        )
        self.types_of = self.nodes.select("id", "label", "__types")

    @staticmethod
    def _attributes(relationships: dict) -> set[str]:
        """The names of the node attributes the relationships are read from."""
        names = set()
        for link in relationships.values():
            if link.form in ("unary", "attribute", "structs"):
                names.add(link.name)
            elif link.form == "reified":
                names.update(var for var, _, entity in link.roles if not entity)
        return names

    def column(self, name: str) -> Optional[str]:
        """The column of the nodes that holds an attribute, if any node has it."""
        if name in self.shadowed:
            return self.shadowed[name]
        return None if name in _SHADOWED or name not in self.nodes.columns else name

    @staticmethod
    def _type_list(nodes: pl.DataFrame) -> pl.Expr:
        """The `type` column as lists of strings: a string is a list of one."""
        dtype = nodes.schema["type"]
        if dtype == pl.List(pl.String):
            return pl.col("type")
        if dtype == pl.String:
            return pl.when(pl.col("type").is_null()).then(None).otherwise(pl.concat_list("type"))
        if dtype == pl.Null:
            return pl.lit(None, dtype=pl.List(pl.String))

        def listed(value: Any) -> Optional[list]:
            if value is None:
                return None
            values = value if isinstance(value, (list, tuple)) else [value]
            return [str(v) for v in values]

        return pl.col("type").map_elements(listed, return_dtype=pl.List(pl.String))

    def typed(self, concept: str) -> pl.DataFrame:
        """The nodes of a concept, those of the concepts that extend it included."""
        if concept == "Any":
            return self.nodes.filter(pl.col("__types").list.len() > 0)
        return self.nodes.filter(pl.col("__types").list.contains(concept))

    def count(self, concept: str) -> int:
        return self.typed(concept).height

    def links(self, link: _Relationship) -> pl.DataFrame:
        """The table of a relationship's links, made the first time it's asked for. A column of
        Python objects (one of values of mixed types) holds their reprs, which can be grouped and
        compared."""
        if link._frame is None:
            link._raw = self._links(link)
            objects = [c for c, dtype in link._raw.schema.items() if dtype == pl.Object]
            link._frame = link._raw.with_columns(
                pl.col(c).map_elements(repr, return_dtype=pl.String) for c in objects
            )
        return link._frame

    def raw(self, link: _Relationship) -> pl.DataFrame:
        """The table of a relationship's links with its Python objects as they are."""
        self.links(link)
        return link._raw

    def _empty(self, link: _Relationship) -> pl.DataFrame:
        schema = {c: pl.Null for c in link.columns}
        schema["__r0"] = pl.Int64
        return pl.DataFrame(schema={**schema, **dict.fromkeys(_WHERE, pl.String)})

    def _links(self, link: _Relationship) -> pl.DataFrame:
        nodes = self.nodes
        if link.form in ("unary", "attribute", "structs"):
            name = self.column(link.name)
            if name is None:
                return self._empty(link)
            owners = self.typed(link.concept)
            dtype = nodes.schema[name]
            where = [
                pl.col("label").alias("__node"),
                *(pl.lit(None, dtype=pl.String).alias(c) for c in _WHERE[1:]),
            ]
            if link.form == "unary":
                held = pl.col(name) if dtype == pl.Boolean else pl.col(name).is_not_null()
                if dtype not in (pl.Boolean, pl.Null):
                    count = owners.filter(pl.col(name).is_not_null()).height
                    link.problems.append(
                        _problem(
                            "datatype",
                            link.declared,
                            None,
                            f"the {link.name} attributes of {link.concept} nodes are {dtype} "
                            f"({count} of them), but {link.declared} has no roles, so they're "
                            "Boolean",
                        )
                    )
                return owners.filter(held.fill_null(False)).select(
                    pl.col("id").alias("__r0"), *where
                )
            frame = owners.select(pl.col("id").alias("__r0"), pl.col(name).alias("__v"), *where)
            if isinstance(dtype, pl.List):
                frame = frame.explode("__v")
            frame = frame.filter(pl.col("__v").is_not_null())
            if link.form == "attribute":
                return frame.rename({"__v": "__r1"}).select(*link.columns, *_WHERE)
            inner = frame.schema["__v"]
            if not isinstance(inner, pl.Struct):
                if inner != pl.Null:
                    link.problems.append(
                        _problem(
                            "datatype",
                            link.declared,
                            None,
                            f"{link.declared} links {len(link.roles) - 1} values, which are "
                            f"structs of the fields {', '.join(v for v, _, _ in link.roles[1:])}, "
                            "but "
                            f"{frame.height} nodes' {link.name} attributes are {inner}",
                        )
                    )
                return self._empty(link)
            fields = {f.name for f in inner.fields}
            return frame.select(
                "__r0",
                *(
                    (pl.col("__v").struct.field(var) if var in fields else pl.lit(None)).alias(
                        f"__r{i}"
                    )
                    for i, (var, _, _) in enumerate(link.roles)
                    if i
                ),
                *_WHERE,
            )
        if link.form == "edge":
            edges = self.edges.filter(
                (pl.col("rel") == link.name)
                & pl.col("__stypes").list.contains(link.concept).fill_null(False)
            )
            target = link.entities[0]
            return edges.select(
                *(
                    pl.col("source").alias("__r0")
                    if i == 0
                    else pl.col("target").alias(f"__r{i}")
                    if i == target
                    else (pl.col(var) if var in edges.columns else pl.lit(None)).alias(f"__r{i}")
                    for i, (var, _, _) in enumerate(link.roles)
                ),
                pl.lit(None, dtype=pl.String).alias("__node"),
                "__source",
                "__target",
                "__rel",
            )
        # A node of each link, with an edge to each entity named by its role (the concept's by
        # the concept's name), and the values as its attributes
        held = nodes.filter(pl.col("type").list.contains(link.declared))
        frame = held.select(
            pl.col("id").alias("__id"),
            *(
                (pl.col(self.column(var)) if self.column(var) else pl.lit(None)).alias(f"__r{i}")
                for i, (var, _, entity) in enumerate(link.roles)
                if not entity
            ),
            pl.col("label").alias("__node"),
            *(pl.lit(None, dtype=pl.String).alias(c) for c in _WHERE[1:]),
        )
        for i in [0, *link.entities]:
            ends = self.edges.filter(pl.col("rel") == link.roles[i][0]).select(
                pl.col("source").alias("__id"), pl.col("target").alias(f"__r{i}")
            )
            frame = frame.join(ends, on="__id", how="left")
        return frame.select(*link.columns, *_WHERE, "__id")


def _problem(
    rule: str,
    declared: Optional[str],
    rel: Optional[str],
    message: str,
    constraint: Optional[str] = None,
) -> pl.DataFrame:
    """A violation that isn't of a node or an edge of its own."""
    return pl.DataFrame(
        [
            {
                "rule": rule,
                "declared": declared,
                "constraint": constraint,
                "node": None,
                "source": None,
                "target": None,
                "rel": rel,
                "message": message,
            }
        ],
        schema=_VIOLATION_SCHEMA,
    )


def _rows(
    frame: pl.DataFrame,
    rule: str,
    declared: Optional[str],
    message: pl.Expr,
    constraint: Optional[str] = None,
    node: Optional[pl.Expr] = None,
) -> pl.DataFrame:
    """The violations of the rows of a table of links, each where its link is."""
    return frame.select(
        pl.lit(rule, dtype=pl.String).alias("rule"),
        pl.lit(declared, dtype=pl.String).alias("declared"),
        pl.lit(constraint, dtype=pl.String).alias("constraint"),
        (pl.col("__node") if node is None else node).cast(pl.String).alias("node"),
        pl.col("__source").cast(pl.String).alias("source"),
        pl.col("__target").cast(pl.String).alias("target"),
        pl.col("__rel").cast(pl.String).alias("rel"),
        message.cast(pl.String).alias("message"),
    )


class _Validator:
    def __init__(self, graph: Any, ontology: dict, closed: bool):
        self.known = known = _Concepts(ontology["concepts"])
        self.ontology = ontology
        self.closed = closed
        self.relationships: dict[tuple[str, str], _Relationship] = {}
        for concept in ontology["concepts"]:
            if concept["type"] != "EntityType":
                continue
            for relationship in concept.get("relationships", []):
                key = concept["name"], relationship["name"]
                self.relationships[key] = _Relationship(concept["name"], relationship, known)
        self.population = _Population(graph, known, self.relationships)
        self.found: list[pl.DataFrame] = []

    def run(self) -> pl.DataFrame:
        for link in self.relationships.values():
            frame = self.population.links(link)
            self.found.extend(link.problems)
            self.endpoints(link, frame)
            self.multiplicity(link, frame)
            self.datatypes(link, self.population.raw(link))
        self.stray_edges()
        self.identifiers()
        self.constraints()
        if self.closed:
            self.undeclared()
        if not self.found:
            return pl.DataFrame(schema=_VIOLATION_SCHEMA)
        found = [f.cast(_VIOLATION_SCHEMA) for f in self.found]
        return pl.concat(found, how="vertical", rechunk=True)

    # -- the structure ---------------------------------------------------------------------

    def label(self, frame: pl.DataFrame, column: str, alias: str) -> pl.DataFrame:
        """The table with the label of the node a column holds."""
        labels = self.population.labels.rename({"id": column, "label": alias})
        return frame.join(labels, on=column, how="left")

    def endpoints(self, link: _Relationship, frame: pl.DataFrame) -> None:
        """Each entity a link links is of the concept of its role."""
        if link.form not in ("edge", "reified"):
            return
        types = self.population.types_of
        for i in ([0] if link.form == "reified" else []) + link.entities:
            var, concept, _ = link.roles[i]
            column = f"__r{i}"
            ends = frame.join(
                types.rename({"id": column, "label": "__end", "__types": "__end_types"}),
                on=column,
                how="left",
            )
            missing = ends.filter(pl.col(column).is_null())
            if missing.height:
                self.found.append(
                    _rows(
                        missing,
                        "endpoint",
                        link.declared,
                        pl.lit(
                            f"is a link of {link.declared} with no {var} edge, to {_a(concept)}"
                        ),
                    )
                )
            if concept == "Any":
                continue
            wrong = ends.filter(
                pl.col(column).is_not_null()
                & ~pl.col("__end_types").list.contains(concept).fill_null(False)
            )
            if wrong.height:
                self.found.append(
                    _rows(
                        wrong,
                        "endpoint",
                        link.declared,
                        pl.concat_str(
                            pl.lit(f"links {_a(link.concept)} to "),
                            pl.col("__end").fill_null("a node"),
                            pl.lit(f" as its {var}, which isn't {_a(concept)}"),
                        ),
                    )
                )
            if link.form == "reified":
                many = (
                    ends.group_by("__id")
                    .agg(pl.col(column).n_unique().alias("__n"), pl.first("__node"))
                    .filter(pl.col("__n") > 1)
                )
                if many.height:
                    self.found.append(
                        _rows(
                            many.with_columns(*(pl.lit(None).alias(c) for c in _WHERE[1:])),
                            "endpoint",
                            link.declared,
                            pl.concat_str(
                                pl.lit(f"is a link of {link.declared} with "),
                                pl.col("__n").cast(pl.String),
                                pl.lit(f" {var} edges; a link has one object in each role"),
                            ),
                        )
                    )

    def stray_edges(self) -> None:
        """Each edge of a relationship comes from an object of a concept that declares it."""
        declaring: dict[str, list[str]] = {}
        for link in self.relationships.values():
            if link.form == "edge":
                declaring.setdefault(link.name, []).append(link.concept)
        edges = self.population.edges.filter(pl.col("__sreified").is_null())
        for rel, concepts in declaring.items():
            stray = edges.filter(
                (pl.col("rel") == rel)
                & ~pl.any_horizontal(
                    pl.col("__stypes").list.contains(c).fill_null(False) for c in concepts
                )
            )
            if not stray.height:
                continue
            owners = " or ".join(_a(c) for c in concepts)
            self.found.append(
                _rows(
                    stray.with_columns(pl.lit(None, dtype=pl.String).alias("__node")),
                    "endpoint",
                    ", ".join(f"{c}.{rel}" for c in concepts),
                    pl.concat_str(
                        pl.lit("comes from "),
                        pl.col("__source").fill_null("a node"),
                        pl.lit(f", but {rel} is a relationship of {owners}"),
                    ),
                )
            )

    def shown(self, frame: pl.DataFrame, i: int, link: _Relationship) -> tuple[pl.DataFrame, str]:
        """The table with a role's objects as they're shown: an entity by its label."""
        column = f"__r{i}"
        if link.roles[i][2]:
            return self.label(frame, column, f"__s{i}"), f"__s{i}"
        return frame.with_columns(
            _text(pl.col(column), frame.schema[column]).alias(f"__s{i}")
        ), f"__s{i}"

    def multiplicity(self, link: _Relationship, frame: pl.DataFrame) -> None:
        """A `ManyToOne` relationship's last role is determined by the others, and a `OneToOne`
        one's roles each by the other."""
        if link.multiplicity not in _SINGLE or len(link.roles) < 2:
            return
        whole = frame.drop_nulls(link.columns)
        if not whole.height:
            return
        *given, last = link.columns
        var, _, _ = link.roles[-1]
        whole, shown = self.shown(whole, len(link.roles) - 1, link)
        many = (
            whole.group_by(given)
            .agg(
                pl.col(last).n_unique().alias("__n"),
                pl.col(shown).unique(maintain_order=True).head(_SHOWN).str.join(", ").alias("__v"),
            )
            .filter(pl.col("__n") > 1)
        )
        if many.height:
            many = self.label(many, "__r0", "__node").with_columns(
                *(pl.lit(None, dtype=pl.String).alias(c) for c in _WHERE[1:])
            )
            self.found.append(
                _rows(
                    many,
                    "multiplicity",
                    link.declared,
                    pl.concat_str(
                        pl.lit(f"{link.declared} is {link.multiplicity}, but this has "),
                        pl.col("__n").cast(pl.String),
                        pl.lit(f" {var} values: "),
                        pl.col("__v"),
                        pl.when(pl.col("__n") > _SHOWN).then(pl.lit(", ...")).otherwise(pl.lit("")),
                    ),
                )
            )
        if link.multiplicity != "OneToOne" or len(link.roles) != 2:
            return
        whole = self.label(whole, "__r0", "__owner")
        shared = (
            whole.group_by(last)
            .agg(
                pl.col("__r0").n_unique().alias("__n"),
                pl.first(shown).alias("__v"),
                pl.col("__owner")
                .unique(maintain_order=True)
                .head(_SHOWN)
                .str.join(", ")
                .alias("__o"),
            )
            .filter(pl.col("__n") > 1)
        )
        if shared.height:
            node = pl.col("__v") if link.roles[1][2] else pl.lit(None, dtype=pl.String)
            self.found.append(
                _rows(
                    shared.with_columns(*(pl.lit(None, dtype=pl.String).alias(c) for c in _WHERE)),
                    "multiplicity",
                    link.declared,
                    pl.concat_str(
                        pl.lit(f"{link.declared} is OneToOne, but "),
                        pl.col("__v"),
                        pl.lit(f" is the {var} of "),
                        pl.col("__n").cast(pl.String),
                        pl.lit(f" {link.concept} objects: "),
                        pl.col("__o"),
                        pl.when(pl.col("__n") > _SHOWN).then(pl.lit(", ...")).otherwise(pl.lit("")),
                    ),
                    node=node,
                )
            )

    def datatypes(self, link: _Relationship, frame: pl.DataFrame) -> None:
        """The values of each value role are of the role's built-in type."""
        for i, (var, concept, entity) in enumerate(link.roles):
            if entity:
                continue
            builtin = _builtin(self.known, concept)
            column = f"__r{i}"
            dtype = frame.schema[column]
            if builtin is None or dtype == pl.Null:
                continue
            values = frame.filter(pl.col(column).is_not_null())
            of = builtin if concept == builtin else f"{concept} (which extends {builtin})"
            if dtype == pl.Object:
                wrong = values.filter(
                    pl.col(column).map_elements(
                        lambda v, b=builtin: not _python_accepts(b, v), return_dtype=pl.Boolean
                    )
                )
                if wrong.height:
                    self.found.append(
                        _rows(
                            wrong,
                            "datatype",
                            link.declared,
                            pl.concat_str(
                                pl.lit(f"has the {var} "),
                                pl.col(column).map_elements(repr, return_dtype=pl.String),
                                pl.lit(f", which isn't {_a(of)}"),
                            ),
                        )
                    )
            elif not _accepts(builtin, dtype):
                rel = link.name if link.form == "edge" else None
                what = link.name if link.form in ("attribute", "structs") else var
                self.found.append(
                    _problem(
                        "datatype",
                        link.declared,
                        rel,
                        f"the {what} values of {link.declared} are {dtype} ({values.height} of "
                        f"them), but each is to be {_a(of)}",
                    )
                )

    def identifiers(self) -> None:
        """Each object of a concept with `identify_by` has its identifying links, and no two
        objects of it have the same."""
        nodes = self.population.nodes.filter(pl.col("__keyed").is_not_null())
        for concept in nodes["__keyed"].unique(maintain_order=True).to_list():
            parts = self.known.identifiers[concept]
            objects = nodes.filter(pl.col("__keyed") == concept).select(
                pl.col("id").alias("__r0"), pl.col("label").alias("__node")
            )
            whole = objects
            for j, part in enumerate(parts):
                declaring = self.known.declaring(concept, part)
                link = self.relationships.get((declaring, part)) if declaring else None
                if link is None or len(link.roles) != 2:
                    continue
                values = (
                    self.population.links(link)
                    .select("__r0", pl.col("__r1").alias(f"__i{j}"))
                    .unique("__r0", keep="first", maintain_order=True)
                )
                missing = objects.join(values, on="__r0", how="anti")
                if missing.height:
                    self.found.append(
                        _rows(
                            missing.with_columns(
                                *(pl.lit(None, dtype=pl.String).alias(c) for c in _WHERE[1:])
                            ),
                            "identifier",
                            concept,
                            pl.lit(f"has no {part}, which identifies {_a(concept)}"),
                        )
                    )
                whole = whole.join(values, on="__r0", how="inner")
            keys = [c for c in whole.columns if c.startswith("__i")]
            if not keys or len(keys) < len(parts):
                continue
            groups = (
                whole.group_by(keys)
                .agg(pl.col("__node").alias("__all"))
                .filter(pl.col("__all").list.len() > 1)
            )
            if not groups.height:
                continue
            # A row for each object, naming (some of) the others with its identifier
            same = (
                groups.with_columns(pl.col("__all").alias("__node"))
                .explode("__node")
                .with_columns((pl.col("__all").list.len()).alias("__n"))
            )
            others = [
                _listed(rest, len(rest))
                for node, everyone in same.select("__node", "__all").iter_rows()
                for rest in [[o for o in everyone if o != node]]
            ]
            same = same.with_columns(
                pl.Series("__o", others, dtype=pl.String),
                *(pl.lit(None, dtype=pl.String).alias(c) for c in _WHERE[1:]),
            )
            named = " and ".join(parts)
            self.found.append(
                _rows(
                    same,
                    "identifier",
                    concept,
                    pl.concat_str(
                        pl.lit(f"has the same {named} as "),
                        (pl.col("__n") - 1).cast(pl.String),
                        pl.lit(f" other {concept} object"),
                        pl.when(pl.col("__n") > 2).then(pl.lit("s")).otherwise(pl.lit("")),
                        pl.lit(", "),
                        pl.col("__o"),
                        pl.lit(f", but {named} identif"),
                        pl.lit("y" if len(parts) > 1 else "ies"),
                        pl.lit(f" {_a(concept)}"),
                    ),
                )
            )

    def undeclared(self) -> None:
        """What the graph has that the ontology doesn't declare: types, relationships of edges,
        and attributes."""
        nodes, known = self.population.nodes, self.known
        exploded = nodes.select("label", pl.col("type").alias("__t")).explode("__t")
        untyped = exploded.filter(pl.col("__t").is_null())
        if untyped.height:
            labels = untyped["label"].to_list()
            self.found.append(
                _problem(
                    "undeclared",
                    None,
                    None,
                    f"{_some(len(labels), 'node', 'has', 'have')} no type: "
                    f"{_listed(labels, len(labels))}",
                )
            )
        named = self.population.reified | known.names
        for name, labels in (
            exploded.filter(pl.col("__t").is_not_null() & ~pl.col("__t").is_in(list(named)))
            .group_by("__t", maintain_order=True)
            .agg("label")
            .iter_rows()
        ):
            self.found.append(
                _problem(
                    "undeclared",
                    None,
                    None,
                    f"{_some(len(labels), 'node', 'is', 'are')} of the type {name}, which "
                    f"isn't a concept of the ontology: {_listed(labels, len(labels))}",
                )
            )
        # The attributes of each concept's nodes, and of the nodes of links of many entities
        attributes: dict[str, set[str]] = {}
        edge_rels: set[str] = set()
        role_edges: dict[str, set[str]] = {}
        edge_attributes: dict[str, set[str]] = {}
        for link in self.relationships.values():
            if link.form in ("unary", "attribute", "structs"):
                attributes.setdefault(link.name, set()).add(link.concept)
            elif link.form == "edge":
                edge_rels.add(link.name)
                edge_attributes.setdefault(link.name, set()).update(
                    var for var, _, entity in link.roles if not entity
                )
            else:
                role_edges[link.declared] = {link.roles[i][0] for i in [0, *link.entities]}
                for var, _, entity in link.roles:
                    if not entity:
                        attributes.setdefault(var, set()).add(link.declared)
        for column in sorted(set(nodes.columns) - _NODE_COLUMNS):
            if column.startswith("__"):
                continue
            owners = attributes.get(column, set())
            held = nodes.filter(pl.col(column).is_not_null())
            if owners:
                held = held.filter(
                    ~pl.any_horizontal(
                        (
                            pl.col("__types").list.contains(owner) | (pl.col("__reified") == owner)
                        ).fill_null(False)
                        for owner in owners
                    )
                )
            if held.height:
                labels = held["label"].to_list()
                self.found.append(
                    _problem(
                        "undeclared",
                        None,
                        None,
                        f"{_some(len(labels), 'node', 'has', 'have')} the attribute {column}, "
                        f"which no relationship of {'their' if len(labels) > 1 else 'its'} "
                        f"concepts declares: {_listed(labels, len(labels))}",
                    )
                )
        edges = self.population.edges
        role = pl.col("__sreified").is_not_null()
        allowed = pl.lit(False)
        for declared, names in role_edges.items():
            allowed = allowed | (
                (pl.col("__sreified") == declared) & pl.col("rel").is_in(list(names))
            )
        stray = edges.filter(
            pl.when(role)
            .then(~allowed)
            .otherwise(~pl.col("rel").is_in(list(edge_rels)))
            .fill_null(True)
        )
        for rel, count, examples in (
            stray.group_by("rel", maintain_order=True)
            .agg(
                pl.len(),
                pl.concat_str(pl.col("__source"), pl.lit(" -> "), pl.col("__target")).head(_SHOWN),
            )
            .iter_rows()
        ):
            what = "no rel" if rel is None else f"the rel {rel}, which the ontology doesn't declare"
            self.found.append(
                _problem(
                    "undeclared",
                    None,
                    rel,
                    f"{_some(count, 'edge', 'has', 'have')} {what}: {_listed(examples, count)}",
                )
            )
        for column in sorted(set(edges.columns) - _EDGE_COLUMNS):
            if column.startswith("__"):
                continue
            rels = [r for r, names in edge_attributes.items() if column in names]
            held = edges.filter(pl.col(column).is_not_null() & ~(pl.col("rel").is_in(rels) & ~role))
            if held.height:
                examples = (
                    held.select(
                        pl.concat_str(pl.col("__source"), pl.lit(" -> "), pl.col("__target"))
                    )
                    .to_series()
                    .to_list()
                )
                self.found.append(
                    _problem(
                        "undeclared",
                        None,
                        None,
                        f"{_some(len(examples), 'edge', 'has', 'have')} the attribute {column}, "
                        "which is a role of no relationship "
                        f"{'they are links' if len(examples) > 1 else 'it is a link'} of: "
                        f"{_listed(examples, len(examples))}",
                    )
                )

    # -- requires ----------------------------------------------------------------------------

    def constraints(self) -> None:
        """The constraints of `requires`: the ontology's, each concept's and each
        relationship's."""
        for text in self.ontology.get("requires", []):
            frame = pl.DataFrame(
                {c: [None] for c in _WHERE}, schema=dict.fromkeys(_WHERE, pl.String)
            )
            self.evaluate(text, None, frame, {})
        for concept in self.ontology["concepts"]:
            name = concept["name"]
            for text in concept.get("requires", []):
                if concept["type"] == "EntityType":
                    frame = self.population.typed(name).select(
                        pl.col("id").alias("__r0"),
                        pl.col("label").alias("__node"),
                        *(pl.lit(None, dtype=pl.String).alias(c) for c in _WHERE[1:]),
                    )
                    self.evaluate(text, name, frame, {name: ("__r0", name, True)})
                    continue
                # A value type's constraint holds of each value of it, or of a type extending
                # it, wherever a link has one
                sources = [
                    (link, i)
                    for link in self.relationships.values()
                    for i, (_, role, entity) in enumerate(link.roles)
                    if not entity and name in self.known.ancestors(role)
                ]
                if not sources:
                    self.evaluate(
                        text,
                        name,
                        _typed_values(
                            self.known,
                            name,
                            pl.DataFrame(
                                schema={"__v": pl.Null, **dict.fromkeys(_WHERE, pl.String)}
                            ),
                        ),
                        {name: ("__v", name, False)},
                    )
                for link, i in sources:
                    frame = _typed_values(
                        self.known,
                        link.roles[i][1],
                        self.population.links(link)
                        .select(pl.col(f"__r{i}").alias("__v"), *_WHERE)
                        .filter(pl.col("__v").is_not_null()),
                    )
                    self.evaluate(
                        text,
                        name,
                        frame,
                        {name: ("__v", link.roles[i][1], False)},
                        of=f"the {link.roles[i][0]} of {link.declared}",
                    )
        for link in self.relationships.values():
            for text in link.relationship.get("requires", []):
                frame = self.population.links(link)
                variables: dict[str, tuple[str, str, bool]] = {}
                for i, (var, concept, entity) in enumerate(link.roles):
                    variables.setdefault(var, (f"__r{i}", concept, entity))
                self.evaluate(text, link.declared, frame, variables)

    def evaluate(
        self,
        text: str,
        declared: Optional[str],
        frame: pl.DataFrame,
        variables: dict,
        of: Optional[str] = None,
    ) -> None:
        scope = _Scope(self, frame, variables)
        try:
            parser = _Constraint(text, scope)
            condition = parser.parse()
            checked = scope.frame.with_columns(condition.alias("__ok"))
            if checked.schema["__ok"] not in (pl.Boolean, pl.Null):
                raise _Unsupported(f"is {checked.schema['__ok']}, not a condition")
            false = checked.filter(~pl.col("__ok"))
            if not false.height:
                return
            false, details = parser.details(false)
        except (_Unsupported, ValueError, pl.exceptions.PolarsError) as error:
            reason = str(error).strip() or type(error).__name__
            if isinstance(error, pl.exceptions.PolarsError):
                reason = "can't be evaluated: " + reason.splitlines()[0]
            elif not isinstance(error, _Unsupported):
                reason = f"can't be read: {reason}"
            self.found.append(_problem("unsupported", declared, None, reason, constraint=text))
            return
        head = f"is false for {of}" if of else "is false"
        parts = [pl.lit(head)]
        for k, (shown_text, column) in enumerate(details):
            parts += [pl.lit(": " if k == 0 else ", "), pl.lit(f"{shown_text} is "), pl.col(column)]
        self.found.append(_rows(false, "requires", declared, pl.concat_str(parts), constraint=text))


class _Scope:
    """The table a constraint is evaluated over, a row a link (or an object, or a value), which
    the paths of the constraint add their columns to as they're read."""

    def __init__(self, validator: _Validator, frame: pl.DataFrame, variables: dict):
        self.validator = validator
        self.known = validator.known
        self.frame = frame
        self.variables = variables
        self.paths: dict[tuple, tuple[str, str, bool]] = {}

    def variable(self, name: str) -> tuple[str, str, bool]:
        if name in self.variables:
            return self.variables[name]
        found = [v for v in self.variables if v.lower() == name.lower()]
        if len(found) == 1:
            return self.variables[found[0]]
        roles = ", ".join(self.variables) or "none"
        raise _Unsupported(f"names {name}, which isn't a role here (the roles: {roles})")

    def relationship(self, concept: str, name: str) -> _Relationship:
        declaring = self.known.declaring(concept, name)
        if declaring is None:
            for ancestor in self.known.ancestors(concept):
                found = [
                    r
                    for r in self.known.relationships.get(ancestor, {})
                    if r.lower() == name.lower()
                ]
                if len(found) == 1:
                    declaring, name = ancestor, found[0]
                    break
        link = self.validator.relationships.get((declaring, name)) if declaring else None
        if link is None:
            raise _Unsupported(f"names {concept}.{name}, which isn't a relationship of {concept}")
        return link

    def many(self, link: _Relationship) -> None:
        """A path along a relationship that can link an object to more than one object."""
        raise _Unsupported(
            f"follows {link.declared}, which can link an object to more than one object, and "
            "validate() follows a path only along a relationship of one value (ManyToOne or "
            "OneToOne)"
        )

    def path(self, parts: list[str]) -> tuple[str, str, bool]:
        """The column of the objects a path leads to, their concept, and whether they're
        entities."""
        column, concept, entity = self.variable(parts[0])
        for step in parts[1:]:
            if not entity:
                raise _Unsupported(f"follows {step} from a value of {concept}")
            link = self.relationship(concept, step)
            if not link.single():
                self.many(link)
            key = (column, link.declared)
            if key not in self.paths:
                links = self.validator.population.links(link)
                if link.form == "unary":
                    lookup = links.select("__r0", pl.lit(True).alias("__r1"))
                else:
                    lookup = links.select("__r0", "__r1")
                new = f"__p{len(self.paths)}"
                if link.single():
                    lookup = lookup.unique("__r0", keep="first")
                lookup = lookup.rename({"__r0": "__k", "__r1": new})
                if self.frame.schema[column] != lookup.schema["__k"]:
                    lookup = lookup.with_columns(pl.col("__k").cast(self.frame.schema[column]))
                self.frame = self.frame.join(lookup, left_on=column, right_on="__k", how="left")
                if "__k" in self.frame.columns:
                    self.frame = self.frame.drop("__k")
                _, role, role_entity = (
                    (None, "Boolean", False) if link.form == "unary" else link.roles[1]
                )
                self.paths[key] = (new, role, role_entity)
            column, concept, entity = self.paths[key]
        return column, concept, entity

    def membership(self, parts: list[str], args: list[pl.Expr]) -> pl.Expr:
        """Whether the link a call names, `Concept.relationship(roles)`, is in the graph."""
        if len(parts) < 2:
            raise _Unsupported(
                f"calls {parts[0]}(), which isn't a relationship of a role (Role.relationship)"
            )
        column, concept, entity = self.path(parts[:-1])
        if not entity:
            raise _Unsupported(f"calls {parts[-1]}() on a value of {concept}")
        link = self.relationship(concept, parts[-1])
        if len(args) != len(link.roles) - 1:
            raise _Unsupported(
                f"gives {link.declared} {len(args)} roles beyond {link.concept}'s, but it has "
                f"{len(link.roles) - 1}"
            )
        links = self.validator.population.links(link)
        keys = (
            links.select(
                pl.concat_str([pl.col(c).cast(pl.String) for c in link.columns], separator="\x1f")
            )
            .to_series()
            .drop_nulls()
            .unique()
        )
        key = pl.concat_str(
            [pl.col(column).cast(pl.String), *(a.cast(pl.String) for a in args)], separator="\x1f"
        )
        return pl.when(key.is_null()).then(None).otherwise(key.is_in(keys.to_list()))


class _Constraint(_Parser):
    """A constraint of `requires`, parsed as an expression of OSSIE_SQL_2026 whose references are
    the paths of a scope, with `Concept.relationship(roles)`, `COUNT[Concept]` and `EXISTS()`."""

    def __init__(self, text: str, scope: _Scope):
        self.tokens = _tokens(text, _BRACKETED)
        self.at = 0
        self.reference = None
        self.dtype_of = lambda expr: scope.frame.head(0).select(expr).to_series().dtype
        self.now = dt.datetime.now()
        self.scope = scope
        # The paths read, by their expressions' ids: the expression, and whether it leads
        # somewhere; and the paths to show in a message, as written, with their columns
        self.paths: dict[int, tuple[pl.Expr, pl.Expr]] = {}
        self.read: dict[str, tuple[str, bool]] = {}

    def condition(self, term: _Term) -> pl.Expr:
        """A term where a condition is expected: a bare path holds where it leads somewhere."""
        found = self.paths.get(id(term.expr))
        return found[1] if found is not None else term.expr

    def parse(self) -> pl.Expr:
        value = self.expression()
        if self.peek().kind != "end":
            raise self.error("expected the end of the constraint")
        return self.condition(value)

    def expression(self) -> _Term:
        left = self.conjunction()
        while self.accept("OR"):
            left = _Term(self.condition(left) | self.condition(self.conjunction()))
        return left

    def conjunction(self) -> _Term:
        left = self.negation()
        while self.accept("AND"):
            left = _Term(self.condition(left) & self.condition(self.negation()))
        return left

    def negation(self) -> _Term:
        if self.accept("NOT"):
            return _Term(~self.condition(self.negation()))
        return self.comparison()

    @staticmethod
    def written(token: _Token) -> str:
        return token.value if token.kind == "quoted" else token.text

    def reference_from(self, token: _Token) -> _Term:
        first = self.written(token)
        if token.kind == "name" and token.value == "COUNT" and self.is_op("["):
            self.advance()
            name = self.advance()
            if name.kind not in ("name", "quoted"):
                self.at -= 1
                raise self.error("expected a concept in COUNT[]")
            self.expect("]", "after the concept of COUNT[")
            concept = self.written(name)
            if concept not in self.scope.known.names:
                raise _Unsupported(f"counts {concept}, which isn't a concept of the ontology")
            count = self.scope.validator.population.count(concept)
            self.read[f"COUNT[{concept}]"] = (str(count), False)
            return _literal(count, pl.Int64)
        parts = [first]
        while self.accept_op("."):
            part = self.advance()
            if part.kind not in ("name", "quoted"):
                self.at -= 1
                raise self.error("expected a name after '.'")
            parts.append(self.written(part))
        if self.accept_op("("):
            args = []
            if not self.accept_op(")"):
                args.append(self.expression().expr)
                while self.accept_op(","):
                    args.append(self.expression().expr)
                self.expect(")", f"after the roles of {'.'.join(parts)}(")
            return _Term(self.scope.membership(parts, args))
        column, _, entity = self.scope.path(parts)
        expr = pl.col(column)
        self.paths[id(expr)] = (expr, expr.is_not_null())
        self.read.setdefault(".".join(parts), (column, entity))
        return _Term(expr)

    def call(self, token: _Token) -> _Term:
        if token.value == "EXISTS":
            self.advance()  # (
            term = self.expression()
            self.expect(")", "to close EXISTS")
            found = self.paths.get(id(term.expr))
            return _Term(found[1] if found is not None else term.expr.is_not_null())
        return super().call(token)

    def details(self, frame: pl.DataFrame) -> tuple[pl.DataFrame, list[tuple[str, str]]]:
        """The rows, with a column for each path read, as it's shown, and those columns."""
        shown = []
        for k, (written, (column, entity)) in enumerate(self.read.items()):
            alias = f"__d{k}"
            if written.startswith("COUNT["):
                frame = frame.with_columns(pl.lit(column).alias(alias))
            elif entity:
                labels = self.scope.validator.population.labels.rename(
                    {"id": column, "label": alias}
                )
                frame = frame.join(labels, on=column, how="left").with_columns(
                    pl.col(alias).fill_null("null")
                )
            else:
                frame = frame.with_columns(_text(pl.col(column), frame.schema[column]).alias(alias))
            shown.append((written, alias))
        return frame, shown


def validate(graph: Any, ontology: Any, closed: bool = False) -> pl.DataFrame:
    """The violations of an ontology in a graph, as `Graph.validate()` gives them."""
    if not isinstance(closed, bool):
        raise TypeError(f"closed= must be True or False; got {type(closed).__name__}")
    if not graph.is_directed():
        raise ValueError(
            "validate() reads a graph's edges as the links of relationships, from the first "
            "role to the second, so the graph must be directed"
        )
    return _Validator(graph, _ontology(ontology), closed).run()
