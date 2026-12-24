"""Deriving the objects and links that an Apache Ossie ontology's `derived_by` rules give a graph,
for `Graph.derive()`.

The graph is read as `validate()` reads it (see `edgecase.ossie_validate`), and each rule is an
expression of OSSIE_SQL_2026 read as a query that constructs links, as a SQL query constructs
rows. In a relationship's rule, the relationship's concept ranges over its objects and each other
role is bound by the rule: by a membership that names it, `Concept.relationship(role)`, by
`Role == value`, or, in a rule that's a value and not a condition, by that value, which plays the
last role. The links are the bindings for which the rest of the rule, its conditions, holds. A path
along a relationship of many values follows each of them. A concept's rules are conditions on the
objects of the concepts it extends, and those for which one holds are objects of it too.

The rules of a relationship (or a concept) are a union. Rules that read what rules derive, their
own included, are evaluated again, round by round, until a round derives nothing new. The closure
of one relationship, a rule that follows it and a rule that follows it once more from the derived
relationship, `Concept.r(role)` and `Concept.derived.r(role)`, is derived in one step, as
`transitive_closure(rel=)` closes the links of `r`. A rule that can't be evaluated (an aggregate,
a role bound under NOT or OR, a role given a value of another type, a relationship that isn't one
of the ontology's) derives nothing, and is named in a warning.
"""

from __future__ import annotations

import re
import warnings
from typing import Any, Optional

import polars as pl

from edgecase._arguments import user_stacklevel
from edgecase.ossie import _SINGLE, _Concepts
from edgecase.ossie_sql import _AGGREGATES, _Term
from edgecase.ossie_validate import (
    _a,
    _accepts,
    _builtin,
    _Constraint,
    _listed,
    _ontology,
    _Population,
    _Relationship,
    _Scope,
    _Unsupported,
)

# The rounds of evaluation after which rules that still derive something new are given up on
_ROUNDS = 1000

# A rule of a relationship that's one step of a path, `Concept.r(role)`, or two,
# `Concept.r.s(role)`: the shapes of a closure's base and recursive rules
_STEPS = re.compile(r"^\s*(\w+)\s*\.\s*(\w+)\s*(?:\.\s*(\w+)\s*)?\(\s*(\w+)\s*\)\s*$")


class _Derived(_Population):
    """The population of the graph, with the links derived so far added to those it holds, and
    its nodes typed by the concepts derived so far too."""

    def __init__(self, graph: Any, known: _Concepts, relationships: dict):
        self.extra: dict[str, pl.DataFrame] = {}
        super().__init__(graph, known, relationships)

    def _links(self, link: _Relationship) -> pl.DataFrame:
        frame = super()._links(link)
        extra = self.extra.get(link.declared)
        if extra is None:
            return frame
        return pl.concat([frame, extra], how="diagonal_relaxed")

    def forget(self) -> None:
        """Drop the tables of links made so far, which are made again from what's derived."""
        for link in self.relationships.values():
            link._frame = link._raw = None
            link.problems = []

    def classify(self, concept: str, ids: list) -> None:
        """Type the nodes as objects of a concept."""
        self.nodes = self.nodes.with_columns(
            __types=pl.when(pl.col("id").is_in(ids))
            .then(pl.concat_list([pl.col("__types"), pl.lit(concept)]))
            .otherwise(pl.col("__types"))
        )
        self.labels = self.nodes.select("id", "label")
        self.types_of = self.nodes.select("id", "label", "__types")
        self.typed_ends()
        self.forget()

    def add(self, link: _Relationship, rows: pl.DataFrame) -> None:
        extra = self.extra.get(link.declared)
        self.extra[link.declared] = (
            rows if extra is None else pl.concat([extra, rows], how="diagonal_relaxed")
        )
        self.forget()


class _Bindings(_Scope):
    """The table a rule is evaluated over, a row for each binding of its roles, which the
    memberships and the `Role == value` conditions that bind roles add to."""

    def __init__(self, deriver: _Deriver, frame: pl.DataFrame, variables: dict, roles: list):
        super().__init__(deriver, frame, variables)
        self.roles = roles
        # The roles a rule is to bind, by their variables, and the columns of those it has
        # bound, by their positions (the concept's, the first, is bound from the start)
        self.free = {
            var: i for i, (var, _, _) in enumerate(roles) if i and var not in self.variables
        }
        self.columns: dict[int, str] = {0: "__r0"}
        self.bindings = 0
        self.expansions = 0
        self.last: tuple[str, str, bool] = ("", "", False)
        self.rule: Optional[_Rule] = None

    def unbound(self, name: str) -> Optional[str]:
        """The role a name names, if the rule hasn't bound it yet."""
        free = [var for var, i in self.free.items() if i not in self.columns]
        if name in free:
            return name
        found = [var for var in free if var.lower() == name.lower()]
        return found[0] if len(found) == 1 else None

    def variable(self, name: str) -> tuple[str, str, bool]:
        var = self.unbound(name)
        if var is not None:
            raise _Unsupported(
                f"reads {var} before binding it (a role is bound by the membership that names "
                f"it, Concept.relationship({var}), or by {var} == value)"
            )
        return super().variable(name)

    def many(self, link: _Relationship) -> None:
        if link.form not in ("attribute", "edge") or len(link.roles) != 2:
            raise _Unsupported(
                f"follows {link.declared}, which links {len(link.roles)} roles, as a path"
            )
        self.expansions += 1

    def path(self, parts: list[str]) -> tuple[str, str, bool]:
        self.last = super().path(parts)
        return self.last

    def bound(self, i: int, column: str) -> None:
        var, concept, entity = self.roles[i]
        self.columns[i] = column
        if var in self.free:
            self.variables[var] = (column, concept, entity)
        self.bindings += 1

    def bind(self, i: int, term: _Term) -> None:
        """Bind a role to a value: an object, or the entity a value identifies."""
        var, concept, entity = self.roles[i]
        kind = self.rule.kinds.get(id(term.expr)) if self.rule else None
        column = f"__b{self.bindings}"
        if entity and not (kind and kind[2]):
            self.frame = self.identified(var, concept, term.expr, column)
        elif not entity and kind and kind[2]:
            raise _Unsupported(f"gives {var}, a value of {concept}, an entity")
        else:
            self.frame = self.frame.with_columns(term.expr.alias(column))
            builtin = _builtin(self.known, concept)
            dtype = self.frame.schema[column]
            if builtin and dtype not in (pl.Null, pl.Object) and not _accepts(builtin, dtype):
                raise _Unsupported(f"gives {var} a value of {dtype}, which isn't {_a(builtin)}")
        self.bound(i, column)

    def identified(self, var: str, concept: str, expr: pl.Expr, column: str) -> pl.DataFrame:
        """The table, with a column of the entities of a concept that the values identify."""
        known = self.known
        keyed = next((c for c in known.ancestors(concept) if known.identifiers.get(c)), None)
        if not known.simply_identified(concept) or keyed is None:
            raise _Unsupported(
                f"gives {var}, {_a(concept)}, a value, but {concept} isn't identified by one value"
            )
        link = self.relationship(keyed, known.identifiers[keyed][0])
        population = self.validator.population
        ids = population.typed(concept)["id"].to_list()
        lookup = (
            population.links(link)
            .filter(pl.col("__r0").is_in(ids))
            .select(pl.col("__r0").alias(column), pl.col("__r1").alias("__v"))
            .unique("__v", keep="first")
        )
        dtype = lookup.schema["__v"]
        if dtype == pl.Null:
            return self.frame.with_columns(pl.lit(None, dtype=pl.Int64).alias(column))
        frame = self.frame.with_columns(expr.cast(dtype, strict=False).alias("__v"))
        return frame.join(lookup, on="__v", how="left", maintain_order="left").drop("__v")

    def membership(self, parts: list[str], args: list[pl.Expr]) -> pl.Expr:
        """A membership, `Concept.relationship(roles)`, that binds the roles it names that
        aren't bound to the links of the relationship that it joins; one that binds none holds
        where its link is in the graph."""
        markers = self.rule.markers if self.rule else {}
        free = [markers.pop(id(arg), None) for arg in args]
        if all(var is None for var in free):
            return super().membership(parts, args)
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
        keys, binding = [], {}
        for i, (expr, var) in enumerate(zip([pl.col(column), *args], [None, *free])):
            if var is None:
                key = f"__j{i}"
                self.frame = self.frame.with_columns(expr.cast(pl.String).alias(key))
                links = links.with_columns(pl.col(f"__r{i}").cast(pl.String).alias(key))
                keys.append(key)
                continue
            if var in binding.values():
                raise _Unsupported(f"names {var} as two roles of {link.declared}")
            role, role_concept, role_entity = self.roles[self.free[var]]
            if role_entity != link.roles[i][2]:
                kind = "an entity" if link.roles[i][2] else "a value"
                raise _Unsupported(
                    f"binds {var}, {_a(role_concept)}, to the {link.roles[i][0]} of "
                    f"{link.declared}, which is {kind}"
                )
            binding[i] = var
        names = {i: f"__b{self.bindings + k}" for k, i in enumerate(binding)}
        found = links.select(*keys, *(pl.col(f"__r{i}").alias(n) for i, n in names.items()))
        self.frame = self.frame.join(
            found.unique(maintain_order=True), on=keys, how="inner", maintain_order="left"
        ).drop(keys)
        for i, var in binding.items():
            self.bound(self.free[var], names[i])
        return pl.lit(True)


class _Rule(_Constraint):
    """A rule of `derived_by`, read as a constraint is, but for the roles it binds: a role named
    as a role of a membership, or as the left side of `Role == value`, before it's bound."""

    def __init__(self, text: str, scope: _Bindings):
        super().__init__(text, scope)
        scope.rule = self
        # The roles named as a membership's roles, by their expressions' ids, until the
        # membership binds them; and the objects each path leads to
        self.markers: dict[int, str] = {}
        self.kinds: dict[int, tuple[str, str, bool]] = {}

    def parse(self) -> pl.Expr:
        value = self.expression()
        if self.peek().kind != "end":
            raise self.error("expected the end of the rule")
        if self.markers:
            var = next(iter(self.markers.values()))
            raise _Unsupported(
                f"reads {var} before binding it (a role is bound by the membership that names "
                f"it, Concept.relationship({var}), or by {var} == value)"
            )
        scope = self.scope
        last = len(scope.roles) - 1
        if last and last not in scope.columns:
            if id(value.expr) in self.kinds or self.dtype(value) not in (pl.Boolean, pl.Null):
                # A rule that's a value: the value plays the last role
                scope.bind(last, value)
                return pl.lit(True)
        return self.condition(value)

    def expression(self) -> _Term:
        before = self.scope.bindings
        left = self.conjunction()
        either = False
        while self.accept("OR"):
            left = _Term(self.condition(left) | self.condition(self.conjunction()))
            either = True
        if either and self.scope.bindings != before:
            raise _Unsupported("binds a role inside OR, where derive() binds none")
        return left

    def negation(self) -> _Term:
        if self.accept("NOT"):
            before = self.scope.bindings, self.scope.expansions
            term = self.negation()
            if (self.scope.bindings, self.scope.expansions) != before:
                raise _Unsupported(
                    "binds a role, or follows a relationship of many values, inside NOT, where "
                    "derive() does neither"
                )
            return _Term(~self.condition(term))
        return self.comparison()

    def comparison(self) -> _Term:
        token, op = self.peek(), self.peek(1)
        if token.kind in ("name", "quoted") and op.kind == "op" and op.value in ("=", "=="):
            var = self.scope.unbound(self.written(token))
            if var is not None:
                self.advance()
                self.advance()
                self.scope.bind(self.scope.free[var], self.concatenation())
                return _Term(pl.lit(True))
        return super().comparison()

    def reference_from(self, token) -> _Term:
        if token.kind == "name" and token.value in _AGGREGATES and self.is_op("["):
            counted = token.value == "COUNT" and self.is_op("]", 2)
            if not counted:
                raise _Unsupported(
                    f"aggregates with {token.value}[...], which derive() doesn't evaluate"
                )
        if not self.is_op(".") and not self.is_op("("):
            var = self.scope.unbound(self.written(token))
            if var is not None:
                marker = pl.lit(None)
                self.markers[id(marker)] = var
                return _Term(marker)
        term = super().reference_from(token)
        if id(term.expr) in self.paths:
            self.kinds[id(term.expr)] = self.scope.last
        return term


class _Deriver:
    def __init__(self, graph: Any, ontology: dict):
        self.graph = graph
        self.known = known = _Concepts(ontology["concepts"])
        self.ontology = ontology
        self.relationships: dict[tuple[str, str], _Relationship] = {}
        for concept in ontology["concepts"]:
            if concept["type"] != "EntityType":
                continue
            for relationship in concept.get("relationships", []):
                key = concept["name"], relationship["name"]
                self.relationships[key] = _Relationship(concept["name"], relationship, known)
        self.population = _Derived(graph, known, self.relationships)
        # What can't be derived: what it's of, the rule (if it's one rule), and why
        self.unsupported: list[tuple[str, Optional[str], str]] = []
        self.unfinished: list[str] = []
        self.failed: set[tuple[str, str]] = set()
        self.concepts: dict[str, list] = {}
        self.conflicts: dict[str, list] = {}

    # -- the rules ---------------------------------------------------------------------------

    def items(self) -> list[tuple]:
        """What the ontology derives: its derived concepts, then its derived relationships."""
        items = []
        for concept in self.ontology["concepts"]:
            rules = concept.get("derived_by", [])
            if not rules:
                continue
            name = concept["name"]
            supertypes = [c for c in concept.get("extends", []) if c != "Any"]
            if concept["type"] != "EntityType":
                self.unsupported.append(
                    (name, None, "derives the values of a value type, which derive() doesn't")
                )
            elif not supertypes:
                self.unsupported.append(
                    (name, None, "extends no concept, whose objects its rules would classify")
                )
            else:
                items.append(("concept", name, supertypes, rules))
        for concept in self.ontology["concepts"]:
            for relationship in concept.get("relationships", []):
                rules = relationship.get("derived_by", [])
                if not rules:
                    continue
                link = self.relationships.get((concept["name"], relationship["name"]))
                if link is None:
                    declared = f"{concept['name']}.{relationship['name']}"
                    self.unsupported.append(
                        (declared, None, "is a relationship of a value type, which derive() skips")
                    )
                else:
                    items.append(("relationship", link, self.closed_over(link, rules), rules))
        return items

    def closed_over(self, link: _Relationship, rules: list[str]) -> Optional[tuple]:
        """The relationship whose closure a relationship's rules derive, and the side the
        recursive rule follows the derived relationship from, if they're a base rule,
        `Concept.r(role)`, and a rule that follows it once more from the derived relationship,
        `Concept.derived.r(role)` or `Concept.r.derived(role)`, and the graph holds none of its
        links yet."""
        if len(rules) != 2 or link.form != "edge" or len(link.roles) != 2:
            return None
        found = [_STEPS.match(rule) for rule in rules]
        if not all(found):
            return None
        last = link.roles[1][0].lower()
        steps = []
        for match in found:
            owner, first, second, var = match.groups()
            if owner.lower() != link.concept.lower() or var.lower() != last:
                return None
            steps.append([first, second] if second else [first])
        steps.sort(key=len)
        base, recursive = steps
        if len(base) != 1 or len(recursive) != 2 or base[0] == link.name:
            return None
        if recursive == [link.name, base[0]]:
            side = "first"
        elif recursive == [base[0], link.name]:
            side = "last"
        else:
            return None
        declaring = self.known.declaring(link.concept, base[0])
        other = self.relationships.get((declaring, base[0])) if declaring else None
        if other is None or other.form != "edge" or len(other.roles) != 2:
            return None
        if self.population.links(link).height:
            return None
        return other, side

    def run(self) -> None:
        items = self.items()
        for _ in range(_ROUNDS):
            changed = [item for item in items if self.step(item)]
            if not changed:
                break
        else:
            self.unfinished = [
                item[1] if item[0] == "concept" else item[1].declared for item in changed
            ]

    def step(self, item: tuple) -> bool:
        """Evaluate the rules of a concept or a relationship once: whether they derive anything
        new."""
        population = self.population
        if item[0] == "concept":
            _, name, supertypes, rules = item
            found = [self.objects(name, supertypes, rule) for rule in rules]
            found = [f for f in found if f is not None]
            if not found:
                return False
            ids = pl.concat(found).unique(maintain_order=True)
            new = ids.filter(~ids.is_in(population.typed(name)["id"].to_list()))
            if not new.len():
                return False
            self.concepts.setdefault(name, []).extend(new.to_list())
            population.classify(name, new.to_list())
            return True
        _, link, closed_over, rules = item
        if closed_over is not None:
            found = [self.closure(link, *closed_over)]
        else:
            found = [self.links(link, rule) for rule in rules]
        found = [f for f in found if f is not None and f.height]
        if not found:
            return False
        rows = pl.concat(found, how="diagonal_relaxed").unique(maintain_order=True)
        key = pl.concat_str([pl.col(c).cast(pl.String) for c in link.columns], separator="\x1f")
        current = population.links(link).select(key.alias("__key")).drop_nulls()
        new = rows.with_columns(key.alias("__key")).join(current, on="__key", how="anti")
        if not new.height:
            return False
        population.add(link, new.drop("__key"))
        return True

    def evaluate(
        self, declared: str, text: str, frame: pl.DataFrame, variables: dict, roles: list
    ) -> Optional[_Bindings]:
        """A rule's bindings, those for which it holds; None for a rule it can't evaluate."""
        if (declared, text) in self.failed:
            return None
        scope = _Bindings(self, frame, variables, roles)
        try:
            condition = _Rule(text, scope).parse()
            missing = [roles[i][0] for i in range(1, len(roles)) if i not in scope.columns]
            if missing:
                raise _Unsupported(
                    f"doesn't bind the role {missing[0]}: a rule binds each role but the last "
                    "by name, and the last by name or by being a value"
                )
            checked = scope.frame.with_columns(condition.alias("__ok"))
            if checked.schema["__ok"] not in (pl.Boolean, pl.Null):
                raise _Unsupported(f"is {checked.schema['__ok']}, not a condition")
            scope.frame = checked.filter(pl.col("__ok"))
        except (_Unsupported, ValueError, pl.exceptions.PolarsError) as error:
            reason = str(error).strip() or type(error).__name__
            if isinstance(error, pl.exceptions.PolarsError):
                reason = "can't be evaluated: " + reason.splitlines()[0]
            elif not isinstance(error, _Unsupported):
                reason = f"can't be read: {reason}"
            self.failed.add((declared, text))
            self.unsupported.append((declared, text, reason))
            return None
        return scope

    def objects(self, name: str, supertypes: list[str], text: str) -> Optional[pl.Series]:
        """The objects of a concept's supertypes that one of its rules classifies as its own."""
        population = self.population
        frame = population.typed(supertypes[0]).select(pl.col("id").alias("__r0"))
        for supertype in supertypes[1:]:
            ids = population.typed(supertype)["id"].to_list()
            frame = frame.filter(pl.col("__r0").is_in(ids))
        variables = {c: ("__r0", c, True) for c in supertypes}
        variables.setdefault(name, ("__r0", name, True))
        scope = self.evaluate(name, text, frame, variables, [(name, name, True)])
        return None if scope is None else scope.frame["__r0"]

    def links(self, link: _Relationship, text: str) -> Optional[pl.DataFrame]:
        """The links of a relationship that one of its rules derives."""
        population = self.population
        frame = population.typed(link.concept).select(pl.col("id").alias("__r0"))
        variables = {link.concept: ("__r0", link.concept, True)}
        scope = self.evaluate(link.declared, text, frame, variables, link.roles)
        if scope is None:
            return None
        rows = scope.frame.select(
            pl.col(scope.columns[i]).alias(c) for i, c in enumerate(link.columns)
        ).drop_nulls()
        # An entity plays a role only if it's of the role's concept
        for i in link.entities:
            ids = population.typed(link.roles[i][1])["id"].to_list()
            rows = rows.filter(pl.col(f"__r{i}").is_in(ids))
        return rows

    def closure(self, link: _Relationship, other: _Relationship, side: str) -> pl.DataFrame:
        """The links of a relationship derived as the closure of another's, the transitive
        closure of the graph of its links. Each step after the first is from an object the
        derived relationship links: one it links to, for a rule that follows it first, or one it
        links from, for a rule that follows it last."""
        from edgecase.graph import Graph

        population = self.population
        pairs = (
            population.links(other).select("__r0", "__r1").drop_nulls().unique(maintain_order=True)
        )
        owners = population.typed(link.concept)["id"].to_list()
        roles = population.typed(link.roles[1][1])["id"].to_list()
        # Restricting the steps to those that can follow one another leaves the closure's
        # paths those the rules follow
        if side == "first":
            pairs = pairs.filter(pl.col("__r1").is_in(roles))
        else:
            pairs = pairs.filter(pl.col("__r0").is_in(owners))
        if not pairs.height:
            return pairs
        graph = Graph(directed=True).add_edges(
            [(str(s), str(t)) for s, t in pairs.iter_rows()],
            rel=other.name,
            auto_create_nodes=True,
        )
        closed = graph.transitive_closure(rel=other.name).get_edge_df(labels=True)
        dtype = pairs.schema["__r0"]
        rows = closed.select(
            pl.col("source").cast(dtype).alias("__r0"), pl.col("target").cast(dtype).alias("__r1")
        )
        return rows.filter(pl.col("__r0").is_in(owners) & pl.col("__r1").is_in(roles))

    # -- the graph ---------------------------------------------------------------------------

    def derived(self) -> Any:
        """A copy of the graph with what's derived added to it."""
        from edgecase._core import subgraph
        from edgecase.graph import Graph

        graph = self.graph
        result = Graph._from_rust(subgraph(graph._graph, graph.get_node_ids(limit=None)))
        marks: dict[Any, list[str]] = {}
        with result._no_recording():
            self.types(result, marks)
            for link in self.relationships.values():
                rows = self.population.extra.get(link.declared)
                if rows is None or not rows.height:
                    continue
                if link.form == "edge":
                    self.edges(result, link, rows)
                elif link.form == "reified":
                    self.nodes(result, link, rows)
                else:
                    self.values(result, link, rows, marks)
            if marks:
                had = graph.get_node_attrs("derived")
                result.set_node_attrs(
                    "derived",
                    {
                        node: list(dict.fromkeys([*(had.get(node) or []), *names]))
                        for node, names in marks.items()
                    },
                )
        return result

    def types(self, result: Any, marks: dict) -> None:
        """Type the objects of each derived concept as its objects too, the most specific of the
        concepts derived first."""
        depth = {name: len(self.known.ancestors(name)) for name in self.concepts}
        added: dict[Any, list[str]] = {}
        for name in sorted(self.concepts, key=lambda c: -depth[c]):
            for node in self.concepts[name]:
                added.setdefault(node, []).append(name)
                marks.setdefault(node, []).append(name)
        if not added:
            return
        types = dict(self.population.nodes.select("id", "type").iter_rows())
        result.set_node_attrs(
            "type", {node: [*names, *(types.get(node) or [])] for node, names in added.items()}
        )

    def edges(self, result: Any, link: _Relationship, rows: pl.DataFrame) -> None:
        target = link.entities[0]
        values = [i for i in range(1, len(link.roles)) if i != target]
        edges = []
        for row in rows.select(link.columns).iter_rows():
            attrs = {"derived": True, **{link.roles[i][0]: row[i] for i in values}}
            edges.append((row[0], row[target], attrs))
        result.add_edges(edges, rel=link.name)

    def nodes(self, result: Any, link: _Relationship, rows: pl.DataFrame) -> None:
        """A node of each derived link of many entities, labeled as `materialize()` labels one,
        with an edge to each entity."""
        labels = dict(self.population.labels.iter_rows())

        def text(i: int, value: Any) -> str:
            if not link.roles[i][2]:
                return str(value)
            label = str(labels.get(value, value))
            return label.split(":", 1)[1] if ":" in label else label

        for row in rows.select(link.columns).iter_rows():
            label = f"{link.declared}:({', '.join(text(i, v) for i, v in enumerate(row))})"
            values = {link.roles[i][0]: v for i, v in enumerate(row) if not link.roles[i][2]}
            result.add_node(label, type=[link.declared], derived=[link.declared], **values)
            node = result.get_id_from_label(label)
            result.add_edges(
                [(node, row[i], {"rel": link.roles[i][0]}) for i in [0, *link.entities]],
                derived=True,
            )

    def values(self, result: Any, link: _Relationship, rows: pl.DataFrame, marks: dict) -> None:
        """Set the attributes of the derived links to values: a value, a list of values, or a
        list of structs, as `materialize()` sets them."""
        single = len(link.roles) == 1 or (len(link.roles) == 2 and link.multiplicity in _SINGLE)
        had = self.graph.get_node_attrs(link.name)
        found: dict[Any, list] = {}
        for row in rows.select(link.columns).iter_rows():
            if link.form == "unary":
                value = True
            elif link.form == "attribute":
                value = row[1]
            else:
                value = {link.roles[i][0]: row[i] for i in range(1, len(row))}
            found.setdefault(row[0], []).append(value)
        written = {}
        for node, values in found.items():
            if single:
                if had.get(node) is not None:
                    continue
                if len(values) > 1:
                    self.conflicts.setdefault(link.declared, []).append(node)
                written[node] = values[0]
            else:
                before = had.get(node)
                before = (
                    [] if before is None else list(before) if isinstance(before, list) else [before]
                )
                written[node] = before + values
            marks.setdefault(node, []).append(link.name)
        if written:
            result.set_node_attrs(link.name, written)

    def warn(self) -> None:
        if self.unsupported:
            lines = [
                f"- {declared}: {rule!r} {reason}" if rule else f"- {declared}: {reason}"
                for declared, rule, reason in self.unsupported
            ]
            warnings.warn(
                "derive() can't evaluate these rules of derived_by, which derive nothing:\n"
                + "\n".join(lines),
                stacklevel=user_stacklevel(),
            )
        if self.unfinished:
            warnings.warn(
                f"the rules of {', '.join(self.unfinished)} still derive more after {_ROUNDS} "
                "rounds of evaluation, so derive() stops there, with what they've derived so far",
                stacklevel=user_stacklevel(),
            )
        labels = dict(self.population.labels.iter_rows())
        for declared, nodes in self.conflicts.items():
            link = next(r for r in self.relationships.values() if r.declared == declared)
            shown = [labels.get(n, n) for n in nodes]
            some = "1 node" if len(nodes) == 1 else f"{len(nodes)} nodes"
            warnings.warn(
                f"{declared} is {link.multiplicity or 'single-valued'}, but its rules derive more "
                f"than one value of it for {some} ({_listed(shown, len(shown))}); each keeps the "
                "first derived",
                stacklevel=user_stacklevel(),
            )


def derive(graph: Any, ontology: Any) -> Any:
    """The graph with what an ontology's rules derive added, as `Graph.derive()` gives it."""
    if not graph.is_directed():
        raise ValueError(
            "derive() reads a graph's edges as the links of relationships, from the first role "
            "to the second, so the graph must be directed"
        )
    deriver = _Deriver(graph, _ontology(ontology))
    deriver.run()
    result = deriver.derived()
    deriver.warn()
    return result
