"""Exceptions raised by EdgeCase."""

from __future__ import annotations

__all__ = [
    "NodeNotFoundError",
    "EdgeNotFoundError",
    "CypherSchemaWarning",
    "CypherTypeWarning",
    "CypherScopeWarning",
    "CypherSchemaError",
]


class NodeNotFoundError(ValueError, KeyError):
    """
    A node ID or label that doesn't exist in the graph.

    Raised whenever a method is given a node that isn't in the graph, whether as an integer ID
    or a string label. It is both a `ValueError` and a `KeyError`, so code written against
    either (older versions raised `KeyError` from some methods, such as `delete_node()` and
    `select_nodes_by_id()`, and `ValueError` from the rest) keeps working.

    Examples
    --------
    ```{python}
    import edgecase as ec

    graph = ec.Graph().add_nodes(["A", "B"])

    try:
        graph.get_node("Z")
    except ec.NodeNotFoundError as e:
        print(e)
    ```
    """

    # KeyError.__str__ would wrap the message in quotes
    __str__ = Exception.__str__


class EdgeNotFoundError(ValueError, KeyError):
    """
    An edge ID that doesn't exist in the graph.

    Raised whenever a method is given an edge ID that isn't in the graph. Like
    `NodeNotFoundError`, it is both a `ValueError` and a `KeyError`.

    Examples
    --------
    ```{python}
    import edgecase as ec

    graph = ec.Graph().add_nodes(["A", "B"]).add_edge("A", "B")

    try:
        graph.get_edge(99)
    except ec.EdgeNotFoundError as e:
        print(e)
    ```
    """

    __str__ = Exception.__str__


class CypherSchemaWarning(UserWarning):
    """
    A Cypher query names a label, relationship type or property that the graph doesn't have.

    Before a query runs, `match()`, `select_match()` and `count_matches()` check the node
    labels, relationship types and properties it names against the graph, and warn once for
    each one that no node or edge has. A misspelled name doesn't make a query fail: it matches
    nothing, or reads `null`, so the warning is the only sign of it. The message gives the line
    and column of the name, and suggests the names the graph has that are close to it. With
    `strict=True`, the methods raise `CypherSchemaError` instead.

    A property is checked against the nodes with the labels its variable has in the query's
    patterns, so `(m:Movie) WHERE m.name = 'x'` warns when no `Movie` node has `name`, even if
    other nodes do. A variable with no labels is checked against every node (or relationship).

    Attributes
    ----------
    line
        The line of the name in the query, counted from 1.
    column
        The column of the name in its line, counted from 1.

    Examples
    --------
    ```{python}
    import warnings

    import edgecase as ec

    graph = ec.from_cypher("CREATE (:Person {name: 'Ann', born: 1990})")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        graph.match("MATCH (p:Person) RETURN p.brn")

    print(caught[0].message)
    ```

    Like any warning, it can be turned into an error, or silenced, with a filter:

    ```{python}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ec.CypherSchemaWarning)
        print(graph.match("MATCH (p:Person) RETURN p.brn"))
    ```
    """

    def __init__(self, message: str, line: int = 0, column: int = 0):
        super().__init__(message)
        self.line = line
        self.column = column


class CypherTypeWarning(UserWarning):
    """
    A Cypher query compared a date or time with a string, or with a date or time of another
    kind.

    Cypher never finds values of different types equal, and gives them no order, so
    `n.born = '1990-05-01'` is false, and `n.born < '2000-01-01'` is `null`, for every date
    `n.born`, even one that the string writes. The same goes for a date beside a date-time,
    and for a date-time with a time zone beside one without. Such a query matches nothing,
    with no error, so `match()`, `select_match()` and `count_matches()` warn, once a query, for
    the first such comparison the query makes. The message gives the line and column of the
    comparison, and how to compare the two, such as reading the string with `date()`.
    `strict=True` doesn't make it an error, since it depends on the values, not the query.

    Attributes
    ----------
    line
        The line of the comparison in the query, counted from 1.
    column
        The column of the comparison's operator in its line, counted from 1.

    Examples
    --------
    ```{python}
    import warnings

    import edgecase as ec

    graph = ec.from_cypher("CREATE (:Person {name: 'Ann', born: date('1990-05-01')})")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        graph.match("MATCH (p:Person) WHERE p.born = '1990-05-01' RETURN p.name")

    print(caught[0].message)
    ```

    Reading the string as a date makes the comparison work:

    ```{python}
    graph.match("MATCH (p:Person) WHERE p.born = date('1990-05-01') RETURN p.name")
    ```
    """

    def __init__(self, message: str, line: int = 0, column: int = 0):
        super().__init__(message)
        self.line = line
        self.column = column


class CypherScopeWarning(UserWarning):
    """
    A `CALL { }` subquery names a variable of the query around it without importing it.

    A `CALL { }` subquery sees only the variables it imports: those listed in its scope, as in
    `CALL (p) { ... }`, or with no scope, those named by a `WITH` that starts it. Any other
    variable of the query around it that the subquery names is a new variable there, so
    `MATCH (p:Person) CALL { MATCH (p)-->(f) RETURN f } RETURN p, f` finds the friends of every
    node for each `p`, not those of `p`. That follows Neo4j, but it's rarely what the query
    means, so `match()`, `select_match()` and `count_matches()` warn once for each such
    subquery. The message lists the variables and gives the scope that imports them.
    `strict=True` doesn't make it an error, since the query is valid Cypher.

    Attributes
    ----------
    line
        The line of the `CALL` in the query, counted from 1.
    column
        The column of the `CALL` in its line, counted from 1.

    Examples
    --------
    ```{python}
    import warnings

    import edgecase as ec

    graph = ec.from_cypher(
        "CREATE (:Person {name: 'Ann'})-[:KNOWS]->(:Person {name: 'Bo'})"
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        graph.match(
            "MATCH (p:Person) CALL { MATCH (p)-->(f) RETURN f } RETURN p.name, f.name"
        )

    print(caught[0].message)
    ```

    Importing the variable makes the subquery read the `p` of each row:

    ```{python}
    graph.match("MATCH (p:Person) CALL (p) { MATCH (p)-->(f) RETURN f } RETURN p.name, f.name")
    ```
    """

    def __init__(self, message: str, line: int = 0, column: int = 0):
        super().__init__(message)
        self.line = line
        self.column = column


class CypherSchemaError(ValueError):
    """
    A Cypher query names labels, relationship types or properties that the graph doesn't have.

    Raised by `match()`, `select_match()` and `count_matches()` with `strict=True`, before the
    search starts, in place of a `CypherSchemaWarning` for each name. The message lists every
    one, a line each, with its line and column in the query. It is a `ValueError`, as the other
    problems with a query are.

    Attributes
    ----------
    problems
        One `(line, column, message)` tuple for each name, in the order they appear in the
        query.
    line
        The line of the first name, counted from 1.
    column
        The column of the first name in its line, counted from 1.

    Examples
    --------
    ```{python}
    import edgecase as ec

    graph = ec.from_cypher(
        "CREATE (:Person {name: 'Ann'})-[:KNOWS]->(:Person {name: 'Bo'})"
    )

    try:
        graph.match("MATCH (p:Persn)-[:KNOW]->(q) RETURN q.name", strict=True)
    except ec.CypherSchemaError as e:
        print(e)
    ```
    """

    def __init__(self, problems: list[tuple[int, int, str]]):
        super().__init__("\n".join(message for _, _, message in problems))
        self.problems = list(problems)
        self.line, self.column = (problems[0][0], problems[0][1]) if problems else (0, 0)
