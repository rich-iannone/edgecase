"""Exceptions raised by EdgeCase."""

from __future__ import annotations

__all__ = [
    "NodeNotFoundError",
    "EdgeNotFoundError",
    "CypherSchemaWarning",
    "CypherTypeWarning",
    "CypherScopeWarning",
    "CypherSchemaError",
    "OssieError",
    "JoinPathError",
]


class NodeNotFoundError(ValueError, KeyError):
    """
    A node ID or label that doesn't exist in the graph.

    Raised whenever a method is given a node that isn't in the graph, whether as an integer ID
    or a string label. It is both a `ValueError` and a `KeyError`, so code written against
    either (older versions raised `KeyError` from some methods, such as `delete_node()` and
    `select_nodes_by_id()`, and `ValueError` from the rest) keeps working.

    See Also
    --------
    Graph.has_node : Check for a node, by ID or label, without raising.
    Graph.get_id_from_label : Look up a label's ID, or `None` for a label the graph lacks.
    EdgeNotFoundError : The same error for an edge ID.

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

    Names that come from elsewhere, such as a file or a user, can include some the graph
    lacks. `has_node()` finds them without raising:

    ```{python}
    names = ["A", "Z", "B", "Y"]
    [name for name in names if not graph.has_node(name)]
    ```

    The error is a `KeyError` too, so code that catches `KeyError`, as a dictionary lookup
    would need, catches it as well:

    ```{python}
    try:
        graph.delete_node("Z")
    except KeyError as e:
        print(f"KeyError: {e}")
    ```
    """

    # KeyError.__str__ would wrap the message in quotes
    __str__ = Exception.__str__


class EdgeNotFoundError(ValueError, KeyError):
    """
    An edge ID that doesn't exist in the graph.

    Raised whenever a method is given an edge ID that isn't in the graph. Like
    `NodeNotFoundError`, it is both a `ValueError` and a `KeyError`.

    See Also
    --------
    Graph.has_edge_id : Check for an edge ID without raising.
    Graph.has_edge : Check for an edge between two nodes, which needs no ID.
    NodeNotFoundError : The same error for a node ID or label.

    Examples
    --------
    The graph has one edge, with ID 1, so there's no edge 99:

    ```{python}
    import edgecase as ec

    graph = ec.Graph().add_nodes(["A", "B"]).add_edge("A", "B")

    try:
        graph.get_edge(99)
    except ec.EdgeNotFoundError as e:
        print(e)
    ```

    `has_edge_id()` checks an ID without raising, and `has_edge()` checks for an edge between
    two nodes, which needs no ID at all:

    ```{python}
    graph.has_edge_id(99), graph.has_edge("A", "B")
    ```

    The error is a `KeyError` too, so code that catches `KeyError` catches it as well:

    ```{python}
    try:
        graph.delete_edge(id=99)
    except KeyError as e:
        print(f"KeyError: {e}")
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

    See Also
    --------
    CypherSchemaError : The error that `strict=True` raises in place of these warnings.
    Graph.match : Run a query, with `strict=True` to raise rather than warn.
    Graph.schema_text : The labels, types and properties that a query can name.

    Examples
    --------
    A query that misspells `born`:

    ```{python}
    import textwrap
    import warnings

    import edgecase as ec

    graph = ec.from_cypher("CREATE (:Person {name: 'Ann', born: 1990})")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        graph.match("MATCH (p:Person) RETURN p.brn")

    print(textwrap.fill(str(caught[0].message), 72))
    ```

    The message points at `p.brn` and suggests `born`, the closest property that `Person`
    nodes have. Like any warning, it can be turned into an error, or silenced, with a filter:

    ```{python}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ec.CypherSchemaWarning)
        print(graph.match("MATCH (p:Person) RETURN p.brn"))
    ```

    Silenced, the query still runs, and reads `null` for Ann.
    """

    def __init__(self, message: str, line: int = 0, column: int = 0):
        super().__init__(message)
        self.line = line
        self.column = column


class CypherTypeWarning(UserWarning):
    """
    A Cypher query compared a date or time with a string, or with a date or time of another
    kind, or a stage of ordinal time with a string that isn't one of the stages.

    Cypher never finds values of different types equal, and gives them no order, so
    `n.born = '1990-05-01'` is false, and `n.born < '2000-01-01'` is `null`, for every date
    `n.born`, even one that the string writes. The same goes for a date beside a date-time,
    and for a date-time with a time zone beside one without. Such a query matches nothing,
    with no error, so `match()`, `select_match()` and `count_matches()` warn, once a query, for
    the first such comparison the query makes. The message gives the line and column of the
    comparison, and how to compare the two, such as reading the string with `date()`.
    `strict=True` doesn't make it an error, since it depends on the values, not the query.

    On a graph with ordinal time (`set_time(order=)`), the stages compare in their order, and
    a string compares with them as the stage it names, so `r.t < 'pupa'` keeps the stages
    before `pupa`. A string that names no stage, a misspelled one say, is never equal to a stage
    and has no order with one, so that comparison warns too, with the closest stage.

    Attributes
    ----------
    line
        The line of the comparison in the query, counted from 1.
    column
        The column of the comparison's operator in its line, counted from 1.

    See Also
    --------
    Graph.match : Run a query, reading a string as a date with `date()`.
    Graph.get_schema : The type of each property, which shows the dates and times.
    CypherSchemaWarning : The warning for a name that the graph doesn't have.

    Examples
    --------
    Ann's `born` is a date, and the query compares it with a string that writes the same
    day:

    ```{python}
    import textwrap
    import warnings

    import edgecase as ec

    graph = ec.from_cypher(
        "CREATE (:Person {name: 'Ann', born: date('1990-05-01')})"
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        graph.match(
            "MATCH (p:Person) WHERE p.born = '1990-05-01' RETURN p.name"
        )

    print(textwrap.fill(str(caught[0].message), 72))
    ```

    The query matched no one. Reading the string as a date, as the message suggests, makes
    the comparison work:

    ```{python}
    graph.match(
        "MATCH (p:Person) WHERE p.born = date('1990-05-01') RETURN p.name"
    )
    ```

    Both sides are dates now, so the query finds Ann. The same goes for `<` and the other
    comparisons, which order two dates but not a date and a string.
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

    See Also
    --------
    Graph.match : Run a query with `CALL { }` subqueries.
    CypherSchemaWarning : The warning for a name that the graph doesn't have.
    CypherTypeWarning : The warning for a comparison that can't be true.

    Examples
    --------
    Ann knows Bo, and the query asks whom each person knows, without importing `p`:

    ```{python}
    import textwrap
    import warnings

    import edgecase as ec

    graph = ec.from_cypher(
        "CREATE (:Person {name: 'Ann'})-[:KNOWS]->(:Person {name: 'Bo'})"
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rows = graph.match(
            "MATCH (p:Person) CALL { MATCH (p)-->(f) RETURN f } "
            "RETURN p.name, f.name"
        )

    print(textwrap.fill(str(caught[0].message), 72))
    ```

    The `p` inside the subquery matched anyone who knows someone, so Bo, who knows no one,
    got Ann's friend as well:

    ```{python}
    rows
    ```

    Importing the variable makes the subquery read the `p` of each row:

    ```{python}
    graph.match(
        "MATCH (p:Person) CALL (p) { MATCH (p)-->(f) RETURN f } "
        "RETURN p.name, f.name"
    )
    ```

    Bo has no row now, since a subquery that returns nothing drops the row it ran for.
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

    See Also
    --------
    CypherSchemaWarning : The warning given for each name without `strict=True`.
    Graph.match : Run a query; `select_match()` and `count_matches()` take `strict=` too.
    Graph.schema_text : The labels, types and properties that a query can name.

    Examples
    --------
    A query with two misspelled names, run with `strict=True`:

    ```{python}
    import textwrap

    import edgecase as ec

    graph = ec.from_cypher(
        "CREATE (:Person {name: 'Ann'})-[:KNOWS]->(:Person {name: 'Bo'})"
    )

    try:
        graph.match("MATCH (p:Persn)-[:KNOW]->(q) RETURN q.name", strict=True)
    except ec.CypherSchemaError as e:
        for _, _, message in e.problems:
            print(textwrap.fill(message, 72))
    ```

    One error lists both names, each with its place in the query and the name the graph has,
    so one run finds every misspelling. It is a `ValueError`, so a handler for the other
    problems with a query catches it too, and `problems` holds each position:

    ```{python}
    try:
        graph.match("MATCH (p:Persn)-[:KNOW]->(q) RETURN q.name", strict=True)
    except ValueError as e:
        print([(line, column) for line, column, _ in e.problems])
    ```
    """

    def __init__(self, problems: list[tuple[int, int, str]]):
        super().__init__("\n".join(message for _, _, message in problems))
        self.problems = list(problems)
        self.line, self.column = (problems[0][0], problems[0][1]) if problems else (0, 0)


class OssieError(ValueError):
    """
    An Apache Ossie document (a semantic model, an ontology or a mapping) that isn't valid.

    Raised by `read_ossie()` and `write_ossie()` for a document that doesn't meet its
    specification, by `from_ossie()` for a semantic model or an ontology that doesn't, and by
    `to_ossie()` for a graph that wouldn't make one. The message lists every problem, a line
    each, with the path to the value that has it: `datasets[1] (customers).primary_key[0]`, say,
    for the first field of the `customers` dataset's primary key. It is a `ValueError`, as the
    other problems with a file are.

    Attributes
    ----------
    problems
        One `(path, message)` pair for each problem, the path `""` for the document itself.

    See Also
    --------
    read_ossie : Read and check a document.
    write_ossie : Check a document and write it to a file.
    to_ossie : Write a graph of datasets and relationships as a model.

    Examples
    --------
    A model whose relationship names a dataset it doesn't have, and joins on two fields of
    `orders` but one of the other dataset's:

    ```{python}
    import edgecase as ec

    model = {
        "version": "0.3.0.dev0",
        "name": "shop",
        "datasets": [
            {
                "name": "orders",
                "source": "shop.public.orders",
                "fields": [
                    {"name": "customer_id", "expression": {"sql": "customer_id"}},
                    {"name": "region_id", "expression": {"sql": "region_id"}},
                ],
            }
        ],
        "relationships": [
            {
                "name": "orders_to_customers",
                "from": "orders",
                "to": "customer",
                "from_columns": ["customer_id", "region_id"],
                "to_columns": ["customer_id"],
            }
        ],
    }

    try:
        ec.read_ossie(model)
    except ec.OssieError as e:
        print(e)
    ```

    `problems` holds the same as pairs, a path and a message, to be looked up or shown in a
    table:

    ```{python}
    try:
        ec.read_ossie(model)
    except ValueError as e:
        problems = e.problems

    problems
    ```
    """

    def __init__(self, problems: list[tuple[str, str]]):
        lines = [f"{path}: {message}" if path else f"The document {message}"
                 for path, message in problems]
        super().__init__("\n".join(lines))
        self.problems = list(problems)


class JoinPathError(ValueError):
    """
    No join path, or more than one, between two datasets of a semantic model.

    Raised by `Graph.join_path()` when the datasets it's given aren't joined by exactly one
    path, with the error code that the wide table interface of Apache Ossie (Layer 3) gives the
    case: `E_NO_PATH` when no path leads from one dataset to the other, and `E_AMBIGUOUS_PATH`
    when two or more do, so that a query joining them could take either. `Graph.join_tree()`
    raises it for a query that can't be answered, with the code of the first error the
    specification's Section 8 gives the query, which can also be
    `E_PARTIAL_DIMENSION_REACHABILITY`, `E_NO_ANCHOR` or `E_UNSUPPORTED_FILTER_PATH`. The
    message starts with the code, as the Ossie project's own errors do. It is a `ValueError`, as
    the other problems with a model are.

    Attributes
    ----------
    code
        The error's code, such as `"E_NO_PATH"` or `"E_AMBIGUOUS_PATH"`.
    source
        The dataset the path would start from, by its label (None for `E_NO_ANCHOR`).
    target
        The dataset the path would end at, by its label (None for `E_NO_ANCHOR`).
    paths
        The paths found, each a list of the names of the relationships it crosses: none, unless
        the code is `E_AMBIGUOUS_PATH`. Then `join_path()` gives the first two, as its search
        stops at the second, and `join_tree()` gives them all, as its message counts them
        (or none, when what is ambiguous is the query's anchor).

    See Also
    --------
    Graph.join_path : The one path between two datasets, or this error.
    Graph.join_tree : The joins of each branch of a query, or this error.
    Graph.join_paths : Every path between two datasets, which raises nothing.

    Examples
    --------
    A store's sales, each made on a date and at a store, and the date each store closed:

    ```{python}
    import textwrap

    import edgecase as ec

    def dataset(name, *fields):
        return {
            "name": name,
            "source": name,
            "primary_key": [fields[0]],
            "fields": [{"name": f, "expression": {"sql": f}} for f in fields],
        }

    def relationship(name, source, target, column, key):
        return {
            "name": name,
            "from": source,
            "to": target,
            "from_columns": [column],
            "to_columns": [key],
        }

    stores = ec.from_ossie({
        "version": "0.3.0.dev0",
        "name": "stores",
        "datasets": [
            dataset("store_sales", "sale_id", "sale_date_id", "store_id"),
            dataset("store", "store_id", "closing_date_id"),
            dataset("date_dim", "date_id"),
        ],
        "relationships": [
            relationship("sale_date", "store_sales", "date_dim", "sale_date_id", "date_id"),
            relationship("sale_store", "store_sales", "store", "store_id", "store_id"),
            relationship("closing_date", "store", "date_dim", "closing_date_id", "date_id"),
        ],
    })
    ```

    A sale reaches a date by its own date, and by its store's closing date, so a query of sales
    by date could mean either:

    ```{python}
    try:
        stores.join_path("store_sales", "date_dim")
    except ec.JoinPathError as e:
        error = e

    print(textwrap.fill(str(error), 72))
    ```

    `code` tells the two errors apart, and `paths` holds the paths the message names:

    ```{python}
    error.code, error.paths
    ```

    A date doesn't reach the stores at all, since each relationship is crossed from its many side
    (many stores close on a date) to its one side:

    ```{python}
    try:
        stores.join_path("date_dim", "store")
    except ValueError as e:
        print(textwrap.fill(str(e), 72))
    ```
    """

    def __init__(
        self,
        code: str,
        message: str,
        source: object = None,
        target: object = None,
        paths: list[list[object]] | None = None,
    ):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.source = source
        self.target = target
        self.paths = [list(p) for p in paths or []]
