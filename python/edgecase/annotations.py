"""
Annotations to the terms of an ontology: reading the GAF files of the Gene Ontology's
annotations, and the true-path rule and the information content that measures of terms build on.

A GAF file (the GO Annotation File format) has a line for each annotation: a gene product, a GO
term it's annotated to, the evidence and the source. `read_gaf()` reads one into a table.
`Graph.propagate_annotations()` applies the true-path rule to annotations, over a graph of the
terms such as `from_obo()` makes: an item annotated to a term is annotated to every term above
it. `Graph.information_content()` gives each term's information content, from how many of the
items it annotates once that's done.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any, Iterable, Optional, Union

import polars as pl

from edgecase._arguments import check_module, user_stacklevel

__all__ = ["read_gaf"]

# The columns of a GAF 2.x line, in order; a GAF 1.0 line lacks the last two
_GAF_COLUMNS = (
    "db",
    "db_object_id",
    "db_object_symbol",
    "qualifier",
    "go_id",
    "db_reference",
    "evidence_code",
    "with_from",
    "aspect",
    "db_object_name",
    "db_object_synonym",
    "db_object_type",
    "taxon",
    "date",
    "assigned_by",
    "annotation_extension",
    "gene_product_form_id",
)

# The columns whose values are separated by pipes, read as lists
_GAF_LISTS = {"qualifier", "db_reference", "with_from", "db_object_synonym", "taxon"}


def read_gaf(source: Union[str, bytes, Path], negated: bool = False) -> pl.DataFrame:
    """
    Read a GAF file of annotations to the terms of the Gene Ontology, as a table.

    The Gene Ontology's annotations of each species' genes come as GAF files (the GO Annotation
    File format), such as `goa_human.gaf.gz`: a tab-separated line for each annotation of a
    gene product to a GO term, with the evidence for it, after a header of `!` lines.
    `read_gaf()` reads one into a table with a row for each annotation and a column for each of
    the format's 17 columns, named in snake case (`db`, `db_object_id`, `db_object_symbol`,
    `qualifier`, `go_id`, `db_reference`, `evidence_code`, `with_from`, `aspect`,
    `db_object_name`, `db_object_synonym`, `db_object_type`, `taxon`, `date`, `assigned_by`,
    `annotation_extension` and `gene_product_form_id`), after two of its own:

    - `item`: the gene product's ID, with its database as a prefix (`UniProtKB:P42574`), unless
      the ID has it already (as MGI's `MGI:MGI:...` IDs do, which become `MGI:...`).
    - `term`: the GO term's ID, as in `go_id`.

    So the table can be passed as it is to `propagate_annotations()` and
    `information_content()`, which read those two columns. The columns of several values
    separated by pipes, `qualifier`, `db_reference`, `with_from`, `db_object_synonym` and
    `taxon`, are lists of strings, `date` is a date, and the rest are strings, null where the
    file leaves them empty.

    An annotation qualified `NOT` says that the gene product *isn't* annotated to the term, so
    it's left out unless `negated` is `True`: the true-path rule doesn't apply to it, and
    `propagate_annotations()` would read it as an annotation.

    Parameters
    ----------
    source
        The GAF file: a path to it, a URL (`http://`, `https://`, `ftp://` or `file://`), its
        text (a string with a new line in it) or its bytes. A file compressed with gzip, bzip2
        or xz (`goa_human.gaf.gz`, say) is read uncompressed.
    negated
        Whether to keep the annotations qualified `NOT`.

    Returns
    -------
    pl.DataFrame
        A row for each annotation, in the order of the file, with the columns `item` and `term`
        and the file's 17. A GAF 1.0 file, which lacks the last two, has them null.

    Raises
    ------
    ValueError
        If a line doesn't have the 15 to 17 columns of a GAF line, or a line's database, ID or
        GO term is empty.
    FileNotFoundError
        If `source` is a path to a file that doesn't exist.

    See Also
    --------
    Graph.propagate_annotations : Apply the true-path rule to annotations.
    Graph.information_content : The information content of each term, from annotations.
    from_obo : Create a graph of an OBO ontology's terms.

    Examples
    --------
    A few lines of the human genes' GAF file, each 17 columns separated by tabs, three of
    them annotating genes to terms about the death of cells:

    ```{python}
    import edgecase as ec

    gaf = (
        "!gaf-version: 2.2\\n"
        "UniProtKB\\tP42574\\tCASP3\\tinvolved_in\\tGO:0097194\\tPMID:16374543\\tIDA\\t\\tP\\t"
        "Caspase-3\\tCASP3|CPP32\\tprotein\\ttaxon:9606\\t20220708\\tUniProt\\t\\t"
        "UniProtKB:P42574\\n"
        "UniProtKB\\tQ07812\\tBAX\\tinvolved_in\\tGO:0006915\\tPMID:9531611\\tIMP\\t\\tP\\t"
        "Apoptosis regulator BAX\\tBAX|BCL2L4\\tprotein\\ttaxon:9606\\t20111211\\tCACAO\\t\\t"
        "UniProtKB:Q07812\\n"
        "UniProtKB\\tQ9Y572\\tRIPK3\\tinvolved_in\\tGO:0070266\\tGO_REF:0000107\\tIEA\\t"
        "UniProtKB:Q9QZL0|ensembl:ENSMUSP00000022830\\tP\\t"
        "Receptor-interacting serine/threonine-protein kinase 3\\tRIPK3|RIP3\\tprotein\\t"
        "taxon:9606\\t20260422\\tEnsembl\\t\\tUniProtKB:Q9Y572\\n"
        "UniProtKB\\tA0A087X1C5\\tCYP2D7\\tNOT|enables\\tGO:0070330\\tPMID:18838503\\tIDA\\t\\t"
        "F\\tCytochrome P450 2D7\\tCYP2D7\\tprotein\\ttaxon:9606\\t20150123\\tUniProt\\t\\t"
        "UniProtKB:A0A087X1C5\\n"
    )
    annotations = ec.read_gaf(gaf)

    annotations.select("item", "term", "db_object_symbol", "qualifier", "evidence_code")
    ```

    The fourth line, qualified `NOT`, says that CYP2D7 *doesn't* have the function of the term
    `GO:0070330`, and is left out. `negated=True` keeps it:

    ```{python}
    ec.read_gaf(gaf, negated=True).select("db_object_symbol", "qualifier", "term")
    ```

    The columns of several values are lists:

    ```{python}
    annotations.select("db_object_symbol", "db_object_synonym", "with_from", "date")
    ```

    The gene symbols make friendlier items than the database IDs, through Polars:

    ```{python}
    annotations.select(item="db_object_symbol", term="go_id")
    ```
    """
    from edgecase.obo import _text

    text = _text(source, "a GAF file")
    lines = (
        pl.DataFrame({"line": text.splitlines()}, schema={"line": pl.String})
        .with_row_index("number", offset=1)
        .filter(~pl.col("line").str.starts_with("!") & (pl.col("line").str.strip_chars() != ""))
    )
    width = pl.col("line").str.count_matches("\t", literal=True) + 1
    ragged = lines.filter((width < 15) | (width > 17)).head(1)
    if ragged.height:
        number, line = ragged.row(0)
        raise ValueError(
            f"Line {number} has {line.count(chr(9)) + 1} tab-separated columns, where a GAF line "
            "has 17 (15 in GAF 1.0)"
        )
    fields = pl.col("line").str.split("\t")
    table = lines.select(
        "number",
        *[
            fields.list.get(i, null_on_oob=True).str.strip_chars().alias(name)
            for i, name in enumerate(_GAF_COLUMNS)
        ],
    ).with_columns(pl.col(name).replace("", None) for name in _GAF_COLUMNS)
    for column in ("db", "db_object_id", "go_id"):
        empty = table.filter(pl.col(column).is_null()).head(1)
        if empty.height:
            raise ValueError(f"Line {empty['number'][0]} has no {column}")
    table = table.with_columns(
        pl.col(name)
        .str.split("|")
        .list.eval(pl.element().str.strip_chars())
        .fill_null(pl.lit([], dtype=pl.List(pl.String)))
        for name in _GAF_LISTS
    )
    if not negated:
        table = table.filter(~pl.col("qualifier").list.contains("NOT"))
    item = (
        pl.when(pl.col("db_object_id").str.starts_with(pl.col("db") + ":"))
        .then(pl.col("db_object_id"))
        .otherwise(pl.col("db") + ":" + pl.col("db_object_id"))
    )
    return table.select(
        item.alias("item"),
        pl.col("go_id").alias("term"),
        *[
            pl.col("date").str.to_date("%Y%m%d", strict=False) if name == "date" else pl.col(name)
            for name in _GAF_COLUMNS
        ],
    )


def _rels(rel: Union[str, Iterable[str], None]) -> Optional[set]:
    """The relationship types to follow, or `None` for every edge."""
    if rel is None:
        return None
    if isinstance(rel, str):
        return {rel}
    rels = set(rel)
    bad = next((r for r in rels if not isinstance(r, str)), None)
    if bad is not None:
        raise TypeError(f"rel= should be a string or a list of strings, not one with {bad!r}")
    return rels


def _parents(graph: Any, rels: Optional[set]) -> dict[int, list[int]]:
    """The terms above each term, by the edges whose `rel` is in `rels` (every edge for
    `None`)."""
    if not graph.is_directed():
        raise ValueError(
            "Annotations propagate over a directed graph, with an edge from each term to each "
            "more general one, as from_obo() gives for an ontology"
        )
    edges = graph.get_edge_df()
    if edges.height == 0:
        return {}
    if rels is not None:
        if "rel" not in edges.columns:
            return {}
        edges = edges.filter(pl.col("rel").is_in(sorted(rels)))
    parents: dict[int, list[int]] = {}
    for source, target in edges.select("source", "target").iter_rows():
        if source != target:
            parents.setdefault(source, []).append(target)
    return parents


def _closure(term: int, parents: dict[int, list[int]], cache: dict[int, set[int]]) -> set[int]:
    """The term and every term above it, from `cache` where a term's are known already."""
    if term in cache:
        return cache[term]
    found = {term}
    frontier = [term]
    while frontier:
        current = frontier.pop()
        for parent in parents.get(current, ()):
            if parent in found:
                continue
            if parent in cache:
                found |= cache[parent]
            else:
                found.add(parent)
                frontier.append(parent)
    cache[term] = found
    return found


def _pairs(graph: Any, annotations: Any) -> tuple[list, list[int], Any]:
    """The items and the term IDs of the annotations, a pair for each, and the item column's
    dtype (or `None`). Terms the graph lacks are left out, with one warning."""
    if isinstance(annotations, pl.DataFrame):
        missing = [c for c in ("item", "term") if c not in annotations.columns]
        if missing:
            raise ValueError(
                f"The annotations table has no {' or '.join(repr(c) for c in missing)} column; "
                "it needs an item column and a term column, as read_gaf() gives"
            )
        table = annotations.select("item", "term").drop_nulls()
        pairs = table.iter_rows()
        dtype = annotations.schema["item"]
    elif isinstance(annotations, dict):
        pairs = (
            (item, term)
            for item, terms in annotations.items()
            for term in ([terms] if isinstance(terms, (str, int)) else terms)
            if term is not None
        )
        dtype = None
    else:
        raise TypeError(
            "annotations= should be a dict of each item's terms or a Polars table with item and "
            f"term columns, not {type(annotations).__name__}"
        )
    ids: dict[Any, Optional[int]] = {}
    alternates: Optional[dict[str, int]] = None
    items, terms = [], []
    unknown: dict[Any, int] = {}
    for item, term in pairs:
        if term not in ids:
            if isinstance(term, bool) or not isinstance(term, (str, int)):
                raise TypeError(
                    f"A term should be a string label or an integer node ID, not {term!r}"
                )
            node = None
            if isinstance(term, int):
                node = term if graph._graph.has_node_id(term) else None
            else:
                try:
                    node = graph._graph.id_from_label(term)
                except Exception:
                    if alternates is None:
                        alternates = _alternates(graph)
                    node = alternates.get(term)
            ids[term] = node
        node = ids[term]
        if node is None:
            unknown[term] = unknown.get(term, 0) + 1
            continue
        items.append(item)
        terms.append(node)
    if unknown:
        count = sum(unknown.values())
        first = next(iter(unknown))
        warnings.warn(
            f"{count} annotation{'s' if count != 1 else ''}, to {len(unknown)} "
            f"term{'s' if len(unknown) != 1 else ''} that the graph doesn't have (such as "
            f"{first!r}), {'are' if count != 1 else 'is'} left out",
            UserWarning,
            stacklevel=user_stacklevel(),
        )
    return items, terms, dtype


def _alternates(graph: Any) -> dict[str, int]:
    """The node of each `alt_id` that isn't a label itself, as from_obo() keeps a term's."""
    found: dict[str, int] = {}
    for node, value in graph.get_node_attrs("alt_id").items():
        for alt in [value] if isinstance(value, str) else value or []:
            if isinstance(alt, str):
                found.setdefault(alt, node)
    return found


def _propagated(
    graph: Any, annotations: Any, rel: Union[str, Iterable[str], None]
) -> tuple[pl.DataFrame, dict[int, list[int]], dict[int, set[int]]]:
    """The propagated annotations, a row for each item and term ID (`item`, `node`, `direct`),
    items in their first order and terms in the graph's, with the parents and the closures
    found."""
    parents = _parents(graph, _rels(rel))
    items, terms, dtype = _pairs(graph, annotations)
    cache: dict[int, set[int]] = {}
    above = pl.DataFrame(
        [(term, node) for term in dict.fromkeys(terms) for node in _closure(term, parents, cache)],
        schema={"term": pl.Int64, "node": pl.Int64},
        orient="row",
    )
    item = pl.Series("item", items, dtype=dtype, strict=False)
    if item.dtype == pl.Null:
        item = item.cast(pl.String)
    direct = (
        pl.DataFrame([item, pl.Series("term", terms, dtype=pl.Int64)])
        .unique(maintain_order=True)
        .with_columns(direct=pl.lit(True))
    )
    order = direct.select("item").unique(maintain_order=True).with_row_index("order")
    table = (
        direct.select("item", "term")
        .join(above, on="term")
        .select("item", "node")
        .unique()
        .join(direct.rename({"term": "node"}), on=["item", "node"], how="left")
        .with_columns(pl.col("direct").fill_null(False))
        .join(order, on="item")
        .sort("order", "node")
        .drop("order")
    )
    return table, parents, cache


def _labels(graph: Any, nodes: Iterable[int]) -> dict[int, Optional[str]]:
    return {node: graph.get_label_from_id(node) for node in nodes}


def _propagate(graph: Any, annotations: Any, rel: Union[str, Iterable[str], None]) -> pl.DataFrame:
    table, _, _ = _propagated(graph, annotations, rel)
    labels = _labels(graph, table["node"].unique().to_list())
    terms = pl.DataFrame(
        {"node": list(labels), "term": list(labels.values())},
        schema={"node": pl.Int64, "term": pl.String},
    )
    return table.join(terms, on="node", how="left", maintain_order="left").select(
        "item", "term", "direct"
    )


def _contents(
    graph: Any, annotations: Any, rel: Union[str, Iterable[str], None]
) -> list[tuple[int, int, Optional[float], Optional[float]]]:
    """Each node's count, frequency and information content, in the order of the node IDs."""
    table, parents, cache = _propagated(graph, annotations, rel)
    nodes = sorted(graph.get_node_ids(limit=None))
    counts = dict(table.group_by("node").len().iter_rows())
    # A term's frequency is over the items annotated under its roots, the terms above it with
    # none above them: for one root, the items annotated to the root
    denominators: dict[frozenset, int] = {}
    rows = []
    for node in nodes:
        roots = frozenset(t for t in _closure(node, parents, cache) if not parents.get(t))
        if roots not in denominators:
            if len(roots) == 1:
                denominators[roots] = counts.get(next(iter(roots)), 0)
            else:
                under = table.filter(pl.col("node").is_in(list(roots)))
                denominators[roots] = under["item"].n_unique()
        total = denominators[roots]
        count = counts.get(node, 0)
        frequency = count / total if total else None
        content = math.log(total / count) if count else None
        rows.append((node, count, frequency, content))
    return rows


def _information_content(
    graph: Any, annotations: Any, rel: Union[str, Iterable[str], None]
) -> pl.DataFrame:
    rows = _contents(graph, annotations, rel)
    labels = _labels(graph, [node for node, _, _, _ in rows])
    return pl.DataFrame(
        [(labels[node], count, frequency, content) for node, count, frequency, content in rows],
        schema={
            "term": pl.String,
            "count": pl.Int64,
            "frequency": pl.Float64,
            "information_content": pl.Float64,
        },
        orient="row",
    )


check_module(__name__)
