"""Check `read_gaf()`, `propagate_annotations()` and `information_content()` against goatools.

Run it by hand, with goatools installed beside edgecase (it isn't a dependency of either the
package or its tests):

    python scripts/compare_goatools.py [obo-file-or-url gaf-file-or-url]

With no arguments it reads the Gene Ontology's `go-basic.obo` and the human genes' annotations,
`goa_human.gaf.gz`. It compares each annotation that `read_gaf()` reads with the one goatools'
`GafReader` reads, field by field; then, for the `is_a` edges and for `is_a` and `part_of`
together, the terms each gene is annotated to after propagation with those of goatools'
`TermCounts`, and each term's count and information content with its counts and
`get_info_content()`. goatools leaves out the annotations with the evidence code `ND`, so they
are left out of `read_gaf()`'s table here too, and it gives 0 for the information content of a
term without annotations, where `information_content()` gives null.
"""

from __future__ import annotations

import gzip
import re
import shutil
import sys
import tempfile
import urllib.request
import warnings
from pathlib import Path

import edgecase as ec
import polars as pl
from goatools.anno.gaf_reader import GafReader
from goatools.obo_parser import GODag
from goatools.semantic import TermCounts, get_info_content

SOURCES = [
    "https://current.geneontology.org/ontology/go-basic.obo",
    "https://current.geneontology.org/annotations/goa_human.gaf.gz",
]

_ASPECTS = {"P": "BP", "F": "MF", "C": "CC"}


def fields(row: dict) -> tuple:
    """An annotation of `read_gaf()`'s table in the form of goatools' fields of it."""
    return (
        row["db"],
        row["db_object_id"],
        row["db_object_symbol"],
        set(row["qualifier"]),
        row["go_id"],
        set(row["db_reference"]),
        row["evidence_code"],
        set(row["with_from"]),
        _ASPECTS[row["aspect"]],
        {row["db_object_name"]} if row["db_object_name"] else set(),
        set(row["db_object_synonym"]),
        row["db_object_type"],
        [int(t.split(":", 1)[1]) for t in row["taxon"]],
        row["date"],
        row["assigned_by"],
        {row["gene_product_form_id"]} if row["gene_product_form_id"] else set(),
    )


def theirs(nt) -> tuple:
    return (
        nt.DB,
        nt.DB_ID,
        nt.DB_Symbol,
        nt.Qualifier,
        nt.GO_ID,
        nt.DB_Reference,
        nt.Evidence_Code,
        nt.With_From,
        nt.NS,
        nt.DB_Name,
        nt.DB_Synonym,
        nt.DB_Type,
        nt.Taxon,
        nt.Date,
        nt.Assigned_By,
        nt.Gene_Product_Form_ID,
    )


def compare(obo: str, gaf: str) -> None:
    reader = GafReader(gaf, prt=None)
    table = ec.read_gaf(gaf, negated=True)
    mine = [fields(row) for row in table.iter_rows(named=True)]
    read = [theirs(nt) for nt in reader.associations]
    differing = [i for i, (a, b) in enumerate(zip(mine, read)) if a != b]
    print(Path(gaf).name)
    print(
        f"  annotations: goatools {len(read):,}, read_gaf() {len(mine):,}, "
        f"differing: {len(differing) + abs(len(read) - len(mine)):,}"
    )
    for i in differing[:3]:
        print(f"    e.g. {mine[i]}\n    and  {read[i]}")

    id2gos = reader.get_id2gos_nss(prt=None)
    annotations = table.filter(
        ~pl.col("qualifier").list.contains("NOT") & (pl.col("evidence_code") != "ND")
    ).select(item="db_object_id", term="term")
    dag = GODag(obo, optional_attrs={"relationship"}, prt=None)
    graph = ec.from_obo(obo)
    print(Path(obo).name)
    for rel, relationships in [("EXTENDS", None), (["EXTENDS", "part_of"], {"part_of"})]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            propagated = graph.propagate_annotations(annotations, rel=rel)
            content = graph.information_content(annotations, rel=rel)
        counts = TermCounts(dag, id2gos, relationships=relationships)
        ours: dict[str, set] = {}
        for item, term in propagated.select("item", "term").iter_rows():
            ours.setdefault(item, set()).add(term)
        expected = {item: set(terms) for item, terms in counts.gene2gos.items()}
        genes = sum(ours.get(g) != expected.get(g) for g in set(ours) | set(expected))
        worst, wrong_counts, wrong_nulls = 0.0, 0, 0
        for term, count, _, value in content.iter_rows():
            wrong_counts += count != counts.gocnts.get(term, 0)
            other = get_info_content(term, counts)
            if value is None:
                wrong_nulls += other != 0
            else:
                worst = max(worst, abs(value - other))
        print(f"  rel={rel!r}")
        print(f"    genes: {len(ours):,}, whose propagated terms differ: {genes:,}")
        print(f"    terms whose counts differ: {wrong_counts:,}")
        print(
            f"    largest difference of information content: {worst:.3g}; null where "
            f"goatools gives more than 0: {wrong_nulls:,}"
        )
        for message in dict.fromkeys(str(warning.message) for warning in caught):
            print(f"    warned: {message}")


def main(sources: list[str]) -> None:
    with tempfile.TemporaryDirectory() as directory:
        paths = []
        for source in sources:
            if re.match(r"(?i)(https?|ftp)://", source):
                path = Path(directory) / source.rsplit("/", 1)[-1]
                urllib.request.urlretrieve(source, path)
                source = str(path)
            if source.endswith(".gz"):
                # goatools reads a GAF file uncompressed
                path = Path(directory) / Path(source).name[:-3]
                with gzip.open(source, "rb") as packed, open(path, "wb") as unpacked:
                    shutil.copyfileobj(packed, unpacked)
                source = str(path)
            paths.append(source)
        compare(*paths)


if __name__ == "__main__":
    main(sys.argv[1:] or SOURCES)
