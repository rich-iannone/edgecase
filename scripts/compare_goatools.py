"""Check `read_gaf()`, `propagate_annotations()`, `information_content()`, `term_similarity()` and
`item_similarity()` against goatools.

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

Then it compares `term_similarity()` of 90 annotated terms, drawn at random (30 of each
ontology), against each of 90 others, with goatools: for the `is_a` edges, which goatools' common
ancestors follow whatever its counts do, Resnik's, Lin's and Schlicker's measures with
`resnik_sim()`, `lin_sim()` and `schlicker_sim()`; for `is_a` and `part_of`, Wang's with its
`SsWang`. goatools has neither Jiang and Conrath's measure nor Wu and Palmer's, so those are
worked out here from its information content, common ancestors and depths, for both. goatools
gives None for terms of different ontologies, or 0 (Wang's), where `term_similarity()` gives
null. Last, `item_similarity()`'s best-match average and the rest are worked out from goatools'
Lin's measure of each two terms of pairs of genes.

Then `term_enrichment()` of a study of genes, half of them of apoptosis, against goatools'
`GOEnrichmentStudy`, for each of the three alternatives: the annotations of biological_process
alone, with the genes annotated in it as the population, as goatools counts every gene it's given
and the ontologies together. Each term's counts and p-value, and its p-values corrected by
Bonferroni's and Holm's methods, are compared with goatools'; Benjamini and Hochberg's, which
goatools has from statsmodels, by SciPy's `false_discovery_control()` of goatools' p-values. And
`map_to_slim()`, by the `is_a` edges, of a sample of the annotated terms to the generic GO slim
of `go_slim()`, against goatools' `mapslim()`: the most specific slim terms as its `direct`, and
every slim term above as its `all`.
"""

from __future__ import annotations

import gzip
import random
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
from goatools.go_enrichment import GOEnrichmentStudy
from goatools.godag.go_tasks import get_go2ancestors, get_go2depth
from goatools.mapslim import mapslim
from goatools.obo_parser import GODag
from goatools.semantic import (
    TermCounts,
    common_parent_go_ids,
    get_info_content,
    lin_sim,
    resnik_sim,
    schlicker_sim,
)
from goatools.semsim.termwise.wang import SsWang
from scipy.stats import false_discovery_control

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
        compare_similarity(dag, graph, annotations, counts, rel, relationships)
        compare_enrichment(dag, graph, annotations, rel, relationships)
    compare_slim(dag, graph, annotations)


def pairs(dag, counts, number: int = 90, seed: int = 0) -> tuple[list[str], list[str]]:
    """Two lists of annotated terms (by their main IDs), as many of each ontology, the second
    with ten of the first's, to score each of the one against each of the other."""
    rng = random.Random(seed)
    terms = sorted(t for t, n in counts.gocnts.items() if n and t in dag and dag[t].item_id == t)
    by_space: dict[str, list[str]] = {}
    for term in terms:
        by_space.setdefault(dag[term].namespace, []).append(term)
    each = number // len(by_space)
    firsts = [t for space in sorted(by_space) for t in rng.sample(by_space[space], each)]
    seconds = [t for space in sorted(by_space) for t in rng.sample(by_space[space], each)]
    return firsts, seconds[: len(seconds) - 10] + rng.sample(firsts, 10)


def same(mine, theirs, tolerance: float = 1e-9) -> bool:
    if mine is None or theirs is None:
        return mine is None and theirs is None
    return abs(mine - theirs) <= tolerance


def report(name: str, mine: list, theirs: list) -> None:
    wrong = [(m, t) for m, t in zip(mine, theirs) if not same(m, t)]
    worst = max(
        (abs(m - t) for m, t in zip(mine, theirs) if m is not None and t is not None),
        default=0.0,
    )
    nulls = sum(m is None for m in mine)
    print(
        f"      {name}: {len(mine):,} pairs ({nulls:,} null), differing: {len(wrong):,}, "
        f"largest difference: {worst:.3g}"
    )
    for m, t in wrong[:3]:
        print(f"        e.g. {m} and {t}")


def compare_similarity(dag, graph, annotations, counts, rel, relationships) -> None:
    firsts, seconds = pairs(dag, counts)
    sample = [(a, b) for a in firsts for b in seconds]
    content = graph.information_content(annotations, rel=rel)

    def ours(method: str) -> list:
        # Each of the first terms against each of the second, in the order of the sample
        table = graph.term_similarity(firsts, seconds, content, method=method, rel=rel)
        return table["similarity"].to_list()

    print("    term_similarity()")
    if relationships is None:
        report("resnik", ours("resnik"), [resnik_sim(a, b, dag, counts) for a, b in sample])
        report("lin", ours("lin"), [lin_sim(a, b, dag, counts) for a, b in sample])
        report(
            "schlicker", ours("schlicker"), [schlicker_sim(a, b, dag, counts) for a, b in sample]
        )
    else:
        wang = SsWang(set(firsts) | set(seconds), dag, relationships)
        theirs = [wang.get_sim(a, b) for a, b in sample]
        # goatools gives 0 for terms with no common ancestor, which are of different ontologies
        theirs = [
            None if dag[a].namespace != dag[b].namespace else value
            for (a, b), value in zip(sample, theirs)
        ]
        report("wang", ours("wang"), theirs)

    # Jiang and Conrath's, from goatools' information content and its most informative common
    # ancestor, over each ontology's largest information content
    terms = {t for t in counts.gocnts if t in dag and dag[t].item_id == t}
    ancestors = get_go2ancestors(
        {dag[t] for t in terms | set(firsts) | set(seconds)}, relationships
    )
    largest: dict[str, float] = {}
    for term in terms:
        if counts.gocnts[term]:
            space = dag[term].namespace
            largest[space] = max(largest.get(space, 0.0), get_info_content(term, counts))

    def common(a: str, b: str) -> set:
        if relationships is None:
            return common_parent_go_ids([a, b], dag)
        return (ancestors.get(a, set()) | {a}) & (ancestors.get(b, set()) | {b})

    theirs = []
    for a, b in sample:
        if dag[a].namespace != dag[b].namespace:
            theirs.append(None)
            continue
        if a == b:
            theirs.append(1.0)
            continue
        mica = max(get_info_content(t, counts) for t in common(a, b))
        ic_a, ic_b = get_info_content(a, counts), get_info_content(b, counts)
        distance = max(ic_a + ic_b - 2 * mica, 0.0)
        theirs.append(1 - min(1.0, distance / largest[dag[a].namespace]))
    report("jiang_conrath", ours("jiang_conrath"), theirs)

    # Wu and Palmer's, by goatools' depths (in edges, so one less than in terms)
    depths = get_go2depth(
        {dag[t] for t in set(firsts) | set(seconds)}
        | {dag[t] for pair in sample for t in common(*pair)},
        relationships,
    )
    theirs = []
    for a, b in sample:
        shared = common(a, b)
        if dag[a].namespace != dag[b].namespace or not shared:
            theirs.append(None)
            continue
        deepest = max(depths[t] for t in shared) + 1
        theirs.append(2 * deepest / (depths[a] + depths[b] + 2))
    report("wu_palmer", ours("wu_palmer"), theirs)

    if relationships is None:
        compare_items(dag, graph, annotations, counts, rel)


def compare_items(dag, graph, annotations, counts, rel) -> None:
    """item_similarity() for pairs of genes, from goatools' Lin's measure of their terms."""
    # The annotations to biological_process's terms, whose information content is the same as
    # of every annotation's, as each ontology is counted apart
    biological = [t for t, term in dag.items() if term.namespace == "biological_process"]
    annotations = annotations.filter(pl.col("term").is_in(biological))
    own: dict[str, list[str]] = {}
    for item, term in annotations.iter_rows():
        own.setdefault(item, []).append(dag[term].item_id)
    own = {item: list(dict.fromkeys(terms)) for item, terms in own.items()}
    genes = random.Random(1).sample(sorted(own), 60)
    sample = [(a, b) for a in genes[:30] for b in genes[30:]]
    print("    item_similarity(), by Lin's measure of the terms of biological_process")
    for combine in ("bma", "max", "avg", "rcmax"):
        theirs = []
        for a, b in sample:
            scores = [[lin_sim(s, t, dag, counts) for t in own[b]] for s in own[a]]
            rows = [max(row) for row in scores]
            columns = [max(column) for column in zip(*scores)]
            values = [v for row in scores for v in row]
            theirs.append(
                {
                    "bma": (sum(rows) + sum(columns)) / (len(rows) + len(columns)),
                    "max": max(values),
                    "avg": sum(values) / len(values),
                    "rcmax": max(sum(rows) / len(rows), sum(columns) / len(columns)),
                }[combine]
            )
        table = graph.item_similarity(
            genes[:30], annotations, genes[30:], method="lin", combine=combine, rel=rel
        )
        report(combine, table["similarity"].to_list(), theirs)


def compare_enrichment(dag, graph, annotations, rel, relationships) -> None:
    """term_enrichment() of a study of genes against goatools' GOEnrichmentStudy, in
    biological_process."""
    biological = [t for t, term in dag.items() if term.namespace == "biological_process"]
    annotations = annotations.filter(pl.col("term").is_in(biological))
    own: dict[str, set[str]] = {}
    for item, term in annotations.iter_rows():
        own.setdefault(item, set()).add(dag[term].item_id)
    population = sorted(own)
    # Half of the study of apoptosis, by the terms under it, and half at random
    under = {t for t in biological if t == "GO:0006915" or "GO:0006915" in dag[t].get_all_parents()}
    dying = sorted(item for item, terms in own.items() if terms & under)
    rng = random.Random(2)
    study = rng.sample(dying, 100)
    study += rng.sample(sorted(set(population) - set(study)), 100)
    print("    term_enrichment(), of 200 genes in biological_process")
    for alternative in ("greater", "less", "two-sided"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            table = graph.term_enrichment(
                study, annotations, alternative=alternative, correction=None, rel=rel
            )
        mine = {row["term"]: row for row in table.rows(named=True)}
        kws = {} if relationships is None else {"relationships": relationships}
        goea = GOEnrichmentStudy(
            population,
            {item: set(terms) for item, terms in own.items()},
            dag,
            methods=["bonferroni", "holm"],
            alternative=alternative,
            log=None,
            **kws,
        )
        results = goea.run_study(study, log=None)
        theirs = {r.GO: r for r in results}
        terms = sorted(set(mine) & set(theirs))
        counts = sum(
            (m["study_count"], m["study_size"], m["population_count"], m["population_size"])
            != (r.study_count, r.study_n, r.pop_count, r.pop_n)
            for m, r in ((mine[t], theirs[t]) for t in terms)
        )

        def worst(values: list[tuple[float, float]]) -> float:
            # The largest difference relative to the larger, of the p-values above 1e-300
            return max(
                (abs(a - b) / max(a, b) for a, b in values if max(a, b) > 1e-300), default=0.0
            )

        raw = [(mine[t]["p_value"], theirs[t].p_uncorrected) for t in terms]
        expected = false_discovery_control([theirs[t].p_uncorrected for t in terms], method="bh")
        corrected = {}
        for correction, field in (("bonferroni", "p_bonferroni"), ("holm", "p_holm")):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                adjusted = graph.term_enrichment(
                    study, annotations, alternative=alternative, correction=correction, rel=rel
                )
            values = dict(adjusted.select("term", "p_adjusted").iter_rows())
            corrected[correction] = worst(
                [(values[t], min(1.0, getattr(theirs[t], field))) for t in terms]
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fdr = graph.term_enrichment(study, annotations, alternative=alternative, rel=rel)
        values = dict(fdr.select("term", "p_adjusted").iter_rows())
        corrected["fdr"] = worst([(values[t], float(e)) for t, e in zip(terms, expected)])
        print(
            f"      {alternative}: terms tested {len(mine):,} (goatools {len(theirs):,}), whose "
            f"counts differ: {counts:,}; largest relative difference of the p-values: "
            f"{worst(raw):.3g}, corrected: "
            + ", ".join(f"{name} {value:.3g}" for name, value in corrected.items())
        )
        smallest = min(m["p_value"] for m in mine.values())
        print(f"        smallest p-value: {smallest:.3g}")


def compare_slim(dag, graph, annotations) -> None:
    """map_to_slim() of a sample of the annotated terms against goatools' mapslim(), by the
    is_a edges, to the generic GO slim."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "goslim_generic.obo"
        source = Path(ec.datasets.GO_DIR) / "goslim_generic.obo.gz"
        with gzip.open(source, "rb") as packed, open(path, "wb") as unpacked:
            shutil.copyfileobj(packed, unpacked)
        slim_dag = GODag(str(path), prt=None)
    terms = sorted({dag[t].item_id for t in annotations["term"].unique() if t in dag})
    sample = random.Random(3).sample(terms, 2000)
    slim = ec.go_slim()
    print("  map_to_slim() of 2,000 annotated terms to the generic GO slim, rel='EXTENDS'")
    for everything in (False, True):
        table = graph.map_to_slim({t: t for t in sample}, slim, all=everything, rel="EXTENDS")
        mine: dict[str, set[str]] = {}
        for item, term in table.iter_rows():
            mine.setdefault(item, set()).add(term)
        wrong = []
        for term in sample:
            direct, above = mapslim(term, dag, slim_dag)
            if mine.get(term, set()) != (above if everything else direct):
                wrong.append(term)
        mapped = sum(len(v) for v in mine.values())
        print(
            f"    all={everything}: {mapped:,} slim terms mapped to, terms mapped differently: "
            f"{len(wrong):,}"
        )
        for term in wrong[:3]:
            theirs = mapslim(term, dag, slim_dag)
            print(f"      e.g. {term}: {sorted(mine.get(term, set()))} and {theirs}")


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
