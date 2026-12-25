"""OBO ontologies → graph (`transform`).

from_obo() goes from a term's stanza in a file of the Gene Ontology to the
directed graph of the terms, each labeled with its ID. The stanza's `is_a`
line, and the EXTENDS edge it becomes, are `g2`; its `relationship` line, and
the part_of edge, are `accent`. The term is `soft`, and only its two edges are
labeled; the other EXTENDS edges, from the terms of the file's other stanzas,
point left or up to the more general term.

propagate_annotations() and information_content() share DEATH, the same terms
and three more under programmed cell death (necrotic cell death, necroptosis
and ferroptosis), each edge pointing left or up to the more general term.
propagate_annotations() sets the term caspase-3 is annotated to `g2` and the
terms and edges the true-path rule follows up from it `accent`, beside the
table of its rows. information_content() puts each term's count of genes in
its circle and shades it by its information content, beside the table; the
term with no genes is `muted`.

term_similarity() sets the execution phase of apoptosis `g2` and apoptosis, the
other term and their most informative common ancestor, `accent`, beside a table
of the six measures of the two. item_similarity() gives the five genes' terms,
beside the matrix of their similarity by Lin's measure, caspase-3 against
caspase-8 `accent`.

term_enrichment() puts in each term's circle the count of the five genes of
the study under it, of twenty in the population; the two terms enriched, with a
corrected p-value below 0.05, are `accent` (and their rows of the table), and
the terms of none of the study's genes `muted`. map_to_slim() sets the slim's
three terms `g2`, and the part_of edge that maps caspase-3 to apoptosis
`accent`, beside the table of each gene's slim term, apoptosis's rows `accent`.
"""

from core import Scene, compute, figure, place, transform

from figures.ossie import UNIT, _named
from figures.similarity import _name

CELL_DEATH = """\
ontology: cell_death
default-namespace: biological_process

[Term]
id: GO:0009987
name: cellular process

[Term]
id: GO:0008219
name: cell death
is_a: GO:0009987 ! cellular process

[Term]
id: GO:0012501
name: programmed cell death
is_a: GO:0008219 ! cell death

[Term]
id: GO:0006915
name: apoptotic process
is_a: GO:0012501 ! programmed cell death

[Term]
id: GO:0097194
name: execution phase of apoptosis
is_a: GO:0009987 ! cellular process
relationship: part_of GO:0006915 ! apoptotic process
"""

TERMS = {"GO:0009987": (0, 0), "GO:0008219": (1.3, 0), "GO:0012501": (2.6, 0),
         "GO:0097194": (0.65, 1.2), "GO:0006915": (2.6, 1.2)}
TERM_NAMES = {"GO:0009987": "n", "GO:0008219": "n", "GO:0012501": "n", "GO:0097194": "s",
              "GO:0006915": "s"}
REL = {"EXTENDS": "g2", "part_of": "accent"}


@figure("from_obo", "mutation", "Read an OBO ontology",
        "Before: the stanza of one term in a file of the Gene Ontology: its id, GO:0097194, its "
        "name, execution phase of apoptosis, an is_a line to GO:0009987 in teal and a "
        "relationship line, part_of GO:0006915, in the accent color. After from_obo(), a "
        "directed graph of the file's terms, each labeled with its ID: GO:0008219 extends "
        "GO:0009987, GO:0012501 extends GO:0008219 and GO:0006915 extends GO:0012501, and "
        "GO:0097194 has an EXTENDS edge to GO:0009987 in teal and a part_of edge to GO:0006915 "
        "in the accent color.")
def from_obo(s: Scene) -> None:
    import edgecase as ec

    g = ec.from_obo(CELL_DEATH)
    edges = g.get_edge_df(labels=True).select("source", "target", "rel").rows()
    assert sorted(edges) == sorted([
        ("GO:0008219", "GO:0009987", "EXTENDS"), ("GO:0012501", "GO:0008219", "EXTENDS"),
        ("GO:0006915", "GO:0012501", "EXTENDS"), ("GO:0097194", "GO:0009987", "EXTENDS"),
        ("GO:0097194", "GO:0006915", "part_of")])
    term = g.get_node("GO:0097194").attributes
    assert term["name"] == "execution phase of apoptosis"
    assert term["type"] == ["Concept", "EntityType"]

    left, right = transform(s, "go.obo", "ec.from_obo(path)")
    s.card_centered(left, ["[Term]", "id: GO:0097194", "name: execution phase of apoptosis",
                           ("is_a: GO:0009987", REL["EXTENDS"]),
                           ("relationship: part_of GO:0006915", REL["part_of"])])
    s.graph(place(TERMS, _named(right), unit=UNIT),
            [(a, b, {"style": REL[rel], "weight": rel} if a == "GO:0097194" else {})
             for a, b, rel in edges], directed=True, labels=False,
            styles={"GO:0097194": "soft"})
    for k, where in TERM_NAMES.items():
        _name(s, k, k, where)


DEATH = CELL_DEATH + """
[Term]
id: GO:0097300
name: programmed necrotic cell death
is_a: GO:0012501 ! programmed cell death

[Term]
id: GO:0070266
name: necroptotic process
is_a: GO:0097300 ! programmed necrotic cell death

[Term]
id: GO:0097707
name: ferroptosis
is_a: GO:0012501 ! programmed cell death
"""

DEATH_TERMS = {"GO:0009987": (0, 0), "GO:0008219": (1.2, 0), "GO:0012501": (2.4, 0),
               "GO:0097707": (3.6, 0), "GO:0097194": (0.6, 1.2), "GO:0006915": (1.8, 1.2),
               "GO:0097300": (3.0, 1.2), "GO:0070266": (4.2, 1.2)}
GENES = {"CASP3": "GO:0097194", "BAX": "GO:0006915", "CASP8": ["GO:0006915", "GO:0097194"],
         "RIPK3": "GO:0070266", "MLKL": "GO:0070266"}


def _death(s: Scene, box, edges: list, styles: dict, **kw) -> None:
    """DEATH's terms, each named above (the top row) or below (the bottom row)."""
    s.graph(place(DEATH_TERMS, _named(box), unit=UNIT), edges, directed=True, styles=styles,
            **kw)
    for k, (_, y) in DEATH_TERMS.items():
        _name(s, k, k, "n" if y == 0 else "s")


@figure("propagate_annotations", "traversal", "Propagate annotations",
        "A directed graph of eight terms of the Gene Ontology, each EXTENDS edge pointing left "
        "or up to the more general term, and a part_of edge from GO:0097194, the execution "
        "phase of apoptosis, to GO:0006915, apoptosis. Caspase-3 is annotated to GO:0097194, "
        "in teal. The true-path rule follows its EXTENDS edge to GO:0009987 and its part_of "
        "edge to GO:0006915, then up from apoptosis through GO:0012501 and GO:0008219 to "
        "GO:0009987, those terms and edges in the accent color; the three terms of necrotic "
        "cell death and ferroptosis aren't reached. The table has a row for CASP3 and each of "
        "the five terms, direct true only for GO:0097194.")
def propagate_annotations(s: Scene) -> None:
    import edgecase as ec

    g = ec.from_obo(DEATH)
    table = g.propagate_annotations({"CASP3": "GO:0097194"})
    rows = table.rows()
    assert rows == [("CASP3", "GO:0009987", False), ("CASP3", "GO:0008219", False),
                    ("CASP3", "GO:0012501", False), ("CASP3", "GO:0006915", False),
                    ("CASP3", "GO:0097194", True)]
    reached = {t for _, t, _ in rows}
    edges = g.get_edge_df(labels=True).select("source", "target", "rel").rows()

    left, right = compute(s, 'g, genes = {"CASP3": "GO:0097194"}',
                          "g.propagate_annotations(genes)")
    styles = {t: "g2" if direct else "accent" for _, t, direct in rows}
    _death(s, left, [(a, b, {"style": "accent", **({"weight": rel} if rel != "EXTENDS" else {})})
                     if a in reached else (a, b) for a, b, rel in edges],
           styles, labels=False)
    s.table_centered(right, [["item", "term", "direct"],
                             *[[i, t, str(d).lower()] for i, t, d in rows]],
                     [60, 96, 60], row_h=20,
                     highlight={(n, 1): "g2" if d else "accent"
                                for n, (_, _, d) in enumerate(rows, 1)})


@figure("information_content", "enrichment", "Information content",
        "A directed graph of eight terms of the Gene Ontology, each EXTENDS edge pointing left "
        "or up to the more general term and a part_of edge from the execution phase of "
        "apoptosis to apoptosis, with the count of five genes annotated to each term "
        "after the true-path rule in its circle, shaded by its information content: 5 for "
        "GO:0009987, the root, and for GO:0008219 and GO:0012501, 3 for apoptosis (GO:0006915), "
        "2 for the execution phase of apoptosis and for the two terms of necroptosis, and 0 for "
        "ferroptosis, which is muted. The table gives each term's count and information "
        "content: 0.00 for the three terms that all five genes are under, 0.51 for apoptosis, "
        "0.92 for the terms of two genes, and null for ferroptosis.")
def information_content(s: Scene) -> None:
    import edgecase as ec

    g = ec.from_obo(DEATH)
    rows = g.information_content(GENES).select("term", "count", "information_content").rows()
    assert [(t, c, None if v is None else round(v, 2)) for t, c, v in rows] == [
        ("GO:0009987", 5, 0.0), ("GO:0008219", 5, 0.0), ("GO:0012501", 5, 0.0),
        ("GO:0006915", 3, 0.51), ("GO:0097194", 2, 0.92), ("GO:0097300", 2, 0.92),
        ("GO:0070266", 2, 0.92), ("GO:0097707", 0, None)]
    edges = g.get_edge_df(labels=True).select("source", "target").rows()
    top = max(v for _, _, v in rows if v is not None)

    left, right = compute(s, "g, genes", "g.information_content(genes)")
    _death(s, left, edges, {t: "muted" for t, _, v in rows if v is None},
           labels={t: str(c) for t, c, _ in rows},
           heat={t: v / top for t, _, v in rows if v is not None})
    s.table_centered(right, [["term", "count", "information"],
                             *[[t, str(c), "null" if v is None else f"{v:.2f}"]
                               for t, c, v in rows]],
                     [96, 52, 84], row_h=18)


MEASURES = ["resnik", "lin", "jiang_conrath", "schlicker", "wu_palmer", "wang"]


@figure("term_similarity", "similarity", "Term similarity",
        "A directed graph of eight terms of the Gene Ontology, each EXTENDS edge pointing left "
        "or up to the more general term. The execution phase of apoptosis, GO:0097194, is in "
        "teal, and apoptosis, GO:0006915, in the accent color: it's the other term and the "
        "most informative ancestor the two have in common, by the part_of edge between them, "
        "also in accent. The table scores the two by each measure, lin's row in accent: "
        "resnik 0.51, lin 0.72, jiang_conrath 0.56, schlicker 0.29, wu_palmer 0.89 and wang "
        "0.84.")
def term_similarity(s: Scene) -> None:
    import edgecase as ec

    g = ec.from_obo(DEATH)
    scores = {}
    for method in MEASURES:
        annotations = None if method in ("wu_palmer", "wang") else GENES
        table = g.term_similarity("GO:0097194", "GO:0006915", annotations, method=method)
        scores[method] = table["similarity"][0]
    assert {m: round(v, 2) for m, v in scores.items()} == {
        "resnik": 0.51, "lin": 0.72, "jiang_conrath": 0.56, "schlicker": 0.29,
        "wu_palmer": 0.89, "wang": 0.84}
    edges = g.get_edge_df(labels=True).select("source", "target", "rel").rows()

    left, right = compute(s, "g, genes", "g.term_similarity(a, b, genes, method=m)")
    _death(s, left, [(a, b, {"style": "accent", "weight": rel}) if rel == "part_of" else (a, b)
                     for a, b, rel in edges],
           {"GO:0097194": "g2", "GO:0006915": "accent"}, labels=False)
    s.table_centered(right, [["method", "similarity"],
                             *[[m, f"{v:.2f}"] for m, v in scores.items()]],
                     [108, 84], row_h=18, highlight={(2, 0): "accent", (2, 1): "accent"})


@figure("item_similarity", "similarity", "Item similarity",
        "A table of five genes and the Gene Ontology terms each is annotated to: CASP3 to "
        "GO:0097194, the execution phase of apoptosis, BAX to GO:0006915, apoptosis, CASP8 to "
        "both, and RIPK3 and MLKL to GO:0070266, necroptosis. The matrix gives each gene's "
        "similarity to each, by the best-match average of Lin's measure of their terms: 1 on "
        "the diagonal, 0.91 for CASP3 and CASP8 (in the accent color) and for BAX and CASP8, "
        "0.72 for CASP3 and BAX, 1 for RIPK3 and MLKL, and 0 for a gene of apoptosis against "
        "one of necroptosis.")
def item_similarity(s: Scene) -> None:
    import edgecase as ec

    g = ec.from_obo(DEATH)
    genes = list(GENES)
    table = g.item_similarity(genes, GENES, method="lin")
    scores = {(a, b): v for a, b, v in table.rows()}
    assert round(scores["CASP3", "CASP8"], 2) == 0.91
    assert round(scores["CASP3", "BAX"], 2) == 0.72
    assert scores["RIPK3", "MLKL"] == 1.0 and scores["BAX", "RIPK3"] == 0.0

    left, right = compute(s, "genes", "g.item_similarity(items, genes, method=m)")
    s.table_centered(left, [["gene", "terms"],
                            *[[gene, ", ".join([terms] if isinstance(terms, str) else terms)]
                              for gene, terms in GENES.items()]],
                     [60, 180], row_h=20)
    s.table_centered(right, [["", *genes],
                             *[[a, *[f"{scores[a, b]:.2f}".rstrip("0").rstrip(".")
                                     for b in genes]] for a in genes]],
                     [44] + [40] * len(genes), row_h=20,
                     highlight={(1, 3): "accent", (3, 1): "accent"})


# The twenty genes of term_enrichment()'s figure, the five of the study first
POPULATION = {"CASP3": "GO:0097194", "CASP7": "GO:0097194",
              "CASP8": ["GO:0006915", "GO:0097194"], "BAX": "GO:0006915", "BID": "GO:0006915",
              "BAK1": "GO:0006915", "CASP9": "GO:0006915", "RIPK1": ["GO:0006915", "GO:0070266"],
              "RIPK3": "GO:0070266", "MLKL": "GO:0070266", "ZBP1": "GO:0070266",
              "GPX4": "GO:0097707", "ACSL4": "GO:0097707", "TP53": "GO:0008219",
              **{g: "GO:0009987" for g in ("MYC", "CDK1", "PCNA", "MKI67", "TOP2A", "AURKB")}}
STUDY = ["CASP3", "CASP7", "CASP8", "BAX", "BID"]


@figure("term_enrichment", "enrichment", "Term enrichment",
        "A directed graph of eight terms of the Gene Ontology, each EXTENDS edge pointing left "
        "or up to the more general term and a part_of edge from the execution phase of "
        "apoptosis to apoptosis, with the count of a study's five genes annotated to each "
        "after the true-path rule in its circle, of twenty in the population: 5 under "
        "the three broadest terms, 5 under apoptosis (GO:0006915) and 3 under the execution "
        "phase of apoptosis (GO:0097194), those two in the accent color, and 0 under the "
        "three terms of necrotic cell death and ferroptosis, which are muted. The table gives "
        "each term's study count, population count and corrected p-value, by increasing "
        "p-value: 0.029 for apoptosis (5 of 8) and 0.035 for its execution phase (3 of 3), "
        "then 0.22 and 0.26 for programmed cell death and cell death, and 1 for the rest.")
def term_enrichment(s: Scene) -> None:
    import edgecase as ec

    g = ec.from_obo(DEATH)
    table = g.term_enrichment(STUDY, POPULATION)
    rows = table.select("term", "study_count", "population_count", "p_adjusted").rows()
    assert [(t, k, n, round(p, 3)) for t, k, n, p in rows][:4] == [
        ("GO:0006915", 5, 8, 0.029), ("GO:0097194", 3, 3, 0.035),
        ("GO:0012501", 5, 13, 0.221), ("GO:0008219", 5, 14, 0.258)]
    assert all(p == 1.0 for *_, p in rows[4:]) and len(rows) == 8
    found = {t for t, _, _, p in rows if p < 0.05}
    edges = g.get_edge_df(labels=True).select("source", "target").rows()

    left, right = compute(s, "g, genes", "g.term_enrichment(study, genes)")
    _death(s, left, edges, {t: "accent" if t in found else "muted" if k == 0 else None
                            for t, k, _, _ in rows},
           labels={t: str(k) for t, k, _, _ in rows})
    s.table_centered(right, [["term", "study", "pop.", "p_adj."],
                             *[[t, str(k), str(n), f"{p:.3f}".rstrip("0").rstrip(".")]
                               for t, k, n, p in rows]],
                     [88, 42, 36, 50], row_h=18,
                     highlight={(r, c): "accent" for r in (1, 2) for c in range(4)})


SLIM = ["GO:0008219", "GO:0012501", "GO:0006915"]


@figure("map_to_slim", "traversal", "Map to a slim",
        "A directed graph of eight terms of the Gene Ontology, each EXTENDS edge pointing left "
        "or up to the more general term and a part_of edge from the execution phase of "
        "apoptosis to apoptosis. The three terms of a slim, cell death (GO:0008219), "
        "programmed cell death (GO:0012501) and apoptosis (GO:0006915), are in teal. The "
        "table maps each of six genes to the most specific slim term above its terms: CASP3, "
        "BAX and CASP8 to apoptosis, in the accent color, by the part_of edge for CASP3's "
        "execution phase of apoptosis, and RIPK3, MLKL and GPX4, of necroptosis and "
        "ferroptosis, to programmed cell death.")
def map_to_slim(s: Scene) -> None:
    import edgecase as ec

    g = ec.from_obo(DEATH)
    genes = {**GENES, "GPX4": "GO:0097707"}
    rows = g.map_to_slim(genes, SLIM).rows()
    assert rows == [("CASP3", "GO:0006915"), ("BAX", "GO:0006915"), ("CASP8", "GO:0006915"),
                    ("RIPK3", "GO:0012501"), ("MLKL", "GO:0012501"), ("GPX4", "GO:0012501")]
    edges = g.get_edge_df(labels=True).select("source", "target", "rel").rows()

    left, right = compute(s, "g, genes", "g.map_to_slim(genes, slim)")
    _death(s, left, [(a, b, {"style": "accent", "weight": rel}) if rel == "part_of" else (a, b)
                     for a, b, rel in edges],
           {t: "g2" for t in SLIM}, labels=False)
    s.table_centered(right, [["item", "term"], *[[i, t] for i, t in rows]],
                     [60, 96], row_h=20,
                     highlight={(n, 1): "accent" for n, (_, t) in enumerate(rows, 1)
                                if t == "GO:0006915"})
