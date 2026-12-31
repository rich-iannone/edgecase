<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/logo.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/logo.light.svg" width="406" alt="EdgeCase">
  </picture>
</p>

<p align="center">
  <strong>Fast, friendly graph analysis for Python.</strong><br>
  A Rust core, Polars tables, Cypher queries and over 750 graph methods in one chainable API.
</p>

<p align="center">
  <a href="https://pypi.org/project/edgecase/"><img
    src="https://img.shields.io/pypi/v/edgecase?logo=python&logoColor=white&color=orange"
    alt="PyPI version"></a>
  <a href="https://pypi.org/project/edgecase/"><img
    src="https://img.shields.io/pypi/pyversions/edgecase?logo=python&logoColor=white"
    alt="Supported Python versions"></a>
  <a href="https://pypistats.org/packages/edgecase"><img
    src="https://img.shields.io/pypi/dm/edgecase" alt="PyPI downloads per month"></a>
  <a href="https://pypi.org/project/edgecase/#files"><img
    src="https://img.shields.io/badge/wheels-Linux%20%7C%20macOS%20%7C%20Windows-informational"
    alt="Wheels for Linux, macOS and Windows"></a>
  <a href="https://github.com/rich-iannone/edgecase/blob/main/LICENSE"><img
    src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT license"></a>
</p>

<p align="center">
  <a href="https://github.com/rich-iannone/edgecase/actions/workflows/ci.yml"><img
    src="https://github.com/rich-iannone/edgecase/actions/workflows/ci.yml/badge.svg?branch=main"
    alt="CI"></a>
  <a href="https://github.com/rich-iannone/edgecase/actions/workflows/docs.yml"><img
    src="https://github.com/rich-iannone/edgecase/actions/workflows/docs.yml/badge.svg?branch=main"
    alt="CI Docs"></a>
  <a href="https://www.repostatus.org/#active"><img
    src="https://www.repostatus.org/badges/latest/active.svg"
    alt="Project status: Active"></a>
  <a href="#tested-and-validated"><img
    src="https://img.shields.io/badge/tests-18%2C000%2B-7c3aed?logo=pytest&logoColor=white"
    alt="Over 18,000 tests"></a>
  <a href="https://github.com/astral-sh/ruff"><img
    src="https://img.shields.io/badge/linter-Ruff-d7ff64?logo=ruff&logoColor=black"
    alt="Linted with Ruff"></a>
</p>

<p align="center">
  <a href="https://www.rust-lang.org"><img
    src="https://img.shields.io/badge/core-Rust-b7410e?logo=rust&logoColor=white"
    alt="Rust core"></a>
  <a href="https://github.com/rich-iannone/edgecase/blob/main/Cargo.toml"><img
    src="https://img.shields.io/badge/MSRV-1.85-b7410e?logo=rust&logoColor=white"
    alt="Minimum supported Rust version 1.85"></a>
  <a href="https://pyo3.rs"><img
    src="https://img.shields.io/badge/bindings-PyO3-ef8a1e" alt="PyO3 bindings"></a>
  <a href="https://www.maturin.rs"><img
    src="https://img.shields.io/badge/built_with-maturin-ef8a1e" alt="Built with maturin"></a>
  <a href="https://pola.rs"><img
    src="https://img.shields.io/badge/tables-Polars-0075ff?logo=polars&logoColor=white"
    alt="Polars tables"></a>
</p>

<p align="center">
  <a href="https://rich-iannone.github.io/edgecase/reference/"><img
    src="https://img.shields.io/badge/graph_methods-750%2B-0f766e" alt="Over 750 graph methods"></a>
  <a href="https://rich-iannone.github.io/edgecase/user-guide/generators.html"><img
    src="https://img.shields.io/badge/generators-85-0f766e" alt="85 graph generators"></a>
  <a href="https://rich-iannone.github.io/edgecase/user-guide/cypher.html"><img
    src="https://img.shields.io/badge/queries-Cypher-018bff?logo=neo4j&logoColor=white"
    alt="Cypher queries"></a>
  <a href="https://rich-iannone.github.io/edgecase/user-guide/networkx-backend.html"><img
    src="https://img.shields.io/badge/NetworkX_backend-200%2B_functions-2c7fb8"
    alt="NetworkX backend with over 200 functions"></a>
  <a href="https://rich-iannone.github.io/edgecase/user-guide/benchmarks.html"><img
    src="https://img.shields.io/badge/benchmarks-faster_than_NetworkX_on_64%2F64-2ea44f"
    alt="Faster than NetworkX on all 64 shared benchmark tasks"></a>
</p>

<p align="center">
  <a href="https://rich-iannone.github.io/edgecase/"><img
    src="https://img.shields.io/badge/docs-project_website-blue.svg" alt="Documentation"></a>
  <a href="https://rich-iannone.github.io/edgecase/user-guide/get-started.html"><img
    src="https://img.shields.io/badge/User_Guide-30%2B_chapters-blue" alt="User Guide"></a>
  <a href="https://github.com/rich-iannone/edgecase/releases"><img
    src="https://img.shields.io/github/release-date/rich-iannone/edgecase" alt="Release date"></a>
  <a href="https://github.com/rich-iannone/edgecase/commits/main"><img
    src="https://img.shields.io/github/last-commit/rich-iannone/edgecase" alt="Last commit"></a>
  <a href="https://github.com/rich-iannone/edgecase/graphs/contributors"><img
    src="https://img.shields.io/github/contributors/rich-iannone/edgecase" alt="Contributors"></a>
  <a href="https://github.com/rich-iannone/edgecase/blob/main/.github/CODE_OF_CONDUCT.md"><img
    src="https://img.shields.io/badge/Contributor%20Covenant-v3.0%20adopted-ff69b4.svg"
    alt="Contributor Covenant 3.0"></a>
  <a href="https://github.com/rich-iannone/edgecase/blob/main/CITATION.cff"><img
    src="https://img.shields.io/badge/cite-CITATION.cff-8a2be2" alt="Cite EdgeCase"></a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/readme/hero.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/readme/hero.light.svg" width="100%" alt="Four graphs, each drawn as the line of EdgeCase code under it types in. Les Misérables (ec.les_miserables().cmty_leiden()) is colored by its six Leiden communities. The Florentine families (ec.florentine_families().betweenness_centrality()) are sized by betweenness centrality, the Medici largest at 0.522. A random geometric graph (ec.Graph().add_random_geometric_graph(60, 0.2, seed=3).shortest_path(44, 45)) has a nine-hop shortest path drawn across it. A triangular lattice (ec.Graph().add_triangular_lattice_graph(6, 10).greedy_color(strategy=&quot;dsatur&quot;)) is filled in with three greedy colors.">
  </picture>
</p>

---

## Why EdgeCase

- **Fast where it counts.** The core algorithms run in Rust. Louvain communities on a 23,000-node
  network take 18 ms (62× faster than NetworkX) and exact betweenness on the 4,941-node US
  power grid takes a quarter of a second (85× faster). EdgeCase was faster than NetworkX on all
  64 benchmark tasks that both finished. See [Performance](#performance).
- **Your data stays in DataFrames.** Nodes and edges live in Polars tables. Every result can be
  stored as a column next to your own attributes, so analysis ends in a DataFrame you can
  filter, join and export.
- **Ask questions in Cypher.** `match()` runs Neo4j-style pattern queries (with `WHERE`,
  aggregation, `ORDER BY`, variable-length paths and `shortestPath`) and returns a DataFrame.
- **Select, then act.** Choose nodes or edges by pattern, degree, centrality or neighborhood, and
  then set attributes, delete, traverse or take a subgraph of just that selection.
- **Over 750 methods.** Paths, centrality, over a dozen community detection methods, flows,
  cuts, matching, coloring, isomorphism, spectral methods, DAGs, motifs, 85 graph generators,
  and toolkits for network biology and spreading processes.
- **Graphs that change over time.** Give edges and nodes times or spans with `from_events()` or
  `set_time()`, then cut the graph into windows, follow journeys that respect time, count
  temporal motifs, keep the graph in step with a table that changes, and draw it as a timeline
  or play it as an animation. See [Follow news through time](#follow-news-through-time).
- **Ontologies and semantic models.** Read [Apache Ossie](https://ossie.apache.org) semantic
  models and ontologies, plan a query's joins, build a knowledge graph from tables with
  `materialize()`, and check it against its ontology with `validate()`. OBO ontologies such as
  the Gene Ontology, GAF annotations and RDF come in too.
- **Publication-ready pictures.** `plot()` draws a self-contained SVG in light or dark themes,
  with nodes colored and sized by any attribute. A WebGL viewer, for exploring graphs of
  hundreds of thousands of edges in 2D or 3D, is one argument away. See
  [Explore it in 3D](#explore-it-in-3d).
- **Every method illustrated.** 759 methods have their own diagram showing what they compute
  on a small example (see the [gallery](#every-method-illustrated)).
- **Validated.** Over 18,000 tests, including cross-checks against NetworkX and property-based
  tests. See [Tested and validated](#tested-and-validated).

## Installation

Install EdgeCase from PyPI:

```bash
pip install edgecase
```

EdgeCase runs on Python 3.10 and later, on macOS, Linux and Windows, with prebuilt wheels for
each, so no Rust toolchain is needed. The optional extras are `networkx` (conversion and
validation), `bio` (SciPy and scikit-learn for the network biology methods), `rdf` (rdflib, for
the RDF formats beyond Turtle and N-Triples), `dev` and `all`:

```bash
pip install "edgecase[networkx]"
```

To install the development version from GitHub, which builds the Rust core and so needs a
[Rust toolchain](https://rustup.rs):

```bash
pip install git+https://github.com/rich-iannone/edgecase.git
```

## A 60-second tour

Load Zachary's Karate Club, find its communities and rank its members, all in one chain:

```python
import edgecase as ec

karate = ec.karate_club().cmty_louvain().pagerank()
karate
```

```
Name of Graph                  : Zachary's Karate Club
Number of nodes                : 34
Number of edges                : 78
Directed                       : False
Density                        : 0.14
Average degree (min, max)      : 4.59 (1, 17)
Connected                      : True
Number of connected components : 1
Tree                           : False
Bipartite                      : False

Computations:
  - cmty_louvain() -> attr: 'cmty_louvain' (34 of 34 nodes)
  - pagerank() -> attr: 'pagerank' (34 of 34 nodes)
```

Each method stored its result as a node attribute, so the node table already holds the answers.
It's a Polars DataFrame:

```python
(
    karate.get_node_df()
    .sort("pagerank", descending=True)
    .select("id", "label", "role", "faction", "cmty_louvain", "pagerank")
    .head(5)
)
```

```
shape: (5, 6)
┌─────┬───────┬───────────────┬─────────┬──────────────┬──────────┐
│ id  ┆ label ┆ role          ┆ faction ┆ cmty_louvain ┆ pagerank │
│ --- ┆ ---   ┆ ---           ┆ ---     ┆ ---          ┆ ---      │
│ i64 ┆ str   ┆ str           ┆ i64     ┆ i64          ┆ f64      │
╞═════╪═══════╪═══════════════╪═════════╪══════════════╪══════════╡
│ 34  ┆ 33    ┆ Administrator ┆ 2       ┆ 2            ┆ 0.100919 │
│ 1   ┆ 0     ┆ Instructor    ┆ 1       ┆ 0            ┆ 0.096998 │
│ 33  ┆ 32    ┆ Member        ┆ 2       ┆ 2            ┆ 0.071693 │
│ 3   ┆ 2     ┆ Member        ┆ 1       ┆ 0            ┆ 0.057079 │
│ 2   ┆ 1     ┆ Member        ┆ 1       ┆ 0            ┆ 0.052877 │
└─────┴───────┴───────────────┴─────────┴──────────────┴──────────┘
```

The two most central members are the club's administrator and its instructor, whose dispute
split the club in two. Did Louvain, which never saw the `faction` column, find that split? Ask
in Cypher:

```python
karate.match("""
    MATCH (n)
    RETURN n.faction AS faction, n.cmty_louvain AS community, count(*) AS members
    ORDER BY faction, community
""")
```

```
shape: (5, 3)
┌─────────┬───────────┬─────────┐
│ faction ┆ community ┆ members │
│ ---     ┆ ---       ┆ ---     │
│ i64     ┆ i64       ┆ i64     │
╞═════════╪═══════════╪═════════╡
│ 1       ┆ 0         ┆ 11      │
│ 1       ┆ 1         ┆ 5       │
│ 2       ┆ 0         ┆ 1       │
│ 2       ┆ 2         ┆ 11      │
│ 2       ┆ 3         ┆ 6       │
└─────────┴───────────┴─────────┘
```

It did: the four communities sit inside the two factions, with a single member on the wrong
side. To see it, color the nodes by community and size them by PageRank:

```python
karate.plot(color_by="cmty_louvain", size_by="pagerank", label_by="label")
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/readme/karate.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/readme/karate.light.svg" width="760" alt="The karate club network with nodes in four community colors. Nodes 0 and 33, the instructor and the administrator, are the largest, each at the center of its own side of the club.">
  </picture>
</p>

`plot()` returns an SVG that renders in notebooks and Quarto documents, and `.save("karate.svg")`
writes it to disk.

## Explore it in 3D

With `backend="viewer"`, `plot()` hands the graph to a WebGL viewer instead. It's built in, with
nothing else to install, and stays quick with hundreds of thousands of edges. Here it shows the
PGP web of trust, 10,680 keys and the signatures between them, colored by the communities that
Louvain finds:

```python
pgp = ec.pgp().to_undirected().simplify().cmty_louvain(attr_name="community")

pgp.plot(dim=3, color_by="community", show_labels=False, spin=8, backend="viewer")
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/readme/viewer.dark.webp">
    <img src="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/readme/viewer.light.webp" width="100%" alt="A screen recording of the EdgeCase viewer showing the PGP web of trust in 3D, its nodes colored by community. The graph turns by itself until it's dragged and released, and then it glides. A scroll zooms in until single keys come apart, and pressing 0 returns to the whole graph. A search for a key flies the camera to it, and hovering over it shows its details. The settings panel enlarges the nodes, and a filter keeps only the nodes of degree 6 or more, leaving the core. In the layout tab the graph is flattened to 2D, the force layout runs live, and switching back to 3D lifts the nodes off the plane. Restoring the positions brings back the original layout, and Copy as code shows the plot() call for the view.">
  </picture>
</p>

Drag to turn the graph, scroll to zoom and hover for details, or press `/` to search. The settings
panel restyles the nodes and edges, filters them by any attribute, and runs the force layout live
in 2D or 3D. When the view is right, "Copy as code" writes the `plot()` call that draws it. In a
notebook, the viewer is a widget whose selection can be read back into Python.

## Use cases

### Find the brokers in a network

Betweenness centrality measures how often a node lies on the shortest paths between others.
In the marriage network of Renaissance Florence, it singles out the family that famously
brokered its way to power:

```python
florentine = ec.florentine_families().betweenness_centrality()

(
    florentine.get_node_df()
    .sort("betweenness_centrality", descending=True)
    .select("label", "degree", "betweenness_centrality")
    .head(5)
)
```

```
shape: (5, 3)
┌──────────┬────────┬────────────────────────┐
│ label    ┆ degree ┆ betweenness_centrality │
│ ---      ┆ ---    ┆ ---                    │
│ str      ┆ i64    ┆ f64                    │
╞══════════╪════════╪════════════════════════╡
│ Medici   ┆ 6      ┆ 0.521978               │
│ Guadagni ┆ 4      ┆ 0.254579               │
│ Albizzi  ┆ 3      ┆ 0.212454               │
│ Salviati ┆ 2      ┆ 0.142857               │
│ Ridolfi  ┆ 3      ┆ 0.113553               │
└──────────┴────────┴────────────────────────┘
```

The Medici have only two more marriage ties than the Guadagni but twice the betweenness: on
average, more than half of the shortest paths between two other families run through them.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/readme/florentine.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/readme/florentine.light.svg" width="560" alt="The Florentine families network with nodes sized by betweenness. The Medici node is by far the largest and sits at the hub joining the rest of the network.">
  </picture>
</p>

### Detect money moving in circles

Money that leaves an account and comes back through two intermediaries is a classic sign of
layering. In Cypher that's a three-node cycle, with the payment amounts stored as edge weights:

```python
payments = ec.Graph.from_edges(
    [
        ("Dee", "Eve", 80), ("Eve", "Dee", 25), ("Ana", "Dee", 120), ("Dee", "Ben", 60),
        ("Ben", "Eve", 300), ("Gus", "Dee", 45), ("Eve", "Finn", 2_000),
        ("Ana", "Ben", 9_500), ("Ben", "Cruz", 9_400), ("Cruz", "Ana", 9_300),
        ("Finn", "Gus", 4_950), ("Gus", "Hal", 4_900), ("Hal", "Finn", 4_850),
    ],
    directed=True,
)

payments.match("""
    MATCH (a)-[x]->(b)-[y]->(c)-[z]->(a)
    WHERE a.name < b.name AND a.name < c.name
    RETURN a.name AS a, b.name AS b, c.name AS c,
           x.weight AS a_to_b, y.weight AS b_to_c, z.weight AS c_to_a
    ORDER BY a_to_b DESC
""")
```

```
shape: (3, 6)
┌──────┬─────┬──────┬────────┬────────┬────────┐
│ a    ┆ b   ┆ c    ┆ a_to_b ┆ b_to_c ┆ c_to_a │
│ ---  ┆ --- ┆ ---  ┆ ---    ┆ ---    ┆ ---    │
│ str  ┆ str ┆ str  ┆ f64    ┆ f64    ┆ f64    │
╞══════╪═════╪══════╪════════╪════════╪════════╡
│ Ana  ┆ Ben ┆ Cruz ┆ 9500.0 ┆ 9400.0 ┆ 9300.0 │
│ Finn ┆ Gus ┆ Hal  ┆ 4950.0 ┆ 4900.0 ┆ 4850.0 │
│ Ben  ┆ Eve ┆ Dee  ┆ 300.0  ┆ 25.0   ┆ 60.0   │
└──────┴─────┴──────┴────────┴────────┴────────┘
```

(`a.name < b.name` lists each cycle once rather than once per starting point.) Two cycles move
nearly the same large amount around the loop, minus a small cut at each hop. `select_match()`
selects what a pattern matches so the next methods act on it. Here it flags the accounts in
the large cycles:

```python
ring = """
    MATCH (a)-[x]->(b)-[y]->(c)-[z]->(a)
    WHERE x.weight >= 1000 AND y.weight >= 1000 AND z.weight >= 1000
"""

(
    payments.select_match(ring)
    .set_node_attrs_ws(flag="ring")
    .invert_node_selection()
    .set_node_attrs_ws(flag="ok")
    .clear_selection()
    .plot(color_by="flag", label_by="label", palette="Set1")
)
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/readme/payments.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/readme/payments.light.svg" width="560" alt="The payment network with arrows for payments. The accounts in the two rings, Ana, Ben and Cruz on one side and Finn, Gus and Hal on the other, are red, and the two ordinary accounts in the middle, Dee and Eve, are blue.">
  </picture>
</p>

Every step is recorded, so the analysis documents itself:

```python
payments.steps
```

```
StepList([
    1  build_nodes    from_edges()
    2  query          match()
    3  select         select_match()
    4  mutate         set_node_attrs_ws()
    5  select         invert_node_selection()
    6  mutate         set_node_attrs_ws()
    7  select         clear_selection()
])
```

`play()` replays the log as an animation, one step at a time.

### Follow news through time

A graph with times answers questions that a static graph can't. Who could news from Ada have
reached, and by when? Each edge here is a message, sent on a date:

```python
import datetime as dt

import polars as pl

messages = pl.DataFrame({
    "sender":    ["Cal", "Ada", "Ben", "Cal", "Dee", "Eve", "Fin", "Eve"],
    "recipient": ["Dee", "Ben", "Cal", "Eve", "Eve", "Fin", "Ada", "Dee"],
    "sent": [dt.date(2024, 3, d) for d in (1, 2, 4, 6, 7, 9, 11, 12)],
})
chat = ec.Graph.from_events(messages, source="sender", target="recipient", time="sent")

chat.time.earliest_arrival("Ada")
```

```
shape: (6, 5)
┌─────┬───────┬────────────┬──────┬──────┐
│ id  ┆ label ┆ arrival    ┆ hops ┆ via  │
│ --- ┆ ---   ┆ ---        ┆ ---  ┆ ---  │
│ i64 ┆ str   ┆ date       ┆ i64  ┆ i64  │
╞═════╪═══════╪════════════╪══════╪══════╡
│ 3   ┆ Ada   ┆ null       ┆ 0    ┆ null │
│ 4   ┆ Ben   ┆ 2024-03-02 ┆ 1    ┆ 2    │
│ 1   ┆ Cal   ┆ 2024-03-04 ┆ 2    ┆ 3    │
│ 5   ┆ Eve   ┆ 2024-03-06 ┆ 3    ┆ 4    │
│ 6   ┆ Fin   ┆ 2024-03-09 ┆ 4    ┆ 6    │
│ 2   ┆ Dee   ┆ 2024-03-12 ┆ 4    ┆ 8    │
└─────┴───────┴────────────┴──────┴──────┘
```

Cal wrote to Dee on the 1st, before the news reached Cal, so Dee hears it only on the 12th,
from Eve, four hops away rather than the three a static graph would give. `plot_timeline()`
draws the graph along time, with a row for each person, here with that journey to Dee:

```python
chat.time.plot_timeline(highlight=chat.time.path("Ada", "Dee"))
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/readme/timeline.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/readme/timeline.light.svg" width="720" alt="A timeline of six people, Cal, Dee, Ada, Ben, Eve and Fin, as rows, with each message drawn as an arrow down or up between two rows at its date, from 1 to 12 March 2024. The journey from Ada to Dee is drawn over them in the accent color: Ada to Ben on the 2nd, Ben to Cal on the 4th, Cal to Eve on the 6th, and Eve to Dee on the 12th. Cal's message to Dee on the 1st, before the journey starts, is grey.">
  </picture>
</p>

`g.time` also cuts a graph into windows and computes metrics across them, tracks communities
as they form and split, counts temporal motifs and cycles, and keeps a graph in step with a
table of current state or a feed of changes. `play()` animates a graph a window at a time, and
`play_arrival()` plays how journeys from a node reach the others.

### Stress-test infrastructure

How much damage can a network take? `network_robustness()` removes nodes one at a time and
tracks the share left in the largest connected piece. On the US Western power grid, random
failures are survivable, but a targeted attack on the best-connected substations is not:

```python
grid = ec.power_grid()

for strategy in ["random", "degree", "betweenness"]:
    curve = grid.network_robustness(strategy=strategy, seed=1, return_dict=True)
    left = next(share for removed, share in curve if removed >= 0.05)
    print(f"{strategy:>11}: {left:.0%} of the grid still connected after losing 5% of substations")
```

```
     random: 92% of the grid still connected after losing 5% of substations
     degree: 52% of the grid still connected after losing 5% of substations
betweenness: 52% of the grid still connected after losing 5% of substations
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/readme/robustness.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/readme/robustness.light.svg" width="760" alt="A line chart of the share of the power grid in its largest connected component as substations are removed, up to 30 percent. Under random failure the share falls slowly, to 92 percent at 5 percent removed and about a third at 30 percent. Attacks by degree and by betweenness fall to 52 percent at 5 percent removed and below 5 percent by 15 percent removed.">
  </picture>
</p>

### Toolkits for domain work

- **Network biology:** propagate signals from seed genes with `random_walk_with_restart()` and
  `heat_diffusion()`, measure drug–disease `network_proximity()` (including the separation
  measure of Menche et al.), build co-expression modules with `soft_threshold_power()` and
  `topological_overlap()`, and test them with `module_annotation_enrichment()`. With the Gene
  Ontology and its annotations, `term_enrichment()` finds the terms a gene set is enriched for,
  `term_similarity()` and `item_similarity()` measure semantic similarity, and `map_to_slim()`
  maps annotations to a GO slim.
- **Spreading and resilience:** `influence_maximization()` picks seed nodes for the widest
  spread, `voterank()` finds spreaders, and `node_percolation()`, `edge_percolation()` and
  `percolation_threshold_analysis()` find where a network falls apart.
- **Fraud and security:** pattern queries with `match()`, `simple_cycles()`, `k_core()` and
  `densest_subgraph()` for tight clusters, and link prediction with `adamic_adar_index()`,
  `jaccard_coefficient()` and `resource_allocation_index()`.
- **Logistics and planning:** `bidirectional_dijkstra()`, `astar_path()`, `k_shortest_paths()`,
  `maximum_flow()`, `minimum_cost_flow()`, `traveling_salesman()`, `steiner_tree()` and
  `minimum_spanning_tree()`.

## Every method, illustrated

Nearly every method's documentation opens with a diagram of what it computes on a small
graph. There are 759 of them, each in a light and a dark version. A few:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/graphs/cmty-louvain.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/graphs/cmty-louvain.light.svg" width="100%" alt="Diagram for cmty_louvain(): a triangle and a four-node cluster joined by one edge, each placed in its own community.">
  </picture>
</p>
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/graphs/betweenness-centrality.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/graphs/betweenness-centrality.light.svg" width="100%" alt="Diagram for betweenness_centrality(): a seven-node strip of triangles with a tail, shaded by betweenness. Bridge node E tops the table at 0.53, ahead of C and F at 0.33.">
  </picture>
</p>
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/graphs/maximum-flow.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/graphs/maximum-flow.light.svg" width="100%" alt="Diagram for maximum_flow(): a network from S to T with each edge labeled flow over capacity, and a card listing the flow on each edge, with a total of 5.">
  </picture>
</p>
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/graphs/match.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/graphs/match.light.svg" width="100%" alt="Diagram for match(): a directed six-node graph where the query MATCH (a)-->(b)-->(a) finds the 2-cycles, shown as a table with one row per match.">
  </picture>
</p>

<details>
<summary>Three more</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/graphs/greedy-color.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/graphs/greedy-color.light.svg" width="100%" alt="Diagram for greedy_color(): a strip of four triangles colored with three colors so that no edge joins two nodes of the same color.">
  </picture>
</p>
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/graphs/k-core.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/graphs/k-core.light.svg" width="100%" alt="Diagram for k_core(): an eight-node graph whose 3-core, the dense cluster A, B, C, D, is highlighted while the rest is peeled away.">
  </picture>
</p>
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/graphs/minimum-spanning-tree.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/graphs/minimum-spanning-tree.light.svg" width="100%" alt="Diagram for minimum_spanning_tree(): a five-node weighted graph with the four tree edges highlighted, for a total weight of 12.">
  </picture>
</p>

</details>

## Performance

EdgeCase against NetworkX and igraph on the same simple graphs, built from one edge list. In the
first table, most tasks use the condensed-matter co-authorship network (`ec.condmat()`: 23,133
nodes and 93,439 edges), and exact betweenness uses the power grid (4,941 nodes, 6,594 edges).
Each time is the fastest of up to five runs, with results returned to Python. The
[benchmarks page](https://rich-iannone.github.io/edgecase/user_guide/89-benchmarks.html) of the
documentation has 68 tasks compared in all, and the time of every method at growing sizes.

<!-- benchmarks:start -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/readme/benchmarks.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/edgecase/main/assets/readme/benchmarks.light.svg" width="760" alt="A bar chart of the speed-up over NetworkX, on a log scale, of EdgeCase and igraph on 9 tasks. EdgeCase's speed-ups: Build from an edge list 5.1×, Connected components 4.0×, PageRank 6.5×, Distances from one node 5.1×, Triangles per node 9.2×, Average clustering 126×, k-core decomposition 20×, Louvain communities 62×, Exact betweenness 85×.">
  </picture>
</p>

| Task                    | EdgeCase | 1 thread | NetworkX |  igraph | Speed-up over NetworkX |
| :---------------------- | -------: | -------: | -------: | ------: | ---------------------: |
| Build from an edge list |  7.32 ms |  7.11 ms |  37.1 ms | 5.43 ms |                   5.1× |
| Connected components    |  2.16 ms |  1.85 ms |  8.63 ms | 2.53 ms |                   4.0× |
| PageRank                |  10.8 ms |  13.6 ms |  69.6 ms | 20.9 ms |                   6.5× |
| Distances from one node |  2.26 ms |  2.28 ms |  11.4 ms | 2.68 ms |                   5.1× |
| Triangles per node      |  7.81 ms |  20.4 ms |  71.6 ms | 16.6 ms |                   9.2× |
| Average clustering      |  3.63 ms |  7.58 ms |   459 ms | 6.65 ms |                   126× |
| k-core decomposition    |  2.73 ms |  2.72 ms |  55.1 ms | 2.24 ms |                    20× |
| Louvain communities     |  18.1 ms |  17.9 ms |   1.13 s | 66.3 ms |                    62× |
| Exact betweenness       |   264 ms |   2.07 s |     22 s |  376 ms |                    85× |

Across all 68 tasks compared, EdgeCase was faster than NetworkX on all 64 that both finished (11× at
the median) and faster than igraph on 36 of the 54 that both finished (1.3× at the median). Some of
the widest gaps, with the speed-up over each library:

| Task                | Graph                | EdgeCase | NetworkX |  igraph | Over NetworkX | Over igraph |
| :------------------ | :------------------- | -------: | -------: | ------: | ------------: | ----------: |
| Triad census        | Gnutella             |  0.99 ms |   816 ms | 14.7 ms |          822× |         15× |
| Harmonic centrality | power grid           |  21.6 ms |   7.34 s |  186 ms |          339× |        8.6× |
| Mean distance       | power grid           |  22.5 ms |   7.17 s |  216 ms |          319× |        9.6× |
| Diameter            | power grid           |  23.8 ms |   6.95 s |  248 ms |          292× |         10× |
| Closeness           | power grid           |  28.3 ms |   5.03 s |  208 ms |          178× |        7.4× |
| Edge betweenness    | power grid           |   176 ms |     26 s |  478 ms |          147× |        2.7× |
| Maximum flow        | power grid, weighted |  0.70 ms |  95.9 ms | 1.91 ms |          136× |        2.7× |
| Spring layout       | power grid           |   151 ms |     20 s |  183 ms |          130× |        1.2× |

<sub>Apple M3 Pro, Python 3.13.12, NetworkX 3.5, python-igraph 1.0.0. The 1-thread column holds
EdgeCase to one core. Reproduce with `scripts/benchmarks/run_compare.py` and `report.py`.</sub>

<!-- benchmarks:end -->

Speed and correctness are both priorities. A lot of effort goes into making the graph methods
fast, and every task's answer is checked against NetworkX's and igraph's.

## Tested and validated

- **Over 18,000 Python tests and 370 Rust tests**, in 282 Python test files.
- **Cross-checked against NetworkX**: over 110 of those files compare results with NetworkX on
  the same graphs.
- **Cross-checked for ontologies**: join planning against Ossie's compliance suite, `validate()`
  against pySHACL, and the Gene Ontology methods against goatools.
- **Property-based tests** with [Hypothesis](https://hypothesis.readthedocs.io), which generate
  random graphs and Cypher queries and check invariants that must always hold.

## Works with what you have

EdgeCase has 36 readers (`from_*()`) and 32 writers (`to_*()`):

| Kind            | Formats                                                                                   |
| :-------------- | :---------------------------------------------------------------------------------------- |
| Libraries       | NetworkX, igraph, Cytoscape (JSON)                                                         |
| Arrays & frames | NumPy, SciPy sparse, Pandas (edge lists and adjacency), Polars (native)                    |
| Graph files     | GraphML, GEXF, GML, DOT, Pajek, LEDA, graph6, sparse6, SIF, TSV edge lists, Matrix Market (read), LaTeX/TikZ (write) |
| Structured data | Cypher (`CREATE` statements), node-link and adjacency JSON, tree data, dicts of dicts and lists, adjacency lists |
| Ontologies      | Ossie semantic models and ontologies (YAML or JSON), OBO, RDF (Turtle and N-Triples; more with the `rdf` extra), GAF annotations (read) |

```python
import networkx as nx
import polars as pl

g = ec.from_networkx(nx.florentine_families_graph())  # and back with ec.to_networkx(g)
ig_graph = ec.to_igraph(g)
ec.to_graphml(g, "florentine.graphml")

flights = pl.DataFrame({
    "from": ["SEA", "SEA", "SFO", "DEN"],
    "to": ["SFO", "DEN", "LAX", "ORD"],
    "minutes": [125, 165, 90, 155],
})
routes = ec.from_pandas_edgelist(flights, source="from", target="to", edge_attr="minutes")
```

`from_pandas_edgelist()` takes Polars DataFrames as well as Pandas ones.

## Use EdgeCase as a NetworkX backend

EdgeCase is also a [NetworkX backend](https://networkx.org/documentation/stable/backends.html):
installed alongside NetworkX, it lets existing NetworkX code run on EdgeCase's Rust core without
changing anything but how the call is dispatched. Installing `edgecase` registers the backend; no
extra package is needed. The backend needs NetworkX 3.7 or later (and so Python 3.11 or later);
with an older NetworkX, NetworkX runs every call itself.

```python
import networkx as nx

G = nx.karate_club_graph()

# Ask for EdgeCase in a single call
nx.betweenness_centrality(G, backend="edgecase")

# Or prefer EdgeCase for every call that it implements
nx.config.backend_priority.algos = ["edgecase"]
nx.community.louvain_communities(G, seed=42)
```

The environment variable `NETWORKX_BACKEND_PRIORITY=edgecase` does the same as the configuration
line. NetworkX converts each graph to EdgeCase on first use and caches the conversion on the
graph, so further calls on an unchanged graph skip it. To keep a converted graph yourself, use
`edgecase.nx_backend.from_networkx(G, preserve_edge_attrs=True, preserve_node_attrs=True,
preserve_graph_attrs=True)`; NetworkX functions given that graph run on EdgeCase directly.

**What it covers.** Over 200 NetworkX functions: components, traversal and DAG ordering,
shortest paths and distance measures, centralities (betweenness, closeness, PageRank, HITS and
more), clustering and triangles, k-cores, community detection (Louvain, label propagation, greedy
modularity, Leiden) and quality measures, flows and cuts, matchings, spanning trees,
assortativity, link prediction, Weisfeiler-Lehman hashes, relabeling and ego graphs, and
adjacency and Laplacian matrices. The full list is in
`nx.utils.backends.backend_info["edgecase"]["functions"]`, and each of these functions' NetworkX
docstring gains a *Backends* section naming EdgeCase. Functions EdgeCase does not implement run
in NetworkX as usual; to pass a converted EdgeCase graph to one of them, set
`nx.config.fallback_to_nx = True` so NetworkX converts it back.

**Same answers as NetworkX.** The backend reproduces NetworkX's results, including the order of
dictionaries, lists and generators and the values of floating-point sums, and raises NetworkX's
errors. Randomized algorithms (Louvain, asynchronous label propagation) draw the same random
numbers from `seed` as NetworkX does and return the same partitions. The known differences:

- Leiden finds its own valid partition for a given `seed` (NetworkX's depends on the iteration
  order of Python sets).
- Where several matchings have the same maximum weight, `max_weight_matching` may pick another.
- `maximum_flow` returns a valid maximum flow, which can differ from the one NetworkX's chosen
  algorithm finds; the flow value and `minimum_cut` are the same.
- `adamic_adar_index`, `resource_allocation_index` and `ra_index_soundarajan_hopcroft` can
  differ from NetworkX in the last bit when two nodes have three or more common neighbors:
  NetworkX adds over a Python set, whose order for string nodes changes with `PYTHONHASHSEED`.
- `generalized_degree` returns equal `Counter`s whose keys can be in another order.
- On graphs that mix integer and float weights, shortest-path lengths are floats where NetworkX
  keeps integers on all-integer paths (the values are equal).
- `find_cliques`, the set-ordered `greedy_color` strategies, `maximal_independent_set` and
  `dominating_set` reproduce NetworkX's order by modelling CPython's set iteration; outside
  CPython 3.10-3.14 NetworkX runs them instead.

**When it pays off.** EdgeCase's speedups are largest for algorithms that do a lot of work per
edge. Some measurements on random graphs (including the conversion unless noted):

| Function | Graph | NetworkX | EdgeCase |
| :-- | :-- | --: | --: |
| `betweenness_centrality` | 2,000 nodes, 10,000 edges | 3.5 s | 0.015 s |
| `louvain_communities` | 20,000 nodes, 100,000 edges | 9.7 s | 0.49 s |
| `greedy_modularity_communities` | 5,000 nodes, 25,000 edges | 8.5 s | 0.35 s |
| `pagerank` (graph already converted) | 200,000 nodes, 2,000,000 edges | 1.0 s | 0.034 s |

For functions that take about as long as the conversion itself (connected components,
traversals, most single-source searches, matrix exports), automatic dispatch uses EdgeCase only
when the graph is already converted; `backend="edgecase"` always uses it.

**Testing against NetworkX's own test suite.** `scripts/run_nx_tests.sh` runs NetworkX's test
suite with EdgeCase as the backend (`NETWORKX_TEST_BACKEND=edgecase`): every NetworkX call that
EdgeCase implements is converted and run on EdgeCase, and the tests check the results. The suite
passes, with a few tests marked as expected failures, each with its reason (in
`python/edgecase/nx_backend/_testing.py`).

## What's inside

<details>
<summary>The method families, with some of their members</summary>

| Family                    | Examples                                                                                                                                                    |
| :------------------------ | :---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Paths and traversal       | `shortest_path()`, `astar_path()`, `bellman_ford_shortest_path()`, `floyd_warshall()`, `johnson()`, `k_shortest_paths()`, `bfs()`, `dfs()`, `eulerian_circuit()` |
| Centrality                | `betweenness_centrality()`, `closeness_centrality()`, `harmonic_centrality()`, `eigen_centrality()`, `katz_centrality()`, `pagerank()`, `current_flow_betweenness_centrality()`, `percolation_centrality()`, `voterank()` |
| Communities               | `cmty_louvain()`, `cmty_leiden()`, `cmty_walktrap()`, `cmty_label_propagation()`, `cmty_fluid()`, `cmty_girvan_newman()`, `cmty_stochastic_block_model()`, `modularity()` |
| Connectivity and flow     | `weakly_connected_components()`, `bridges()`, `articulation_points()`, `k_components()`, `stoer_wagner()`, `gomory_hu_tree()`, `maximum_flow()`, `minimum_cost_flow()` |
| Cores, cliques and motifs | `k_core()`, `k_truss()`, `find_cliques()`, `maximum_clique()`, `count_triangles()`, `motif_census()`, `triadic_census()`, `rich_club_coefficient()` |
| Coloring and matching     | `greedy_color()`, `edge_coloring()`, `maximum_weight_matching()`, `bipartite_maximum_matching()`, `dominating_set()`, `maximum_independent_set()` |
| Similarity and isomorphism | `is_isomorphic()`, `subgraph_isomorphisms()`, `weisfeiler_lehman_graph_hash()`, `graph_edit_distance()`, `simrank_similarity()`, `adamic_adar_index()` |
| DAGs and trees            | `topological_generations()`, `dag_longest_path()`, `transitive_reduction()`, `immediate_dominators()`, `minimum_spanning_tree()`, `steiner_tree()`, `tree_decomposition()` |
| Spectral                  | `laplacian_matrix()`, `adjacency_spectrum()`, `fiedler_vector()`, `algebraic_connectivity()`, `spectral_bisection()`, `magnetic_laplacian_matrix()` |
| Time                      | `time.window()`, `time.windows()`, `time.earliest_arrival()`, `time.path()`, `time.sync()`, `time.burstiness()`, `time.motif_counts()`, `time.cycles()`, `time.plot_timeline()`, `time.play()` |
| Ontologies                | `supertypes()`, `concept_hierarchy()`, `verbalize()`, `validate()`, `derive()`, `join_path()`, `join_tree()`, `audit_ontology()`, `term_enrichment()`, `term_similarity()` |
| Building graphs           | 85 generators (`add_gnp_graph()`, `add_lfr_graph()`, `add_smallworld_graph()`, ...), 23 datasets, set operations, products and `from_cypher()` |
| Plotting                  | `plot()` (static SVG, or the WebGL viewer for interactive and large graphs), `plot_traversal()`, `play()`, and 13 `layout_*()` methods |

</details>

## Documentation

The [documentation site](https://rich-iannone.github.io/edgecase/) has a User Guide of more
than 40 chapters (from building graphs to Cypher, temporal graphs, ontologies, communities,
plotting, network biology and spreading processes), a glossary, and a reference page for every method, nearly all
with a diagram.

## Stability

EdgeCase is in alpha, and its API may change before 1.0.

## License

EdgeCase is licensed under the MIT License. See
[LICENSE](https://github.com/rich-iannone/edgecase/blob/main/LICENSE) for details.
