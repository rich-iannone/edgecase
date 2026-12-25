import gzip
import json
import os
from pathlib import Path
from typing import Any, Optional

import polars as pl

from edgecase._arguments import check_module
from edgecase.graph import Graph
from edgecase.io import _build_graph, from_matrix_market

# Path to the bundled data directory (shipped inside the package)
DATA_DIR = Path(__file__).parent / "data"

# Cache directory for downloaded datasets
CACHE_DIR = Path.home() / ".cache" / "edgecase" / "datasets"

# Base URL for dataset downloads: the repository's data/ folder, on main, where the files stay
# put so that every release can download them
DATASET_BASE_URL = "https://raw.githubusercontent.com/rich-iannone/edgecase/main/data"

# Allow users to disable auto-download
ALLOW_DOWNLOAD = os.environ.get("EDGECASE_NO_DOWNLOAD", "0") != "1"

# Dataset registry with metadata for known datasets
# Includes location (bundled vs remote) and download info
DATASET_REGISTRY = {
    "karate": {
        "filename": "karate.mtx",
        "name": "Zachary's Karate Club",
        "nodes": 34,
        "edges": 78,
        "directed": False,
        "description": "Classic social network of karate club friendships",
        "location": "bundled",
        "size_kb": 2,
    },
    "dolphins": {
        "filename": "dolphins.mtx",
        "name": "Dolphin Social Network",
        "nodes": 62,
        "edges": 159,
        "directed": False,
        "description": "Social network of bottlenose dolphins in Doubtful Sound, New Zealand",
        "source": "NetworkRepository",
        "location": "bundled",
        "compressed_bundled": "dolphins.mtx.gz",
        "size_kb": 3,
        "compressed_kb": 1,
    },
    "football": {
        "filename": "football.mtx",
        "name": "American College Football",
        "nodes": 115,
        "edges": 613,
        "directed": False,
        "description": "Games between Division I-A college football teams in the 2000 season",
        "source": "Mark Newman (Girvan and Newman 2002)",
        "location": "bundled",
        "compressed_bundled": "football.mtx.gz",
        "size_kb": 4,
        "compressed_kb": 1.4,
    },
    "polbooks": {
        "filename": "polbooks.mtx",
        "name": "Political Books",
        "nodes": 105,
        "edges": 441,
        "directed": False,
        "description": "Network of books about US politics sold by Amazon, edges link frequently co-purchased books",
        "source": "NetworkRepository",
        "location": "bundled",
        "compressed_bundled": "polbooks.mtx.gz",
        "size_kb": 6,
        "compressed_kb": 2,
    },
    "jazz": {
        "filename": "jazz.mtx",
        "name": "Jazz Musicians Network",
        "nodes": 198,
        "edges": 2742,
        "directed": False,
        "description": "Jazz bands of 1912 to 1940, linked when they shared a musician",
        "source": "NetworkRepository",
        "location": "bundled",
        "compressed_bundled": "jazz.mtx.gz",
        "size_kb": 19,
        "compressed_kb": 7,
    },
    "celegans": {
        "filename": "celegans.mtx",
        "name": "C. Elegans Metabolic Network",
        "nodes": 453,
        "edges": 2040,
        "directed": False,
        "description": "Metabolic network of C. Elegans (nematode worm)",
        "source": "NetworkRepository",
        "location": "bundled",
        "compressed_bundled": "celegans.mtx.gz",
        "size_kb": 16,
        "compressed_kb": 5,
    },
    "celegans_neural": {
        "filename": "celegans_neural.mtx",
        "name": "C. Elegans Neural Network",
        "nodes": 297,
        "edges": 2345,
        "directed": True,
        "weighted": True,
        "description": "Neural network of C. Elegans (nematode worm), weighted connections",
        "source": "Mark Newman (Watts and Strogatz 1998)",
        "location": "bundled",
        "compressed_bundled": "celegans_neural.mtx.gz",
        "size_kb": 21,
        "compressed_kb": 7,
    },
    "power_grid": {
        "filename": "power_grid.mtx",
        "name": "US Power Grid",
        "nodes": 4941,
        "edges": 6594,
        "directed": False,
        "description": "Topology of the Western States Power Grid of the United States",
        "source": "NetworkRepository",
        "location": "bundled",
        "compressed_bundled": "power_grid.mtx.gz",
        "size_kb": 63,
        "compressed_kb": 23,
    },
    "ca_grqc": {
        "filename": "ca_grqc.mtx",
        "name": "Arxiv GR-QC Collaboration Network",
        "nodes": 5242,
        "edges": 28980,
        "directed": False,
        "description": "Scientific collaboration network from arXiv General Relativity",
        "source": "SNAP",
        "location": "bundled",
        "compressed_bundled": "ca_grqc.mtx.gz",
        "size_kb": 330,
        "compressed_kb": 103,
    },
    "wiki_vote": {
        "filename": "wiki_vote.mtx",
        "name": "Wikipedia Voting Network",
        "nodes": 7115,
        "edges": 103689,
        "directed": True,
        "description": "Wikipedia adminship voting network",
        "source": "SNAP",
        "location": "bundled",
        "compressed_bundled": "wiki_vote.mtx.gz",
        "size_kb": 900,
        "compressed_kb": 279,
    },
    "ca_hepph": {
        "filename": "physics.mtx",
        "name": "High Energy Physics Collaboration Network",
        "nodes": 12008,
        "edges": 237010,
        "directed": False,
        "description": "Collaboration network from arXiv High Energy Physics - Phenomenology",
        "source": "SNAP",
        "location": "bundled",
        "compressed_bundled": "physics.mtx.gz",
        "size_kb": 1900,
        "compressed_kb": 774,
    },
    "pgp": {
        "filename": "pgp.mtx",
        "name": "PGP Trust Network",
        "nodes": 10680,
        "edges": 24340,
        "directed": True,
        "description": "Pretty-Good-Privacy (PGP) web of trust network",
        "source": "NetworkRepository",
        "location": "bundled",
        "compressed_bundled": "pgp.mtx.gz",
        "size_kb": 220,
        "compressed_kb": 81,
    },
    "internet": {
        "filename": "internet.mtx",
        "name": "Internet Autonomous Systems",
        "nodes": 6474,
        "edges": 13895,
        "directed": False,
        "description": "Internet topology at autonomous system level from January 2000",
        "source": "SNAP",
        "location": "bundled",
        "compressed_bundled": "internet.mtx.gz",
        "size_kb": 120,
        "compressed_kb": 39,
    },
    "ca_condmat": {
        "filename": "condmat.mtx",
        "name": "Condensed Matter Collaboration Network",
        "nodes": 23133,
        "edges": 186936,
        "directed": False,
        "description": "Collaboration network from arXiv Condensed Matter category",
        "source": "SNAP",
        "location": "bundled",
        "compressed_bundled": "condmat.mtx.gz",
        "size_kb": 1600,
        "compressed_kb": 694,
    },
    "enron": {
        "filename": "enron.mtx",
        "name": "Enron Email Network",
        "nodes": 36692,
        "edges": 367662,
        "directed": True,
        "description": "Email communication network from Enron corpus",
        "source": "SNAP",
        "location": "bundled",
        "compressed_bundled": "enron.mtx.gz",
        "size_kb": 2900,
        "compressed_kb": 1013,
    },
    "gnutella": {
        "filename": "gnutella.mtx",
        "name": "Gnutella P2P Network",
        "nodes": 6301,
        "edges": 20777,
        "directed": True,
        "description": "Gnutella peer-to-peer network snapshot from August 8, 2002",
        "source": "SNAP",
        "location": "bundled",
        "compressed_bundled": "gnutella.mtx.gz",
        "size_kb": 180,
        "compressed_kb": 61,
    },
    "roadnet_pa": {
        "filename": "roadnet_pa.mtx",
        "name": "Pennsylvania Road Network",
        "nodes": 1087562,
        "edges": 1541514,
        "directed": False,
        "description": "Road network of Pennsylvania",
        "location": "remote",
        "compressed": "roadnet_pa.mtx.gz",
        "size_mb": 21,
        "compressed_mb": 6,
    },
    "web_google": {
        "filename": "web_google.mtx",
        "name": "Google Web Graph",
        "nodes": 875713,
        "edges": 5105039,
        "directed": True,
        "description": "Web graph from Google (2002)",
        "source": "SNAP",
        "location": "remote",
        "compressed": "web_google.mtx.gz",
        "size_mb": 70,
        "compressed_mb": 21,
    },
}


def get_dataset_info(name: str) -> dict:
    """
    Get metadata about a dataset.

    Parameters
    ----------
    name
        Dataset name (with or without .mtx extension)

    Returns
    -------
    dict
        Dataset metadata including nodes, edges, description, etc.

    See Also
    --------
    list_registered_datasets : List the names the registry knows.
    load_dataset : Load a registered dataset by name.
    dolphins : The dataset looked up here, with the dolphins' names.

    Examples
    --------
    The record for a bundled dataset gives its size, whether it is directed, and where it comes
    from:

    ```{python}
    import pprint

    import edgecase as ec

    print(pprint.pformat(ec.get_dataset_info("dolphins"), width=72))
    ```

    Only the registry is read, so the size of a remote dataset can be checked before anything is
    downloaded. The Google web graph has over 5 million arcs:

    ```{python}
    info = ec.get_dataset_info("web_google")
    print(f"{info['edges']:,} arcs, {info['compressed_mb']} MB to download")

    info["location"]
    ```

    [Datasets](../user-guide/datasets.qmd#the-dataset-registry) describes the registry and the
    remote datasets.
    """
    # Remove .mtx extension if present
    name = name.replace(".mtx", "")

    if name in DATASET_REGISTRY:
        return DATASET_REGISTRY[name].copy()

    # Check if file exists even if not in registry
    filename = f"{name}.mtx"
    filepath = DATA_DIR / filename
    if filepath.exists():
        return {
            "filename": filename,
            "name": name,
            "description": "Custom dataset (no metadata available)",
        }

    raise ValueError(
        f"Dataset '{name}' not found.\n"
        f"Available registered datasets: {list(DATASET_REGISTRY.keys())}\n"
        f"Available files: {list_available_datasets()}"
    )


def list_registered_datasets() -> list[str]:
    """
    List all registered datasets with metadata.

    Returns
    -------
    list[str]
        List of registered dataset names

    See Also
    --------
    get_dataset_info : Look up what the registry records about one dataset.
    list_available_datasets : List the dataset files bundled with the package.
    load_dataset : Load a registered dataset by name.

    Examples
    --------
    The registry knows 19 datasets. Most of their names are also the names of their loaders, but
    not these four: `karate`, `ca_hepph` and `ca_condmat` are loaded by `karate_club()`,
    `physics()` and `condmat()`, and `roadnet_pa` only by `load_dataset()`:

    ```{python}
    import edgecase as ec

    names = ec.list_registered_datasets()
    print(len(names))

    [name for name in names if not hasattr(ec, name)]
    ```

    With `get_dataset_info()`, the names make a table of the registry. Seven of the datasets are
    directed, and the two largest of them are not bundled but downloaded on first use:

    ```{python}
    import polars as pl

    registry = pl.DataFrame([ec.get_dataset_info(name) for name in names])
    directed = registry.filter(directed=True)

    directed.select("name", "nodes", "edges", "location")
    ```

    [Datasets](../user-guide/datasets.qmd#the-dataset-registry) describes the registry and the
    remote datasets.
    """
    return list(DATASET_REGISTRY.keys())


def _download_dataset(name: str, compressed_filename: str) -> Path:
    """
    Download a dataset from remote repository and decompress it.

    Downloads to ~/.cache/edgecase/datasets/ and decompresses if needed.

    Parameters
    ----------
    name
        Dataset name (for metadata lookup)
    compressed_filename
        Filename of compressed dataset (e.g., roadnet_pa.mtx.gz)

    Returns
    -------
    Path
        Path to decompressed .mtx file in cache
    """
    import gzip
    from urllib.request import urlretrieve

    # Ensure cache directory exists
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Determine output filename (remove .gz)
    output_filename = compressed_filename.replace(".gz", "")
    output_path = CACHE_DIR / output_filename

    # Return if already cached
    if output_path.exists():
        return output_path

    # Construct download URL
    url = f"{DATASET_BASE_URL}/{compressed_filename}"
    temp_path = CACHE_DIR / f"{compressed_filename}.download"

    print(f"Downloading {name} dataset...")
    print(f"  Source: {url}")
    print(f"  This is a one-time download, cached at: {CACHE_DIR}")

    try:
        # Download compressed file
        urlretrieve(url, temp_path)

        # Decompress if .gz
        if compressed_filename.endswith(".gz"):
            print("  Decompressing...")
            with gzip.open(temp_path, "rb") as f_in:
                with open(output_path, "wb") as f_out:
                    f_out.write(f_in.read())
            temp_path.unlink()  # Remove compressed file
        else:
            # Not compressed, just rename
            temp_path.rename(output_path)

        print("  ✓ Download complete!")
        return output_path

    except Exception as e:
        # Clean up on failure
        if temp_path.exists():
            temp_path.unlink()
        raise RuntimeError(
            f"Failed to download dataset '{name}'.\n"
            f"Error: {e}\n\n"
            f"You can manually download from:\n  {url}\n"
            f"And place it at:\n  {output_path}"
        ) from e


def _load_dataset_from_file(
    filename: str,
    directed: Optional[bool] = None,
    weighted: Optional[bool] = None,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Load a dataset from a file in the data directory or cache.

    Checks bundled data/ directory first, then cache directory.
    Supports Matrix Market (.mtx and .mtx.gz) format.

    Parameters
    ----------
    filename
        Name of the file (e.g., karate.mtx or karate.mtx.gz).
    directed
        Whether graph is directed (auto-detected from file if None).
    weighted
        Whether graph is weighted (auto-detected from file if None).
    graph_name
        Name for the graph.

    Returns
    -------
    Graph
        Loaded graph
    """
    import gzip
    import tempfile

    # Check bundled data directory first (try both .mtx and .mtx.gz)
    filepath = DATA_DIR / filename
    compressed_filepath = DATA_DIR / f"{filename}.gz"

    # Determine which file exists
    if filepath.exists():
        final_path = filepath
        is_compressed = False
    elif compressed_filepath.exists():
        final_path = compressed_filepath
        is_compressed = True
    else:
        # Check cache directory
        cache_path = CACHE_DIR / filename
        if cache_path.exists():
            final_path = cache_path
            is_compressed = False
        else:
            raise FileNotFoundError(
                f"Dataset file not found: {filename}\n"
                f"Checked locations:\n"
                f"  - Bundled: {DATA_DIR}\n"
                f"  - Bundled compressed: {DATA_DIR} (.gz)\n"
                f"  - Cache: {CACHE_DIR}\n"
                f"Available bundled datasets: {list_available_datasets()}"
            )

    # Handle compressed files - decompress to temp file
    if is_compressed or str(final_path).endswith(".gz"):
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".mtx", delete=False) as tmp_file:
            with gzip.open(final_path, "rb") as f_in:
                tmp_file.write(f_in.read())
            temp_path = Path(tmp_file.name)

        try:
            result = from_matrix_market(
                temp_path, directed=directed, weighted=weighted, graph_name=graph_name
            )
        finally:
            temp_path.unlink()  # Clean up temp file
        return result

    # Support Matrix Market format
    if filename.endswith(".mtx"):
        return from_matrix_market(
            final_path, directed=directed, weighted=weighted, graph_name=graph_name
        )

    # Add more format support here (e.g., .csv, .json, .graphml)
    else:
        raise ValueError(f"Unsupported file format: {filename}")


def list_available_datasets() -> list[str]:
    """
    List all available dataset files in the data directory.

    These are the Matrix Market datasets bundled with the package, which `load_dataset()` loads.
    The remote ones aren't included, even once they are downloaded and cached, nor is the
    knowledge graph that `christmas_carol()` loads.

    Returns
    -------
    list[str]
        List of dataset filenames, in no particular order

    See Also
    --------
    list_registered_datasets : List the datasets the registry records.
    load_dataset : Load a dataset by its registered name or by its file's.

    Examples
    --------
    Sixteen datasets are bundled with the package, as gzipped Matrix Market files:

    ```{python}
    import edgecase as ec

    files = sorted(ec.list_available_datasets())
    print(len(files))

    files[:3]
    ```

    A file's name without `.mtx.gz` also loads with `load_dataset()`. Two of them differ from the
    names the datasets are registered under, `ca_condmat` and `ca_hepph`:

    ```{python}
    registered = ec.list_registered_datasets()
    stems = [file.removesuffix(".mtx.gz") for file in files]

    [stem for stem in stems if stem not in registered]
    ```

    [Datasets](../user-guide/datasets.qmd#the-dataset-registry) describes the registry and the
    bundled files.
    """
    if not DATA_DIR.exists():
        return []

    return [
        f.name
        for f in DATA_DIR.iterdir()
        if f.is_file() and not f.name.startswith(".") and f.name.endswith((".mtx", ".mtx.gz"))
    ]


def karate_club() -> Graph:
    """
    Zachary's Karate Club network.

    A social network of friendships between 34 members of a karate club at a US university in the
    1970s. The network became famous when the club split into two factions due to a dispute between
    the administrator ("John A.") and instructor ("Mr. Hi"), and the split could be predicted by
    network analysis.

    Network Properties:

    - 34 nodes (club members, labeled `"0"` to `"33"`; `"0"` is Mr. Hi, the instructor, and
      `"33"` is John A., the administrator)
    - 78 edges (friendships), 10 of them between the two factions
    - Undirected, unweighted
    - Density: 0.139
    - 2 factions (the actual split of the club)

    Network Metrics:

    - Degree: max 17, min 1, average 4.588
    - Degree assortativity: -0.476
    - Triangles: 45, with at most 18 at one member
    - Average clustering coefficient: 0.571
    - Transitivity (fraction of closed triads): 0.256
    - Maximum k-core: 4

    Node Attributes:

    - `faction`: Which faction the member joined (1 = Mr. Hi, 2 = John A.)
    - `role`: Club role ("Administrator", "Instructor", or "Member")

    Returns
    -------
    Graph
        The karate club network

    See Also
    --------
    football : Another network whose known groups community detection should find.
    polbooks : Two sides again, from co-purchases rather than friendships.
    Graph.cmty_louvain : Find the factions, and smaller groups within them.
    Graph.assortativity_degree : Why the club's hubs are linked to its least connected members.

    Notes
    -----
    Zachary, W. W. (1977). An information flow model for conflict and fission in small groups.
    *Journal of Anthropological Research*, 33(4), 452-473.

    This is one of the most well-studied networks in social network analysis. The network split
    prediction problem has been validated multiple times, and the dataset serves as a standard
    benchmark for community detection algorithms.

    Examples
    --------
    Load the club, and look at its two leaders. `faction` records the side each member took in
    the split, `1` for the instructor's and `2` for the administrator's:

    ```{python}
    import edgecase as ec
    import polars as pl

    karate = ec.karate_club()
    print(karate.count_nodes(), karate.count_edges(), karate.is_directed())

    karate.get_node_df().filter(pl.col("role") != "Member")
    ```

    The friendships alone are enough to predict the split. Louvain, set with `resolution=0.5` to
    look for a few large communities, finds two, and counting members by faction and community
    shows that each community is one faction, member for member:

    ```{python}
    karate.cmty_louvain(resolution=0.5)

    (
        karate.get_node_df()
        .group_by("faction", "cmty_louvain")
        .len()
        .sort("faction")
    )
    ```

    Colored by faction, the instructor (`"0"`) and the administrator (`"33"`) are the hubs of
    their sides, and only 10 of the 78 friendships cross between them:

    ```{python}
    karate.plot(color_by="faction", label_by="label", seed=1)
    ```

    [Datasets](../user-guide/datasets.qmd#the-classic-networks) lists the other classic networks
    and the idea each is the standard example of.
    """

    # Node data with factions (1 = Mr. Hi's faction, 2 = John A.'s faction)
    # Based on the actual split that occurred
    nodes_df = pl.DataFrame(
        {
            "id": list(range(34)),
            "faction": [
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                2,
                2,  # 0-9
                1,
                1,
                1,
                1,
                2,
                2,
                1,
                1,
                2,
                1,  # 10-19
                2,
                1,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,  # 20-29
                2,
                2,
                2,
                2,  # 30-33
            ],
            "role": ["Instructor"] + ["Member"] * 32 + ["Administrator"],
        }
    )

    # Edge list (undirected friendships) - canonical Zachary karate club network
    # 78 undirected edges from the Matrix Market format file (soc-karate.mtx)
    # Edges are 0-indexed (converted from 1-indexed in the original file)
    edge_list = [
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 4),
        (0, 5),
        (0, 6),
        (0, 7),
        (0, 8),
        (0, 10),
        (0, 11),
        (0, 12),
        (0, 13),
        (0, 17),
        (0, 19),
        (0, 21),
        (0, 31),
        (1, 2),
        (1, 3),
        (1, 7),
        (1, 13),
        (1, 17),
        (1, 19),
        (1, 21),
        (1, 30),
        (2, 3),
        (2, 7),
        (2, 8),
        (2, 9),
        (2, 13),
        (2, 27),
        (2, 28),
        (2, 32),
        (3, 7),
        (3, 12),
        (3, 13),
        (4, 6),
        (4, 10),
        (5, 6),
        (5, 10),
        (5, 16),
        (6, 16),
        (8, 30),
        (8, 32),
        (8, 33),
        (9, 33),
        (13, 33),
        (14, 32),
        (14, 33),
        (15, 32),
        (15, 33),
        (18, 32),
        (18, 33),
        (19, 33),
        (20, 32),
        (20, 33),
        (22, 32),
        (22, 33),
        (23, 25),
        (23, 27),
        (23, 29),
        (23, 32),
        (23, 33),
        (24, 25),
        (24, 27),
        (24, 31),
        (25, 31),
        (26, 29),
        (26, 33),
        (27, 33),
        (28, 31),
        (28, 33),
        (29, 32),
        (29, 33),
        (30, 32),
        (30, 33),
        (31, 32),
        (31, 33),
        (32, 33),
    ]

    edges_df = pl.DataFrame(
        {"source": [e[0] for e in edge_list], "target": [e[1] for e in edge_list]}
    )

    # Build graph using the Graph constructor
    graph = Graph(
        directed=False, nodes_df=nodes_df, edges_df=edges_df, graph_name="Zachary's Karate Club"
    )

    return graph


def _labeled_graph(
    nodes: list[tuple[str, dict]],
    edges: list[tuple[str, str, Optional[float]]],
    weighted: bool,
    graph_name: str,
    code: str,
) -> Graph:
    """An undirected graph whose nodes are labeled with their names, built as a single step."""
    return _build_graph(
        [(name, name, attrs) for name, attrs in nodes],
        [(u, v, w, {}) for u, v, w in edges],
        False,
        weighted,
        graph_name,
        code,
    )


def davis_southern_women() -> Graph:
    """
    Davis Southern Women network.

    A two-mode network of 18 women and the 14 social events they attended in a town in the
    American South in the 1930s, collected by Davis, Gardner and Gardner for their 1941 study
    *Deep South*. Each edge joins a woman to an event she attended. It's the standard example
    for bipartite network analysis: projecting it onto the women links those who met at the same
    events, and the women fall into two overlapping groups.

    Network Properties:

    - 32 nodes (18 women, then 14 events labeled `"E1"` to `"E14"`)
    - 89 edges (attendances)
    - Undirected, unweighted, bipartite

    Node Attributes:

    - `bipartite`: `0` for the women, `1` for the events

    The nodes, their order, labels and attributes match NetworkX's
    `davis_southern_women_graph()`.

    Returns
    -------
    Graph
        The Davis Southern Women network

    See Also
    --------
    florentine_families : Another classic network of social ties, with two kinds of tie.
    Graph.bipartite_projection : Link the women who met, weighted by the events they shared.
    Graph.layout_bipartite : Lay the women and the events out in two columns.
    Graph.bipartite_degree_centrality : Degree measured against the size of the other side.

    Notes
    -----
    Davis, A., Gardner, B. B. and Gardner, M. R. (1941). *Deep South: A Social Anthropological
    Study of Caste and Class*. University of Chicago Press.

    Examples
    --------
    Load the network. The `bipartite` attribute says which side each node is on, `0` for the 18
    women and `1` for the 14 events, and a node's degree is the number of events a woman went to,
    or the number of women at an event:

    ```{python}
    import edgecase as ec
    import polars as pl

    davis = ec.davis_southern_women()
    print(davis.count_nodes(), davis.count_edges(), davis.is_bipartite())

    nodes = davis.get_node_df().select("label", "bipartite", "degree")
    pl.concat([nodes.head(3), nodes.tail(3)])
    ```

    Projected onto the women, two women are linked when they went to an event together. The
    biggest events, E8 with 14 of the women and E9 with 12, bring nearly everyone together, so 139
    of the 153 pairs met. Even Charlotte McDowd, who met the fewest, met 11 of the 17 others:

    ```{python}
    women = davis.bipartite_projection(which=0)
    print(women.count_nodes(), women.count_edges())

    women.get_node_df().sort("degree").select("label", "degree").head(3)
    ```

    Drawn in two columns, the women on the left and the events on the right:

    ```{python}
    women = nodes.filter(bipartite=0)["label"].to_list()

    davis.layout_bipartite(nodes=women, aspect_ratio=0.75).plot(
        layout="pos", color_by="bipartite", label_by="label",
        node_size=10, height=640,
    )
    ```

    [Datasets](../user-guide/datasets.qmd#the-classic-networks) projects the network onto the
    women and finds the pairs who met most often.
    """
    attended = {
        "Evelyn Jefferson": [1, 2, 3, 4, 5, 6, 8, 9],
        "Laura Mandeville": [1, 2, 3, 5, 6, 7, 8],
        "Theresa Anderson": [2, 3, 4, 5, 6, 7, 8, 9],
        "Brenda Rogers": [1, 3, 4, 5, 6, 7, 8],
        "Charlotte McDowd": [3, 4, 5, 7],
        "Frances Anderson": [3, 5, 6, 8],
        "Eleanor Nye": [5, 6, 7, 8],
        "Pearl Oglethorpe": [6, 8, 9],
        "Ruth DeSand": [5, 7, 8, 9],
        "Verne Sanderson": [7, 8, 9, 12],
        "Myra Liddel": [8, 9, 10, 12],
        "Katherina Rogers": [8, 9, 10, 12, 13, 14],
        "Sylvia Avondale": [7, 8, 9, 10, 12, 13, 14],
        "Nora Fayette": [6, 7, 9, 10, 11, 12, 13, 14],
        "Helen Lloyd": [7, 8, 10, 11, 12],
        "Dorothy Murchison": [8, 9],
        "Olivia Carleton": [9, 11],
        "Flora Price": [9, 11],
    }
    nodes = [(woman, {"bipartite": 0}) for woman in attended]
    nodes += [(f"E{i}", {"bipartite": 1}) for i in range(1, 15)]
    edges = [(woman, f"E{i}", None) for woman, events in attended.items() for i in events]
    return _labeled_graph(nodes, edges, False, "Davis Southern Women", "davis_southern_women()")


# Florentine marriage and business ties, from Padgett's data as subset by Breiger and Pattison
_FLORENTINE_MARRIAGE = [
    ("Acciaiuoli", "Medici"),
    ("Castellani", "Peruzzi"),
    ("Castellani", "Strozzi"),
    ("Castellani", "Barbadori"),
    ("Medici", "Barbadori"),
    ("Medici", "Ridolfi"),
    ("Medici", "Tornabuoni"),
    ("Medici", "Albizzi"),
    ("Medici", "Salviati"),
    ("Salviati", "Pazzi"),
    ("Peruzzi", "Strozzi"),
    ("Peruzzi", "Bischeri"),
    ("Strozzi", "Ridolfi"),
    ("Strozzi", "Bischeri"),
    ("Ridolfi", "Tornabuoni"),
    ("Tornabuoni", "Guadagni"),
    ("Albizzi", "Ginori"),
    ("Albizzi", "Guadagni"),
    ("Bischeri", "Guadagni"),
    ("Guadagni", "Lamberteschi"),
]
_FLORENTINE_BUSINESS = [
    ("Barbadori", "Castellani"),
    ("Barbadori", "Ginori"),
    ("Barbadori", "Medici"),
    ("Barbadori", "Peruzzi"),
    ("Bischeri", "Guadagni"),
    ("Bischeri", "Lamberteschi"),
    ("Bischeri", "Peruzzi"),
    ("Castellani", "Lamberteschi"),
    ("Castellani", "Peruzzi"),
    ("Ginori", "Medici"),
    ("Guadagni", "Lamberteschi"),
    ("Lamberteschi", "Peruzzi"),
    ("Medici", "Pazzi"),
    ("Medici", "Salviati"),
    ("Medici", "Tornabuoni"),
]


def florentine_families(ties: str = "marriage") -> Graph:
    """
    Florentine families network.

    Marriage and business ties between 15 leading families of Renaissance Florence around 1430,
    from the data John Padgett collected to study the rise of the Medici. The Medici weren't the
    richest or the most powerful family, but they sat at the center of the marriage network,
    bridging families that had no ties to each other; the network is a classic example for
    betweenness centrality. The business ties (partnerships, loans and shared ownership) form a
    second, sparser network, and comparing the two is the usual exercise for multiplex analysis.

    Network Properties:

    - 15 nodes (families, labeled by name), the same in every version
    - Edges: 20 marriage ties, 15 business ties, or 27 for `"all"` (8 pairs have both)
    - Undirected, unweighted
    - The marriage network is connected (the isolated Pucci family is left out); in the business
      network, Acciaiuoli, Albizzi, Ridolfi and Strozzi have no ties

    Edge Attributes:

    - `rel`: the kind of tie, `"marriage"` or `"business"` (`"both"` for the 8 pairs with both
      when `ties="all"`)

    The nodes, their order and labels match NetworkX's `florentine_families_graph()`, and the
    marriage edges are its edges.

    Parameters
    ----------
    ties
        Which ties to include: `"marriage"` (the default and the classic network), `"business"`,
        or `"all"` for both, with one edge per pair of families.

    Returns
    -------
    Graph
        The Florentine families network

    See Also
    --------
    davis_southern_women : Another classic network of social ties, two-mode.
    karate_club : A classic network with a known split.
    Graph.betweenness_centrality : The Medici's betweenness, against the other families'.
    Graph.constraint : How few of the Medici's partners were tied to each other.

    Notes
    -----
    Padgett, J. F. and Ansell, C. K. (1993). Robust Action and the Rise of the Medici,
    1400-1434. *American Journal of Sociology*, 98(6), 1259-1319. The edges here follow
    Breiger, R. L. and Pattison, P. E. (1986). Cumulated social roles: The duality of persons
    and their algebras. *Social Networks*, 8(3), 215-256.

    Examples
    --------
    With `ties="all"`, the network holds both kinds of tie, one edge per pair of families, and
    `rel` says which kind it is:

    ```{python}
    import edgecase as ec

    families = ec.florentine_families(ties="all")
    print(
        families.count_nodes(), families.count_edges(), families.is_directed()
    )

    families.get_edge_df(labels=True).select("source", "target", "rel").head()
    ```

    The Medici's power came from marriage. Their betweenness in the marriage network is twice that
    of the next family, but in business they are second, just behind the Barbadori:

    ```{python}
    for ties in ["marriage", "business"]:
        graph = ec.florentine_families(ties=ties)
        scores = graph.betweenness_centrality(return_dict=True)
        top = sorted(scores, key=scores.get, reverse=True)[:2]
        names = [graph.get_label_from_id(n) for n in top]
        print(ties, names, [round(scores[n], 3) for n in top])
    ```

    Both networks together, with the edges colored by kind of tie:

    ```{python}
    families.plot(
        edge_color_by="rel", edge_width=3, edge_opacity=0.9, label_by="label",
        seed=1,
    )
    ```

    [Datasets](../user-guide/datasets.qmd#the-classic-networks) ranks the families by their
    betweenness in the marriage network.
    """
    if ties not in ("marriage", "business", "all"):
        raise ValueError(f"ties must be 'marriage', 'business' or 'all', not {ties!r}")
    families: list[str] = []
    for pair in _FLORENTINE_MARRIAGE:
        families.extend(f for f in pair if f not in families)

    pairs: dict[frozenset, tuple[str, str, str]] = {}
    for kind, edges in (("marriage", _FLORENTINE_MARRIAGE), ("business", _FLORENTINE_BUSINESS)):
        if ties in (kind, "all"):
            for u, v in edges:
                key = frozenset((u, v))
                pairs[key] = (*pairs[key][:2], "both") if key in pairs else (u, v, kind)
    edge_rows = [(u, v, None, {"rel": rel}) for u, v, rel in pairs.values()]

    code = "florentine_families()" if ties == "marriage" else f"florentine_families(ties={ties!r})"
    return _build_graph(
        [(f, f, {}) for f in families], edge_rows, False, False, "Florentine Families", code
    )


# Les Misérables coappearances as "character character weight", separated by commas and newlines
_LES_MISERABLES = """
Napoleon Myriel 1, MlleBaptistine Myriel 8, MmeMagloire Myriel 10
MmeMagloire MlleBaptistine 6, CountessDeLo Myriel 1, Geborand Myriel 1
Champtercier Myriel 1, Cravatte Myriel 1, Count Myriel 2, OldMan Myriel 1
Valjean Labarre 1, Valjean MmeMagloire 3, Valjean MlleBaptistine 3, Valjean Myriel 5
Marguerite Valjean 1, MmeDeR Valjean 1, Isabeau Valjean 1, Gervais Valjean 1
Listolier Tholomyes 4, Fameuil Tholomyes 4, Fameuil Listolier 4
Blacheville Tholomyes 4, Blacheville Listolier 4, Blacheville Fameuil 4
Favourite Tholomyes 3, Favourite Listolier 3, Favourite Fameuil 3
Favourite Blacheville 4, Dahlia Tholomyes 3, Dahlia Listolier 3, Dahlia Fameuil 3
Dahlia Blacheville 3, Dahlia Favourite 5, Zephine Tholomyes 3, Zephine Listolier 3
Zephine Fameuil 3, Zephine Blacheville 3, Zephine Favourite 4, Zephine Dahlia 4
Fantine Tholomyes 3, Fantine Listolier 3, Fantine Fameuil 3, Fantine Blacheville 3
Fantine Favourite 4, Fantine Dahlia 4, Fantine Zephine 4, Fantine Marguerite 2
Fantine Valjean 9, MmeThenardier Fantine 2, MmeThenardier Valjean 7
Thenardier MmeThenardier 13, Thenardier Fantine 1, Thenardier Valjean 12
Cosette MmeThenardier 4, Cosette Valjean 31, Cosette Tholomyes 1
Cosette Thenardier 1, Javert Valjean 17, Javert Fantine 5, Javert Thenardier 5
Javert MmeThenardier 1, Javert Cosette 1, Fauchelevent Valjean 8
Fauchelevent Javert 1, Bamatabois Fantine 1, Bamatabois Javert 1
Bamatabois Valjean 2, Perpetue Fantine 1, Simplice Perpetue 2, Simplice Valjean 3
Simplice Fantine 2, Simplice Javert 1, Scaufflaire Valjean 1, Woman1 Valjean 2
Woman1 Javert 1, Judge Valjean 3, Judge Bamatabois 2, Champmathieu Valjean 3
Champmathieu Judge 3, Champmathieu Bamatabois 2, Brevet Judge 2
Brevet Champmathieu 2, Brevet Valjean 2, Brevet Bamatabois 1, Chenildieu Judge 2
Chenildieu Champmathieu 2, Chenildieu Brevet 2, Chenildieu Valjean 2
Chenildieu Bamatabois 1, Cochepaille Judge 2, Cochepaille Champmathieu 2
Cochepaille Brevet 2, Cochepaille Chenildieu 2, Cochepaille Valjean 2
Cochepaille Bamatabois 1, Pontmercy Thenardier 1, Boulatruelle Thenardier 1
Eponine MmeThenardier 2, Eponine Thenardier 3, Anzelma Eponine 2
Anzelma Thenardier 2, Anzelma MmeThenardier 1, Woman2 Valjean 3, Woman2 Cosette 1
Woman2 Javert 1, MotherInnocent Fauchelevent 3, MotherInnocent Valjean 1
Gribier Fauchelevent 2, MmeBurgon Jondrette 1, Gavroche MmeBurgon 2
Gavroche Thenardier 1, Gavroche Javert 1, Gavroche Valjean 1, Gillenormand Cosette 3
Gillenormand Valjean 2, Magnon Gillenormand 1, Magnon MmeThenardier 1
MlleGillenormand Gillenormand 9, MlleGillenormand Cosette 2
MlleGillenormand Valjean 2, MmePontmercy MlleGillenormand 1, MmePontmercy Pontmercy 1
MlleVaubois MlleGillenormand 1, LtGillenormand MlleGillenormand 2
LtGillenormand Gillenormand 1, LtGillenormand Cosette 1, Marius MlleGillenormand 6
Marius Gillenormand 12, Marius Pontmercy 1, Marius LtGillenormand 1
Marius Cosette 21, Marius Valjean 19, Marius Tholomyes 1, Marius Thenardier 2
Marius Eponine 5, Marius Gavroche 4, BaronessT Gillenormand 1, BaronessT Marius 1
Mabeuf Marius 1, Mabeuf Eponine 1, Mabeuf Gavroche 1, Enjolras Marius 7
Enjolras Gavroche 7, Enjolras Javert 6, Enjolras Mabeuf 1, Enjolras Valjean 4
Combeferre Enjolras 15, Combeferre Marius 5, Combeferre Gavroche 6
Combeferre Mabeuf 2, Prouvaire Gavroche 1, Prouvaire Enjolras 4
Prouvaire Combeferre 2, Feuilly Gavroche 2, Feuilly Enjolras 6, Feuilly Prouvaire 2
Feuilly Combeferre 5, Feuilly Mabeuf 1, Feuilly Marius 1, Courfeyrac Marius 9
Courfeyrac Enjolras 17, Courfeyrac Combeferre 13, Courfeyrac Gavroche 7
Courfeyrac Mabeuf 2, Courfeyrac Eponine 1, Courfeyrac Feuilly 6
Courfeyrac Prouvaire 3, Bahorel Combeferre 5, Bahorel Gavroche 5
Bahorel Courfeyrac 6, Bahorel Mabeuf 2, Bahorel Enjolras 4, Bahorel Feuilly 3
Bahorel Prouvaire 2, Bahorel Marius 1, Bossuet Marius 5, Bossuet Courfeyrac 12
Bossuet Gavroche 5, Bossuet Bahorel 4, Bossuet Enjolras 10, Bossuet Feuilly 6
Bossuet Prouvaire 2, Bossuet Combeferre 9, Bossuet Mabeuf 1, Bossuet Valjean 1
Joly Bahorel 5, Joly Bossuet 7, Joly Gavroche 3, Joly Courfeyrac 5, Joly Enjolras 5
Joly Feuilly 5, Joly Prouvaire 2, Joly Combeferre 5, Joly Mabeuf 1, Joly Marius 2
Grantaire Bossuet 3, Grantaire Enjolras 3, Grantaire Combeferre 1
Grantaire Courfeyrac 2, Grantaire Joly 2, Grantaire Gavroche 1, Grantaire Bahorel 1
Grantaire Feuilly 1, Grantaire Prouvaire 1, MotherPlutarch Mabeuf 3
Gueulemer Thenardier 5, Gueulemer Valjean 1, Gueulemer MmeThenardier 1
Gueulemer Javert 1, Gueulemer Gavroche 1, Gueulemer Eponine 1, Babet Thenardier 6
Babet Gueulemer 6, Babet Valjean 1, Babet MmeThenardier 1, Babet Javert 2
Babet Gavroche 1, Babet Eponine 1, Claquesous Thenardier 4, Claquesous Babet 4
Claquesous Gueulemer 4, Claquesous Valjean 1, Claquesous MmeThenardier 1
Claquesous Javert 1, Claquesous Eponine 1, Claquesous Enjolras 1
Montparnasse Javert 1, Montparnasse Babet 2, Montparnasse Gueulemer 2
Montparnasse Claquesous 2, Montparnasse Valjean 1, Montparnasse Gavroche 1
Montparnasse Eponine 1, Montparnasse Thenardier 1, Toussaint Cosette 2
Toussaint Javert 1, Toussaint Valjean 1, Child1 Gavroche 2, Child2 Gavroche 2
Child2 Child1 3, Brujon Babet 3, Brujon Gueulemer 3, Brujon Thenardier 3
Brujon Gavroche 1, Brujon Eponine 1, Brujon Claquesous 1, Brujon Montparnasse 1
MmeHucheloup Bossuet 1, MmeHucheloup Joly 1, MmeHucheloup Grantaire 1
MmeHucheloup Bahorel 1, MmeHucheloup Courfeyrac 1, MmeHucheloup Gavroche 1
MmeHucheloup Enjolras 1
"""


def les_miserables() -> Graph:
    """
    Les Misérables character coappearance network.

    The characters of Victor Hugo's novel *Les Misérables*, joined when they appear together in
    a chapter, with the number of chapters they share as the edge weight. Compiled by Donald
    Knuth for the Stanford GraphBase, it's a standard example for weighted community detection
    and for drawing graphs: Valjean sits at the center, with clusters for the Thénardiers, the
    students of the ABC society and Fantine's circle.

    Network Properties:

    - 77 nodes (characters, labeled by name as in the Stanford GraphBase, e.g. `"Valjean"`)
    - 254 edges (coappearances)
    - Undirected, weighted (weights from 1 to 31)

    The nodes, their order, labels and weights match NetworkX's `les_miserables_graph()`.

    Returns
    -------
    Graph
        The Les Misérables coappearance network

    See Also
    --------
    dolphins : Another network whose communities tell a story.
    Graph.cmty_louvain : Find the storylines, with the weights.
    Graph.pagerank : Rank the characters by their coappearances.
    Graph.coreness : The tightly knit students at the barricade.

    Notes
    -----
    Knuth, D. E. (1993). *The Stanford GraphBase: A Platform for Combinatorial Computing*.
    Addison-Wesley.

    Examples
    --------
    Load the network. Its nodes carry only the characters' names, and the edge weights count the
    chapters two characters share. Cosette and Valjean share the most, 31:

    ```{python}
    import edgecase as ec
    import polars as pl

    les_mis = ec.les_miserables()
    print(les_mis.count_nodes(), les_mis.count_edges(), les_mis.is_weighted())

    (
        les_mis.get_edge_df(labels=True)
        .select("source", "target", "weight")
        .sort("weight", descending=True)
        .head(3)
    )
    ```

    Weighted Louvain finds the novel's storylines. Listing each community with its size and its
    best-connected character, the largest is Valjean's, then the students at the barricade with
    Gavroche, the Thénardiers and their gang, Fantine's circle, Bishop Myriel's household, and the
    six characters at the trial of Champmathieu:

    ```{python}
    les_mis.cmty_louvain()

    (
        les_mis.get_node_df()
        .sort("degree", descending=True)
        .group_by("cmty_louvain", maintain_order=True)
        .agg(
            pl.len().alias("characters"),
            pl.col("label").first().alias("lead"),
        )
    )
    ```

    Colored by community, with each edge as wide as the chapters it stands for:

    ```{python}
    les_mis.plot(
        color_by="cmty_louvain", edge_width_by="weight", label_by="label",
        seed=2,
    )
    ```

    [Datasets](../user-guide/datasets.qmd#the-classic-networks) draws the communities with the
    nodes sized by degree.
    """
    edges = []
    for entry in _LES_MISERABLES.replace("\n", ",").split(","):
        if entry.strip():
            u, v, weight = entry.split()
            edges.append((u, v, float(weight)))
    return _labeled_graph([], edges, True, "Les Misérables", "les_miserables()")


# The recorded extraction of A Christmas Carol, written by scripts/extract_christmas_carol.py
CHRISTMAS_CAROL_FILE = DATA_DIR / "christmas_carol.json.gz"


def _christmas_carol_data() -> dict:
    if not CHRISTMAS_CAROL_FILE.exists():
        raise FileNotFoundError(
            f"{CHRISTMAS_CAROL_FILE} isn't there; scripts/extract_christmas_carol.py builds it"
        )
    with gzip.open(CHRISTMAS_CAROL_FILE, "rt", encoding="utf-8") as f:
        return json.load(f)


def _merge_extraction(
    entities: list[tuple[str, str, Optional[str], str]],
    relationships: list[tuple[str, str, str, str, float]],
) -> tuple[dict[str, dict], dict[tuple[str, str], dict]]:
    """
    Merge the mentions of each entity and each relationship, as GraphRAG does.

    `entities` holds `(text_unit_id, title, type, description)` and `relationships`
    `(text_unit_id, source, target, description, weight)`, in the order they were extracted.
    An entity is merged by its title, with the type most of its mentions give (the first of
    them on a tie); a relationship by its pair of entities either way round, as the graph is
    undirected, keeping the first mention's direction and adding the weights up. A relationship
    whose source or target isn't an extracted entity is dropped, as GraphRAG drops it. The
    descriptions and text units are kept once each, in order.
    """
    merged: dict[str, dict] = {}
    for unit, title, kind, description in entities:
        entity = merged.setdefault(
            title, {"types": {}, "descriptions": [], "text_unit_ids": [], "frequency": 0}
        )
        if kind:
            entity["types"][kind] = entity["types"].get(kind, 0) + 1
        if description and description not in entity["descriptions"]:
            entity["descriptions"].append(description)
        if unit not in entity["text_unit_ids"]:
            entity["text_unit_ids"].append(unit)
        entity["frequency"] += 1
    for entity in merged.values():
        types = entity.pop("types")
        entity["type"] = max(types, key=types.get) if types else None

    pairs: dict[tuple[str, str], dict] = {}
    for unit, source, target, description, weight in relationships:
        if source not in merged or target not in merged:
            continue
        key = (target, source) if (target, source) in pairs else (source, target)
        pair = pairs.setdefault(key, {"descriptions": [], "text_unit_ids": [], "weight": 0.0})
        if description and description not in pair["descriptions"]:
            pair["descriptions"].append(description)
        if unit not in pair["text_unit_ids"]:
            pair["text_unit_ids"].append(unit)
        pair["weight"] += weight
    return merged, pairs


def _summary(descriptions: list[str], summaries: dict, key: Any) -> str:
    # GraphRAG summarizes only what has more than one description
    if len(descriptions) <= 1:
        return descriptions[0] if descriptions else ""
    return summaries[key]


def christmas_carol(text_units: bool = False) -> Graph:
    """
    A knowledge graph of Charles Dickens's *A Christmas Carol*, extracted as GraphRAG does.

    Microsoft GraphRAG's own tutorial indexes *A Christmas Carol*, and this graph was made the
    same way. The book was cut into text units of about 1,200 tokens, and a language model read
    each one with GraphRAG's extraction prompt, writing out the entities in it (people,
    organizations, places and events) and the relationships between them. Then each entity's
    mentions were merged into one node, and each relationship's into one edge, with the model
    summarizing their descriptions. The model was Anthropic's Claude Sonnet 5, and its output was
    recorded once, so loading the graph calls no model. `scripts/extract_christmas_carol.py` made
    it, and `scripts/christmas_carol/run.json` holds the run's settings.

    Network Properties:

    - 179 nodes (entities, labeled by name in capitals as GraphRAG writes them, e.g.
      `"SCROOGE"`): 104 people, 31 events, 31 places and 13 organizations
    - 377 edges (relationships)
    - Undirected, weighted (weights from 2 to 79)
    - 7 components: one of 170 nodes, one of 3, one of 2 and 4 isolated nodes

    The model didn't always name an entity the same way, and the graph keeps the names as they
    were written, as GraphRAG does: Scrooge is also `"EBENEZER SCROOGE"`, and his partner both
    `"MARLEY"` and `"JACOB MARLEY"`.

    The nodes have these attributes:

    - `type`: `"PERSON"`, `"ORGANIZATION"`, `"GEO"` or `"EVENT"`, as most of its mentions gave
      it;
    - `description`: the model's summary of what the text units say about it;
    - `descriptions`: those descriptions, in the order of the book;
    - `text_unit_ids`: the text units it was found in;
    - `frequency`: the number of times it was extracted.

    The edges are the relationships, undirected. An edge's `weight` is the sum of the strengths
    the model gave it each time it was found (from 1 to 10), and its `description`,
    `descriptions` and `text_unit_ids` are as for a node.

    `christmas_carol_extraction()` gives the extraction before it was merged.

    Parameters
    ----------
    text_units
        Whether each text unit is a node too, of type `TextUnit`, labeled with its ID (`"c01"`
        and on) and holding its `text` and `stave`, with a `MENTIONS` edge to each entity found
        in it, as `from_graphrag(text_units=True)` reads them. Default is `False`.

    Returns
    -------
    Graph
        The knowledge graph of *A Christmas Carol*

    See Also
    --------
    christmas_carol_extraction : The extraction, chunk by chunk, before it was merged.
    from_graphrag : Read a knowledge graph that GraphRAG made.
    Graph.to_context : Write the graph as text for a language model's prompt.
    Graph.cmty_leiden_hierarchical : GraphRAG's hierarchy of communities.

    Notes
    -----
    Dickens, C. (1843). *A Christmas Carol in Prose; Being a Ghost Story of Christmas*. Chapman &
    Hall. The text is Project Gutenberg's eBook #46.

    Edge, D., Trinh, H., Cheng, N., Bradley, J., Chao, A., Mody, A., Truitt, S., Metropolitansky,
    D., Ness, R. O., and Larson, J. (2024). From local to global: A graph RAG approach to
    query-focused summarization. *arXiv:2404.16130*.

    Examples
    --------
    Load the graph. Most of its entities are people, then the events and places of the story:

    ```{python}
    import edgecase as ec
    import polars as pl

    carol = ec.christmas_carol()
    print(carol.count_nodes(), carol.count_edges(), carol.is_weighted())

    carol.get_node_df().group_by("type").len().sort("len", "type", descending=[True, False])
    ```

    Scrooge is in the story from its first page to its last, and in the graph he's linked to
    115 of the other entities, five times as many as Bob Cratchit. His `frequency` counts the 41
    times the model extracted him:

    ```{python}
    (
        carol.get_node_df()
        .sort("degree", "label", descending=[True, False])
        .select("label", "type", "degree", "frequency")
        .head(5)
    )
    ```

    With `text_units=True`, the 38 text units are nodes too, each linked to the entities found
    in it. Following Tiny Tim's links back to their text units places him in the book: four in
    stave 3, where the Ghost of Christmas Present shows Scrooge the Cratchits' Christmas, two in
    stave 4, the future in which Tiny Tim has died, and two in stave 5, once Scrooge has changed:

    ```{python}
    with_units = ec.christmas_carol(text_units=True)
    print(with_units.count_nodes(), with_units.count_edges())

    staves = with_units.get_node_df().filter(type="TextUnit").select("label", "stave")
    (
        with_units.get_edge_df(labels=True)
        .filter(rel="MENTIONS", target="TINY TIM")
        .join(staves, left_on="source", right_on="label")
        .group_by("stave")
        .agg(pl.col("source").sort().str.join(", ").alias("text_units"))
        .sort("stave")
    )
    ```

    `christmas_carol_extraction()` has what each of those text units says about him.

    Colored by type and sized by degree, the graph has Scrooge at its center, with the Cratchits
    to one side and Fezziwig's Christmas party, from Scrooge's past, to the other:

    ```{python}
    carol.plot(
        color_by="type", size_by="degree", label_by="label", max_labels=8,
        seed=1,
    )
    ```

    [Datasets](../user-guide/datasets.qmd#a-knowledge-graph) compares the graph with the
    extraction it was merged from, and
    [Knowledge graphs and GraphRAG](../user-guide/knowledge-graphs.qmd) builds and searches graphs
    like it.
    """
    data = _christmas_carol_data()
    merged, pairs = _merge_extraction(
        [tuple(row) for row in data["entities"]],
        [tuple(row) for row in data["relationships"]],
    )
    entity_summaries = dict(data["summaries"]["entities"])
    pair_summaries = {(a, b): text for a, b, text in data["summaries"]["relationships"]}

    nodes = []
    for title, entity in merged.items():
        attrs = {
            "type": entity["type"],
            "description": _summary(entity["descriptions"], entity_summaries, title),
            "descriptions": entity["descriptions"],
            "text_unit_ids": entity["text_unit_ids"],
            "frequency": entity["frequency"],
        }
        nodes.append((title, title, attrs))
    edges = []
    for (source, target), pair in pairs.items():
        attrs = {
            "description": _summary(pair["descriptions"], pair_summaries, (source, target)),
            "descriptions": pair["descriptions"],
            "text_unit_ids": pair["text_unit_ids"],
        }
        edges.append((source, target, pair["weight"], attrs))

    if text_units:
        for unit in data["text_units"]:
            attrs = {"type": "TextUnit", "text": unit["text"], "stave": unit["stave"]}
            nodes.append((unit["id"], unit["id"], attrs))
        for unit in data["text_units"]:
            edges.extend(
                (unit["id"], title, None, {"rel": "MENTIONS"})
                for title, entity in merged.items()
                if unit["id"] in entity["text_unit_ids"]
            )
    code = "christmas_carol(text_units=True)" if text_units else "christmas_carol()"
    return _build_graph(nodes, edges, False, True, "A Christmas Carol", code)


def christmas_carol_extraction() -> dict[str, pl.DataFrame]:
    """
    The extraction that `christmas_carol()` is merged from, text unit by text unit.

    A language model read *A Christmas Carol* a text unit (a chunk of about 1,200 tokens) at a
    time, with Microsoft GraphRAG's extraction prompt, and wrote out the entities and the
    relationships it found. These are its records as GraphRAG parses them, before any merging:
    an entity found in twenty text units has twenty rows here, each with what that text unit
    says about it. They're the raw material of a knowledge graph, for building one with
    `from_triples()` or `Graph.upsert_nodes()` and for finding the duplicates the model wrote
    (`"SCROOGE"` and `"EBENEZER SCROOGE"`) with `Graph.find_duplicate_nodes()`.

    The three tables:

    - `text_units`: `id` (`"c01"` and on), `stave` (the book's five chapters are staves, as of
      a carol), and `text`;
    - `entities`: `text_unit_id`, `title` (the name, in capitals), `type` and `description`;
    - `relationships`: `text_unit_id`, `source`, `target`, `description` and `weight` (the
      strength the model gave it, from 1 to 10).

    GraphRAG drops a relationship that names an entity no text unit extracted, and so does
    `christmas_carol()`, but every relationship here names entities that were extracted.

    Returns
    -------
    dict[str, polars.DataFrame]
        The `text_units`, `entities` and `relationships` tables, in the order of the book

    See Also
    --------
    christmas_carol : The knowledge graph merged from these tables.
    from_triples : Build a graph from (subject, predicate, object) rows.
    Graph.upsert_nodes : Add entities, merging those already there.
    Graph.find_duplicate_nodes : Find entities that are probably the same.

    Examples
    --------
    Load the tables. The book is in 38 text units, and the model found 328 entities and 491
    relationships in them. The first text unit opens the book:

    ```{python}
    import edgecase as ec

    extraction = ec.christmas_carol_extraction()
    print({name: table.height for name, table in extraction.items()})

    text_units = extraction["text_units"]
    print(text_units["text"][0][:31])
    text_units.group_by("stave").len().sort("stave")
    ```

    An entity has a row for each text unit it was found in, with what that text unit says about
    it. Tiny Tim's eight, with their staves, tell his story: the frail boy at the Cratchits'
    Christmas in stave 3, the son who has died in the future of stave 4, and in stave 5 the boy
    who survives, with Scrooge as a second father:

    ```{python}
    tiny_tim = (
        extraction["entities"]
        .filter(title="TINY TIM")
        .join(text_units.select("id", "stave"), left_on="text_unit_id", right_on="id")
    )
    for stave, description in tiny_tim.select("stave", "description").rows():
        print(stave, description)
    ```

    Merged by title, the 328 rows are the 179 nodes of `christmas_carol()`, and the rows of an
    entity are its `frequency` there. Scrooge has the most rows by far:

    ```{python}
    entities = extraction["entities"]
    print(entities["title"].n_unique(), ec.christmas_carol().count_nodes())

    (
        entities.group_by("title")
        .len()
        .sort("len", "title", descending=[True, False])
        .head(5)
    )
    ```
    """
    data = _christmas_carol_data()
    return {
        "text_units": pl.DataFrame(
            data["text_units"],
            schema={"id": pl.String, "stave": pl.Int64, "text": pl.String},
        ),
        "entities": pl.DataFrame(
            data["entities"],
            schema={
                "text_unit_id": pl.String,
                "title": pl.String,
                "type": pl.String,
                "description": pl.String,
            },
            orient="row",
        ),
        "relationships": pl.DataFrame(
            data["relationships"],
            schema={
                "text_unit_id": pl.String,
                "source": pl.String,
                "target": pl.String,
                "description": pl.String,
                "weight": pl.Float64,
            },
            orient="row",
        ),
    }


OSSIE_DIR = DATA_DIR / "ossie"

# The Ossie documents that ship with the package, by the names ossie_example() takes
_OSSIE_EXAMPLES = {
    "flights.ontology": "flights.ontology.yaml",
    "flights.mapping": "flights.mapping.yaml",
    "flights.semantic_model": "flights.semantic_model.yaml",
}


def ossie_example(name: str) -> Path:
    """
    The path of an Apache Ossie example document that ships with EdgeCase.

    Apache Ossie's flights example is an ontology of flights into and out of airports, a
    semantic model of six tables, and a mapping from the tables to the ontology. EdgeCase ships
    the three documents unchanged, with Ossie's license (Apache 2.0) and notice, and
    `flights_tables()` makes tables for them: the example has none.

    The mapping names the other two by paths relative to its own, so `materialize()` given the
    mapping's path follows them.

    Parameters
    ----------
    name
        The document: `"flights.ontology"`, `"flights.mapping"` or `"flights.semantic_model"`.

    Returns
    -------
    pathlib.Path
        The path of the document, a YAML file

    Raises
    ------
    ValueError
        If `name` isn't one of the documents.

    See Also
    --------
    flights_tables : Tables for the flights example to read.
    read_ossie : Read and check an Ossie document.
    materialize : Build the instance graph of an ontology from tables.
    Graph.validate : Check a graph against an ontology.

    Examples
    --------
    Read the ontology. Its 44 concepts are the value types and entity types of flights, with
    the rules their values must keep, such as that every airport has a latitude:

    ```{python}
    import edgecase as ec

    path = ec.ossie_example("flights.ontology")
    print(path.name)

    ontology = ec.read_ossie(path)
    print(ontology["name"], len(ontology["concepts"]))
    airport = next(c for c in ontology["concepts"] if c["name"] == "Airport")
    print(airport["identify_by"], airport["requires"])
    ```

    The mapping reads the tables of the semantic model into the ontology's concepts. Given
    tables, `materialize()` builds the graph of the airports, the routes between them and the
    flights along them:

    ```{python}
    graph = ec.materialize(ec.ossie_example("flights.mapping"), ec.flights_tables())
    print(graph.count_nodes(), graph.count_edges())
    ```
    """
    if name not in _OSSIE_EXAMPLES:
        listed = ", ".join(repr(n) for n in _OSSIE_EXAMPLES)
        raise ValueError(f"{name!r} isn't an Ossie example that ships with EdgeCase: {listed}")
    return OSSIE_DIR / _OSSIE_EXAMPLES[name]


GO_DIR = DATA_DIR / "go"


def go_slim() -> Graph:
    """
    The generic GO slim, the broad terms of the Gene Ontology, as a graph of its terms.

    A GO slim is a cut-down version of the Gene Ontology, a hundred or so broad terms that
    between them cover most of it, for a summary of what a set of genes does. The generic GO
    slim, the Gene Ontology Consortium's `goslim_generic`, isn't for any one species: it has
    140 terms, 72 of biological process, 40 of molecular function and 28 of cellular component.
    EdgeCase ships its OBO file of the release of 2026-07-26, unchanged, under the Gene
    Ontology's license (CC BY 4.0), and `go_slim()` reads it with `from_obo()`: a node for each
    term, labeled by its ID, with its name, namespace, definition and the rest of its tags, and
    an edge for each `is_a` and relationship between two of them.

    `Graph.map_to_slim()` takes the graph as its `slim=`, to map annotations to the terms of the
    whole Gene Ontology to the slim's. The whole Gene Ontology isn't shipped: it's
    `go-basic.obo` at <https://current.geneontology.org/ontology/go-basic.obo>, whose terms
    carry their subset tags, so that `slim="goslim_generic"` names the same terms.

    Returns
    -------
    Graph
        A directed graph of the slim's 140 terms, an edge from each to each more general one.

    See Also
    --------
    Graph.map_to_slim : Map annotations to the terms of a slim of an ontology.
    Graph.term_enrichment : Find the terms that a study set of items is enriched in.
    from_obo : Create a graph of an OBO ontology's terms.

    Notes
    -----
    The Gene Ontology Consortium's GO slims are at
    <https://current.geneontology.org/ontology/subsets/>; `goslim_generic.obo` is the one
    shipped, attributed to the Gene Ontology Consortium (<https://geneontology.org>) and
    licensed under CC BY 4.0 (<https://creativecommons.org/licenses/by/4.0/>). Ashburner et al.
    (2000), "Gene Ontology: tool for the unification of biology", *Nature Genetics* 25:25-29,
    and the Gene Ontology Consortium (2023), "The Gene Ontology knowledgebase in 2023",
    *Genetics* 224(1):iyad031, are the papers to cite.

    Examples
    --------
    The slim's terms of each of the Gene Ontology's three ontologies:

    ```{python}
    import edgecase as ec
    import polars as pl

    slim = ec.go_slim()

    slim.get_node_df().group_by("namespace", maintain_order=True).len()
    ```

    A few of its terms of biological process:

    ```{python}
    (
        slim.get_node_df()
        .filter(pl.col("namespace") == "biological_process")
        .select("label", "name")
        .head()
    )
    ```
    """
    from edgecase.obo import from_obo

    return from_obo(GO_DIR / "goslim_generic.obo.gz")


# The airports of flights_tables(): IATA code, name, city, state, market, latitude, longitude
_AIRPORTS = [
    ("ATL", "Hartsfield-Jackson Atlanta International", "Atlanta", "GA", "Atlanta, GA",
     33.6407, -84.4277),
    ("BOS", "Boston Logan International", "Boston", "MA", "Boston, MA", 42.3656, -71.0096),
    ("CLT", "Charlotte Douglas International", "Charlotte", "NC", "Charlotte, NC",
     35.2144, -80.9473),
    ("DAL", "Dallas Love Field", "Dallas", "TX", "Dallas/Fort Worth, TX", 32.8471, -96.8518),
    ("DCA", "Ronald Reagan Washington National", "Arlington", "VA", "Washington, DC",
     38.8512, -77.0402),
    ("DEN", "Denver International", "Denver", "CO", "Denver, CO", 39.8561, -104.6737),
    ("DFW", "Dallas/Fort Worth International", "Dallas", "TX", "Dallas/Fort Worth, TX",
     32.8998, -97.0403),
    ("DTW", "Detroit Metropolitan Wayne County", "Detroit", "MI", "Detroit, MI",
     42.2162, -83.3554),
    ("IAD", "Washington Dulles International", "Dulles", "VA", "Washington, DC",
     38.9531, -77.4565),
    ("JFK", "John F. Kennedy International", "New York", "NY", "New York City, NY",
     40.6413, -73.7781),
    ("LAS", "Harry Reid International", "Las Vegas", "NV", "Las Vegas, NV", 36.0840, -115.1537),
    ("LAX", "Los Angeles International", "Los Angeles", "CA", "Los Angeles, CA",
     33.9416, -118.4085),
    ("LGA", "LaGuardia", "New York", "NY", "New York City, NY", 40.7769, -73.8740),
    ("MCO", "Orlando International", "Orlando", "FL", "Orlando, FL", 28.4312, -81.3081),
    ("MDW", "Chicago Midway International", "Chicago", "IL", "Chicago, IL", 41.7868, -87.7522),
    ("MIA", "Miami International", "Miami", "FL", "Miami, FL", 25.7959, -80.2870),
    ("MSP", "Minneapolis-Saint Paul International", "Minneapolis", "MN", "Minneapolis, MN",
     44.8848, -93.2223),
    ("ORD", "O'Hare International", "Chicago", "IL", "Chicago, IL", 41.9742, -87.9073),
    ("PHX", "Phoenix Sky Harbor International", "Phoenix", "AZ", "Phoenix, AZ",
     33.4352, -112.0101),
    ("SAN", "San Diego International", "San Diego", "CA", "San Diego, CA", 32.7338, -117.1933),
    ("SEA", "Seattle-Tacoma International", "Seattle", "WA", "Seattle, WA", 47.4502, -122.3088),
    ("SFO", "San Francisco International", "San Francisco", "CA", "San Francisco, CA",
     37.6213, -122.3790),
]

_STATES = {
    "AZ": "Arizona",
    "CA": "California",
    "CO": "Colorado",
    "FL": "Florida",
    "GA": "Georgia",
    "IL": "Illinois",
    "MA": "Massachusetts",
    "MI": "Michigan",
    "MN": "Minnesota",
    "NC": "North Carolina",
    "NV": "Nevada",
    "NY": "New York",
    "TX": "Texas",
    "VA": "Virginia",
    "WA": "Washington",
}

_CARRIERS = [
    ("AA", "American Airlines"),
    ("AS", "Alaska Airlines"),
    ("B6", "JetBlue Airways"),
    ("DL", "Delta Air Lines"),
    ("UA", "United Airlines"),
    ("WN", "Southwest Airlines"),
]

# The models of flights_tables(): manufacturer, model, seats and capacity (pounds)
_MODELS = [
    ("Airbus", "A220-300", 130, 33000),
    ("Airbus", "A320", 150, 40000),
    ("Airbus", "A321", 190, 48000),
    ("Boeing", "737-800", 172, 44000),
    ("Boeing", "737 MAX 8", 172, 45000),
    ("Boeing", "787-9", 290, 115000),
    ("Embraer", "E175", 76, 22000),
]

# The cancelation codes, as the US Bureau of Transportation Statistics gives them (carrier,
# weather, the national air system and security), with how often each is the reason
_CANCELATIONS = (["A"] * 3) + (["B"] * 4) + (["C"] * 2) + ["D"]


def _miles(a: tuple, b: tuple) -> int:
    """The great-circle distance between two airports, in whole statute miles."""
    import math

    lat1, lon1, lat2, lon2 = map(math.radians, (a[5], a[6], b[5], b[6]))
    h = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return round(2 * 3958.8 * math.asin(math.sqrt(h)))


def flights_tables(flights: int = 500, seed: int = 0) -> dict[str, pl.DataFrame]:
    """
    Tables for Apache Ossie's flights example to map, generated at random.

    Ossie's flights example (see `ossie_example()`) is an ontology of flights, the aircraft that
    fly them and the routes between airports, a semantic model of six tables and a mapping from
    the tables to the ontology, but it comes with no data. These are tables for it, made up with
    a seeded random number generator, so that the same `flights=` and `seed=` give the same
    tables. The 22 airports are real US airports, in their real places, and the six carriers are
    real US airlines, but the aircraft, the routes and the flights are made up.

    The tables are keyed by the semantic model's dataset names, and their columns are its field
    names:

    - `AIRPORT`: `code`, `name`, `city_nm`, `state_code`, `state_nm`, `market_nm` (the area an
      airport serves, as the US Bureau of Transportation Statistics names them, so that both of
      Chicago's are in `"Chicago, IL"`), `latitude` and `longitude`;
    - `RUNWAY`: `airport_code`, `designator` (`"09L/27R"`), `length` in feet and `shape`, a
      polygon as well-known text;
    - `CARRIER`: `code` and `name`;
    - `AIRCRAFT`: `tail_nr`, `serial_nr`, `name`, `nr_seats`, `carrier_code`, `manufacturer`,
      `model`, `year` and `capacity` in pounds;
    - `ROUTE`: `id` (`"ATL -> DCA"`), `orig_airport_code`, `dest_airport_code`, `distance` in
      miles, `dist_grp` (the distance in groups of 250 miles, from 1 to 10) and `name`;
    - `FLIGHT`: a row a flight, in January 2026, with `id`, `nr`, `carrier_code`, `tail_nr`,
      `route_id`, `date`, the times `scheduled_departure`, `scheduled_arrival`, `departure`,
      `arrival`, `wheels_off` and `wheels_on`, the delays `dep_delay` and `arr_delay` in
      minutes (negative for early), the durations `scheduled_duration`, `duration` and
      `air_time` in minutes, `distance`, `cancelled` with its `cancel_code`, and `diverted`.

    About one flight in 70 is canceled, and has none of the times it would have flown at, and
    one in 400 is diverted, and has no arrival. The semantic model's `AIRPORT.opened` isn't a
    column, since the mapping doesn't read it.

    Parameters
    ----------
    flights
        The number of flights. The fleet grows with them, an aircraft for every 40 flights (and
        6 at the least), and so do the routes, one for every 10 flights (from 20 up to all 462
        pairs of the airports).
    seed
        The seed of the random number generator.

    Returns
    -------
    dict[str, polars.DataFrame]
        The six tables, keyed by dataset name

    Raises
    ------
    ValueError
        If `flights=` isn't a non-negative integer.
    TypeError
        If `seed=` isn't an integer.

    See Also
    --------
    ossie_example : The documents of Ossie's flights example.
    materialize : Build the instance graph of an ontology from tables.
    Graph.validate : Check a graph against an ontology.

    Examples
    --------
    Make the tables. The 500 flights fly 50 routes, between the 22 airports, in 12 aircraft:

    ```{python}
    import edgecase as ec
    import polars as pl

    tables = ec.flights_tables()
    print({name: table.height for name, table in tables.items()})

    tables["FLIGHT"].select("id", "nr", "route_id", "scheduled_departure", "dep_delay").head()
    ```

    The delays are those of an airline's month: most flights leave on time or a few minutes
    early, some up to three-quarters of an hour late, and a few hours late. These are the
    carriers' average delays at departure, in minutes:

    ```{python}
    (
        tables["FLIGHT"]
        .group_by("carrier_code")
        .agg(flights=pl.len(), mean_delay=pl.col("dep_delay").mean().round(1))
        .sort("carrier_code")
    )
    ```

    The mapping of Ossie's flights example reads the tables into the concepts of its ontology.
    Each node of the graph that `materialize()` builds is an instance of one, and the most of
    them are flights:

    ```{python}
    graph = ec.materialize(ec.ossie_example("flights.mapping"), tables)

    (
        graph.get_node_df()
        .group_by(concept=pl.col("type").list.first())
        .len()
        .sort("len", "concept", descending=[True, False])
    )
    ```

    Other sizes and seeds give other tables. With 5,000 flights, every one of the 462 pairs of
    airports is a route:

    ```{python}
    print(ec.flights_tables(5_000, seed=1)["ROUTE"].height)
    ```
    """
    import datetime as dt
    import random

    if isinstance(flights, bool) or not isinstance(flights, int) or flights < 0:
        raise ValueError(f"flights= must be a non-negative integer; got {flights!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed= must be an integer; got {type(seed).__name__}")
    rng = random.Random(seed)

    airport = pl.DataFrame(
        [
            (code, name, city, state, _STATES[state], market, lat, lon)
            for code, name, city, state, market, lat, lon in _AIRPORTS
        ],
        schema={
            "code": pl.String,
            "name": pl.String,
            "city_nm": pl.String,
            "state_code": pl.String,
            "state_nm": pl.String,
            "market_nm": pl.String,
            "latitude": pl.Float64,
            "longitude": pl.Float64,
        },
        orient="row",
    )

    # Two to four runways an airport: parallel ones on a main heading (named L, C and R, which
    # swap at the far end), and maybe a crosswind one
    runways = []
    for code, *_, lat, lon in _AIRPORTS:
        heading = rng.randint(1, 18)
        parallel = rng.randint(1, 3)
        sides = {1: [""], 2: ["L", "R"], 3: ["L", "C", "R"]}[parallel]
        strips = [(heading, side, offset) for offset, side in enumerate(sides)]
        if parallel == 1 or rng.random() < 0.5:
            strips.append(((heading + 8) % 18 + 1, "", parallel + 1))
        for end, side, offset in strips:
            far = {"L": "R", "R": "L"}.get(side, side)
            length = rng.randrange(7000, 13001, 100)
            runways.append(
                (
                    code,
                    f"{end:02d}{side}/{end + 18:02d}{far}",
                    length,
                    _runway_shape(lat, lon, end, length, offset),
                )
            )
    runway = pl.DataFrame(
        runways,
        schema={
            "airport_code": pl.String,
            "designator": pl.String,
            "length": pl.Int64,
            "shape": pl.String,
        },
        orient="row",
    )

    carrier = pl.DataFrame(_CARRIERS, schema={"code": pl.String, "name": pl.String}, orient="row")

    # A fleet a fortieth the size of the flights (six at the least), each aircraft flying for
    # one carrier
    fleets: dict[str, list[str]] = {code: [] for code, _ in _CARRIERS}
    aircraft_rows = []
    for i in range(max(6, flights // 40)):
        code = _CARRIERS[i % len(_CARRIERS)][0] if i < len(_CARRIERS) else rng.choice(_CARRIERS)[0]
        manufacturer, model, seats, capacity = rng.choice(_MODELS)
        tail = f"N{100 + i}{code[0]}{chr(65 + i % 26)}"
        fleets[code].append(tail)
        aircraft_rows.append(
            (
                tail,
                f"{manufacturer[0]}{10000 + i}",
                f"Ship {i + 1:04d}",
                seats,
                code,
                manufacturer,
                model,
                str(rng.randint(2000, 2025)),
                capacity,
            )
        )
    aircraft = pl.DataFrame(
        aircraft_rows,
        schema={
            "tail_nr": pl.String,
            "serial_nr": pl.String,
            "name": pl.String,
            "nr_seats": pl.Int64,
            "carrier_code": pl.String,
            "manufacturer": pl.String,
            "model": pl.String,
            "year": pl.String,
            "capacity": pl.Int64,
        },
        orient="row",
    )

    # Routes between pairs of airports (a tenth as many as the flights, twenty at the least),
    # each flown by one or two carriers under a flight number of its own
    pairs = [(a, b) for a in _AIRPORTS for b in _AIRPORTS if a is not b]
    chosen = rng.sample(pairs, min(len(pairs), max(20, flights // 10)))
    route_rows, services = [], []
    used: set[str] = set()
    for a, b in chosen:
        miles = _miles(a, b)
        route_id = f"{a[0]} -> {b[0]}"
        route_rows.append(
            (route_id, a[0], b[0], miles, min(10, miles // 250 + 1), f"{a[2]} to {b[2]}")
        )
        for code in rng.sample([c for c, _ in _CARRIERS], rng.randint(1, 2)):
            number = f"{code}{rng.randint(1, 9999)}"
            while number in used:
                number = f"{code}{rng.randint(1, 9999)}"
            used.add(number)
            services.append((route_id, miles, code, number))
    route = pl.DataFrame(
        route_rows,
        schema={
            "id": pl.String,
            "orig_airport_code": pl.String,
            "dest_airport_code": pl.String,
            "distance": pl.Int64,
            "dist_grp": pl.Int64,
            "name": pl.String,
        },
        orient="row",
    )

    # The flights of January 2026: a service a flight, its scheduled times on a day of the month,
    # its delays, and now and then a cancelation or a diversion
    columns: dict[str, list] = {name: [] for name in _FLIGHT_SCHEMA}
    minute = dt.timedelta(minutes=1)
    for i in range(flights):
        route_id, miles, code, number = rng.choice(services)
        day = dt.date(2026, 1, rng.randint(1, 31))
        scheduled_departure = dt.datetime(
            day.year, day.month, day.day, rng.randint(6, 21), rng.randrange(0, 60, 5)
        )
        scheduled_duration = round(miles / 8 + 30)
        scheduled_arrival = scheduled_departure + scheduled_duration * minute
        roll = rng.random()
        cancelled, diverted = roll < 0.015, 0.015 <= roll < 0.0175
        cancel_code = rng.choice(_CANCELATIONS) if cancelled else None
        dep_delay = arr_delay = departure = arrival = None
        wheels_off = wheels_on = air_time = duration = None
        if not cancelled:
            spread = rng.random()
            # Most flights leave on time or early, some late, and a few very late
            if spread < 0.6:
                dep_delay = rng.randint(-10, 0)
            elif spread < 0.9:
                dep_delay = rng.randint(1, 45)
            else:
                dep_delay = rng.randint(46, 240)
            departure = scheduled_departure + dep_delay * minute
            wheels_off = departure + rng.randint(10, 25) * minute
            if not diverted:
                # The time in the air and the time taxiing in, about the half hour the
                # schedule allows for taxiing at both ends
                air_time = max(15, round(miles / 8) + rng.randint(-10, 10))
                wheels_on = wheels_off + air_time * minute
                arrival = wheels_on + rng.randint(5, 15) * minute
                arr_delay = (arrival - scheduled_arrival) // minute
                duration = (arrival - departure) // minute
        row = (
            f"{i + 1:07d}",
            number,
            code,
            rng.choice(fleets[code]),
            route_id,
            day,
            scheduled_departure,
            scheduled_arrival,
            scheduled_duration,
            departure,
            arrival,
            wheels_off,
            wheels_on,
            dep_delay,
            arr_delay,
            air_time,
            duration,
            miles,
            cancelled,
            cancel_code,
            diverted,
        )
        for name, value in zip(_FLIGHT_SCHEMA, row):
            columns[name].append(value)
    flight = pl.DataFrame(columns, schema=_FLIGHT_SCHEMA)

    return {
        "RUNWAY": runway,
        "AIRCRAFT": aircraft,
        "AIRPORT": airport,
        "FLIGHT": flight,
        "CARRIER": carrier,
        "ROUTE": route,
    }


_FLIGHT_SCHEMA = {
    "id": pl.String,
    "nr": pl.String,
    "carrier_code": pl.String,
    "tail_nr": pl.String,
    "route_id": pl.String,
    "date": pl.Date,
    "scheduled_departure": pl.Datetime("us"),
    "scheduled_arrival": pl.Datetime("us"),
    "scheduled_duration": pl.Int64,
    "departure": pl.Datetime("us"),
    "arrival": pl.Datetime("us"),
    "wheels_off": pl.Datetime("us"),
    "wheels_on": pl.Datetime("us"),
    "dep_delay": pl.Int64,
    "arr_delay": pl.Int64,
    "air_time": pl.Int64,
    "duration": pl.Int64,
    "distance": pl.Int64,
    "cancelled": pl.Boolean,
    "cancel_code": pl.String,
    "diverted": pl.Boolean,
}


def _runway_shape(lat: float, lon: float, end: int, length: int, offset: int) -> str:
    """A runway as a polygon of four corners (longitude, then latitude), a long rectangle on the
    runway's heading near its airport's center, side by side with the airport's others."""
    import math

    heading = math.radians(end * 10)
    half = length / 2 / 364000  # feet to degrees of latitude
    width = 150 / 364000
    across = offset * 1500 / 364000
    scale = 1 / math.cos(math.radians(lat))
    dy, dx = math.cos(heading), math.sin(heading)
    corners = []
    for along, side in ((-half, -width), (half, -width), (half, width), (-half, width)):
        y = lat + along * dy - (side + across) * dx
        x = lon + (along * dx + (side + across) * dy) * scale
        corners.append(f"{x:.5f} {y:.5f}")
    return f"POLYGON(({', '.join(corners + corners[:1])}))"
def web_google() -> Graph:
    """
    Google web graph.

    The web pages and the hyperlinks between them that Google released in 2002 for the Google
    Programming Contest, a common benchmark for PageRank. Each node is a page and each arc a link
    from one page to another. The pages are numbered, without their addresses.

    Network Properties:

    - 875,713 nodes (pages)
    - 5,105,039 arcs (hyperlinks)
    - Directed, unweighted
    - Average degree: 11.66, in and out together
    - 2,746 weak components, the largest with 855,802 pages (98%)

    The graph isn't bundled with the package. The first call downloads it and caches it in
    `~/.cache/edgecase/datasets/`, and later calls read it from there (see `load_dataset()`).

    Returns
    -------
    Graph
        The Google web graph

    See Also
    --------
    Graph.pagerank : Rank the pages by the links into them.
    Graph.strongly_connected_components : The pages that can all reach each other.

    Notes
    -----
    Leskovec, J., Lang, K., Dasgupta, A. and Mahoney, M. (2009). Community structure in large
    networks: natural cluster sizes and the absence of large well-defined clusters. *Internet
    Mathematics*, 6(1), 29-123.

    Examples
    --------
    The examples aren't run here, as the graph is downloaded. Reading it takes about a second and
    under 1 GB of memory:

    ```python
    import edgecase as ec

    web = ec.web_google()
    web.count_nodes(), web.count_edges(), web.is_directed()
    # (875713, 5105039, True)
    ```

    PageRank, which takes a few seconds, stores each page's rank on the nodes. A few pages hold
    much of it: the top 1%, 8,757 pages, hold 27% of the rank, which sums to 1:

    ```python
    ranked = web.pagerank().get_node_df().sort("pagerank", descending=True)
    top = ranked["pagerank"].head(web.count_nodes() // 100)
    round(top.sum(), 2)
    # 0.27
    ```

    Each page passes its rank on in shares along its links, so the order isn't that of the links
    in. The page with the most, 6,326, ranks fourth, and the page ranked second has 4,219:

    ```python
    in_links = [web.get_in_degree(n) for n in ranked["id"]]
    in_links[:5], max(in_links)
    # ([5354, 4219, 4731, 6326, 4010], 6326)
    ```

    Just under half the pages, 434,818, can all reach each other along the links, and 98% are in
    one weak component. Under a third of the links, 31%, are returned:

    ```python
    strong = max(web.strongly_connected_components(), key=len)
    weak = max(web.weakly_connected_components(), key=len)
    len(strong), len(weak), round(web.reciprocity(), 2)
    # (434818, 855802, 0.31)
    ```

    [Datasets](../user-guide/datasets.qmd#very-large-networks) describes the networks that are
    downloaded.
    """
    return load_dataset("web_google")


# Teams of the 2000 Division I-A season, each with its conference (numbered as in the source file)
_FOOTBALL_TEAMS = """
BrighamYoung 7, FloridaState 0, Iowa 2, KansasState 3, NewMexico 7, TexasTech 3, PennState 2,
SouthernCalifornia 8, ArizonaState 8, SanDiegoState 7, Baylor 3, NorthTexas 10,
NorthernIllinois 6, Northwestern 2, WesternMichigan 6, Wisconsin 2, Wyoming 7, Auburn 9,
Akron 6, VirginiaTech 1, Alabama 9, UCLA 8, Arizona 8, Utah 7, ArkansasState 10,
NorthCarolinaState 0, BallState 6, Florida 9, BoiseState 11, BostonCollege 1, WestVirginia 1,
BowlingGreenState 6, Michigan 2, Virginia 0, Buffalo 6, Syracuse 1, CentralFlorida 5,
GeorgiaTech 0, CentralMichigan 6, Purdue 2, Colorado 3, ColoradoState 7, Connecticut 5,
EasternMichigan 6, EastCarolina 4, Duke 0, FresnoState 11, OhioState 2, Houston 4, Rice 11,
Idaho 10, Washington 8, Kansas 3, SouthernMethodist 11, Kent 6, Pittsburgh 1, Kentucky 9,
Louisville 4, LouisianaTech 11, LouisianaMonroe 10, Minnesota 2, MiamiOhio 6, Vanderbilt 9,
MiddleTennesseeState 10, Illinois 2, MississippiState 9, Memphis 4, Nevada 11, Oregon 8,
NewMexicoState 10, SouthCarolina 9, Ohio 6, IowaState 3, SanJoseState 11, Nebraska 3,
SouthernMississippi 4, Tennessee 9, Stanford 8, WashingtonState 8, Temple 1, Navy 5, TexasA&M 3,
NotreDame 5, TexasElPaso 11, Oklahoma 3, Toledo 6, Tulane 4, Mississippi 9, Tulsa 11,
NorthCarolina 0, UtahState 5, Army 4, Cincinnati 4, AirForce 7, Rutgers 1, Georgia 9,
LouisianaState 9, LouisianaLafayette 10, Texas 3, Marshall 6, MichiganState 2, MiamiFlorida 1,
Missouri 3, Clemson 0, NevadaLasVegas 7, WakeForest 0, Indiana 2, OklahomaState 3,
OregonState 8, Maryland 0, TexasChristian 4, California 8, AlabamaBirmingham 4, Arkansas 9,
Hawaii 11
"""

# Political books, one per line: the leaning Mark Newman assigned (l, n or c), then the title
_POLBOOKS = """
n 1000 Years for Revenge
c Bush vs. the Beltway
c Charlie Wilson's War
c Losing Bin Laden
n Sleeping With the Devil
c The Man Who Warned America
n Why America Slept
n Ghost Wars
c A National Party No More
c Bush Country
c Dereliction of Duty
c Legacy
c Off with Their Heads
c Persecution
c Rumsfeld's War
c Breakdown
c Betrayal
c Shut Up and Sing
n Meant To Be
c The Right Man
c Ten Minutes from Normal
c Hillary's Scheme
c The French Betrayal of America
c Tales from the Left Coast
c Hating America
c The Third Terrorist
c Endgame
c Spin Sisters
n All the Shah's Men
c Dangerous Dimplomacy
l The Price of Loyalty
l House of Bush, House of Saud
c The Death of Right and Wrong
c Useful Idiots
c The O'Reilly Factor
c Let Freedom Ring
c Those Who Trespass
c Bias
c Slander
c The Savage Nation
c Deliver Us from Evil
c Give Me a Break
c The Enemy Within
c The Real America
c Who's Looking Out for You?
c The Official Handbook Vast Right Wing Conspiracy
n Power Plays
c Arrogance
n The Perfect Wife
c The Bushes
c Things Worth Fighting For
n Surprise, Security, the American Experience
c Allies
c Why Courage Matters
c Hollywood Interrupted
c Fighting Back
c We Will Prevail
c The Faith of George W Bush
c Rise of the Vulcans
l Downsize This!
l Stupid White Men
l Rush Limbaugh Is a Big Fat Idiot
l The Best Democracy Money Can Buy
l The Culture of Fear
l America Unbound
l The Choice
l The Great Unraveling
l Rogue Nation
l Soft Power
n Colossus
l The Sorrows of Empire
l Against All Enemies
l American Dynasty
l Big Lies
l The Lies of George W. Bush
l Worse Than Watergate
n Plan of Attack
c Bush at War
l The New Pearl Harbor
l Bushwomen
l The Bubble of American Supremacy
l Living History
l The Politics of Truth
l Fanatics and Fools
l Bushwhacked
l Disarming Iraq
l Lies and the Lying Liars Who Tell Them
l MoveOn's 50 Ways to Love Your Country
l The Buying of the President 2004
l Perfectly Legal
l Hegemony or Survival
l The Exception to the Rulers
l Freethinkers
l Had Enough?
l It's Still the Economy, Stupid!
l We're Right They're Wrong
l What Liberal Media?
l The Clinton Wars
l Weapons of Mass Deception
l Dude, Where's My Country?
l Thieves in High Places
l Shrub
l Buck Up Suck Up
n The Future of Freedom
n Empire
"""

# The dolphins' names, in the order of the source file
_DOLPHINS = """
Beak Beescratch Bumper CCL Cross DN16 DN21 DN63 Double Feather Fish Five Fork Gallatin Grin
Haecksel Hook Jet Jonah Knit Kringel MN105 MN23 MN60 MN83 Mus Notch Number1 Oscar Patchback PL
Quasi Ripplefluke Scabs Shmuddel SMN5 SN100 SN4 SN63 SN89 SN9 SN90 SN96 Stripes Thumper Topless
TR120 TR77 TR82 TR88 TR99 Trigger TSN103 TSN83 Upbang Vau Wave Web Whitetip Zap Zig Zipfel
"""


def _mtx_edges(filename: str) -> list[tuple[int, int, Optional[float]]]:
    """The 1-based `(row, column, value)` entries of a bundled Matrix Market file, in file order."""
    import gzip

    with gzip.open(DATA_DIR / f"{filename}.gz", "rt") as fh:
        rows = [line.split() for line in fh if line.strip() and not line.startswith("%")]
    return [(int(r[0]), int(r[1]), float(r[2]) if len(r) > 2 else None) for r in rows[1:]]


def _named_mtx_graph(
    filename: str,
    nodes: list[tuple[str, dict]],
    directed: bool,
    weighted: bool,
    graph_name: str,
    code: str,
) -> Graph:
    """A bundled Matrix Market network whose nodes (numbered 1, 2, ... in the file) get names."""
    return _build_graph(
        [(i, label, attrs) for i, (label, attrs) in enumerate(nodes, start=1)],
        [(u, v, w if weighted else None, {}) for u, v, w in _mtx_edges(filename)],
        directed,
        weighted,
        graph_name,
        code,
    )


def dolphins() -> Graph:
    """
    Dolphin social network.

    Frequent associations among the 62 bottlenose dolphins of a community living in Doubtful
    Sound, New Zealand, observed by David Lusseau and colleagues between 1994 and 2001. Two
    dolphins are linked when they were seen together more often than chance would predict. During
    the study the community split in two after one dolphin left, which made the network a standard
    test for community detection.

    Network Properties:

    - 62 nodes (dolphins, labeled by the names the researchers gave them, e.g. `"Beak"`)
    - 159 edges (frequent associations)
    - Undirected, unweighted

    The nodes, their order and labels match the network as published by Mark Newman.

    Returns
    -------
    Graph
        The dolphin social network

    See Also
    --------
    karate_club : Another community that split in two, with the split recorded.
    les_miserables : Another network whose communities tell a story.
    Graph.cmty_louvain : Find the two groups of dolphins.
    Graph.betweenness_centrality : The dolphins that sit between the groups.

    Notes
    -----
    Lusseau, D., Schneider, K., Boisseau, O. J., Haase, P., Slooten, E. and Dawson, S. M. (2003).
    The bottlenose dolphin community of Doubtful Sound features a large proportion of long-lasting
    associations. *Behavioral Ecology and Sociobiology*, 54(4), 396-405.

    The source data doesn't record which side of the split each dolphin joined, so there's no
    ground-truth attribute.

    Examples
    --------
    Load the network. Its nodes carry only the dolphins' names, since the data doesn't record which
    side of the split each dolphin took:

    ```{python}
    import edgecase as ec

    dolphins = ec.dolphins()
    print(
        dolphins.count_nodes(), dolphins.count_edges(), dolphins.is_directed()
    )

    dolphins.get_node_df().head(3)
    ```

    Louvain with `resolution=0.5`, set to look for a few large communities, finds two, of 22 and 40
    dolphins, and only 7 of the 159 associations cross between them. The two dolphins with the
    highest betweenness, SN100 and Beescratch, are on either side of the boundary, with two of those
    7 each:

    ```{python}
    dolphins.cmty_louvain(resolution=0.5).betweenness_centrality()

    (
        dolphins.get_node_df()
        .sort("betweenness_centrality", descending=True)
        .select("label", "cmty_louvain", "betweenness_centrality")
        .head(4)
    )
    ```

    Colored by community, with the associations that cross between them in gray:

    ```{python}
    dolphins.plot(
        color_by="cmty_louvain", edge_color_by="cmty_louvain",
        label_by="label", seed=1,
    )
    ```

    [Datasets](../user-guide/datasets.qmd#choosing-a-dataset) suggests which classic network to
    start with for each kind of method.
    """
    nodes = [(name, {}) for name in _DOLPHINS.split()]
    return _named_mtx_graph(
        "dolphins.mtx", nodes, False, False, "Dolphin Social Network", "dolphins()"
    )


# The conferences of the football network, in the order of their numbers in the source file
FOOTBALL_CONFERENCES = [
    "Atlantic Coast",
    "Big East",
    "Big Ten",
    "Big Twelve",
    "Conference USA",
    "Independents",
    "Mid-American",
    "Mountain West",
    "Pacific Ten",
    "Southeastern",
    "Sun Belt",
    "Western Athletic",
]


def football() -> Graph:
    """
    American college football network.

    The games played between the 115 Division I-A college football teams in the regular season of
    fall 2000, compiled by Michelle Girvan and Mark Newman. Two teams are linked when they played
    each other. Teams play most of their games within their own conference, so the eleven
    conferences (and the independent teams) are a ground truth for community detection, and the
    network is one of the standard benchmarks for it.

    Network Properties:

    - 115 nodes (teams, labeled by name as in the source, e.g. `"FloridaState"`)
    - 613 edges (games)
    - Undirected, unweighted

    Node Attributes:

    - `conference`: the team's conference, e.g. `"Big Ten"`, or `"Independents"` for the five
      teams in none

    The nodes, their order, labels and conferences match the network as published by Mark Newman.

    Returns
    -------
    Graph
        The college football network

    See Also
    --------
    polbooks : Another network with a known grouping to recover.
    karate_club : A network with two known groups.
    Graph.cmty_leiden : Find the conferences, community by community.
    Graph.cmty_louvain : Find the conferences, with modularity.

    Notes
    -----
    Girvan, M. and Newman, M. E. J. (2002). Community structure in social and biological networks.
    *Proceedings of the National Academy of Sciences*, 99(12), 7821-7826.

    T. S. Evans pointed out that the conferences in the published file appear to be those of the
    2001 season rather than 2000, so a few teams are listed in a conference they joined a year
    later, and some detected communities disagree with the conferences for that reason. The data
    is kept as published, which is the version other libraries ship.

    Examples
    --------
    Load the network. `conference` is each team's conference, or `"Independents"`:

    ```{python}
    import edgecase as ec
    import polars as pl

    football = ec.football()
    print(
        football.count_nodes(), football.count_edges(), football.is_directed()
    )

    football.get_node_df().head(3)
    ```

    Teams play most of their games within their conference, so Louvain should find the
    conferences. It finds 10 communities, and 8 of the 11 conferences each fall into a single
    one. Listing the conferences that are split:

    ```{python}
    football.cmty_louvain()

    (
        football.get_node_df()
        .group_by("conference")
        .agg(pl.col("cmty_louvain").n_unique().alias("communities"))
        .filter(pl.col("communities") > 1)
        .sort("conference")
    )
    ```

    The Independents belong to no conference, so they are spread over the communities of the teams
    they played. The others are split because the games are from 2000 but the conferences are those
    of 2001 (see the Notes). The Sun Belt only began playing football in 2001, and three teams
    changed conference that year: Texas Christian left the Western Athletic, Boise State came from
    the Big West and Louisiana Tech had been independent. Each is in the community of the teams it
    played:

    ```{python}
    main = pl.col("conference").mode().first().over("cmty_louvain")

    (
        football.get_node_df()
        .with_columns(community=main)
        .filter(
            pl.col("conference") != pl.col("community"),
            ~pl.col("conference").is_in(["Independents", "Sun Belt"]),
        )
        .select("label", "conference", "community")
    )
    ```

    Colored by conference, the conferences are the clusters of the drawing:

    ```{python}
    football.plot(
        color_by="conference", palette="Paired", show_labels=False, seed=1
    )
    ```

    [Datasets](../user-guide/datasets.qmd#the-classic-networks) lists the other networks with a
    known grouping of their nodes.
    """
    nodes = []
    for entry in _FOOTBALL_TEAMS.replace("\n", " ").split(","):
        team, conference = entry.split()
        nodes.append((team, {"conference": FOOTBALL_CONFERENCES[int(conference)]}))
    return _named_mtx_graph(
        "football.mtx", nodes, False, False, "American College Football", "football()"
    )


def polbooks() -> Graph:
    """
    Political books network.

    The 105 books about US politics published around the 2004 presidential election and sold by
    Amazon.com, compiled by Valdis Krebs. Two books are linked when Amazon's "customers who bought
    this book also bought" list showed that the same buyers often bought both. Mark Newman labeled
    each book liberal, neutral or conservative from its description and reviews. Readers mostly buy
    books on their own side, so the network falls into two groups, with the few neutral books in
    between.

    Network Properties:

    - 105 nodes (books, labeled by title, e.g. `"Stupid White Men"`)
    - 441 edges (frequent co-purchases)
    - Undirected, unweighted

    Node Attributes:

    - `leaning`: `"liberal"` (43 books), `"conservative"` (49) or `"neutral"` (13)

    The nodes, their order, labels and leanings match the network as published by Mark Newman.

    Returns
    -------
    Graph
        The political books co-purchasing network

    See Also
    --------
    karate_club : Another network that falls into two sides.
    football : Another network with a known grouping to recover.
    Graph.assortativity_nominal : How strongly the books keep to their own leaning.
    Graph.attribute_mixing_matrix : The links within and between the leanings.

    Notes
    -----
    Krebs, V. (2004). Books about US politics. Unpublished; see http://www.orgnet.com/.
    The leanings are Mark Newman's, from Newman, M. E. J. (2006). Modularity and community
    structure in networks. *Proceedings of the National Academy of Sciences*, 103(23), 8577-8582.

    Examples
    --------
    Load the network. `leaning` is Mark Newman's label for each book:

    ```{python}
    import edgecase as ec

    books = ec.polbooks()
    print(books.count_nodes(), books.count_edges(), books.is_directed())

    books.get_node_df().head(3)
    ```

    Buyers mostly stay on their own side. The assortativity of the leanings is 0.723, and only 12
    of the 441 links join a liberal book to a conservative one:

    ```{python}
    leaning = books.get_node_attrs("leaning")
    across = sum(
        {leaning[u], leaning[v]} == {"liberal", "conservative"}
        for _, u, v in books.get_edges_as_tuples()
    )

    round(books.assortativity_nominal("leaning"), 3), across
    ```

    Colored by leaning, the liberal and conservative books form two clusters, with most of the
    neutral books between them:

    ```{python}
    books.plot(
        color_by="leaning", edge_color_by="leaning", show_labels=False, seed=1
    )
    ```

    [Datasets](../user-guide/datasets.qmd#the-classic-networks) explains what an assortativity of
    0.72 means for community detection.
    """
    leanings = {"l": "liberal", "n": "neutral", "c": "conservative"}
    nodes = []
    for line in _POLBOOKS.strip().splitlines():
        leaning, title = line.split(" ", 1)
        nodes.append((title, {"leaning": leanings[leaning]}))
    return _named_mtx_graph("polbooks.mtx", nodes, False, False, "Political Books", "polbooks()")


def jazz() -> Graph:
    """
    Jazz bands network.

    The 198 jazz bands that performed between 1912 and 1940, as collected by Pablo Gleiser and Leon
    Danon from the Red Hot Jazz Archive. Two bands are linked when at least one musician played in
    both. Despite the network's name, the nodes are bands, not musicians.

    Network Properties:

    - 198 nodes (bands, labeled `"0"` to `"197"`, each one less than its number in the source file)
    - 2,742 edges (bands that shared a musician)
    - Undirected, unweighted
    - Average degree: 27.70
    - Connected, with a diameter of 6

    It's a highly clustered network: the transitivity is 0.52 and the average clustering
    coefficient 0.617.

    Returns
    -------
    Graph
        The jazz bands network

    See Also
    --------
    celegans : Another network distributed as a numbered edge list.
    les_miserables : Another network of who appeared with whom, of characters and weighted.
    Graph.transitivity : How often two of a band's partners shared a musician too.
    Graph.cmty_louvain : Find the groups of bands.

    Notes
    -----
    Gleiser, P. M. and Danon, L. (2003). Community structure in jazz. *Advances in Complex
    Systems*, 6(4), 565-573.

    Examples
    --------
    Load the network. The bands are labeled by their numbers in the source file, less one:

    ```{python}
    import edgecase as ec

    jazz = ec.jazz()
    print(jazz.count_nodes(), jazz.count_edges(), jazz.is_directed())

    jazz.get_node_df().head(3)
    ```

    Bands that shared a musician with the same band often shared one with each other. The
    transitivity is 0.52, almost four times the density of 0.141, which is the chance that two
    bands picked at random shared a musician:

    ```{python}
    round(jazz.transitivity(), 3), round(jazz.density(), 3)
    ```

    Louvain finds four communities, three of about 60 bands and one of 21:

    ```{python}
    jazz.cmty_louvain().plot(
        color_by="cmty_louvain", show_labels=False, seed=1
    )
    ```

    [Datasets](../user-guide/datasets.qmd#networks-from-data-repositories) lists the other
    networks from public collections.
    """
    return _load_dataset_from_file(
        "jazz.mtx",
        directed=False,
        weighted=False,
        graph_name="Jazz Musicians Network",
    )


def celegans() -> Graph:
    """
    C. Elegans metabolic network.

    Metabolic network of the nematode worm *Caenorhabditis elegans*. Nodes represent metabolites,
    edges represent metabolic reactions. It's a different network from the worm's neural network,
    `celegans_neural()`.

    Network Properties:

    - 453 nodes (metabolites, labeled `"0"` to `"452"`, each one less than its number in the
      source file)
    - 2,040 edges, 15 of them loops, so 2,025 between distinct metabolites
    - Undirected, unweighted
    - Average degree: 9.01
    - Connected

    Returns
    -------
    Graph
        C. elegans metabolic network

    See Also
    --------
    celegans_neural : The same worm's neural network.
    jazz : Another network distributed as a numbered edge list.
    Graph.degree_distribution : Count the metabolites by degree.
    Graph.simplify : Drop the 15 loops.

    Notes
    -----
    Duch, J. and Arenas, A. (2005). Community detection in complex networks using extremal
    optimization. *Physical Review E*, 72(2), 027104. The data are from Jeong, H., Tombor, B.,
    Albert, R., Oltvai, Z. N. and Barabási, A.-L. (2000). The large-scale organization of metabolic
    networks. *Nature*, 407(6804), 651-654.

    Examples
    --------
    Load the network. The metabolites are labeled by their numbers in the source file, less one,
    and 15 of the edges are loops:

    ```{python}
    import edgecase as ec

    celegans = ec.celegans()
    print(
        celegans.count_nodes(), celegans.count_edges(), celegans.is_directed()
    )

    sum(celegans.count_loops().values())
    ```

    Most metabolites take part in a few reactions, but a few hubs take part in many. The median
    degree is 5, while 13 metabolites have a degree of 50 or more, and the largest has 239:

    ```{python}
    degrees = celegans.get_node_df().sort("degree", descending=True)
    print(degrees["degree"].median(), (degrees["degree"] >= 50).sum())

    degrees.select("label", "degree").head(3)
    ```

    Sized by degree, the hubs stand out at the center:

    ```{python}
    celegans.plot(size_by="degree", show_labels=False, seed=1)
    ```

    [Datasets](../user-guide/datasets.qmd#networks-from-data-repositories) lists the other
    networks from public collections, and how to simplify those that aren't simple.
    """
    return _load_dataset_from_file(
        "celegans.mtx",
        directed=False,
        weighted=False,
        graph_name="C. Elegans Metabolic Network",
    )


# C. elegans neurons, labeled by their numbers in Watts's data file, in node order
_CELEGANS_NEURAL = """
1 51 72 77 78 2 90 92 158 159 113 69 71 89 91 3 47 9 17 21 93 94 23 121 125 131 31 4 60 10 16
18 22 24 97 122 126 132 32 303 5 7 222 101 305 6 102 99 100 27 8 26 44 37 11 19 29 12 41 118 25
30 13 143 28 43 14 144 20 34 15 40 128 139 140 108 35 107 133 134 105 106 36 33 73 136 74 161
129 135 120 38 39 160 130 174 42 189 82 70 45 141 55 119 137 46 142 114 56 62 86 193 138 109 52
58 61 75 76 81 85 48 110 80 88 216 49 54 50 154 96 127 95 166 53 57 63 198 87 84 59 67 178 64
65 220 66 68 221 111 112 146 225 186 226 227 228 229 230 150 234 235 236 237 238 239 187 188
240 242 203 179 217 162 164 249 250 195 251 252 253 254 255 197 204 180 163 117 256 276 306 177
241 200 215 199 165 169 79 148 168 145 147 192 219 157 172 218 83 98 124 103 104 115 123 156
170 183 116 153 224 196 214 213 155 173 149 275 205 206 151 277 152 245 278 201 202 167 269 184
171 185 175 176 272 270 258 181 182 274 190 191 194 244 260 207 223 208 209 210 211 212 261 262
263 264 265 266 282 279 231 280 232 281 233 246 247 248 243 257 259 267 268 271 273 291 292 293
294 295 296 297 298 299 300 301 302
"""


def celegans_neural() -> Graph:
    """
    C. elegans neural network.

    The neural network of the nematode worm *Caenorhabditis elegans*, as compiled by Duncan Watts
    and Steven Strogatz from the wiring diagram that White and colleagues reconstructed from
    electron micrographs. Each node is a neuron and each arc a connection from one neuron to
    another, weighted by its strength in Watts's data. It's one of the original small-world
    networks, and as a directed network with few reciprocated arcs it's a standard case for
    reciprocity and motif counts.

    Network Properties:

    - 297 nodes (neurons, labeled by their numbers in Watts's data file, e.g. `"51"`; the source
      doesn't give neuron names)
    - 2,345 arcs (connections)
    - Directed, weighted (`weight` from 1 to 70)
    - Weakly connected

    The nodes and their order match the network as published by Mark Newman. Newman's file lists 14
    pairs of neurons twice; here each pair is one arc whose weight is the sum of the two.

    Returns
    -------
    Graph
        The C. elegans neural network

    See Also
    --------
    celegans : The same worm's metabolic network.
    Graph.reciprocity : The share of connections that run both ways.
    Graph.strongly_connected_components : The neurons that can reach each other.
    Graph.triadic_census : Count the patterns of connection among three neurons.

    Notes
    -----
    White, J. G., Southgate, E., Thomson, J. N. and Brenner, S. (1986). The structure of the
    nervous system of the nematode *Caenorhabditis elegans*. *Philosophical Transactions of the
    Royal Society of London B*, 314(1165), 1-340.

    Watts, D. J. and Strogatz, S. H. (1998). Collective dynamics of 'small-world' networks.
    *Nature*, 393(6684), 440-442.

    Not to be confused with `celegans()`, the worm's metabolic network.

    Examples
    --------
    Load the network. Each arc is a connection from one neuron to another, weighted by its
    strength, and the strongest, at 70, link neuron 75 to 71 and 76 to 72:

    ```{python}
    import edgecase as ec

    neural = ec.celegans_neural()
    print(neural.count_nodes(), neural.count_edges(), neural.is_directed())

    (
        neural.get_edge_df(labels=True)
        .select("source", "target", "weight")
        .sort("weight", descending=True)
        .head(3)
    )
    ```

    Signals mostly run one way. Only 0.168 of the arcs are reciprocated, and 239 of the 297
    neurons can reach each other; the rest are outside that strongly connected component, among
    them 27 neurons that no arc reaches:

    ```{python}
    largest = max(neural.strongly_connected_components(), key=len)
    in_degrees = [neural.get_in_degree(n) for n in neural.get_node_ids()]

    round(neural.reciprocity(), 3), len(largest), in_degrees.count(0)
    ```

    Drawn with each arc as wide as its weight and each neuron sized by its degree:

    ```{python}
    neural.plot(
        edge_width_by="weight", size_by="degree", show_labels=False, seed=1
    )
    ```

    [Datasets](../user-guide/datasets.qmd#choosing-a-dataset) suggests this network for directed,
    weighted methods.
    """
    nodes = [(neuron, {}) for neuron in _CELEGANS_NEURAL.split()]
    return _named_mtx_graph(
        "celegans_neural.mtx", nodes, True, True, "C. Elegans Neural Network", "celegans_neural()"
    )


def power_grid() -> Graph:
    """
    US power grid network.

    The high-voltage power grid of the Western States of the United States, as compiled by Duncan
    Watts and Steven Strogatz. Each node is a generator, transformer or substation, and each edge
    a transmission line between two of them. It's one of the original small-world networks, and a
    sparse infrastructure network often used to study robustness and cascading failures.

    Network Properties:

    - 4,941 nodes (stations, labeled `"0"` to `"4940"`, each one less than its number in the
      source file)
    - 6,594 edges (transmission lines)
    - Undirected, unweighted
    - Average degree: 2.67
    - Connected, with a diameter of 46

    Returns
    -------
    Graph
        The US power grid network

    See Also
    --------
    internet : Another infrastructure network, with hubs where the grid has none.
    Graph.diameter : The longest of the shortest paths between stations.
    Graph.mean_distance : The typical number of lines between two stations.

    Notes
    -----
    Watts, D. J. and Strogatz, S. H. (1998). Collective dynamics of 'small-world' networks.
    *Nature*, 393(6684), 440-442.

    Examples
    --------
    Load the network. The stations are labeled by their numbers in the source file, less one:

    ```{python}
    import edgecase as ec

    grid = ec.power_grid()
    print(grid.count_nodes(), grid.count_edges(), grid.is_directed())

    grid.get_node_df().head(3)
    ```

    The profile charts the grid's degrees, components and cores:

    ```{python}
    grid.plot_profile()
    ```

    No station has more than 19 lines, and a quarter of them, 1,226, have one. The grid is in one
    piece, and its cores are shallow: 4,710 of the 4,941 stations are in no core past the 2-core,
    and the deepest is the 5-core, of 12.

    A grid spread across half a continent has few shortcuts, so its paths are long. The two
    stations farthest apart are 46 lines from each other and a typical pair about 19, and even the
    most central station is 23 lines from the farthest:

    ```{python}
    grid.diameter(), grid.radius(), round(grid.mean_distance(), 2)
    ```

    Drawn whole, the grid has no hubs to hold it together, only chains of stations and loose
    clusters:

    ```{python}
    grid.plot(show_labels=False, seed=1)
    ```

    [Datasets](../user-guide/datasets.qmd#networks-from-data-repositories) compares these
    distances with those of the other networks.
    """
    return _load_dataset_from_file(
        "power_grid.mtx",
        directed=False,
        weighted=False,
        graph_name="US Power Grid",
    )


def pgp() -> Graph:
    """
    PGP web of trust network.

    The largest connected group of users of the Pretty Good Privacy (PGP) encryption software,
    as studied by Marián Boguñá and colleagues. Two users are linked when one has signed the
    other's public key, vouching for it, so the web records whom each user trusts. It's a
    social network that grew without central control, with a heavy-tailed degree distribution.

    Network Properties:

    - 10,680 nodes (users, labeled `"0"` to `"10679"`, each one less than its number in the
      source file)
    - 24,340 arcs (signatures)
    - Loaded as directed, unweighted
    - Average degree: 4.56
    - Connected

    The network was published as undirected, and the file stores each link once, so no arc is
    reciprocated and an arc's direction is only the order its pair is stored in. 24 pairs are
    stored twice, as parallel arcs, which `to_undirected()` keeps and `simplify()` merges,
    giving the published network of 24,316 links.

    Returns
    -------
    Graph
        The PGP web of trust

    See Also
    --------
    internet : A network of about the same size whose hubs avoid each other.
    Graph.to_undirected : Make the web undirected, as published.
    Graph.simplify : Merge the pairs stored twice.
    Graph.assortativity_degree : Whether users with many links link to each other.

    Notes
    -----
    Boguñá, M., Pastor-Satorras, R., Díaz-Guilera, A. and Arenas, A. (2004). Models of social
    networks based on social distance attachment. *Physical Review E*, 70(5), 056122.

    Examples
    --------
    Load the network. It loads as directed, but no arc is reciprocated:

    ```{python}
    import edgecase as ec

    pgp = ec.pgp()
    print(pgp.count_nodes(), pgp.count_edges(), pgp.is_directed())

    pgp.reciprocity()
    ```

    The profile of the network's degrees, components and cores, with each user's arcs in and out
    counted together:

    ```{python}
    pgp.plot_profile()
    ```

    4,229 of the 10,680 users, two fifths, have one signature, and six have a hundred or more, up
    to 206. The web is in one piece. About half its users are in no core past the 1-core, and the
    deepest is the 31-core, of 41.
    [Static plots](../user-guide/plotting.qmd#a-profile-of-the-graph) compares these cores with
    those that `plot(reduce="core")` draws.

    Made undirected, as published, the web has 24,316 links. Users with many links tend to be
    linked to each other: the degree assortativity is positive, 0.238, as in many social
    networks, where that of the `internet()`, whose hubs link mostly to small systems, is
    -0.182. A user's contacts often know each other too, with a transitivity of 0.378:

    ```{python}
    trust = pgp.to_undirected().simplify()
    print(trust.count_edges())

    round(trust.assortativity_degree(), 3), round(trust.transitivity(), 3)
    ```

    Drawn whole, the web is a loose core with chains of users and small clusters reaching out
    from it:

    ```{python}
    trust.plot(show_labels=False, seed=1)
    ```

    [Datasets](../user-guide/datasets.qmd#networks-from-data-repositories) lists the other
    networks from public collections.
    """
    return _load_dataset_from_file(
        "pgp.mtx",
        directed=True,
        weighted=False,
        graph_name="PGP Trust Network",
    )


def internet() -> Graph:
    """
    Internet autonomous systems network.

    The links between the autonomous systems of the Internet on January 2, 2000, from the BGP
    logs of the University of Oregon's Route Views project, as published by Jure Leskovec and
    colleagues. An autonomous system is a network under one administration, such as an Internet
    provider's or a university's, and two are linked when they exchange traffic directly.

    Network Properties:

    - 6,474 nodes (autonomous systems, labeled `"-1"` to `"6472"`, each one less than its number
      in the source file, which counts from 0)
    - 13,895 edges, 1,323 of them loops, so 12,572 between distinct systems
    - Undirected, unweighted
    - Average degree: 3.88, not counting the loops
    - Connected

    Returns
    -------
    Graph
        The Internet autonomous systems network

    See Also
    --------
    power_grid : Another infrastructure network, with no hubs.
    pgp : A network of about the same size whose hubs link to each other.
    Graph.assortativity_degree : Whether systems with many links link to each other.
    Graph.simplify : Drop the 1,323 loops.

    Notes
    -----
    Leskovec, J., Kleinberg, J. and Faloutsos, C. (2005). Graphs over time: densification laws,
    shrinking diameters and possible explanations. *Proceedings of the Eleventh ACM SIGKDD
    International Conference on Knowledge Discovery and Data Mining*, 177-187.

    Examples
    --------
    Load the network. The systems are labeled by their numbers in the source file, less one, and
    1,323 of the edges are loops:

    ```{python}
    import edgecase as ec

    internet = ec.internet()
    print(
        internet.count_nodes(), internet.count_edges(), internet.is_directed()
    )

    sum(internet.count_loops().values())
    ```

    The profile of the network's degrees, components and cores:

    ```{python}
    internet.plot_profile()
    ```

    The degrees fall on a nearly straight line on the log axes, a heavy tail: 2,384 of the 6,474
    systems, 37%, have one link, and one has 1,458. The profile leaves out the file's 1,323
    self-loops. The network is in one piece, and its deepest core, the 12-core, has 21 systems.

    The hubs link mostly to small systems rather than to each other. Without the loops, the degree
    assortativity is -0.182, and the systems with one or two links have neighbors of about 300
    links on average, where the 20 systems with a hundred or more have neighbors of 31:

    ```{python}
    import polars as pl

    internet.simplify().average_neighbor_degree()
    print(round(internet.assortativity_degree(), 3))

    labels = ["1-2", "3-9", "10-99", "100+"]
    links = pl.col("degree").cut([2, 9, 99], labels=labels)
    (
        internet.get_node_df()
        .sort("degree")
        .group_by(links=links, maintain_order=True)
        .agg(
            systems=pl.len(),
            neighbor_degree=pl.col("average_neighbor_degree").mean().round(1),
        )
    )
    ```

    Drawn whole, the systems pack into one dense mass, with many of those of few links scattered
    around its edge:

    ```{python}
    internet.plot(show_labels=False, seed=1)
    ```

    [Datasets](../user-guide/datasets.qmd#networks-from-data-repositories) lists the other
    networks from public collections, and how to simplify those that aren't simple.
    """
    return _load_dataset_from_file(
        "internet.mtx",
        directed=False,
        weighted=False,
        graph_name="Internet Autonomous Systems",
    )


def ca_grqc() -> Graph:
    """
    arXiv GR-QC (General Relativity and Quantum Cosmology) collaboration network.

    The co-authorships among the authors of the papers submitted to the General Relativity and
    Quantum Cosmology section of arXiv from January 1993 to April 2003, as published by Jure
    Leskovec and colleagues. Two authors are linked when they wrote a paper together, so the
    authors of each paper are all linked to each other.

    Network Properties:

    - 5,242 nodes (authors, labeled by their numbers in the source file less one, e.g. `"12"`;
      the numbers have gaps)
    - 28,980 edges: each of the 14,484 collaborations twice, once each way, and 12 loops
    - Undirected, unweighted
    - Average degree: 5.53, once simplified
    - 355 components, the largest of 4,158 authors

    Returns
    -------
    Graph
        The arXiv GR-QC collaboration network

    See Also
    --------
    physics : The co-authorships of another section of arXiv.
    condmat : The co-authorships of another section of arXiv.
    Graph.simplify : Make each collaboration one edge.
    Graph.weakly_connected_components : The groups of authors linked by co-authorship.

    Notes
    -----
    Leskovec, J., Kleinberg, J. and Faloutsos, C. (2007). Graph evolution: densification and
    shrinking diameters. *ACM Transactions on Knowledge Discovery from Data*, 1(1), 2.

    Examples
    --------
    Load the network. The file lists every collaboration twice, once each way, and has 12 loops,
    so `simplify()` comes first; without it, every degree and core number would be doubled:

    ```{python}
    import edgecase as ec

    coauthors = ec.ca_grqc()
    print(coauthors.count_nodes(), coauthors.count_edges())

    coauthors.simplify()
    coauthors.count_edges()
    ```

    The profile of the network's degrees, components and cores:

    ```{python}
    coauthors.plot_profile()
    ```

    An author has 5.53 co-authors on average, and at most 81. The network falls into 355
    components: the largest holds 79% of the authors, and 177 are pairs who wrote only with each
    other. The deepest core is the 43-core, of 44 authors who are all linked to each other, most
    likely the authors of a single paper.

    The 1,084 authors outside the largest component are in 354 small groups who wrote only among
    themselves. The largest of these has 14 authors, after the 4,158 of the largest component, and
    most are pairs or triples:

    ```{python}
    from collections import Counter

    components = coauthors.weakly_connected_components()
    sizes = Counter(len(component) for component in components)

    sorted(sizes)[-2:], sizes.most_common(4)
    ```

    Drawn whole, the small groups are set out in rows beside and below the largest component:

    ```{python}
    coauthors.plot(show_labels=False, seed=1)
    ```

    [Datasets](../user-guide/datasets.qmd#networks-from-data-repositories) lists the other
    networks from public collections, and how to simplify those that aren't simple.
    """
    return _load_dataset_from_file(
        "ca_grqc.mtx",
        directed=False,
        weighted=False,
        graph_name="Arxiv GR-QC Collaboration Network",
    )


def physics() -> Graph:
    """
    arXiv HEP-PH (High Energy Physics - Phenomenology) collaboration network.

    The co-authorships among the authors of the papers submitted to the High Energy Physics -
    Phenomenology section of arXiv from January 1993 to April 2003, as published by Jure Leskovec
    and colleagues. Two authors are linked when they wrote a paper together, so the authors of
    each paper are all linked to each other.

    Network Properties:

    - 12,008 nodes (authors, labeled by their numbers in the source file less one, e.g. `"4"`; the
      numbers have gaps)
    - 237,010 edges: each of the 118,489 collaborations twice, once each way, and 32 loops
    - Undirected, unweighted
    - Average degree: 19.74, once simplified
    - 278 components, the largest holding 93% of the authors

    Returns
    -------
    Graph
        The arXiv HEP-PH collaboration network

    See Also
    --------
    ca_grqc : The co-authorships of another section of arXiv.
    condmat : The co-authorships of another section of arXiv.
    Graph.coreness : The deepest core each author is in.
    Graph.simplify : Make each collaboration one edge.

    Notes
    -----
    Leskovec, J., Kleinberg, J. and Faloutsos, C. (2007). Graph evolution: densification and
    shrinking diameters. *ACM Transactions on Knowledge Discovery from Data*, 1(1), 2.

    Examples
    --------
    Load the network. The file lists every collaboration twice, once each way, and has 32 loops,
    so `simplify()` comes first; without it, every degree and core number would be doubled:

    ```{python}
    import edgecase as ec

    physics = ec.physics()
    print(physics.count_nodes(), physics.count_edges())

    physics.simplify()
    physics.count_edges()
    ```

    The profile of the network's degrees, components and cores:

    ```{python}
    physics.plot_profile()
    ```

    An author has 19.7 co-authors on average, and 428 have a hundred or more, up to 491. The
    largest of the 278 components holds 93% of the authors. One core lies far past the others:
    after the 98-core, the next is the 238-core, of 239 authors who are all linked to each other,
    most likely the authors of a single paper.

    That one paper weighs on any measure that counts edges. Its 239 authors are linked by 28,441
    collaborations, every pair of them, which is 24% of all the network's edges:

    ```{python}
    cores = physics.coreness(return_dict=True)
    paper = physics.subgraph([n for n, k in cores.items() if k == 238])
    print(paper.count_nodes(), paper.count_edges())

    round(paper.count_edges() / physics.count_edges(), 3)
    ```

    Drawn whole, the small components are set out in rows beside and below the largest one:

    ```{python}
    physics.plot(show_labels=False, seed=1)
    ```

    [Datasets](../user-guide/datasets.qmd#networks-from-data-repositories) lists the other
    networks from public collections, and how to simplify those that aren't simple.
    """
    return _load_dataset_from_file(
        "physics.mtx",
        directed=False,
        weighted=False,
        graph_name="High Energy Physics Collaboration Network",
    )


def wiki_vote() -> Graph:
    """
    Wikipedia adminship voting network.

    The votes in the elections of Wikipedia's administrators, from the start of Wikipedia to
    January 2008, as published by Jure Leskovec and colleagues. A user becomes an administrator
    after an election in which other users vote for or against them, and each arc is a vote, from
    the voter to the candidate. The data doesn't record which way each vote went.

    Network Properties:

    - 7,115 nodes (users, labeled by their numbers in the source file less one, e.g. `"2"`; the
      numbers have gaps)
    - 103,689 arcs (votes, from voter to candidate)
    - Directed, unweighted
    - Average degree: 29.15, in and out together, so 14.57 votes cast per user
    - 24 weak components, the largest of all but 49 users

    Returns
    -------
    Graph
        The Wikipedia adminship voting network

    See Also
    --------
    gnutella : Another directed network with few arcs returned.
    Graph.reciprocity : The share of votes that were returned.
    Graph.triadic_census : Count the patterns of votes among three users.
    Graph.pagerank : Rank the candidates by the votes they received.

    Notes
    -----
    Leskovec, J., Huttenlocher, D. and Kleinberg, J. (2010). Signed networks in social media.
    *Proceedings of the SIGCHI Conference on Human Factors in Computing Systems*, 1361-1370.

    Examples
    --------
    Load the network. Each arc is a vote, from the voter to the candidate:

    ```{python}
    import edgecase as ec

    wiki = ec.wiki_vote()
    print(wiki.count_nodes(), wiki.count_edges(), wiki.is_directed())

    wiki.get_edge_df(labels=True).head(3)
    ```

    The profile of the network's degrees, components and cores, with the votes cast and received
    counted together:

    ```{python}
    wiki.plot_profile()
    ```

    A user has 29.1 votes on average, and 2,315 of the 7,115, a third, have one; 561 have a hundred
    or more, up to 1,167. All but 49 users are in one weak component, and the others are in 20
    pairs and 3 triples. The cores run deep: 2,329 users are in no core past the 1-core, but the
    56-core still has 313.

    The users fall into voters and candidates. 6,110 cast a vote and 2,381 stood as candidates,
    and 1,376 of them did both. The candidates who received the most votes had 457, 361 and 340:

    ```{python}
    votes = wiki.get_edge_df(labels=True)
    voters = votes["source"].unique()
    candidates = votes["target"].unique()
    both = voters.is_in(candidates.implode()).sum()
    print(voters.len(), candidates.len(), both)

    votes.group_by("target").len().sort("len", descending=True).head(3)
    ```

    Drawn whole, nearly all the users are in one dense mass, with a few small pieces apart:

    ```{python}
    wiki.plot(show_labels=False, seed=1)
    ```

    [Datasets](../user-guide/datasets.qmd#networks-from-data-repositories) lists the other
    networks from public collections.
    """
    return _load_dataset_from_file(
        "wiki_vote.mtx",
        directed=True,
        weighted=False,
        graph_name="Wikipedia Voting Network",
    )


def condmat() -> Graph:
    """
    arXiv Condensed Matter collaboration network.

    The co-authorships among the authors of the papers submitted to the Condensed Matter section
    of arXiv from January 1993 to April 2003, as published by Jure Leskovec and colleagues. Two
    authors are linked when they wrote a paper together, so the authors of each paper are all
    linked to each other.

    Network Properties:

    - 23,133 nodes (authors, labeled by their numbers in the source file less one, e.g. `"0"`; the
      numbers have gaps)
    - 186,936 edges: each of the 93,439 collaborations twice, once each way, and 58 loops
    - Undirected, unweighted
    - Average degree: 8.08, once simplified
    - 567 components, the largest holding 92% of the authors

    Returns
    -------
    Graph
        The arXiv Condensed Matter collaboration network

    See Also
    --------
    ca_grqc : The co-authorships of another section of arXiv.
    physics : The co-authorships of another section of arXiv.
    Graph.clustering_coefficient : How often an author's co-authors wrote together too.
    Graph.transitivity : The same, over all the pairs of co-authors at once.

    Notes
    -----
    Leskovec, J., Kleinberg, J. and Faloutsos, C. (2007). Graph evolution: densification and
    shrinking diameters. *ACM Transactions on Knowledge Discovery from Data*, 1(1), 2.

    Examples
    --------
    Load the network. The file lists every collaboration twice, once each way, and has 58 loops,
    so `simplify()` comes first; without it, every degree and core number would be doubled:

    ```{python}
    import edgecase as ec

    condmat = ec.condmat()
    print(condmat.count_nodes(), condmat.count_edges())

    condmat.simplify()
    condmat.count_edges()
    ```

    The profile of the network's degrees, components and cores:

    ```{python}
    condmat.plot_profile()
    ```

    An author has 8.08 co-authors on average, and at most 279. The largest of the 567 components
    holds 92% of the authors, and 287 are pairs. The core numbers spread wider than in the other
    co-authorship networks: the most common is 2, that of 3,639 authors, and the deepest core is
    the 25-core, of 26 authors who are all linked to each other.

    Two measures of clustering disagree. The average clustering coefficient is 0.633, but the
    transitivity is only 0.264. The average counts each author once, and most authors have a few
    co-authors who often wrote together too. The transitivity counts each pair of an author's
    co-authors, and most pairs are those of the prolific authors, whose co-authors seldom wrote
    with each other:

    ```{python}
    import polars as pl

    print(
        round(condmat.average_clustering_coefficient(), 3),
        round(condmat.transitivity(), 3),
    )

    condmat.clustering_coefficient()
    labels = ["0-5", "6-20", "21-99", "100+"]
    coauthors = pl.col("degree").cut([5, 20, 99], labels=labels)
    (
        condmat.get_node_df()
        .sort("degree")
        .group_by(coauthors=coauthors, maintain_order=True)
        .agg(
            authors=pl.len(),
            clustering=pl.col("clustering_coefficient").mean().round(3),
        )
    )
    ```

    Past 20,000 nodes, `plot()` draws each crowd of nodes that is small on screen as one disc, a
    stand-in, so the largest component is drawn as a field of them, with the small components in
    rows below and beside it:

    ```{python}
    condmat.plot(show_labels=False, seed=1)
    ```

    [Datasets](../user-guide/datasets.qmd#networks-from-data-repositories) lists the other
    networks from public collections, and how to simplify those that aren't simple.
    """
    return _load_dataset_from_file(
        "condmat.mtx",
        directed=False,
        weighted=False,
        graph_name="Condensed Matter Collaboration Network",
    )


def enron() -> Graph:
    """
    Enron email network.

    The email of the Enron corporation, from the corpus of about half a million emails that the
    Federal Energy Regulatory Commission made public during its investigation of the company, as
    published by Jure Leskovec and colleagues. Each node is an email address, and two addresses
    are linked when at least one email was sent between them, either way. The corpus is the
    mailboxes of a group of Enron employees, so addresses outside Enron appear only through the
    email they exchanged with those employees.

    Network Properties:

    - 36,692 nodes (email addresses, labeled `"-1"` to `"36690"`, each one less than its number in
      the source file, which counts from 0)
    - 367,662 arcs: each of the 183,831 pairs of addresses that exchanged email, once each way
    - Loaded as directed, unweighted; `to_undirected()` makes each pair one edge
    - Average degree: 10.02, once undirected
    - 1,065 components, the largest holding 92% of the addresses

    The arcs' directions don't record who wrote to whom: an arc runs each way between any two
    addresses linked by an email.

    Returns
    -------
    Graph
        The Enron email network

    See Also
    --------
    wiki_vote : A directed network whose arcs do record a direction.
    Graph.reciprocity : The share of arcs whose reverse is there too.
    Graph.to_undirected : Make each pair of addresses one edge.

    Notes
    -----
    Klimt, B. and Yang, Y. (2004). Introducing the Enron corpus. *First Conference on Email and
    Anti-Spam (CEAS)*.

    Leskovec, J., Lang, K. J., Dasgupta, A. and Mahoney, M. W. (2009). Community structure in large
    networks: natural cluster sizes and the absence of large well-defined clusters. *Internet
    Mathematics*, 6(1), 29-123.

    Examples
    --------
    Load the network. It loads as directed:

    ```{python}
    import edgecase as ec

    enron = ec.enron()
    print(enron.count_nodes(), enron.count_edges(), enron.is_directed())
    ```

    Every arc's reverse is there too, so the reciprocity is 1, and `to_undirected()` makes each
    pair of arcs one edge, half as many:

    ```{python}
    email = enron.to_undirected()

    enron.reciprocity(), email.count_edges()
    ```

    Each address's degree is then the number of addresses it exchanged email with, where the
    directed graph's profile would double every degree and core number:

    ```{python}
    email.plot_profile()
    ```

    An address exchanged email with 10 others on average, and one with 1,383. The largest of the
    1,065 components holds 92% of the addresses, and 727 of the others are pairs. The deepest
    core is the 43-core, of 275 addresses.

    Past 20,000 nodes, `plot()` draws each crowd of nodes that is small on screen as one disc, a
    stand-in, so the largest component is drawn as a field of them, with the small components in
    rows below and beside it:

    ```{python}
    email.plot(show_labels=False, seed=1)
    ```

    [Datasets](../user-guide/datasets.qmd#networks-from-data-repositories) lists the other
    networks from public collections.
    """
    return _load_dataset_from_file(
        "enron.mtx",
        directed=True,
        weighted=False,
        graph_name="Enron Email Network",
    )


def gnutella() -> Graph:
    """
    Gnutella peer-to-peer network.

    A snapshot of the Gnutella peer-to-peer file-sharing network on August 8, 2002, one of a series
    from that month published by Jure Leskovec and colleagues. Each node is a host running
    Gnutella, and each arc a connection from one host to another in the network's topology.

    Network Properties:

    - 6,301 nodes (hosts, labeled `"-1"` to `"6299"`, each one less than its number in the
      source file, which counts from 0)
    - 20,777 arcs (connections)
    - Directed, unweighted
    - Average degree: 6.59, in and out together
    - Two weak components: all the hosts but a pair are in one

    Returns
    -------
    Graph
        The Gnutella peer-to-peer network

    See Also
    --------
    wiki_vote : Another directed network with few arcs returned.
    Graph.strongly_connected_components : The hosts that can reach each other.
    Graph.reciprocity : The share of connections that run both ways.

    Notes
    -----
    Ripeanu, M., Foster, I. and Iamnitchi, A. (2002). Mapping the Gnutella network: properties of
    large-scale peer-to-peer systems and implications for system design. *IEEE Internet
    Computing*, 6(1), 50-57.

    Leskovec, J., Kleinberg, J. and Faloutsos, C. (2007). Graph evolution: densification and
    shrinking diameters. *ACM Transactions on Knowledge Discovery from Data*, 1(1), 2.

    Examples
    --------
    Load the network. The hosts are labeled by their numbers in the source file, less one:

    ```{python}
    import edgecase as ec

    gnutella = ec.gnutella()
    print(
        gnutella.count_nodes(), gnutella.count_edges(), gnutella.is_directed()
    )

    gnutella.get_node_df().head(3)
    ```

    The profile of the network's degrees, components and cores:

    ```{python}
    gnutella.plot_profile()
    ```

    The degree chart bends at 10: 4,411 of the 6,301 hosts, 70%, have ten edges or fewer, and past
    that the count falls off steeply, to a most of 97. All the hosts but a pair are in one weak
    component. The most common core number is 5, that of 2,090 hosts, a third of them, and the
    deepest core, the 10-core, has 268.

    No connection runs both ways, so the reciprocity is 0, and only 2,068 hosts, a third, can all
    reach each other along the arcs. Most of the others, 3,836 hosts, have no arcs out at all, so
    they reach no other host:

    ```{python}
    largest = max(gnutella.strongly_connected_components(), key=len)
    ids = gnutella.get_node_ids(limit=None)
    out_degrees = [gnutella.get_out_degree(n) for n in ids]

    gnutella.reciprocity(), len(largest), out_degrees.count(0)
    ```

    Drawn whole, the hosts are one dense mass, with a few small clusters hanging off it and the
    pair on its own:

    ```{python}
    gnutella.plot(show_labels=False, seed=1)
    ```

    [Datasets](../user-guide/datasets.qmd#networks-from-data-repositories) lists the other
    networks from public collections.
    """
    return _load_dataset_from_file(
        "gnutella.mtx",
        directed=True,
        weighted=False,
        graph_name="Gnutella P2P Network",
    )


def load_dataset(name: str, directed: bool = None, weighted: bool = False) -> Graph:
    """
    Load a dataset by name from the data directory.

    Automatically adds '.mtx' extension if not present. For registered datasets,
    metadata like directed/weighted flags are applied automatically unless overridden.

    Parameters
    ----------
    name
        Name of the dataset file (with or without .mtx extension)
    directed
        Override the graph type. If None, uses registry metadata or auto-detects from file.
    weighted
        Whether to treat edge weights as significant

    Returns
    -------
    Graph
        The loaded graph

    Raises
    ------
    RuntimeError
        If a remote dataset isn't cached yet and `EDGECASE_NO_DOWNLOAD=1` is set, or if its
        download fails.
    FileNotFoundError
        If no bundled or cached file has the name.

    See Also
    --------
    list_registered_datasets : List the names that load with the registry's metadata.
    get_dataset_info : Look up a dataset before loading it.
    karate_club : Load the karate club with the members' factions and roles.

    Notes
    -----
    Sixteen datasets are bundled with the package, as gzipped Matrix Market files (see
    `list_available_datasets()`). The two remote ones, `roadnet_pa` and `web_google`, are
    downloaded on first use from the project's GitHub repository and cached in
    `~/.cache/edgecase/datasets/`. Set `EDGECASE_NO_DOWNLOAD=1` to turn the download off.

    Examples
    --------
    A registered dataset loads under its registry name. Only the file is read, so the karate club
    comes without the `faction` and `role` that `karate_club()` adds:

    ```{python}
    import edgecase as ec

    karate = ec.load_dataset("karate")
    print(karate.get_graph_name(), karate.count_nodes(), karate.count_edges())

    print(karate.get_node_df().columns)
    ec.karate_club().get_node_df().columns
    ```

    Weights are dropped unless `weighted=True`. The neural network of *C. elegans* records the
    strength of each connection, which `celegans_neural()` keeps:

    ```{python}
    neural = ec.load_dataset("celegans_neural", weighted=True)
    neural.is_weighted(), ec.load_dataset("celegans_neural").is_weighted()
    ```

    [Datasets](../user-guide/datasets.qmd#loading-a-dataset) shows the other ways to load the
    datasets.
    """
    # Remove .mtx extension if present to check registry
    name_key = name.replace(".mtx", "")

    # Check registry for metadata
    if name_key in DATASET_REGISTRY:
        metadata = DATASET_REGISTRY[name_key]
        filename = metadata["filename"]
        location = metadata.get("location", "bundled")

        # Use registry metadata if not overridden
        if directed is None:
            directed = metadata.get("directed", None)
        graph_name = metadata.get("name", name_key)

        # Handle remote datasets - download if needed
        if location == "remote":
            compressed = metadata.get("compressed")
            if compressed:
                # Check if file exists locally in bundled data (for development)
                bundled_path = DATA_DIR / filename
                cache_path = CACHE_DIR / filename

                if not bundled_path.exists() and not cache_path.exists():
                    # Not bundled and not cached - need to download
                    if not ALLOW_DOWNLOAD:
                        raise RuntimeError(
                            f"Dataset '{name_key}' requires download but "
                            f"EDGECASE_NO_DOWNLOAD=1 is set.\n"
                            f"To enable downloads, unset the environment variable.\n"
                            f"Or manually download from: "
                            f"{DATASET_BASE_URL}/{compressed}"
                        )
                    # Download and decompress
                    _download_dataset(name_key, compressed)
    else:
        # Not in registry - use filename as-is (add .mtx if missing)
        filename = name if name.endswith(".mtx") else f"{name}.mtx"
        graph_name = name_key

    return _load_dataset_from_file(
        filename=filename, directed=directed, weighted=weighted, graph_name=graph_name
    )


__all__ = [
    "karate_club",
    "davis_southern_women",
    "florentine_families",
    "les_miserables",
    "dolphins",
    "football",
    "polbooks",
    "jazz",
    "celegans",
    "celegans_neural",
    "power_grid",
    "ca_grqc",
    "physics",
    "condmat",
    "wiki_vote",
    "pgp",
    "internet",
    "enron",
    "gnutella",
    "web_google",
    "christmas_carol",
    "christmas_carol_extraction",
    "flights_tables",
    "ossie_example",
    "go_slim",
    "load_dataset",
    "list_available_datasets",
    "list_registered_datasets",
    "get_dataset_info",
]

check_module(__name__)
