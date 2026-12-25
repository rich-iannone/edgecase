try:
    from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
    from importlib.metadata import version as _version
except ImportError:  # pragma: no cover
    from importlib_metadata import PackageNotFoundError as _PackageNotFoundError
    from importlib_metadata import version as _version

try:  # pragma: no cover
    __version__ = _version("edgecase")
except _PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"

# Import Rust core with Python wrapper for API compatibility
from edgecase.annotations import read_gaf
from edgecase.colors import (
    COLOR_PALETTES,
    get_palette,
    list_palettes,
)
from edgecase.context import Context
from edgecase.datasets import (
    ca_grqc,
    celegans,
    celegans_neural,
    christmas_carol,
    christmas_carol_extraction,
    condmat,
    davis_southern_women,
    dolphins,
    enron,
    flights_tables,
    florentine_families,
    football,
    get_dataset_info,
    gnutella,
    go_slim,
    internet,
    jazz,
    karate_club,
    les_miserables,
    list_available_datasets,
    list_registered_datasets,
    load_dataset,
    ossie_example,
    pgp,
    physics,
    polbooks,
    power_grid,
    web_google,
    wiki_vote,
)
from edgecase.errors import (
    CypherSchemaError,
    CypherSchemaWarning,
    CypherScopeWarning,
    CypherTypeWarning,
    EdgeNotFoundError,
    JoinPathError,
    NodeNotFoundError,
    OssieError,
)
from edgecase.example_networks import (
    causal,
    citations,
    control_flow,
    courses,
    currency,
    exams,
    food_web,
    friends,
    konigsberg,
    metro,
    molecules,
    offices,
    org_chart,
    payments,
    pipeline,
    project,
    proteins,
    teams,
    towns,
)
from edgecase.graph import (
    Edge,
    Graph,
    Node,
)
from edgecase.io import (
    from_adjacency_data,
    from_adjlist,
    from_biadjacency_matrix,
    from_csv,
    from_cypher,
    from_cytoscape,
    from_dict_of_dicts,
    from_dict_of_lists,
    from_dot,
    from_gexf,
    from_gml,
    from_graph6,
    from_graph_documents,
    from_graphml,
    from_graphrag,
    from_leda,
    from_matrix_market,
    from_multiline_adjlist,
    from_node_link,
    from_numpy_array,
    from_pajek,
    from_pandas_adjacency,
    from_pandas_edgelist,
    from_parquet,
    from_scipy_sparse_array,
    from_sif,
    from_sparse6,
    from_tree_data,
    from_triples,
    from_tsv_edge_list,
    load_kg,
    save_kg,
    to_adjacency_data,
    to_adjlist,
    to_cypher,
    to_cytoscape,
    to_dict_of_dicts,
    to_dict_of_lists,
    to_dot,
    to_gexf,
    to_gml,
    to_graph6,
    to_graphml,
    to_graphrag,
    to_latex,
    to_latex_raw,
    to_leda,
    to_multiline_adjlist,
    to_node_link,
    to_numpy_array,
    to_pajek,
    to_pandas_adjacency,
    to_pandas_edgelist,
    to_parquet,
    to_scipy_sparse_array,
    to_sif,
    to_sparse6,
    to_tree_data,
    to_tsv_edge_list,
)
from edgecase.multiplex import MultiplexGraph
from edgecase.obo import from_obo, read_obo
from edgecase.ossie import from_ossie, materialize, read_ossie, to_ossie, write_ossie
from edgecase.rdf import from_rdf, read_rdf, to_rdf
from edgecase.retrieval import Retrieval
from edgecase.svg_renderer import StepPlayer, runtime_tags, set_runtime, write_runtime

# Python-layer functionality
# Polars integration: Use Graph(nodes_df=..., edges_df=...) to create from DataFrames
# Use graph.get_node_df() and graph.get_edge_df() to export to DataFrames
from edgecase.tables import tbl_centrality, tbl_network_summary
from edgecase.vectors import Vector

# NetworkX interoperability (optional)
try:
    from edgecase.networkx import from_networkx, to_networkx

    _HAS_NETWORKX = True
except ImportError:
    _HAS_NETWORKX = False
    to_networkx = None
    from_networkx = None

# igraph interoperability (optional)
try:
    from edgecase.igraph_interop import from_igraph, to_igraph

    _HAS_IGRAPH = True
except ImportError:
    _HAS_IGRAPH = False
    to_igraph = None
    from_igraph = None

# Matrix utilities (always available)
from edgecase.matrix_utils import from_adjacency_matrix, to_adjacency_matrix

__all__ = [
    # Version
    "__version__",
    # Core classes
    "Graph",
    "MultiplexGraph",
    # Exceptions
    "NodeNotFoundError",
    "EdgeNotFoundError",
    "CypherSchemaWarning",
    "CypherTypeWarning",
    "CypherScopeWarning",
    "CypherSchemaError",
    "OssieError",
    "JoinPathError",
    "Node",
    "Edge",
    "Context",
    "Retrieval",
    "Vector",
    # I/O
    "to_networkx",
    "from_networkx",
    "to_igraph",
    "from_igraph",
    "to_adjacency_matrix",
    "from_adjacency_matrix",
    # Visualization
    "StepPlayer",
    "runtime_tags",
    "set_runtime",
    "write_runtime",
    # Palettes
    "get_palette",
    "list_palettes",
    # Tables
    "tbl_centrality",
    "tbl_network_summary",
    # File format I/O
    "from_graphml",
    "to_graphml",
    "from_gml",
    "to_gml",
    "from_sif",
    "to_sif",
    "from_tsv_edge_list",
    "to_tsv_edge_list",
    "from_gexf",
    "to_gexf",
    "from_node_link",
    "to_node_link",
    "from_cytoscape",
    "to_cytoscape",
    "from_parquet",
    "to_parquet",
    "from_csv",
    "from_pajek",
    "to_pajek",
    "from_leda",
    "to_leda",
    "to_latex",
    "to_latex_raw",
    "from_graph6",
    "to_graph6",
    "from_sparse6",
    "to_sparse6",
    "to_numpy_array",
    "from_numpy_array",
    "to_scipy_sparse_array",
    "from_scipy_sparse_array",
    "from_biadjacency_matrix",
    "to_pandas_adjacency",
    "from_pandas_adjacency",
    "to_pandas_edgelist",
    "from_pandas_edgelist",
    "to_adjlist",
    "from_adjlist",
    "to_multiline_adjlist",
    "from_multiline_adjlist",
    "to_adjacency_data",
    "from_adjacency_data",
    "to_tree_data",
    "from_tree_data",
    "to_dict_of_dicts",
    "from_dict_of_dicts",
    "to_dict_of_lists",
    "from_dict_of_lists",
    "to_cypher",
    "from_cypher",
    "to_dot",
    "from_dot",
    "from_triples",
    "from_graph_documents",
    "from_graphrag",
    "to_graphrag",
    "save_kg",
    "load_kg",
    "read_ossie",
    "write_ossie",
    "from_ossie",
    "to_ossie",
    "materialize",
    "read_obo",
    "from_obo",
    "read_gaf",
    "read_rdf",
    "from_rdf",
    "to_rdf",
    # Datasets
    "from_matrix_market",
    "load_dataset",
    "list_available_datasets",
    "karate_club",
    "davis_southern_women",
    "florentine_families",
    "les_miserables",
    "christmas_carol",
    "christmas_carol_extraction",
    "flights_tables",
    "ossie_example",
    "go_slim",
    "web_google",
    "ca_grqc",
    "celegans",
    "celegans_neural",
    "condmat",
    "dolphins",
    "enron",
    "football",
    "get_dataset_info",
    "gnutella",
    "internet",
    "jazz",
    "pgp",
    "physics",
    "polbooks",
    "power_grid",
    "wiki_vote",
    # Example networks
    "causal",
    "citations",
    "control_flow",
    "courses",
    "currency",
    "exams",
    "food_web",
    "friends",
    "konigsberg",
    "metro",
    "molecules",
    "offices",
    "org_chart",
    "payments",
    "pipeline",
    "project",
    "proteins",
    "teams",
    "towns",
]

# Exclude Rust types from documentation generation (they can't be introspected by quartodoc)
__gt_exclude__ = ["Node", "Edge"]
