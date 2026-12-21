"""The cases of the scan: every public Graph method, with arguments filled in for a graph size.

A method's required arguments are filled by parameter name (`source` is node "0", `target`
the last node, and so on), or by an entry in OVERRIDES for the methods that need something
particular. A `seed=` argument, where there is one, is fixed so that the runs repeat. The
generators (`add_*_graph` and the like) start from an empty graph and are asked for about n
nodes. Methods in SKIP aren't run: they draw, open something interactive, read or write
files, call a language model, or give an output that grows exponentially with the graph.
"""

from __future__ import annotations

import inspect
import itertools
import math
import random
from functools import lru_cache

import edgecase as ec
import graphs
import yaml
from harness import ROOT, best_of

SKIP = {
    "plot": "draws",
    "plot_profile": "draws",
    "plot_traversal": "draws",
    "play": "interactive",
    "print_steps": "prints",
    "describe": "prints",
    "note": "step log",
    "record_traversal": "step log",
    "clear_steps": "step log",
    "summarize_communities": "calls a language model",
    "all_simple_paths": "output grows exponentially",
    "all_simple_edge_paths": "output grows exponentially",
    "all_spanning_trees": "output grows exponentially",
    "iter_spanning_trees": "output grows exponentially",
    "iter_spanning_arborescences": "output grows exponentially",
    "enumerate_all_cliques": "output grows exponentially",
    "all_topological_sorts": "output grows exponentially",
    "antichains": "output grows exponentially",
    "enumerate_trails": "output grows exponentially",
    "count_trails": "exponential time",
    "dag_to_branching": "output grows exponentially",
    "all_node_cuts": "output grows exponentially",
    "find_maximal_independent_sets": "output grows exponentially",
    "simple_cycles": "output grows exponentially",
    "shortest_simple_paths": "output grows exponentially",
    "graph_edit_distance": "exponential time",
    "optimal_edit_paths": "exponential time",
    "optimize_edit_paths": "exponential time",
    "optimize_graph_edit_distance": "exponential time",
    "atlas_graphs": "fixed small graphs",
    "count_nonisomorphic_trees": "output grows exponentially",
    "iter_nonisomorphic_trees": "output grows exponentially",
}

# Methods whose output is a fixed small graph, run at one size only
FIXED = {"add_named_graph", "add_sudoku_graph", "add_atlas_graph"}

# Methods whose output has about n^2 entries (edges, matrix cells or node pairs), so that the
# scan stops at a smaller n
DENSE = {
    "add_full_graph",
    "add_complete_bipartite_graph",
    "add_complete_multipartite_graph",
    "add_turan_graph",
    "add_paley_graph",
    "add_kneser_graph",
    "add_johnson_graph",
    "add_barbell_graph",
    "add_waxman_graph",
    "complement",
    "transitive_closure",
    "power",
    "adjacency_matrix",
    "attr_matrix",
    "bethe_hessian_matrix",
    "biadjacency_matrix",
    "incidence_matrix",
    "laplacian_matrix",
    "magnetic_laplacian_matrix",
    "modularity_matrix",
    "normalized_laplacian_matrix",
    "pairwise_similarity",
    "all_pairs_shortest_path",
    "johnson",
    "cn_soundarajan_hopcroft",
    "ra_index_soundarajan_hopcroft",
    "within_inter_cluster",
}


def _labels(n, step=1, start=0):
    return [str(i) for i in range(start, n, step)]


def _spread(n, count, start=0):
    step = max(1, n // count)
    return _labels(n, step, start)[:count]


def _prime(n, mod4=None):
    """The smallest prime >= n (and = 1 mod 4 if `mod4`)."""
    k = max(n, 5)
    while True:
        if all(k % d for d in range(2, math.isqrt(k) + 1)) and (mod4 is None or k % 4 == 1):
            return k
        k += 1


def _side(n):
    return max(2, math.isqrt(n))


def _even(n):
    return n - n % 2


GENERATORS = {
    "add_atlas_graph": lambda n: {"index": 100},
    "add_balanced_tree": lambda n: {"k": 2, "h": max(1, round(math.log2(n)) - 1)},
    "add_barbell_graph": lambda n: {"m1": _side(n), "m2": n - 2 * _side(n)},
    "add_binomial_tree": lambda n: {"order": max(1, round(math.log2(n)))},
    "add_bipartite_configuration_model": lambda n: {
        "aseq": [2] * (n // 2),
        "bseq": [2] * (n // 2),
    },
    "add_bipartite_gnm_graph": lambda n: {"n1": n // 2, "n2": n // 2, "m": 2 * n},
    "add_bipartite_gnp_graph": lambda n: {"n1": n // 2, "n2": n // 2, "p": 8 / n},
    "add_bipartite_havel_hakimi_graph": lambda n: {"aseq": [2] * (n // 2), "bseq": [2] * (n // 2)},
    "add_bipartite_preferential_attachment_graph": lambda n: {"aseq": [2] * (n // 2), "p": 0.5},
    "add_caveman_graph": lambda n: {"num_cliques": n // 10, "clique_size": 10},
    "add_chordal_cycle_graph": lambda n: {"p": _prime(n)},
    "add_circulant_graph": lambda n: {"n": n, "offsets": [1, 2]},
    "add_complete_bipartite_graph": lambda n: {"n1": n // 2, "n2": n // 2},
    "add_complete_multipartite_graph": lambda n: {"sizes": [n // 4] * 4},
    "add_connected_caveman_graph": lambda n: {"num_cliques": n // 10, "clique_size": 10},
    "add_connected_watts_strogatz_graph": lambda n: {"n": n, "k": 4, "p": 0.1},
    "add_directed_configuration_model": lambda n: {
        "in_degree_sequence": [2] * n,
        "out_degree_sequence": [2] * n,
    },
    "add_directed_havel_hakimi_graph": lambda n: {
        "in_degree_sequence": [2] * n,
        "out_degree_sequence": [2] * n,
    },
    "add_dual_barabasi_albert_graph": lambda n: {"n": n, "m1": 1, "m2": 3, "p": 0.5},
    "add_duplication_divergence_graph": lambda n: {"n": n, "p": 0.3},
    "add_extended_barabasi_albert_graph": lambda n: {"n": n, "m": 2, "p": 0.1, "q": 0.1},
    "add_full_rary_tree": lambda n: {"r": 3, "n": n},
    "add_gaussian_random_partition_graph": lambda n: {
        "n": n,
        "mean_size": 50,
        "shape": 10,
        "p_in": 0.1,
        "p_out": 2 / n,
    },
    "add_generalized_petersen_graph": lambda n: {"n": n // 2, "k": 2},
    "add_geographical_threshold_graph": lambda n: {"n": n, "theta": n / 4},
    "add_gnm_graph": lambda n: {"n": n, "m": 2 * n},
    "add_gnp_graph": lambda n: {"n": n, "p": 4 / n},
    "add_gnr_graph": lambda n: {"n": n, "p": 0.5},
    "add_grid_2d": lambda n: {"rows": _side(n), "cols": _side(n)},
    "add_grid_graph": lambda n: {"dims": [_side(n), _side(n)]},
    "add_havel_hakimi_graph": lambda n: {"degree_sequence": [2] * n},
    "add_hexagonal_lattice_graph": lambda n: {"rows": _side(n // 2), "cols": _side(n // 2)},
    "add_hypercube_graph": lambda n: {"d": max(1, round(math.log2(n)))},
    "add_interval_graph": lambda n: {"intervals": [(i, i + 3) for i in range(n)]},
    "add_johnson_graph": lambda n: {"n": max(3, math.isqrt(2 * n)), "k": 2},
    "add_joint_degree_graph": lambda n: {"joint_degrees": {2: {2: _even(n)}}},
    "add_kneser_graph": lambda n: {"n": max(5, math.isqrt(2 * n)), "k": 2},
    "add_ladder_graph": lambda n: {"n": n // 2},
    "add_lcf_graph": lambda n: {"n": _even(n), "shifts": [5, -5]},
    "add_lfr_graph": lambda n: {"n": n, "mu": 0.1, "average_degree": 5},
    "add_lollipop_graph": lambda n: {"m": _side(n), "n": n - _side(n)},
    "add_margulis_gabber_galil_graph": lambda n: {"n": _side(n)},
    "add_maybe_regular_expander": lambda n: {"n": n, "d": 4},
    "add_mycielski_graph": lambda n: {"n": max(2, round(math.log2(n / 3)) + 2)},
    "add_named_graph": lambda n: {"name": "petersen"},
    "add_navigable_small_world_graph": lambda n: {"n": _side(n)},
    "add_newman_watts_strogatz_graph": lambda n: {"n": n, "k": 4, "p": 0.1},
    "add_paley_graph": lambda n: {"p": _prime(n, mod4=True)},
    "add_partial_duplication_graph": lambda n: {"n": n, "n_initial": 5, "p": 0.5, "q": 0.5},
    "add_planted_partition_graph": lambda n: {
        "num_groups": n // 50,
        "group_size": 50,
        "p_in": 0.1,
        "p_out": 1 / n,
    },
    "add_powerlaw_cluster_graph": lambda n: {"n": n, "m": 2, "p": 0.1},
    "add_prefix_tree": lambda n: {
        "paths": [[str(c) for c in f"{i:05d}"] for i in random.Random(n).sample(range(10**5), n)]
    },
    "add_prism_graph": lambda n: {"n": n // 2},
    "add_random_clustered_graph": lambda n: {"joint_degree_sequence": [(2, 1)] * (n - n % 6)},
    "add_random_degree_sequence_graph": lambda n: {"degree_sequence": [2] * n},
    "add_random_geometric_graph": lambda n: {"n": n, "radius": math.sqrt(4 / (math.pi * n))},
    "add_random_k_out_graph": lambda n: {"n": n, "k": 3, "alpha": 1.0},
    "add_random_kernel_graph": lambda n: {
        "n": n,
        "kernel_integral": lambda u, w, z: 4 * (z - w),
        "kernel_root": lambda u, w, r: w + r / 4,
    },
    "add_random_lobster": lambda n: {"n": n // 3, "p1": 0.5, "p2": 0.5},
    "add_random_powerlaw_tree": lambda n: {"n": n, "tries": 100_000},
    "add_random_partition_graph": lambda n: {
        "sizes": [50] * (n // 50),
        "p_in": 0.1,
        "p_out": 1 / n,
    },
    "add_random_regular_expander_graph": lambda n: {"n": n, "d": 4},
    "add_random_regular_graph": lambda n: {"n": _even(n), "d": 3},
    "add_relaxed_caveman_graph": lambda n: {"num_cliques": n // 10, "clique_size": 10, "p": 0.1},
    "add_ring_of_cliques": lambda n: {"num_cliques": n // 10, "clique_size": 10},
    "add_soft_random_geometric_graph": lambda n: {
        "n": n,
        "radius": math.sqrt(4 / (math.pi * n)),
    },
    "add_tadpole_graph": lambda n: {"m": 10, "n": n - 10},
    "add_triangular_lattice_graph": lambda n: {"rows": _side(n // 2), "cols": _side(n // 2)},
    "add_turan_graph": lambda n: {"n": n, "r": 4},
    "add_visibility_graph": lambda n: {"series": [random.Random(n).random() for _ in range(n)]},
    "add_windmill_graph": lambda n: {"n": n // 4, "k": 5},
}


class Context:
    """What the argument fills can draw on: the size, the family, and the graph."""

    def __init__(self, family: str, n: int, g: ec.Graph):
        self.family = family
        self.n = n
        self.g = g
        self.last = str(n - 1)

    def twin(self) -> ec.Graph:
        return graphs.build(self.family, self.n)

    def groups(self) -> list[list[str]]:
        return [_labels(self.n, 5, start) for start in range(5)]

    def group_of(self) -> dict[str, int]:
        return {str(i): i % 5 for i in range(self.n)}

    def scores(self) -> dict[str, float]:
        rng = random.Random(self.n)
        return {str(i): rng.random() for i in range(self.n)}

    def degrees(self) -> dict[str, int]:
        found = dict.fromkeys(_labels(self.n), 0)
        for a, b in graphs.edge_list(self.family, self.n)[1]:
            found[str(a)] += 1
            found[str(b)] += 1
        return found

    def vectors(self):
        rng = random.Random(self.n)
        return [[rng.random() for _ in range(8)] for _ in range(self.n)]


def _small(directed=False):
    return ec.Graph.from_edges([("a", "b"), ("b", "c"), ("c", "a")], directed=directed)


# Fills by parameter name
FILLS = {
    "source": lambda c: "0",
    "target": lambda c: c.last,
    "node": lambda c: "0",
    "node_1": lambda c: "0",
    "node_2": lambda c: "1",
    "candidate": lambda c: "0",
    "root": lambda c: "0",
    "nodes": lambda c: _spread(c.n, 10),
    "S": lambda c: _labels(c.n // 2),
    "sources": lambda c: _spread(c.n, 10),
    "targets": lambda c: _spread(c.n, 10, start=5),
    "group": lambda c: _spread(c.n, 10),
    "set_a": lambda c: _spread(c.n, 10),
    "set_b": lambda c: _spread(c.n, 10, start=5),
    "subgraph_nodes": lambda c: _labels(c.n // 2),
    "top_nodes": lambda c: _labels(c.n, 2),
    "terminal_nodes": lambda c: _spread(c.n, 10),
    "seeds": lambda c: _spread(c.n, 5),
    "k": lambda c: 3,
    "q": lambda c: 0.5,
    "p": lambda c: 0.1,
    "distance": lambda c: 3,
    "steps": lambda c: c.n,
    "walk_length": lambda c: 3,
    "sample_size": lambda c: 100,
    "stretch": lambda c: 3.0,
    "max_size": lambda c: 10,
    "agg": lambda c: "mean",
    "attribute": lambda c: "group",
    "label_name": lambda c: "group",
    "node_attr": lambda c: "group",
    "edge_attr": lambda c: "weight",
    "group_by": lambda c: "group",
    "ring_by": lambda c: "group",
    "other": lambda c: c.twin(),
    "pattern": lambda c: _small(c.g.is_directed()),
    "communities": lambda c: c.groups(),
    "partition": lambda c: c.groups(),
    "scores": lambda c: c.scores(),
    "personalization": lambda c: {"0": 1.0},
    "known_labels": lambda c: {"0": 0, "1": 1},
    "prizes": lambda c: {str(i): 8.0 for i in range(0, c.n, 100)},
    "value": lambda c: "score",
    "edge": lambda c: ("0", c.last),
    "x": lambda c: ["0"],
    "y": lambda c: [c.last],
    "z": lambda c: [str(c.n // 2)],
    "query": lambda c: "MATCH (a)-->(b)-->(c) RETURN a, b, c",
    "text": lambda c: "1",
    "predicate": lambda c: lambda node: node.id % 2 == 0,
    "conditions": lambda c: lambda node_id: node_id % 50 == 0,
    "mapping": lambda c: {str(i): f"v{i}" for i in range(c.n)},
    "community": lambda c: 0,
    "label": lambda c: "0",
    "node_id": lambda c: 1,
    "edge_id": lambda c: 1,
    "node_ids": lambda c: list(range(1, c.n + 1, 10)),
    "edge_ids": lambda c: c.g.get_edge_ids()[::10],
    "degree_sequence": lambda c: [2] * c.n,
    "weights": lambda c: [4.0] * c.n,
    "n": lambda c: 10,
    "func": lambda c: lambda value: value,
    "values": lambda c: list(range(c.n)),
    "graphs": lambda c: [c.g, c.twin()],
    "sequence": lambda c: [random.Random(c.n).randrange(c.n) for _ in range(c.n - 2)],
}


def _with_vectors(c):
    c.g.set_node_vectors("embedding", c.vectors())


def _edge_selection(c):
    """Select one of every ten edges, for the traversals that start from edges."""
    c.g.select_edges_by_id(c.g.get_edge_ids(limit=None)[::10])


def _matching(c):
    return [edge_id for edge_id in c.g.maximal_matching()]


# Per-method arguments, given the context; a `prepare` key changes the graph beforehand
OVERRIDES = {
    "ancestors": lambda c: {"node": c.last},
    "delete_edge": lambda c: {"source": "0", "target": "1"},
    "colorize_node_attrs": lambda c: {"node_attr_from": "group"},
    "rescale_node_attrs": lambda c: {"node_attr_from": "score"},
    "layout_multipartite": lambda c: {"subset_key": "group"},
    "rescale_layout": lambda c: {"prepare": lambda c: c.g.layout_circular()},
    "select_match": lambda c: {"query": "MATCH (a)-->(b)-->(c)"},
    "subgraph": lambda c: {"nodes": list(range(1, c.n // 2 + 1))},
    "motif_significance": lambda c: {"n_random": 10},
    "is_aperiodic": lambda c: {"prepare": lambda c: c.g.add_edge(c.last, "0")},
    "node_redundancy": lambda c: {"nodes": [v for v, d in c.degrees().items() if d >= 2]},
    "find_negative_cycle": lambda c: {
        "prepare": lambda c: c.g.add_edge("1", "0", weight=-100.0),
    },
    "add_edge": lambda c: {"source": "0", "target": c.last},
    "add_edges": lambda c: {"edges": [(str(i), str(i + 2)) for i in range(c.n - 2)]},
    "add_edge_by_id": lambda c: {"source": 1, "target": c.n},
    "add_edges_by_id": lambda c: {"edges": [(i, i + 2) for i in range(1, c.n - 1)]},
    "add_nodes": lambda c: {"nodes": [f"new{i}" for i in range(c.n)]},
    "upsert_nodes": lambda c: {"nodes": [f"new{i}" for i in range(c.n)]},
    "upsert_edges": lambda c: {"edges": [(str(i), str(i + 2)) for i in range(c.n - 2)]},
    "merge_nodes": lambda c: {"nodes": _spread(c.n, 10)},
    "is_simple_path": lambda c: {"nodes": _labels(c.n)},
    "is_dominating_set": lambda c: {"nodes": _labels(c.n, 2)},
    "is_vertex_cover": lambda c: {"nodes": _labels(c.n, 2)},
    "is_independent_set": lambda c: {"nodes": _labels(c.n, 2)},
    "is_bipartite_node_set": lambda c: {"nodes": _labels(c.n, 2)},
    "contract_nodes_multi": lambda c: {"nodes": _spread(c.n, 10)},
    "select_nodes_in_neighborhood": lambda c: {"nodes": _spread(c.n, 10)},
    "select_edges_by_node": lambda c: {"nodes": _spread(c.n, 10)},
    "triad_type": lambda c: {"nodes": ["0", "1", "2"]},
    "is_matching": lambda c: {"edges": _matching(c)},
    "is_maximal_matching": lambda c: {"edges": _matching(c)},
    "is_perfect_matching": lambda c: {"edges": _matching(c)},
    "is_edge_cover": lambda c: {"edges": c.g.get_edge_ids()},
    "edge_subgraph": lambda c: {"edges": c.g.get_edge_ids()[::2]},
    "is_valid_coloring": lambda c: {"coloring": c.g.greedy_color()},
    "is_valid_edge_coloring": lambda c: {"coloring": c.g.edge_coloring()},
    "module_annotation_enrichment": lambda c: {
        "communities": c.group_of(),
        "attribute": "side",
    },
    "subgraph_enrichment": lambda c: {"subgraph_nodes": _labels(c.n // 2), "attribute": "side"},
    "heat_diffusion": lambda c: {"seeds": {"0": 1.0, "1": 1.0}},
    "random_walk_with_restart": lambda c: {"seeds": {"0": 1.0, "1": 1.0}},
    "retrieve": lambda c: {"seeds": ["0"]},
    "expand_seed_set": lambda c: {"seeds": _labels(5)},
    "label_propagation": lambda c: {"known_labels": {"0": 0, "1": 1}},
    "update_communities": lambda c: {"previous": c.g.cmty_leiden_hierarchical(seed=1)},
    "community_context": lambda c: {
        "community": 0,
        "prepare": lambda c: c.g.cmty_leiden_hierarchical(seed=1),
    },
    "is_lowest_common_ancestor": lambda c: {"node_1": "1", "node_2": "2", "candidate": "0"},
    "lowest_common_ancestor": lambda c: {"node_1": "1", "node_2": "2"},
    "all_lowest_common_ancestors": lambda c: {"node_1": "1", "node_2": "2"},
    "is_k_edge_connected": lambda c: {"k": 2},
    "is_locally_k_edge_connected": lambda c: {"source": "0", "target": c.last, "k": 2},
    "k_edge_augmentation": lambda c: {"k": 2},
    "is_k_regular": lambda c: {"k": 2},
    "rooted_product": lambda c: {"other": _small(c.g.is_directed()), "root": "a"},
    "cartesian_product": lambda c: {"other": _small(c.g.is_directed())},
    "corona_product": lambda c: {"other": _small(c.g.is_directed())},
    "lexicographic_product": lambda c: {"other": _small(c.g.is_directed())},
    "strong_product": lambda c: {"other": _small(c.g.is_directed())},
    "tensor_product": lambda c: {"other": _small(c.g.is_directed())},
    "modular_product": lambda c: {"other": _small(c.g.is_directed())},
    "largest_common_subgraph": lambda c: {"other": _small(c.g.is_directed())},
    "to_nested_tuple": lambda c: {"root": "0"},
    "lukes_partitioning": lambda c: {"max_size": 10},
    "vector_search": lambda c: {"query": "0", "name": "embedding", "prepare": _with_vectors},
    "add_knn_edges": lambda c: {"name": "embedding", "prepare": _with_vectors},
    "get_node_vectors": lambda c: {"name": "embedding", "prepare": _with_vectors},
    "layout_embedding": lambda c: {"embedding": "embedding", "prepare": _with_vectors},
    "set_node_vectors": lambda c: {"name": "embedding", "vectors": c.vectors()},
    "set_node_attrs": lambda c: {"node_attr": "x", "values": list(range(c.n))},
    "set_edge_attrs": lambda c: {"edge_attr": "x", "values": 1},
    "get_edge_attrs": lambda c: {"edge_attr": "weight"},
    "get_edge_attrs_by_id": lambda c: {"edge_attr": "weight"},
    "mutate_node_attrs_ws": lambda c: {
        "node_attr": "score",
        "func": lambda value: value,
        "prepare": lambda c: c.g.select_nodes(lambda node: True),
    },
    "mutate_edge_attrs_ws": lambda c: {
        "edge_attr": "x",
        "func": lambda value: value,
        "prepare": lambda c: c.g.set_edge_attrs("x", 1).select_edges(lambda edge: True),
    },
    "select_last_nodes_created": lambda c: {"n": c.n // 2},
    "select_last_edges_created": lambda c: {"n": c.n // 2},
    "random_k_lift": lambda c: {"k": 2},
    "power": lambda c: {"k": 2},
    "configuration_model": lambda c: {"degree_sequence": [2] * c.n},
    "generate_stochastic_block_model": lambda c: {
        "sizes": [c.n // 2, c.n - c.n // 2],
        "p_matrix": [4 / c.n, 0.5 / c.n, 0.5 / c.n, 4 / c.n],
    },
    "from_edges": lambda c: {"edges": [(str(i), str(i + 1)) for i in range(c.n - 1)]},
    "from_prufer_sequence": lambda c: {
        "sequence": [random.Random(c.n).randrange(c.n) for _ in range(c.n - 2)]
    },
    "from_nested_tuple": lambda c: {"sequence": c.g.to_nested_tuple("0")},
    "join_trees": lambda c: {"rooted_trees": [(c.g, "0"), (c.twin(), "0")]},
    "is_valid_tree_degree_sequence": lambda c: {"degree_sequence": [1, 1] + [2] * (c.n - 2)},
    "compose_all": lambda c: {"graphs": [c.g, c.twin()]},
    "union_all": lambda c: {"graphs": [c.g, c.twin()]},
    "disjoint_union_all": lambda c: {"graphs": [c.g, c.twin()]},
    "intersection_all": lambda c: {"graphs": [c.g, c.twin()]},
    "trav_out_until": lambda c: {
        "conditions": lambda node_id: node_id % 50 == 0,
        "prepare": lambda c: c.g.select_nodes_by_id([1]),
    },
    "trav_in_until": lambda c: {
        "conditions": lambda node_id: node_id % 50 == 0,
        "prepare": lambda c: c.g.select_nodes_by_id([c.n]),
    },
    "trav_out_node": lambda c: {"prepare": _edge_selection},
    "trav_in_node": lambda c: {"prepare": _edge_selection},
}

# Traversals and _ws methods act on a selection; these start from one of every ten nodes
SELECTION = (
    "trav_",
    "delete_nodes_ws",
    "delete_edges_ws",
    "set_node_attrs_ws",
    "set_edge_attrs_ws",
    "rev_edge_dir_ws",
    "add_reverse_edges_ws",
    "fully_connect_nodes_ws",
    "transform_to_subgraph_ws",
    "get_node_df_ws",
    "get_edge_df_ws",
    "invert_",
    "clear_selection",
    "count_selected",
    "get_selected",
)


@lru_cache(maxsize=1)
def sections() -> dict[str, str]:
    """The API reference section of each Graph method, from great-docs.yml."""
    config = yaml.safe_load((ROOT / "great-docs.yml").read_text())
    found = {}
    for section in config["reference"]["sections"]:
        for item in section.get("contents", []):
            name = item if isinstance(item, str) else item.get("name", "")
            if name.startswith("Graph."):
                found.setdefault(name.removeprefix("Graph."), section["title"])
    return found


def methods() -> list[str]:
    """Every public Graph method, by name."""
    names = []
    for name in sorted(dir(ec.Graph)):
        if name.startswith("_"):
            continue
        if isinstance(inspect.getattr_static(ec.Graph, name), property):
            continue
        if callable(getattr(ec.Graph, name)):
            names.append(name)
    return names


def is_generator(name: str) -> bool:
    """Whether a method adds a generated graph (and so starts from an empty one)."""
    if name in GENERATORS:
        return True
    return name.startswith("add_") and name.endswith(("_graph", "_tree", "_model"))


def _required(fn) -> list[str]:
    params = inspect.signature(fn).parameters.values()
    return [
        p.name
        for p in params
        if p.default is p.empty
        and p.name != "self"
        and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    ]


def arguments(name: str, c: Context) -> tuple[dict, object]:
    """The keyword arguments for a method, and a function to run on the graph beforehand."""
    fn = getattr(ec.Graph, name)
    if name in GENERATORS:
        kwargs = GENERATORS[name](c.n)
    elif is_generator(name):
        kwargs = {p: c.n for p in _required(fn) if p == "n"}
    else:
        kwargs = {}
    if name in OVERRIDES:
        kwargs.update(OVERRIDES[name](c))
    prepare = kwargs.pop("prepare", None)
    for param in _required(fn):
        if param not in kwargs:
            if param not in FILLS:
                raise KeyError(f"no fill for parameter {param!r}")
            kwargs[param] = FILLS[param](c)
    if "seed" in inspect.signature(fn).parameters:
        kwargs.setdefault("seed", 1)
    return kwargs, prepare


def _consume(result):
    """Exhaust a lazy result, so that the work it stands for is timed."""
    if inspect.isgenerator(result) or isinstance(result, itertools.chain):
        return next(result, None)
    return result


def describe(kwargs: dict) -> str:
    """A short account of the arguments, for the results table."""

    def short(value):
        if isinstance(value, ec.Graph):
            return "<graph>"
        if callable(value):
            return "<function>"
        if isinstance(value, (list, tuple, dict, set)) and len(value) > 3:
            return f"<{type(value).__name__} of {len(value)}>"
        return repr(value)

    return ", ".join(f"{key}={short(value)}" for key, value in kwargs.items())


def run_case(name: str, family: str, n: int, repeat: int = 5, budget: float = 1.0) -> dict:
    """Time one method on one graph family at size n."""
    fn = getattr(ec.Graph, name)
    static = isinstance(inspect.getattr_static(ec.Graph, name), (staticmethod, classmethod))

    used = {}

    def setup():
        g = graphs.build("empty" if is_generator(name) else family, n)
        c = Context(family, n, g)
        kwargs, prepare = arguments(name, c)
        if prepare is not None:
            prepare(c)
        elif name.startswith(SELECTION):
            g.select_nodes_by_id(list(range(1, n + 1, 10)))
        used["arguments"] = describe(kwargs)
        return g, kwargs

    def run(arg):
        g, kwargs = arg
        return _consume(fn(**kwargs) if static else getattr(g, name)(**kwargs))

    seconds, repeats, _ = best_of(run, setup, repeat=repeat, budget=budget)
    return {"status": "ok", "seconds": seconds, "repeats": repeats, **used}
