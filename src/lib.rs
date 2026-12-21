//! EdgeCase: High-performance graph analysis library
//!
//! This is the Rust core that provides performance-critical graph algorithms
//! with Python bindings via PyO3.

use pyo3::prelude::*;

pub mod algorithms;
pub mod cypher;
mod edge_key;
pub mod graph;
pub mod layout;
mod matrix_market;
pub mod retrieval;
pub mod scene;
pub mod temporal;
pub mod utils;
pub mod vectors;

/// Initialize the Python module
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<graph::Graph>()?;
    m.add_class::<graph::Node>()?;
    m.add_class::<graph::Edge>()?;
    m.add_class::<graph::AdaStar>()?;
    m.add_class::<algorithms::generators::IndexPairs>()?;
    m.add_class::<vectors::Vector>()?;
    m.add_function(wrap_pyfunction!(vectors::vectors_from_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(vectors::vectors_to_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(vectors::node_vectors, m)?)?;
    m.add_function(wrap_pyfunction!(vectors::vector_top_k, m)?)?;
    m.add_function(wrap_pyfunction!(vectors::vector_knn_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(vectors::similar_vector_pairs, m)?)?;
    m.add_class::<vectors::SimilarityValues>()?;
    m.add_function(wrap_pyfunction!(vectors::read_similarity_values, m)?)?;
    m.add_function(wrap_pyfunction!(vectors::vector_similarity, m)?)?;
    m.add_function(wrap_pyfunction!(vectors::vector_index_query, m)?)?;
    m.add_function(wrap_pyfunction!(retrieval::retrieval_hops, m)?)?;
    m.add_function(wrap_pyfunction!(retrieval::retrieval_pagerank, m)?)?;
    m.add_function(wrap_pyfunction!(retrieval::retrieval_steiner, m)?)?;
    m.add_function(wrap_pyfunction!(retrieval::retrieval_paths, m)?)?;
    m.add_function(wrap_pyfunction!(retrieval::retrieval_degrees, m)?)?;
    m.add_function(wrap_pyfunction!(retrieval::retrieval_edges, m)?)?;
    m.add_function(wrap_pyfunction!(retrieval::retrieval_graph, m)?)?;

    // Algorithm functions
    m.add_function(wrap_pyfunction!(
        algorithms::centrality::betweenness_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality::load_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality::second_order_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality::average_neighbor_degree,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality::harmonic_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::centrality::pagerank, m)?)?;
    // Kernels with NetworkX's semantics, for the NetworkX backend
    m.add_function(wrap_pyfunction!(algorithms::nx_compat::nx_pagerank, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_compat::nx_betweenness_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_compat::nx_strongly_connected_components,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_compat::nx_random_shuffles,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::nx_compat::nx_asyn_lpa, m)?)?;
    m.add_class::<algorithms::nx_compat::NxLouvain>()?;
    m.add_class::<algorithms::nx_compat::NxWlGraph>()?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_compat::nx_greedy_modularity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_compat::nx_global_efficiency_sum,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_compat::nx_local_efficiency_sums,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality::knotty_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality::bridging_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality::laplacian_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality::closeness_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality::incremental_closeness_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality::degree_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality::edge_betweenness_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::path_queries::multi_source_distances,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::path_queries::multi_source_paths,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::path_queries::shortest_path_length,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::path_queries::has_path, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::path_queries::all_shortest_paths,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::dag::ancestors, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::dag::descendants, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::dag::topological_generations,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::dag::topological_generations_partial,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::dag::dag_longest_path, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::dag::condensation, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::dag::reachability_index, m)?)?;
    m.add_class::<algorithms::dag::ReachIndex>()?;
    m.add_function(wrap_pyfunction!(
        algorithms::dag::lowest_common_ancestor,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::dag::lowest_common_ancestors_of_pairs,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::community_detection::modularity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::community_detection::modularity_of_groups,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::community_detection::constant_potts_model,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::community_detection::overlapping_modularity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::community_detection::bipartite_modularity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::community_detection::leiden,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::community_detection::leiden_hierarchical,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::community_detection::leiden_hierarchical_part,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::community_detection::label_propagation_communities,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::community_detection::k_clique_communities,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality::betweenness_centrality_weighted,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::path_queries::bidirectional_dijkstra,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::dag::all_topological_sorts, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::dag::antichain_width, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::community_detection::partition_quality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::community_detection::greedy_modularity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::structure_basics::biconnected_components,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::structure_basics::local_bridges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::structure_basics::isolates, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::structure_basics::barycenter,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::structure_basics::nodes_within,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::traversal::bfs_search, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::traversal::dfs_search, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::traversal::bfs_beam_search, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::traversal::dfs_labeled_search,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::traversal::tree_graph, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::eulerian::eulerian_path, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::eulerian::has_eulerian_path,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::eulerian::eulerize, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::cuts::minimum_cut, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::cuts::stoer_wagner, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::cuts::gomory_hu, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::cuts::weighted_tree_graph, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::cuts::edge_disjoint_paths, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::cuts::node_disjoint_paths, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::cuts::triadic_census, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality_extra::subgraph_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality_extra::current_flow_betweenness_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality_extra::current_flow_closeness_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality_extra::group_betweenness_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality_extra::group_closeness_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality_extra::group_degree_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::centrality_extra::voterank, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality_extra::trophic_levels,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality_extra::local_reaching_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality_extra::betweenness_centrality_subset,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality_extra::effective_size,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality_extra::local_constraint,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality_extra::current_flow_betweenness_centrality_subset,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality_extra::edge_current_flow_betweenness_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality_extra::approximate_current_flow_betweenness_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality_extra::edge_betweenness_centrality_subset,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality_extra::edge_load_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::centrality_extra::prominent_group,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::mixing_cuts::square_clustering,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::mixing_cuts::butterflies, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::mixing_cuts::generalized_degree,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::mixing_cuts::average_degree_connectivity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::mixing_cuts::degree_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::mixing_cuts::cut_profile, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::branchings::optimum_branching,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::branchings::spanning_subgraph,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::branchings::edge_values, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::branchings::edge_triples, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::branchings::number_of_spanning_trees,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::branchings::random_spanning_tree,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::branchings::is_branching, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::branchings::to_prufer_sequence,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::branchings::from_prufer_sequence,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::branchings::partition_spanning_tree,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::branchings::random_spanning_tree_additive,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::branchings::join_trees, m)?)?;
    m.add_class::<algorithms::branchings::SpanningTreeIter>()?;
    m.add_class::<algorithms::branchings::ArborescenceIter>()?;
    m.add_function(wrap_pyfunction!(
        algorithms::matching_cover::blossom_max_weight_matching,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::matching_cover::hopcroft_karp_matching,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::matching_cover::bipartite_vertex_cover,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::matching_cover::min_weight_full_matching,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::matching_cover::min_edge_cover,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::matching_cover::min_weighted_vertex_cover,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::approximation::traveling_salesman,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::approximation::metric_closure,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::approximation::tree_decomposition,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::approximation::densest_subgraph,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::approximation::max_cut, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::isomorphism::match_graphs, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::weisfeiler_lehman::weisfeiler_lehman_rounds,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::weisfeiler_lehman::weisfeiler_lehman_counts,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::isomorphism::automorphism_cosets,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::canonical::canonical_labeling,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::isomorphism::largest_common_subgraph,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::isomorphism::simrank, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::connectivity_extras::chain_decomposition,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::connectivity_extras::dominators,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::connectivity_extras::k_edge_components,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::connectivity_extras::average_node_connectivity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::connectivity_extras::all_pairs_node_connectivity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::connectivity_extras::all_node_cuts,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::connectivity_extras::reference_graph,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::connectivity_extras::small_world,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::connectivity_extras::negative_edge_cycle,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::connectivity_extras::find_negative_cycle,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::connectivity_extras::goldberg_radzik,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::connectivity_extras::link_scores,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::products::graph_product, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::products::graph_power, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::products::random_k_lift, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::path_extras::shortest_path_predecessors,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::path_extras::floyd_warshall,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::path_extras::johnson, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::path_extras::astar, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::path_extras::simple_edge_paths,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::path_extras::shortest_simple_paths,
        m
    )?)?;
    m.add_class::<algorithms::path_extras::ShortestSimplePaths>()?;
    m.add_function(wrap_pyfunction!(algorithms::path_extras::alt_heuristic, m)?)?;
    m.add_class::<algorithms::path_extras::AltTable>()?;
    m.add_function(wrap_pyfunction!(algorithms::chordal::is_chordal, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::chordal::is_perfect_graph, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::chordal::chordal_graph_cliques,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::chordal::complete_to_chordal,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::chordal::junction_tree_parts,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::chordal::find_induced_nodes,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::chordal::enumerate_all_cliques,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::chordal::max_weight_clique, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::chordal::with_extra_edges, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::community_extra::fluid_communities,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::community_extra::kernighan_lin,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::community_extra::greedy_node_swap_bipartition,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::community_extra::fast_label_propagation,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::community_extra::semi_synchronous_label_propagation,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::community_extra::lukes_partitioning,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::community_extra::spread_labels,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::community_detection::community_levels,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::linalg::adjacency_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::linalg::exp_cosh_diagonals, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::linalg::spectral_bipartivity_value,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::linalg::incidence_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::linalg::laplacian_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::linalg::directed_laplacian_matrix,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::linalg::modularity_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::linalg::spectral_modularity_bipartition,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::linalg::magnetic_laplacian_matrix,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::linalg::magnetic_spectrum, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::linalg::bethe_hessian_matrix,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::linalg::modularity_spectrum,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::linalg::bethe_hessian_spectrum,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::linalg::algebraic_connectivity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::linalg::fiedler_vector, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::linalg::spectral_ordering, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::linalg::kemeny_constant, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::community::detect_communities,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::community::girvan_newman, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::cycles::find_cycles, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::cycles::simple_cycles, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::cycles::cycle_basis, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::cycles::minimum_cycle_basis,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::cycles::feedback_edge_set, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::modular::modular_decomposition,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::modular::is_cograph, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::cycles::directed_cycle_basis,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::connectivity::k_components, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::domirank::domirank, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::paths::shortest_path, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::paths::bellman_ford_shortest_path,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::paths::all_pairs_shortest_path_length,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::paths::all_pairs_shortest_path,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::paths::k_shortest_paths, m)?)?;
    m.add_class::<algorithms::path_search::PathAdjacency>()?;
    m.add_class::<algorithms::path_search::GoldbergRadzik>()?;
    m.add_class::<algorithms::nx_cliques::CliqueSearch>()?;
    m.add_class::<algorithms::nx_cliques::AllCliques>()?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_coloring::nx_greedy_color,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_coloring::nx_maximal_independent_set,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_coloring::nx_dominating_set,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_cliques::nx_max_weight_clique,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_cliques::nx_pyset_model_check,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_structure::nx_biconnected_dfs,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_structure::nx_chain_decomposition,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_structure::nx_cycle_basis,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_structure::nx_local_bridges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::nx_structure::nx_girth, m)?)?;
    m.add_class::<algorithms::nx_structure::ArcAdjacency>()?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_structure::nx_bipartite_color,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_structure::nx_immediate_dominators,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_structure::nx_is_aperiodic,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::nx_centrality::nx_hypot, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_centrality::nx_eigenvector_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_centrality::nx_katz_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::nx_centrality::nx_brandes, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_centrality::nx_link_scores,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_centrality::nx_community_link_scores,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::nx_centrality::nx_load_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::structure::k_core, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::structure::k_shell, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::structure::k_crust, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::structure::k_truss, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::structure::k_corona, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::matching::is_matching, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::matching::maximal_matching, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::matching::max_weight_matching,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::eulerian::is_eulerian, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::eulerian::is_semieulerian, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::eulerian::eulerian_circuit, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::bridges::bridges, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::bridges::has_bridges, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::node_vitality::node_vitality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::node_vitality::closeness_vitality_weighted,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::regularity::is_regular, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::regularity::is_k_regular, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::dispersion::dispersion, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::string_similarity::similar_string_pairs,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::string_similarity::string_scores,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::efficiency::global_efficiency,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::efficiency::local_efficiency,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::independent_set::maximal_independent_set,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::independent_set::maximum_independent_set,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::independent_set::is_independent_set,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::independent_set::find_maximal_independent_sets,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::dominating_set::is_dominating_set,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::dominating_set::dominating_set,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::dominating_set::min_weighted_dominating_set,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::spanning_trees::steiner_tree,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::spanning_trees::all_spanning_trees,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::spanning_trees::directed_steiner_tree,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::coloring::greedy_color, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::coloring::is_valid_coloring,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::coloring::chromatic_number_upper_bound,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::coloring::edge_coloring, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::line_graph::line_graph, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::line_graph::line_graph_node_mapping,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::flow::max_flow, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::flow::max_flow_value, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::flow::max_flow_details, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::flow::min_cost_flow, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::link_prediction::common_neighbors,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::link_prediction::jaccard_coefficient,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::link_prediction::adamic_adar_index,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::link_prediction::resource_allocation_index,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::link_prediction::preferential_attachment,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::contraction::contract_nodes,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::contraction::contracted_edge,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::contraction::contract_nodes_multi,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::contraction::quotient_graph,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::contraction::block_summary, m)?)?;
    m.add_class::<algorithms::contraction::Blocks>()?;
    m.add_function(wrap_pyfunction!(algorithms::levels::block_tree, m)?)?;
    m.add_class::<algorithms::levels::BlockTree>()?;
    m.add_function(wrap_pyfunction!(algorithms::contraction::core_nodes, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::contraction::ego_nodes, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::contraction::profile_counts,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::contraction::walk_sample, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::graph_ops::graph_union, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::graph_ops::graph_intersection,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::graph_ops::graph_difference,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::graph_ops::graph_symmetric_difference,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::graph_ops::graph_compose, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::graph_ops::graph_disjoint_union,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::graph_ops::transitive_closure,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::graph_ops::transitive_reduction,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::graph_ops::subgraph, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::graph_ops::edge_subgraph, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::graph_ops::to_adjacency_matrix,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::graph_ops::from_adjacency_matrix,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::communicability::communicability,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::communicability::communicability_exp,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::communicability::communicability_betweenness_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::percolation::percolation_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::percolation::node_percolation,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::percolation::edge_percolation,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::percolation::largest_component_size,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::percolation::percolation_threshold_analysis,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::distance_metrics::wiener_index,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::distance_metrics::hyper_wiener_index,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::distance_metrics::estrada_index,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::distance_metrics::resistance_distance,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::distance_metrics::resistance_distance_matrix,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::distance_metrics::kirchhoff_index,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::rich_club::rich_club_coefficient,
        m
    )?)?;

    // SimRank* similarity
    m.add_function(wrap_pyfunction!(
        algorithms::simrank::simrank_star_similarity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::simrank::simrank_star_similarity_pair,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::simrank::panther_similarity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::simrank::panther_vector_similarity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::simrank::generate_random_paths,
        m
    )?)?;

    // Propagation algorithms
    m.add_function(wrap_pyfunction!(
        algorithms::propagation::personalized_pagerank,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::propagation::random_walk_with_restart,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::propagation::heat_diffusion,
        m
    )?)?;

    // Bipartite algorithms
    m.add_function(wrap_pyfunction!(algorithms::bipartite::bipartite_sets, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::bipartite::odd_cycle, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::bipartite::bipartite_projection,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::bipartite::bipartite_degree_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::bipartite::bipartite_closeness_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::bipartite::bipartite_betweenness_centrality,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::bipartite::maximal_extendability,
        m
    )?)?;

    // Seed module discovery
    m.add_function(wrap_pyfunction!(
        algorithms::spanning_trees::prize_collecting_steiner_tree,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::spanning_trees::expand_seed_set,
        m
    )?)?;

    // Null models and randomization
    m.add_function(wrap_pyfunction!(
        algorithms::null_models::configuration_model,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::null_models::degree_preserving_rewire,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::null_models::expected_degree_graph,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::null_models::generate_stochastic_block_model,
        m
    )?)?;

    // Community benchmark generators
    m.add_function(wrap_pyfunction!(
        algorithms::generators::random_partition_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::generators::gaussian_random_partition,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::generators::relaxed_caveman_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::generators::lfr_benchmark, m)?)?;

    // Random graph models (growth, degree sequence, directed, geometric)
    m.add_function(wrap_pyfunction!(
        algorithms::random_models::random_regular_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::random_models::powerlaw_cluster_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::random_models::newman_watts_strogatz_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::random_models::connected_watts_strogatz_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::random_models::extended_barabasi_albert_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::random_models::dual_barabasi_albert_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::random_models::random_lobster_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::random_models::random_labeled_tree_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::random_models::random_powerlaw_tree_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::random_models::havel_hakimi_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::random_models::directed_configuration_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::random_models::directed_havel_hakimi_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::random_models::random_degree_sequence_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::random_models::joint_degree_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::random_models::gn_edges, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::random_models::gnr_edges, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::random_models::gnc_edges, m)?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::random_models::scale_free_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::random_models::random_k_out_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::random_models::waxman_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::random_models::soft_random_geometric_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::random_models::geographical_threshold_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::random_models::navigable_small_world_edges,
        m
    )?)?;

    // Bipartite, duplication, internet, expander and other special generators
    m.add_function(wrap_pyfunction!(
        algorithms::special_generators::bipartite_configuration_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::special_generators::bipartite_havel_hakimi_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::special_generators::bipartite_preferential_attachment_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::special_generators::bipartite_gnp_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::special_generators::bipartite_gnmk_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::special_generators::partial_duplication_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::special_generators::duplication_divergence_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::special_generators::random_clustered_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::special_generators::internet_as_graph,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::special_generators::margulis_gabber_galil_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::special_generators::chordal_cycle_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::special_generators::paley_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::special_generators::maybe_regular_expander_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::special_generators::random_regular_expander_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::special_generators::adjacency_second_eigenvalue,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::special_generators::grid_2d_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::special_generators::sudoku_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::special_generators::visibility_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::special_generators::interval_edges,
        m
    )?)?;

    // Network motif census
    m.add_function(wrap_pyfunction!(algorithms::motifs::motif_census, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::motifs::motif_significance, m)?)?;

    // Network proximity
    m.add_function(wrap_pyfunction!(
        algorithms::network_proximity::network_proximity,
        m
    )?)?;

    // Label propagation
    m.add_function(wrap_pyfunction!(
        algorithms::label_propagation::label_propagation,
        m
    )?)?;

    // Topological overlap
    m.add_function(wrap_pyfunction!(
        algorithms::topological_overlap::topological_overlap_matrix,
        m
    )?)?;

    // Network robustness
    m.add_function(wrap_pyfunction!(
        algorithms::robustness::network_robustness,
        m
    )?)?;

    // Influence maximization
    m.add_function(wrap_pyfunction!(
        algorithms::influence_maximization::influence_maximization,
        m
    )?)?;

    // Network smoothing
    m.add_function(wrap_pyfunction!(
        algorithms::network_smoothing::network_smooth,
        m
    )?)?;

    // WGCNA
    m.add_function(wrap_pyfunction!(
        algorithms::wgcna::soft_threshold_power,
        m
    )?)?;

    // Network comparison
    m.add_function(wrap_pyfunction!(
        algorithms::network_comparison::edge_overlap,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::network_comparison::differential_edges,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::network_comparison::graph_edit_distance,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::edit_distance::optimize_edit_paths,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::planarity::planar_embedding,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        algorithms::planarity::planarity_counterexample,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(algorithms::planarity::planar_layout, m)?)?;
    m.add_function(wrap_pyfunction!(algorithms::planarity::planar_faces, m)?)?;

    // Layout functions
    m.add_class::<layout::forces::ForceSimulation>()?;
    m.add_function(wrap_pyfunction!(layout::multilevel::force_layout, m)?)?;
    m.add_function(wrap_pyfunction!(layout::multilevel::graph_force_layout, m)?)?;
    m.add_function(wrap_pyfunction!(layout::algorithms::spring_layout, m)?)?;
    m.add_function(wrap_pyfunction!(
        layout::algorithms::kamada_kawai_layout,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(layout::algorithms::spectral_layout, m)?)?;
    m.add_function(wrap_pyfunction!(layout::algorithms::forceatlas2_layout, m)?)?;
    m.add_function(wrap_pyfunction!(layout::algorithms::arf_layout, m)?)?;
    m.add_function(wrap_pyfunction!(layout::routing::route_edges, m)?)?;
    m.add_function(wrap_pyfunction!(layout::overlap::remove_overlaps, m)?)?;
    m.add_function(wrap_pyfunction!(layout::packing::shelve_pieces, m)?)?;
    m.add_class::<layout::packing::BallPacker>()?;
    m.add_function(wrap_pyfunction!(
        layout::structured::graph_group_in_a_box,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(layout::structured::graph_rings, m)?)?;
    m.add_function(wrap_pyfunction!(
        layout::structured::py_principal_components,
        m
    )?)?;
    m.add_class::<scene::Scene>()?;
    m.add_class::<scene::Backdrop>()?;
    m.add_function(wrap_pyfunction!(scene::draw_backdrop, m)?)?;
    m.add_function(wrap_pyfunction!(scene::level_host, m)?)?;
    m.add_class::<scene::LevelHost>()?;
    m.add_function(wrap_pyfunction!(scene::open_levels, m)?)?;
    m.add_function(wrap_pyfunction!(scene::fit_viewbox, m)?)?;
    m.add_function(wrap_pyfunction!(scene::shade_stops, m)?)?;
    m.add_class::<scene::SceneBuilder>()?;
    m.add_function(wrap_pyfunction!(scene::tooltip_attrs, m)?)?;
    m.add_function(wrap_pyfunction!(scene::tooltip_table, m)?)?;
    m.add_function(wrap_pyfunction!(scene::marked_nodes, m)?)?;
    m.add_function(wrap_pyfunction!(scene::marked_edges, m)?)?;
    m.add_function(wrap_pyfunction!(scene::edge_ends, m)?)?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_module_initialization() {
        // Test that the module can be initialized
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "_core").unwrap();
            assert!(_core(&module).is_ok());
        });
    }
}
