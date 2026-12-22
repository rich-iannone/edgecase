//! Line graph construction
//!
//! The line graph L(G) of a graph G transforms edges into nodes.
//! Each edge in the original graph becomes a node in the line graph,
//! and two nodes in the line graph are connected if their corresponding
//! edges in the original graph share a common endpoint.
//!
//! This module provides:
//!
//! - `line_graph`: Construct the line graph of a given graph

use crate::graph::{Graph, Node};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

/// Construct the line graph L(G) of a graph G.
///
/// In the line graph:
/// - Each edge in G becomes a node in L(G)
/// - Two nodes in L(G) are connected if their corresponding edges in G share an endpoint
///
/// # Arguments
/// * `graph` - The input graph
/// * `create_using_directed` - If Some(true), create directed line graph; if Some(false), undirected;
///                             if None, match the directedness of input graph
///
/// # Returns
/// A new Graph representing the line graph
///
/// # Notes
/// - For undirected graphs: two edges are adjacent if they share a vertex
/// - For directed graphs: edge (u,v) connects to edge (v,w) if v is shared
/// - Node attributes in L(G) contain the original edge endpoints as "source" and "target"
/// - Self-loops in G create nodes in L(G) that connect to all edges incident to that vertex
#[pyfunction]
#[pyo3(signature = (graph, create_using_directed=None))]
pub fn line_graph(graph: &Graph, create_using_directed: Option<bool>) -> PyResult<Graph> {
    // Determine directedness of result graph
    let directed = create_using_directed.unwrap_or_else(|| graph.is_directed());

    // Create new graph for the line graph
    let mut lg = Graph::new_rust(directed, graph.is_weighted());

    // Get all edges from the original graph
    let edges_internal = graph.get_edges_internal();

    if edges_internal.is_empty() {
        return Ok(lg);
    }

    // The line graph node of each edge, by the edge's position in `edges_internal`
    let mut node_of: Vec<u64> = Vec::with_capacity(edges_internal.len());

    // Create a node in L(G) for each edge in G
    // First, detect if there are multi-edges (multiple edges between same endpoints)
    // If so, we need to include edge ID in label to make them unique
    let mut endpoint_counts: FxHashMap<(u64, u64), u32> = FxHashMap::default();
    for edge in edges_internal {
        let key = if edge.source <= edge.target {
            (edge.source, edge.target)
        } else {
            (edge.target, edge.source)
        };
        *endpoint_counts.entry(key).or_insert(0) += 1;
    }
    let has_multi_edges = endpoint_counts.values().any(|&count| count > 1);

    Python::with_gil(|py| -> PyResult<()> {
        for edge in edges_internal {
            // Create attributes dict with original edge endpoints
            let attrs = PyDict::new(py);
            attrs.set_item(intern!(py, "original_edge_id"), edge.id)?;
            attrs.set_item(intern!(py, "original_source"), edge.source)?;
            attrs.set_item(intern!(py, "original_target"), edge.target)?;

            // Get original edge weight if available
            if let Some(weight) = edge.weight {
                attrs.set_item(intern!(py, "original_weight"), weight)?;
            }

            // Create label from original edge
            // Include edge ID if there are multi-edges to ensure uniqueness
            let label = if has_multi_edges {
                format!("{}-{}-e{}", edge.source, edge.target, edge.id)
            } else {
                format!("{}-{}", edge.source, edge.target)
            };

            // Create node struct directly (all fields are public)
            let node = Node {
                id: 0, // Will be auto-assigned
                label: Some(label),
                attributes: Some(attrs.into()),
                types: 0,
                time: None,
            };

            node_of.push(lg.add_node_rust(node)?);
        }
        Ok(())
    })?;

    // Pairs of positions in `edges_internal`, one per line graph edge
    let mut pairs: Vec<(u32, u32)> = Vec::new();

    if graph.is_directed() {
        // For directed line graph: connect edge1 to edge2 if edge1.target == edge2.source
        // i.e., if edge1 = (u,v) and edge2 = (v,w), then edge1 -> edge2 in L(G). Each
        // (edge1, edge2) comes up once, so there's nothing to deduplicate.
        let mut vertex_outgoing: FxHashMap<u64, Vec<u32>> = FxHashMap::default();
        for (k, edge) in edges_internal.iter().enumerate() {
            vertex_outgoing
                .entry(edge.source)
                .or_default()
                .push(k as u32);
        }
        for (k, edge) in edges_internal.iter().enumerate() {
            // Find all edges that start from where this edge ends
            if let Some(outgoing_from_target) = vertex_outgoing.get(&edge.target) {
                let k = k as u32;
                pairs.extend(
                    outgoing_from_target
                        .iter()
                        .filter(|&&o| o != k)
                        .map(|&o| (k, o)),
                );
            }
        }
    } else {
        // For undirected graphs: edges are adjacent if they share any endpoint
        let mut vertex_to_edges: FxHashMap<u64, Vec<u32>> = FxHashMap::default();
        for (k, edge) in edges_internal.iter().enumerate() {
            vertex_to_edges
                .entry(edge.source)
                .or_default()
                .push(k as u32);
            if edge.source != edge.target {
                // Don't add twice for self-loops
                vertex_to_edges
                    .entry(edge.target)
                    .or_default()
                    .push(k as u32);
            }
        }

        // All edges incident to a vertex are pairwise adjacent in L(G), each pair ordered by
        // line graph node ID
        let at_vertex: Vec<&Vec<u32>> = vertex_to_edges.values().collect();
        let node_of = &node_of;
        pairs = at_vertex
            .par_iter()
            .with_min_len(64)
            .flat_map_iter(|edges| {
                edges.iter().enumerate().flat_map(move |(i, &e1)| {
                    edges[i + 1..].iter().map(move |&e2| {
                        if node_of[e1 as usize] < node_of[e2 as usize] {
                            (e1, e2)
                        } else {
                            (e2, e1)
                        }
                    })
                })
            })
            .collect();

        // Two edges share both endpoints only if they're parallel, and then they'd be joined
        // twice
        if has_multi_edges {
            let mut added_edges: FxHashSet<(u32, u32)> = FxHashSet::default();
            pairs.retain(|&pair| added_edges.insert(pair));
        }
    }

    lg.add_plain_edges(&node_of, &pairs);

    Ok(lg)
}

/// Get the inverse line graph mapping: returns a dict mapping line graph node IDs
/// to their original edge information (source, target, edge_id)
#[pyfunction]
pub fn line_graph_node_mapping(line_graph: &Graph) -> PyResult<Py<PyDict>> {
    Python::with_gil(|py| {
        let result = PyDict::new(py);

        for node_id in line_graph.get_node_ids() {
            if let Some(node) = line_graph.get_node(node_id) {
                if let Some(ref attrs) = node.attributes {
                    let attrs_dict = attrs.bind(py);

                    let info = PyDict::new(py);

                    if let Ok(Some(orig_edge_id)) = attrs_dict.get_item("original_edge_id") {
                        info.set_item("edge_id", orig_edge_id)?;
                    }
                    if let Ok(Some(orig_source)) = attrs_dict.get_item("original_source") {
                        info.set_item("source", orig_source)?;
                    }
                    if let Ok(Some(orig_target)) = attrs_dict.get_item("original_target") {
                        info.set_item("target", orig_target)?;
                    }
                    if let Ok(Some(orig_weight)) = attrs_dict.get_item("original_weight") {
                        info.set_item("weight", orig_weight)?;
                    }

                    result.set_item(node_id, info)?;
                }
            }
        }

        Ok(result.into())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Edge;

    #[test]
    fn test_line_graph_empty() {
        pyo3::prepare_freethreaded_python();

        let g = Graph::new_rust(false, false);
        let lg = line_graph(&g, None).unwrap();
        assert_eq!(lg.num_nodes(), 0);
        assert_eq!(lg.num_edges(), 0);
    }

    #[test]
    fn test_line_graph_single_edge() {
        pyo3::prepare_freethreaded_python();

        let mut g = Graph::new_rust(false, false);

        // Create nodes directly using struct initialization
        let node1 = Node {
            id: 0,
            label: Some("A".to_string()),
            attributes: None,
            types: 0,
            time: None,
        };
        let node2 = Node {
            id: 0,
            label: Some("B".to_string()),
            attributes: None,
            types: 0,
            time: None,
        };
        let n1_id = g.add_node_rust(node1).unwrap();
        let n2_id = g.add_node_rust(node2).unwrap();

        // Create edge directly using struct initialization
        let edge = Edge {
            id: 0,
            source: n1_id,
            target: n2_id,
            weight: None,
            attributes: None,
            types: 0,
            time: None,
            key: None,
        };
        g.add_edge_rust(edge).unwrap();

        let lg = line_graph(&g, None).unwrap();

        // Line graph of single edge has 1 node and 0 edges
        assert_eq!(lg.num_nodes(), 1);
        assert_eq!(lg.num_edges(), 0);
    }

    #[test]
    fn test_line_graph_path() {
        pyo3::prepare_freethreaded_python();

        // Path: A -- B -- C (2 edges)
        let mut g = Graph::new_rust(false, false);

        let n1 = g
            .add_node_rust(Node {
                id: 0,
                label: Some("A".to_string()),
                attributes: None,
                types: 0,
                time: None,
            })
            .unwrap();
        let n2 = g
            .add_node_rust(Node {
                id: 0,
                label: Some("B".to_string()),
                attributes: None,
                types: 0,
                time: None,
            })
            .unwrap();
        let n3 = g
            .add_node_rust(Node {
                id: 0,
                label: Some("C".to_string()),
                attributes: None,
                types: 0,
                time: None,
            })
            .unwrap();

        g.add_edge_rust(Edge {
            id: 0,
            source: n1,
            target: n2,
            weight: None,
            attributes: None,
            types: 0,
            time: None,
            key: None,
        })
        .unwrap(); // A-B
        g.add_edge_rust(Edge {
            id: 0,
            source: n2,
            target: n3,
            weight: None,
            attributes: None,
            types: 0,
            time: None,
            key: None,
        })
        .unwrap(); // B-C

        let lg = line_graph(&g, None).unwrap();

        // Line graph of path with 2 edges:
        // - 2 nodes (one for each edge)
        // - 1 edge (connecting them because they share vertex B)
        assert_eq!(lg.num_nodes(), 2);
        assert_eq!(lg.num_edges(), 1);
    }

    #[test]
    fn test_line_graph_triangle() {
        pyo3::prepare_freethreaded_python();

        // Triangle: A -- B -- C -- A (3 edges)
        let mut g = Graph::new_rust(false, false);

        let n1 = g
            .add_node_rust(Node {
                id: 0,
                label: Some("A".to_string()),
                attributes: None,
                types: 0,
                time: None,
            })
            .unwrap();
        let n2 = g
            .add_node_rust(Node {
                id: 0,
                label: Some("B".to_string()),
                attributes: None,
                types: 0,
                time: None,
            })
            .unwrap();
        let n3 = g
            .add_node_rust(Node {
                id: 0,
                label: Some("C".to_string()),
                attributes: None,
                types: 0,
                time: None,
            })
            .unwrap();

        g.add_edge_rust(Edge {
            id: 0,
            source: n1,
            target: n2,
            weight: None,
            attributes: None,
            types: 0,
            time: None,
            key: None,
        })
        .unwrap(); // A-B
        g.add_edge_rust(Edge {
            id: 0,
            source: n2,
            target: n3,
            weight: None,
            attributes: None,
            types: 0,
            time: None,
            key: None,
        })
        .unwrap(); // B-C
        g.add_edge_rust(Edge {
            id: 0,
            source: n3,
            target: n1,
            weight: None,
            attributes: None,
            types: 0,
            time: None,
            key: None,
        })
        .unwrap(); // C-A

        let lg = line_graph(&g, None).unwrap();

        // Line graph of triangle:
        // - 3 nodes (one for each edge)
        // - 3 edges (each pair of edges shares a vertex)
        // The line graph of K3 is also K3!
        assert_eq!(lg.num_nodes(), 3);
        assert_eq!(lg.num_edges(), 3);
    }

    #[test]
    fn test_line_graph_star() {
        pyo3::prepare_freethreaded_python();

        // Star: center connected to 4 leaves (4 edges)
        let mut g = Graph::new_rust(false, false);

        let center = g
            .add_node_rust(Node {
                id: 0,
                label: Some("center".to_string()),
                attributes: None,
                types: 0,
                time: None,
            })
            .unwrap();

        for i in 1..=4 {
            let leaf = g
                .add_node_rust(Node {
                    id: 0,
                    label: Some(format!("leaf{}", i)),
                    attributes: None,
                    types: 0,
                    time: None,
                })
                .unwrap();
            g.add_edge_rust(Edge {
                id: 0,
                source: center,
                target: leaf,
                weight: None,
                attributes: None,
                types: 0,
                time: None,
                key: None,
            })
            .unwrap();
        }

        let lg = line_graph(&g, None).unwrap();

        // Line graph of star with 4 edges:
        // - 4 nodes (one for each edge)
        // - 6 edges (K4: each pair of edges shares the center vertex)
        // The line graph of a star K_{1,n} is K_n
        assert_eq!(lg.num_nodes(), 4);
        assert_eq!(lg.num_edges(), 6); // C(4,2) = 6
    }

    #[test]
    fn test_line_graph_directed() {
        pyo3::prepare_freethreaded_python();

        // Directed chain: A -> B -> C (2 edges)
        let mut g = Graph::new_rust(true, false);

        let n1 = g
            .add_node_rust(Node {
                id: 0,
                label: Some("A".to_string()),
                attributes: None,
                types: 0,
                time: None,
            })
            .unwrap();
        let n2 = g
            .add_node_rust(Node {
                id: 0,
                label: Some("B".to_string()),
                attributes: None,
                types: 0,
                time: None,
            })
            .unwrap();
        let n3 = g
            .add_node_rust(Node {
                id: 0,
                label: Some("C".to_string()),
                attributes: None,
                types: 0,
                time: None,
            })
            .unwrap();

        g.add_edge_rust(Edge {
            id: 0,
            source: n1,
            target: n2,
            weight: None,
            attributes: None,
            types: 0,
            time: None,
            key: None,
        })
        .unwrap(); // A->B
        g.add_edge_rust(Edge {
            id: 0,
            source: n2,
            target: n3,
            weight: None,
            attributes: None,
            types: 0,
            time: None,
            key: None,
        })
        .unwrap(); // B->C

        let lg = line_graph(&g, None).unwrap();

        // Line graph of directed chain:
        // - 2 nodes (one for each edge)
        // - 1 edge: (A->B) connects to (B->C) because B is shared
        assert_eq!(lg.num_nodes(), 2);
        assert_eq!(lg.num_edges(), 1);
        assert!(lg.is_directed());
    }
}
