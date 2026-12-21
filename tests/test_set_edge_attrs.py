import pytest
import edgecase as ec


class TestSetEdgeAttrsBasic:
    """Test basic functionality of set_edge_attrs()."""

    def test_set_edge_attr_all_edges_single_value(self):
        """Set same value for all edges."""
        G = ec.Graph(directed=True)
        G.add_node("A")
        G.add_node("B")
        G.add_node("C")
        G.add_node("D")
        G.add_edge("A", "B")
        G.add_edge("B", "C")
        G.add_edge("C", "D")

        G.set_edge_attrs("color", "red")

        result = G.get_edge_attrs("color")
        edge_ids = list(G.get_edge_ids())
        assert len(result) == 3
        assert all(result[eid] == "red" for eid in edge_ids)

    def test_set_edge_attr_specific_edges(self):
        """Set attribute for specific edges only."""
        G = ec.Graph(directed=True)
        G.add_node("A")
        G.add_node("B")
        G.add_node("C")
        G.add_node("D")
        G.add_edge("A", "B")
        G.add_edge("B", "C")
        G.add_edge("C", "D")

        G.set_edge_attrs("color", "blue", edges=[("A", "B"), ("C", "D")])

        result = G.get_edge_attrs("color")
        edge_ids = list(G.get_edge_ids())
        # Only first and third edges should have color
        assert len(result) == 2
        assert edge_ids[0] in result and result[edge_ids[0]] == "blue"
        assert edge_ids[2] in result and result[edge_ids[2]] == "blue"
        # Middle edge should not have the attribute
        assert edge_ids[1] not in result

    def test_set_edge_attr_from_to_filtering(self):
        """Set attribute using from/to node filtering."""
        G = ec.Graph(directed=True)
        G.add_node("A")
        G.add_node("B")
        G.add_node("C")
        G.add_node("D")
        G.add_edge("A", "B")
        G.add_edge("A", "C")
        G.add_edge("B", "C")
        G.add_edge("B", "D")

        # Set for edges from A to B or C
        G.set_edge_attrs("type", "important", sources=["A"], targets=["B", "C"])

        result = G.get_edge_attrs("type")
        edge_ids = list(G.get_edge_ids())
        # First two edges are A->B and A->C
        assert len(result) == 2
        assert edge_ids[0] in result and result[edge_ids[0]] == "important"
        assert edge_ids[1] in result and result[edge_ids[1]] == "important"

    def test_set_edge_attr_list_values(self):
        """Set different values using a list."""
        G = ec.Graph(directed=True)
        G.add_node("A")
        G.add_node("B")
        G.add_node("C")
        G.add_node("D")
        G.add_edge("A", "B")
        G.add_edge("B", "C")
        G.add_edge("C", "D")

        G.set_edge_attrs("priority", [1, 2, 3], edges=[("A", "B"), ("B", "C"), ("C", "D")])

        result = G.get_edge_attrs("priority")
        assert len(result) == 3
        assert set(result.values()) == {1, 2, 3}

    def test_set_edge_attr_dict_values(self):
        """Set values using a dict mapping edge IDs to values."""
        G = ec.Graph(directed=True)
        G.add_node("A")
        G.add_node("B")
        G.add_node("C")
        G.add_edge("A", "B")
        G.add_edge("B", "C")

        edge_ids = G.get_edge_ids()
        value_dict = {edge_ids[0]: "high", edge_ids[1]: "low"}

        G.set_edge_attrs("priority", value_dict)

        result = G.get_edge_attrs("priority")
        assert len(result) == 2
        assert set(result.values()) == {"high", "low"}


class TestSetEdgeAttrsWeight:
    """Test weight attribute handling (special case)."""

    def test_set_weight_all_edges(self):
        """Set weight for all edges."""
        G = ec.Graph(directed=True)
        G.add_node("A")
        G.add_node("B")
        G.add_node("C")
        G.add_edge("A", "B")
        G.add_edge("B", "C")

        G.set_edge_attrs("weight", 5.0)

        result = G.get_edge_attrs("weight")
        edge_ids = list(G.get_edge_ids())
        assert len(result) == 2
        assert all(result[eid] == 5.0 for eid in edge_ids)

    def test_set_weight_specific_edges(self):
        """Set weight for specific edges."""
        G = ec.Graph(directed=True)
        G.add_node("A")
        G.add_node("B")
        G.add_node("C")
        G.add_node("D")
        G.add_edge("A", "B", weight=1.0)
        G.add_edge("B", "C", weight=2.0)
        G.add_edge("C", "D", weight=3.0)

        G.set_edge_attrs("weight", 10.0, edges=[("A", "B"), ("C", "D")])

        result = G.get_edge_attrs("weight")
        edge_ids = list(G.get_edge_ids())
        assert result[edge_ids[0]] == 10.0
        assert result[edge_ids[1]] == 2.0  # Unchanged
        assert result[edge_ids[2]] == 10.0

    def test_set_weight_list_values(self):
        """Set different weights using a list."""
        G = ec.Graph(directed=True)
        G.add_node("A")
        G.add_node("B")
        G.add_node("C")
        G.add_edge("A", "B")
        G.add_edge("B", "C")

        G.set_edge_attrs("weight", [1.5, 2.5], edges=[("A", "B"), ("B", "C")])

        result = G.get_edge_attrs("weight")
        edge_ids = list(G.get_edge_ids())
        assert result[edge_ids[0]] == 1.5
        assert result[edge_ids[1]] == 2.5


class TestSetEdgeAttrsMultigraph:
    """Test with multiple edges between same nodes."""

    def test_set_attr_multigraph_all_parallel_edges(self):
        """Set attribute on all parallel edges."""
        G = ec.Graph(directed=True)
        G.add_node("A")
        G.add_node("B")
        G.add_edge("A", "B", type="friend")
        G.add_edge("A", "B", type="colleague")
        G.add_edge("A", "B", type="family")

        # Should update all three edges
        G.set_edge_attrs("status", "active", edges=[("A", "B")])

        result = G.get_edge_attrs_by_id("status")
        # All three A->B edges should have status
        assert len(result) == 3
        assert all(v == "active" for v in result.values())

    def test_set_attr_by_edge_id_multigraph(self):
        """Set attribute on specific parallel edge by ID."""
        G = ec.Graph()
        G.add_node("A")
        G.add_node("B")
        G.add_edge("A", "B", type="friend")
        G.add_edge("A", "B", type="colleague")

        edge_ids = G.get_edge_ids()

        # Set attribute using dict with specific edge ID
        G.set_edge_attrs("priority", {edge_ids[0]: "high"})

        result = G.get_edge_attrs_by_id("priority")
        assert edge_ids[0] in result
        assert result[edge_ids[0]] == "high"
        # Second edge should not have priority
        assert edge_ids[1] not in result


class TestSetEdgeAttrsChaining:
    """Test method chaining."""

    def test_chaining_returns_self(self):
        """Verify set_edge_attrs returns self for chaining."""
        G = ec.Graph(directed=True)
        G.add_node("A")
        G.add_node("B")
        G.add_edge("A", "B")

        result = G.set_edge_attrs("color", "red")
        assert result is G

    def test_chaining_multiple_operations(self):
        """Chain multiple set_edge_attrs calls."""
        G = ec.Graph(directed=True)
        G.add_node("A")
        G.add_node("B")
        G.add_node("C")
        G.add_edge("A", "B")
        G.add_edge("B", "C")

        G.set_edge_attrs("color", "red").set_edge_attrs("weight", 2.0).set_edge_attrs(
            "type", "link"
        )

        edge_ids = list(G.get_edge_ids())
        colors = G.get_edge_attrs("color")
        weights = G.get_edge_attrs("weight")
        types = G.get_edge_attrs("type")
        assert len(colors) == 2 and all(colors[eid] == "red" for eid in edge_ids)
        assert len(weights) == 2 and all(weights[eid] == 2.0 for eid in edge_ids)
        assert len(types) == 2 and all(types[eid] == "link" for eid in edge_ids)


class TestSetEdgeAttrsDirected:
    """Test with directed graphs."""

    def test_directed_graph_from_to_filtering(self):
        """Test source/target filtering respects direction."""
        G = ec.Graph(directed=True)
        G.add_node("A")
        G.add_node("B")
        G.add_node("C")
        G.add_edge("A", "B")
        G.add_edge("B", "A")  # Reverse edge
        G.add_edge("A", "C")

        # Only A->B should be updated
        G.set_edge_attrs("marked", True, sources=["A"], targets=["B"])

        result = G.get_edge_attrs("marked")
        edge_ids = list(G.get_edge_ids())
        # Only first edge (A->B) should be marked
        assert len(result) == 1
        assert edge_ids[0] in result and result[edge_ids[0]] == True
        # B->A (second edge) should not be marked
        assert edge_ids[1] not in result


class TestSetEdgeAttrsUndirected:
    """Test with undirected graphs."""

    def test_undirected_graph_basic(self):
        """Set attributes on undirected graph."""
        G = ec.Graph(directed=False)
        G.add_node("A")
        G.add_node("B")
        G.add_node("C")
        G.add_edge("A", "B")
        G.add_edge("B", "C")

        G.set_edge_attrs("type", "connection")

        result = G.get_edge_attrs("type")
        edge_ids = list(G.get_edge_ids())
        assert len(result) == 2
        assert all(result[eid] == "connection" for eid in edge_ids)


class TestSetEdgeAttrsErrors:
    """Test error handling."""

    def test_error_list_length_mismatch(self):
        """Raise error if list length doesn't match edges."""
        G = ec.Graph(directed=True)
        G.add_node("A")
        G.add_node("B")
        G.add_node("C")
        G.add_edge("A", "B")
        G.add_edge("B", "C")

        with pytest.raises(ValueError, match="Length of values .* must match"):
            G.set_edge_attrs("color", ["red"], edges=[("A", "B"), ("B", "C")])

    def test_error_nonexistent_edge(self):
        """Handle nonexistent edges gracefully."""
        G = ec.Graph(directed=True)
        G.add_node("A")
        G.add_node("B")
        G.add_edge("A", "B")

        # Trying to set attribute on nonexistent edge should just not find it
        # (find_edge_ids returns empty list)
        G.set_edge_attrs("color", "red", edges=[("X", "Y")])

        # Should not raise error, just have no effect
        result = G.get_edge_attrs("color")
        assert result == {}


class TestSetEdgeAttrsEmptyGraph:
    """Test edge cases with empty or minimal graphs."""

    def test_empty_graph(self):
        """Set attributes on empty graph should work but have no effect."""
        G = ec.Graph(directed=True)
        G.set_edge_attrs("color", "red")

        result = G.get_edge_attrs("color")
        assert result == {}

    def test_single_edge(self):
        """Set attribute on graph with single edge."""
        G = ec.Graph(directed=True)
        G.add_node("A")
        G.add_node("B")
        G.add_edge("A", "B")

        G.set_edge_attrs("important", True)

        result = G.get_edge_attrs("important")
        edge_ids = list(G.get_edge_ids())
        assert len(result) == 1
        assert result[edge_ids[0]] == True


class TestSetEdgeAttrsOverwrite:
    """Test overwriting existing attributes."""

    def test_overwrite_existing_attr(self):
        """Overwrite existing attribute value."""
        G = ec.Graph(directed=True)
        G.add_node("A")
        G.add_node("B")
        G.add_edge("A", "B", color="red")

        G.set_edge_attrs("color", "blue")

        result = G.get_edge_attrs("color")
        edge_ids = list(G.get_edge_ids())
        assert len(result) == 1
        assert result[edge_ids[0]] == "blue"

    def test_overwrite_weight(self):
        """Overwrite existing weight."""
        G = ec.Graph(directed=True)
        G.add_node("A")
        G.add_node("B")
        G.add_edge("A", "B", weight=1.0)

        G.set_edge_attrs("weight", 5.0)

        result = G.get_edge_attrs("weight")
        edge_ids = list(G.get_edge_ids())
        assert len(result) == 1
        assert result[edge_ids[0]] == 5.0

    def test_partial_overwrite(self):
        """Overwrite some edges but not all."""
        G = ec.Graph(directed=True)
        G.add_node("A")
        G.add_node("B")
        G.add_node("C")
        G.add_node("D")
        G.add_edge("A", "B", status="old")
        G.add_edge("B", "C", status="old")
        G.add_edge("C", "D", status="old")

        G.set_edge_attrs("status", "new", edges=[("A", "B"), ("C", "D")])

        result = G.get_edge_attrs("status")
        edge_ids = list(G.get_edge_ids())
        assert result[edge_ids[0]] == "new"
        assert result[edge_ids[1]] == "old"  # Unchanged
        assert result[edge_ids[2]] == "new"


class TestSetEdgeAttrsSourceTargetFilters:
    """Test sources= / targets= filtering when only one of them is given."""

    def test_sources_alone_only_touches_those_edges(self):
        """sources= on its own updates only edges leaving those nodes."""
        G_ = ec.Graph(directed=True)
        for label in "ABCD":
            G_.add_node(label=label)
        for u, v in [("A", "B"), ("A", "C"), ("B", "C"), ("B", "D"), ("C", "D")]:
            G_.add_edge(u, v)
        G_.set_edge_attrs("w", 0)
        G_.set_edge_attrs("w", 5, sources=["B"])
        changed = {e for e, v in G_.get_edge_attrs("w").items() if v == 5}
        assert changed == set(G_.get_edge_attrs("w", sources=["B"]))
        assert len(changed) == 2

    def test_undirected_matches_either_orientation(self):
        """For undirected graphs an edge matches a filter in either orientation."""
        G_ = ec.Graph()
        for label in "ABC":
            G_.add_node(label=label)
        G_.add_edge("A", "B")
        G_.add_edge("C", "A")
        G_.set_edge_attrs("w", 1, sources=["A"])
        assert len(G_.get_edge_attrs("w")) == 2


class TestSetEdgeAttrsWeightsAfterIndexing:
    """Weights changed after a search has indexed the edges count as a new graph's would."""

    # Parallel edges, and pairs stored both ways round, so an undirected pair has several edges
    EDGES = [("A", "B"), ("B", "A"), ("A", "B"), ("B", "C"), ("C", "D"), ("D", "C"), ("A", "D"),
             ("D", "E"), ("E", "F"), ("C", "F"), ("F", "C")]

    def build(self, directed, weights):
        G_ = ec.Graph(directed=directed, weighted=True)
        for label in "ABCDEF":
            G_.add_node(label=label)
        for (u, v), w in zip(self.EDGES, weights):
            G_.add_edge(u, v, weight=w)
        return G_

    @pytest.mark.parametrize("directed", [False, True])
    def test_shortest_paths_match_a_new_graph(self, directed):
        """The cheapest edge of each pair is worked out again when one of its edges changes."""
        import random

        rng = random.Random(3)
        weights = [float(rng.randint(1, 9)) for _ in self.EDGES]
        G_ = self.build(directed, weights)
        for _ in range(30):
            G_.all_pairs_shortest_path_length()
            edge = rng.randrange(len(self.EDGES))
            weights[edge] = None if rng.random() < 0.2 else float(rng.randint(1, 9))
            G_.set_edge_attrs("weight", {G_.get_edge_ids()[edge]: weights[edge]})
            fresh = self.build(directed, weights)
            assert G_.all_pairs_shortest_path_length() == fresh.all_pairs_shortest_path_length()

    def test_total_weight_of_parallel_edges_follows_a_change(self):
        """Label votes use the sum of a pair's weights, which follows a changed edge."""
        G_ = ec.Graph(weighted=True)
        for label in "ABC":
            G_.add_node(label=label)
        G_.add_edge("C", "A", weight=1.0)
        G_.add_edge("A", "C", weight=1.0)
        G_.add_edge("C", "B", weight=3.0)
        a, b, c = (G_.get_id_from_label(x) for x in "ABC")
        assert G_.label_propagation({a: 0, b: 1}, return_dict=True)[c] == 1
        G_.set_edge_attrs("weight", {G_.get_edge_ids()[1]: 5.0})
        assert G_.label_propagation({a: 0, b: 1}, return_dict=True)[c] == 0

    def test_other_attributes_and_missing_edges(self):
        """Other attributes leave the weights be, and an edge that isn't there is an error."""
        G_ = self.build(False, [2.0] * len(self.EDGES))
        before = G_.all_pairs_shortest_path_length()
        G_.set_edge_attrs("color", "red")
        assert G_.all_pairs_shortest_path_length() == before
        with pytest.raises(KeyError, match="Edge with ID 999 does not exist"):
            G_._graph.set_edge_attr(999, "weight", 1.0)


class TestSetEdgeAttrsBeyondDefaultLimit:
    """Every edge is read and written, not only the first 1,000 (get_edge_ids()'s default)."""

    def test_all_edges(self):
        G_ = ec.Graph().add_path_graph(n=1500)
        ids = G_.get_edge_ids(limit=None)
        G_.set_edge_attrs("w", {e: e for e in ids})
        G_.set_edge_attrs("color", "red")
        assert G_.get_edge_attrs("w") == {e: e for e in ids}
        assert G_.get_edge_attrs_by_id("w") == {e: e for e in ids}
        assert len(G_.get_edge_attrs("color")) == 1499
        G_.set_edge_attrs("n", list(range(1499)))
        assert sorted(G_.get_edge_attrs("n").values()) == list(range(1499))
