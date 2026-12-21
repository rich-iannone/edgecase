"""An argument of the wrong type is named in the error, whichever public method or function it's
passed to (see `edgecase._arguments`)."""

import inspect

import edgecase as ec
import pytest
from edgecase import _arguments
from edgecase.graph import _UNWRAPPED


@pytest.fixture
def g():
    return ec.Graph.from_edges([("a", "b"), ("b", "c"), ("c", "a"), ("c", "d")])


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda g: g.k_core(k="2"), "k= must be an integer; got str"),
        (lambda g: g.is_isomorphic("graph"), "other= must be a Graph; got str"),
        (lambda g: g.shortest_path(object(), "b"), "source= must be an integer or a string"),
        (lambda g: ec.Graph.from_edges(42), "edges= must be a list; got int"),
        (lambda g: g.select_match(3), "query= must be a string"),
        (lambda g: ec.to_gml("graph", "g.gml"), "graph= must be a Graph; got str"),
        (lambda g: ec.load_dataset(3), "name= must be a string; got int"),
        (lambda g: ec.get_palette(3), "name= must be a string; got int"),
        (lambda g: ec.from_graph6(3), "source= must be a string, bytes or a path; got int"),
        (lambda g: ec.from_pandas_edgelist(5), "df= must be a pandas or Polars DataFrame"),
        (lambda g: ec.from_networkx(5), "nx_graph= must be a NetworkX graph; got int"),
        (lambda g: ec.from_igraph(5), "ig_graph= must be an igraph Graph; got int"),
    ],
)
def test_the_argument_of_the_wrong_type_is_named(g, call, message):
    with pytest.raises(TypeError, match=message):
        call(g)


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda g: g.add_node(label="e", from_node=object()), "from_node= must be an integer ID"),
        (lambda g: g.add_edge("a", object()), "target= must be an integer ID or a string label"),
        (lambda g: g.get_degree(object()), "node= must be an integer ID or a string label"),
        (
            lambda g: ec.Graph(directed=True).get_out_degree(1.5),
            "node= must be an integer ID or a string label",
        ),
        (lambda g: g.get_neighbors([1]), "node= must be an integer ID or a string label"),
    ],
)
def test_the_unwrapped_methods_name_a_node_of_the_wrong_type(g, call, message):
    with pytest.raises(TypeError, match=message):
        call(g)


def test_the_items_of_a_list_are_checked():
    with pytest.raises(TypeError, match="intervals= items must each be a tuple; got int"):
        ec.Graph().add_interval_graph(intervals=[5])


def test_the_original_error_is_the_cause(g):
    with pytest.raises(TypeError) as caught:
        g.k_core(k="2")
    assert isinstance(caught.value.__cause__, TypeError)
    assert "k=" not in str(caught.value.__cause__)


def test_a_value_error_about_a_value_of_the_wrong_type_names_the_argument():
    # The palette is looked up by name, and a number isn't one
    with pytest.raises(TypeError, match="name= must be a string; got int") as caught:
        ec.get_palette(3)
    assert isinstance(caught.value.__cause__, ValueError)


def test_errors_about_arguments_of_the_right_type_are_unchanged(g):
    with pytest.raises(ValueError, match="Unknown palette 'nope'"):
        ec.get_palette("nope")
    with pytest.raises(ec.NodeNotFoundError, match="'zz'"):
        g.shortest_path("zz", "b")
    with pytest.raises(ValueError, match=r"Not graph6/sparse6 data"):
        ec.from_graph6("not graph6 data")


def test_a_message_that_names_the_argument_is_kept(g):
    with pytest.raises(ValueError, match=r"center must be an \(x, y\) pair of numbers"):
        g.layout_circular(center=(1,))
    with pytest.raises(TypeError, match="columns= must be an attribute name or a tuple"):
        g.set_edge_key(5)


def test_the_signature_and_docstring_are_kept():
    method = ec.Graph.k_core
    assert "k" in inspect.signature(method).parameters
    assert method.__doc__ == method.__wrapped__.__doc__
    assert "graph" in inspect.signature(ec.to_gml).parameters


def test_a_generator_method_stays_a_generator():
    trees = ec.Graph.iter_nonisomorphic_trees(4)
    assert inspect.isgenerator(trees)
    assert len(list(trees)) == 2
    with pytest.raises(TypeError, match="order= must be an integer; got str"):
        next(ec.Graph.iter_nonisomorphic_trees("4"))


def test_every_public_method_and_function_is_wrapped():
    def wrapped(member):
        func = member.__func__ if isinstance(member, (staticmethod, classmethod)) else member
        return hasattr(func, "__wrapped__")

    for cls in (ec.Graph, ec.MultiplexGraph, ec.Retrieval, ec.StepPlayer):
        for name, member in vars(cls).items():
            if name.startswith("_") or name in _UNWRAPPED:
                continue
            func = member.__func__ if isinstance(member, (staticmethod, classmethod)) else member
            if inspect.isfunction(func) and len(inspect.signature(func).parameters) > 1:
                assert wrapped(member), f"{cls.__name__}.{name}"
    for name in ec.__all__:
        func = getattr(ec, name)
        if inspect.isfunction(func) and inspect.signature(func).parameters:
            assert wrapped(func), name


def test_a_warning_points_past_the_wrappers(g):
    with pytest.warns(ec.CypherSchemaWarning, match="no node label `Nope`") as caught:
        g.match("MATCH (n:Nope) RETURN n")
    assert caught[0].filename == __file__
    pytest.importorskip("networkx")
    g.add_edge("a", "b")
    with pytest.warns(UserWarning, match="multiple edges between some node pairs") as caught:
        ec.to_networkx(g)
    assert caught[0].filename == __file__


def test_a_hint_the_checks_cant_read_is_skipped():
    def method(self, x: "NotAName", y: int = 0):  # noqa: F821
        raise RuntimeError("from the method")

    class Thing:
        pass

    Thing.method = method
    _arguments.check_arguments(Thing)
    with pytest.raises(RuntimeError, match="from the method"):
        Thing().method(1)
    with pytest.raises(TypeError, match="y= must be an integer; got str"):
        Thing().method(1, "2")
