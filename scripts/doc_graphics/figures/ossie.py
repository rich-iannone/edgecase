"""Apache Ossie semantic models ↔ graph (`transform`).

from_ossie() and to_ossie() go between a shop's semantic model and the
directed graph of its datasets and relationships, each edge leading from the
many side to the one side and labeled with the field it joins on. The model
is drawn as its relationships table (from, to, and the field), as the
relationships are what become edges. The relationship read into an edge, or
the edge added to the graph and written out as a relationship, is `accent`
on both sides.

The join paths of Layer 3 (Section 4) use the same names on the nodes.
join_steps() turns a shop's relationships, labeled with their cardinality,
into steps: the step against a OneToMany edge and the step back across a
OneToOne edge are `accent`, and the self-relationship, which is no step, is
`removed`. join_paths() and join_path() share STORES, a model of sales whose
two paths to a date are `accent` and `g2` (store in the color of the path
through it), the endpoints `soft` and the rest `muted`; join_path() sets the
one path to a region beside the ambiguous pair, in the `contrast` layout of a
call that succeeds and one that raises. check_reachability() draws a shop of
orders and returns, each made by a customer, beside a query of both by region
with a filter on orders; the pair that fails, and the filter it can't reach,
are `accent`. join_tree() draws a row of returns, orders, customers and
regions beside a query of both metrics by region, each home and its branch's
rows in its color (orders `accent`, returns `g2`). audit_semantic_model()
draws STORES with both paths of the ambiguous pair `accent` beside the table
of findings, the warning `accent`.

The concept graphs of ontologies come last. supertypes(), subtypes() and
concept_hierarchy() share PARTIES, a shop's parties in a column for each
depth, so every EXTENDS edge points left: supertypes() and subtypes() outline
the concept (`soft`) and set what they find, and the edges to it, `accent`,
beside a card of them by distance, and concept_hierarchy() sets each depth in
its color and region beside the table. audit_ontology() draws SLIPS, the
ontology of its docstring's example, its warnings `accent` (the concepts
without an identifier, and the reified relationship with the role its pattern
leaves out) and its information `g2` (the redundant EXTENDS edge, the unused
value type), beside the table of findings in the same colors. verbalize()
draws PETS, Cat and Dog extending Pet and Pet's owner a Person, beside a card
of the sentences, the owner's edge and its two sentences `accent`.

materialize() goes from a table of employees, each with a department and a
manager, to the graph of the objects the HR mapping finds in it, each edge
labeled with its relationship (the short reports_to edges above, the
works_in ones on them); the second employee's row, and the two edges it
makes, are `accent`. validate() draws an extraction of the same graph with two
slips beside the table of violations: employee 2's two works_in edges, and
its multiplicity row, are `accent`, and employee 3's reports_to edge to a
department, and its endpoint row, are `g2`. derive() goes from three
generations of a family, linked by parent_of, to the same graph with the
ancestor_of edges that the family ontology's rules derive, as `accent` arcs.
"""

from core import SIZE_NOTE, Box, Scene, compute, contrast, figure, place, transform

from figures.similarity import _name

UNIT = 80  # the mutation family's density

SHOP = {"order_lines": (0, 0), "orders": (1.4, 0), "customers": (3.2, 0), "products": (0, 1.2),
        "regions": (3.2, 1.2)}
SHOP_NAMES = {"order_lines": "n", "orders": "n", "customers": "n", "products": "s",
              "regions": "s"}


def _shop(regions: bool) -> dict:
    """The shop's model, with a dataset of regions that customers join to if `regions`."""

    def dataset(name, *fields):
        return {"name": name, "source": f"shop.public.{name}", "primary_key": [fields[0]],
                "fields": [{"name": f, "expression": {"sql": f}} for f in fields]}

    def relationship(source, target, field):
        return {"name": f"{source}_to_{target}", "from": source, "to": target,
                "from_columns": [field], "to_columns": [field]}

    customers = ("customer_id", "region_id") if regions else ("customer_id",)
    model = {
        "version": "0.3.0.dev0",
        "name": "shop",
        "datasets": [
            dataset("order_lines", "line_id", "order_id", "product_id"),
            dataset("orders", "order_id", "customer_id"),
            dataset("products", "product_id"),
            dataset("customers", *customers),
        ],
        "relationships": [
            relationship("order_lines", "orders", "order_id"),
            relationship("order_lines", "products", "product_id"),
            relationship("orders", "customers", "customer_id"),
        ],
    }
    if regions:
        model["datasets"].append(dataset("regions", "region_id"))
        model["relationships"].append(relationship("customers", "regions", "region_id"))
    return model


def _relationships(model: dict) -> list[tuple[str, str, str]]:
    return [(r["from"], r["to"], ", ".join(r["from_columns"])) for r in model["relationships"]]


def _shop_graph(s: Scene, box: Box, edges: list, accent: tuple) -> None:
    pos = {k: SHOP[k] for k in SHOP if any(k in e[:2] for e in edges)}
    s.graph(place(pos, box, unit=UNIT),
            [(a, b, {"weight": on, **({"style": "accent"} if (a, b) == accent else {})})
             for a, b, on in edges], directed=True, labels=False)
    for k in pos:
        _name(s, k, k, SHOP_NAMES[k])


def _relationships_table(s: Scene, box: Box, edges: list, accent: tuple) -> None:
    rows = [["from", "to", "on"], *[list(e) for e in edges]]
    row = next(i for i, e in enumerate(edges, 1) if e[:2] == accent)
    col_w = [82, 76, 82]
    x = box.cx - sum(col_w) / 2
    y = box.cy - len(rows) * 10 + 8
    s.text(box.cx, y - 11, "relationships", size=SIZE_NOTE, opacity=0.6, role="card")
    s.table(x, y, rows, col_w, highlight={(row, j): "accent" for j in range(3)})


@figure("from_ossie", "mutation", "Read an Ossie model",
        "Before: the relationships of a shop's Ossie semantic model, as a table: order_lines "
        "to orders on order_id, order_lines to products on product_id, and orders to "
        "customers on customer_id, that row in the accent color. After from_ossie(), a "
        "directed graph of the four datasets, with an edge for each relationship, from "
        "order_lines to orders and to products and from orders to customers, each labeled "
        "with the field it joins on; the orders to customers edge is in the accent color.")
def from_ossie(s: Scene) -> None:
    import edgecase as ec

    model = _shop(regions=False)
    g = ec.from_ossie(model)
    got = [(a, b, ", ".join(cols))
           for a, b, cols in g.get_edge_df(labels=True).select("source", "target",
                                                               "from_columns").iter_rows()]
    assert got == _relationships(model) and g.is_directed()
    assert g.get_node("orders").attributes["primary_key"] == ["order_id"]

    left, right = transform(s, "Ossie semantic model", "ec.from_ossie(model)")
    _relationships_table(s, left, _relationships(model), ("orders", "customers"))
    _shop_graph(s, right, got, ("orders", "customers"))


@figure("to_ossie", "mutation", "Write an Ossie model",
        "Before: a directed graph of the datasets of a shop, order_lines joined to orders on "
        "order_id and to products on product_id, and orders to customers on customer_id, with "
        "a new edge from customers to regions on region_id in the accent color. After "
        "to_ossie(), the relationships of the Ossie semantic model the graph holds, as a "
        "table, one row for each edge, the new customers to regions row in the accent color.")
def to_ossie(s: Scene) -> None:
    import edgecase as ec

    before = _shop(regions=False)
    g = ec.from_ossie(before)
    after = _shop(regions=True)
    g.set_node_attrs("fields", {"customers": after["datasets"][3]["fields"]})
    regions = after["datasets"][4]
    g.add_node("regions", source=regions["source"], primary_key=regions["primary_key"],
               fields=regions["fields"])
    g.add_edge("customers", "regions", name="customers_to_regions",
               from_columns=["region_id"], to_columns=["region_id"])
    model = ec.to_ossie(g)
    assert model["datasets"] == after["datasets"]
    assert _relationships(model) == _relationships(after)

    left, right = transform(s, "graph", "ec.to_ossie(graph)")
    _shop_graph(s, left, _relationships(after), ("customers", "regions"))
    _relationships_table(s, right, _relationships(model), ("customers", "regions"))


# --- join paths ----------------------------------------------------------------


def _model(name: str, datasets: list, relationships: list) -> dict:
    """A model of datasets, each a name and its fields (the first its key), and relationships,
    each (name, from, to, column, key, cardinality or None)."""
    return {
        "version": "0.3.0.dev0",
        "name": name,
        "datasets": [{"name": d, "source": d, "primary_key": [fields[0]],
                      "fields": [{"name": f, "expression": {"sql": f}} for f in fields]}
                     for d, *fields in datasets],
        "relationships": [{"name": r, "from": a, "to": b, "from_columns": [c],
                           "to_columns": [k], **({"cardinality": card} if card else {})}
                          for r, a, b, c, k, card in relationships],
    }


SHOP_STEPS = {"orders": (0, 0.9), "customers": (1.7, 0.9), "loyalty": (3.4, 0.3),
              "visits": (3.4, 1.5)}
STEP_NAMES = {"orders": "s", "loyalty": "n", "visits": "s"}
CARD = {"ManyToOne": "M:1", "OneToMany": "1:M", "OneToOne": "1:1"}


def _step_names(s: Scene) -> None:
    for k, where in STEP_NAMES.items():
        _name(s, k, k, where)
    # Above the self-loop that customers has on the left
    n = s.nodes["customers"]
    s.text(n.x, n.y - 52, "customers", size=13, mono=False, weight=600, anchor="middle",
           role="name")


@figure("join_steps", "transforms", "Join steps",
        "Before: a directed graph of a shop's datasets, an edge for each relationship, from its "
        "from dataset to its to dataset and labeled with its cardinality: orders to customers "
        "M:1, customers to visits 1:M, customers to loyalty 1:1, and a loop on customers, "
        "for the customer who referred each one. After join_steps(), an edge for each "
        "step towards a relationship's one side: orders to customers as before, visits to "
        "customers in the accent color, against its 1:M edge, customers to loyalty and, in "
        "the accent color, back from loyalty to customers, and the loop removed.")
def join_steps(s: Scene) -> None:
    import edgecase as ec

    rels = [("ordered_by", "orders", "customers", "customer_id", "customer_id", None),
            ("visits_of", "customers", "visits", "customer_id", "customer_id", "OneToMany"),
            ("account_of", "customers", "loyalty", "customer_id", "customer_id", "OneToOne"),
            ("referred_by", "customers", "customers", "referrer_id", "customer_id", None)]
    g = ec.from_ossie(_model("shop", [("orders", "order_id", "customer_id"),
                                      ("customers", "customer_id", "referrer_id"),
                                      ("visits", "visit_id", "customer_id"),
                                      ("loyalty", "customer_id", "tier")], rels))
    got = g.join_steps().get_edge_df(labels=True).select("source", "target").rows()
    assert got == [("orders", "customers"), ("visits", "customers"),
                   ("customers", "loyalty"), ("loyalty", "customers")]

    left, right = transform(s, "graph", "graph.join_steps()")
    s.graph(place(SHOP_STEPS, left, unit=UNIT),
            [(a, b, {"weight": CARD[card or "ManyToOne"]} if a != b else {})
             for _, a, b, _, _, card in rels],
            directed=True, labels=False)
    _step_names(s)

    right_steps = [("orders", "customers", {}), ("visits", "customers", {"style": "accent"}),
                   ("customers", "loyalty", {"bend": -7}),
                   ("loyalty", "customers", {"style": "accent", "bend": -7}),
                   ("customers", "customers", {"style": "removed"})]
    s.graph(place(SHOP_STEPS, right, unit=UNIT), right_steps, directed=True, labels=False,
            prefix="r_")
    for k, where in STEP_NAMES.items():
        _name(s, "r_" + k, k, where)
    n = s.nodes["r_customers"]
    s.text(n.x, n.y - 52, "customers", size=13, mono=False, weight=600, anchor="middle",
           role="name")


STORES = {"sales": (0, 0), "date": (3, 0), "store": (1.3, 1.2), "region": (3.3, 1.2)}
STORES_NAMES = {"sales": "n", "date": "n", "store": "s", "region": "s"}
STORES_RELS = [("sale_date", "sales", "date", "date_id", "date_id", None),
               ("sale_store", "sales", "store", "store_id", "store_id", None),
               ("closing_date", "store", "date", "closing_date_id", "date_id", None),
               ("store_region", "store", "region", "region_id", "region_id", None)]


def _stores():
    import edgecase as ec

    return ec.from_ossie(_model("stores", [("sales", "sale_id", "date_id", "store_id"),
                                           ("store", "store_id", "closing_date_id",
                                            "region_id"),
                                           ("date", "date_id"), ("region", "region_id")],
                                STORES_RELS))


def _stores_graph(s: Scene, box: Box, colors: dict, ends: tuple, prefix: str = "") -> None:
    """The stores graph, each relationship in its color in `colors` (or muted) and labeled, and
    store in the color of the path through it."""
    styles = {k: "soft" if k in ends else "default" for k in STORES}
    styles["store"] = colors.get("sale_store", "default")
    s.graph(place(STORES, box, unit=UNIT),
            [(a, b, {"weight": r, "style": colors.get(r, "muted")})
             for r, a, b, *_ in STORES_RELS],
            directed=True, labels=False, styles=styles, prefix=prefix)
    for k, where in STORES_NAMES.items():
        _name(s, prefix + k, k, where)


@figure("join_paths", "paths", "Join paths",
        "A directed graph of the datasets of a chain of stores: sales joins to date by "
        "sale_date and to store by sale_store, and store joins to date by closing_date and to "
        "region by store_region. join_paths() from sales to date finds two paths, drawn in "
        "their own colors: sale_date in the accent color, and sale_store then closing_date, "
        "through store, in teal. The table lists them a step to a row, with the path's "
        "number, the step's and the relationship, each row in its path's color.")
def join_paths(s: Scene) -> None:
    g = _stores()
    table = g.join_paths("sales", "date")
    rows = table.select("path", "step", "relationship").rows()
    assert rows == [(1, 1, "sale_date"), (2, 1, "sale_store"), (2, 2, "closing_date")]

    left, right = compute(s, "g", 'g.join_paths("sales", "date")')
    _stores_graph(s, left, {"sale_date": "accent", "sale_store": "g2", "closing_date": "g2"},
                  ("sales", "date"))
    color = {1: "accent", 2: "g2"}
    s.table_centered(right, [["path", "step", "relationship"],
                             *[[str(p), str(n), r] for p, n, r in rows]], [44, 44, 104],
                     highlight={(i, j): color[p] for i, (p, _, _) in enumerate(rows, 1)
                                for j in range(3)})


@figure("join_path", "paths", "Join path",
        "Two copies of a directed graph of the datasets of a chain of stores, in which sales "
        "joins to date and to store, and store to date and to region. On the left, join_path() "
        "from sales to region returns its one path, sale_store then store_region, in the "
        "accent color, as a table of two steps. On the right, join_path() from sales to date "
        "raises an E_AMBIGUOUS_PATH error, as two paths lead there: sale_date in the accent "
        "color, and sale_store then closing_date in teal.")
def join_path(s: Scene) -> None:
    import edgecase as ec

    g = _stores()
    path = g.join_path("sales", "region")
    assert path["relationship"].to_list() == ["sale_store", "store_region"]
    try:
        g.join_path("sales", "date")
        raise AssertionError("sales to date is ambiguous")
    except ec.JoinPathError as e:
        assert e.code == "E_AMBIGUOUS_PATH"
        assert e.paths == [["sale_date"], ["sale_store", "closing_date"]]

    left, right = contrast(s, 'g.join_path("sales", "region")', 'g.join_path("sales", "date")',
                           "2 steps", "E_AMBIGUOUS_PATH")
    _stores_graph(s, left, {"sale_store": "accent", "store_region": "accent"},
                  ("sales", "region"), prefix="a_")
    _stores_graph(s, right, {"sale_date": "accent", "sale_store": "g2", "closing_date": "g2"},
                  ("sales", "date"), prefix="b_")


@figure("check_reachability", "paths", "Check reachability",
        "A directed graph of a shop's datasets, orders and returns each joined to customers, and "
        "beneath it a query: the dimension customers.region, the metrics orders.revenue and "
        "returns.returned, and the filter orders.amount > 100, in the accent color. "
        "check_reachability() returns a table of each metric and the dataset it must reach: "
        "revenue reaches customers and orders, returned reaches customers, but not orders, the "
        "filter's dataset, and that row is in the accent color.")
def check_reachability(s: Scene) -> None:
    import edgecase as ec

    model = _model("shop", [("orders", "order_id", "customer_id", "amount"),
                            ("customers", "customer_id", "region"),
                            ("returns", "return_id", "customer_id", "amount")],
                   [("ordered_by", "orders", "customers", "customer_id", "customer_id", None),
                    ("returned_by", "returns", "customers", "customer_id", "customer_id", None)])
    for dataset, metric in ((0, "revenue"), (2, "returned")):
        model["datasets"][dataset]["metrics"] = [{"name": metric,
                                                  "expression": {"sql": "SUM(amount)"}}]
    g = ec.from_ossie(model)
    table = g.check_reachability(dimensions=["customers.region"],
                                 metrics=["orders.revenue", "returns.returned"],
                                 filters=["orders.amount > 100"])
    rows = table.select("metric", "target", "reaches", "code").rows()
    assert rows == [("orders.revenue", "customers", True, None),
                    ("orders.revenue", "orders", True, None),
                    ("returns.returned", "customers", True, None),
                    ("returns.returned", "orders", False, "E_UNSUPPORTED_FILTER_PATH")]

    left, right = compute(s, "g, query", "g.check_reachability(**query)")
    top = Box(left.x0, left.y0, left.x1, 96)
    pos = {"orders": (0, 0), "customers": (1.7, 0), "returns": (3.4, 0)}
    s.graph(place(pos, top, unit=UNIT),
            [("orders", "customers", {"weight": "M:1"}),
             ("returns", "customers", {"weight": "M:1"})], directed=True, labels=False)
    for k in pos:
        _name(s, k, k, "n")
    s.card_centered(Box(left.x0, 100, left.x1, 184),
                    ["dimensions  customers.region",
                     "metrics     orders.revenue, returns.returned",
                     ("filters     orders.amount > 100", "accent")])
    s.table_centered(right, [["metric", "target", "reaches"],
                             *[[m.split(".")[1], t, str(r).lower()] for m, t, r, _ in rows]],
                     [80, 84, 64], highlight={(4, j): "accent" for j in range(3)})


@figure("join_tree", "paths", "Join tree",
        "A directed graph of a shop's datasets in a row: returns joins to orders by return_of, "
        "orders to customers by ordered_by, and customers to regions by lives_in; orders is in "
        "the accent color and returns in teal. Beneath it, a query of the revenue of orders and "
        "the returns by region. join_tree() returns a branch for each metric's home: from "
        "orders, in the accent color, joining customers by ordered_by and regions by lives_in, "
        "and from returns, in teal, joining orders by return_of, then customers and regions.")
def join_tree(s: Scene) -> None:
    import edgecase as ec

    model = _model("shop", [("returns", "return_id", "order_id", "amount"),
                            ("orders", "order_id", "customer_id", "amount"),
                            ("customers", "customer_id", "region_id"),
                            ("regions", "region_id", "name")],
                   [("return_of", "returns", "orders", "order_id", "order_id", None),
                    ("ordered_by", "orders", "customers", "customer_id", "customer_id", None),
                    ("lives_in", "customers", "regions", "region_id", "region_id", None)])
    for dataset, metric in ((1, "revenue"), (0, "returned")):
        model["datasets"][dataset]["metrics"] = [{"name": metric,
                                                  "expression": {"sql": "SUM(amount)"}}]
    g = ec.from_ossie(model)
    tree = g.join_tree(dimensions=["regions.name"], metrics=["orders.revenue", "returns.returned"])
    rows = tree.select("home", "target", "relationship").rows()
    assert rows == [("orders", "orders", None), ("orders", "customers", "ordered_by"),
                    ("orders", "regions", "lives_in"), ("returns", "returns", None),
                    ("returns", "orders", "return_of"), ("returns", "customers", "ordered_by"),
                    ("returns", "regions", "lives_in")]

    left, right = compute(s, "g, query", "g.join_tree(**query)")
    top = Box(left.x0, left.y0, left.x1, 96)
    pos = {"returns": (0, 0), "orders": (1.5, 0), "customers": (3, 0), "regions": (4.5, 0)}
    s.graph(place(pos, top, unit=UNIT),
            [("returns", "orders", {"weight": "return_of"}),
             ("orders", "customers", {"weight": "ordered_by"}),
             ("customers", "regions", {"weight": "lives_in"})], directed=True, labels=False,
            styles={"orders": "accent", "returns": "g2"})
    for k in pos:
        _name(s, k, k, "n")
    s.card_centered(Box(left.x0, 100, left.x1, 184),
                    ["dimensions  regions.name", "metrics     orders.revenue, returns.returned"])
    color = {"orders": "accent", "returns": "g2"}
    s.table_centered(right, [["home", "target", "relationship"],
                             *[[h, t, r or "—"] for h, t, r in rows]], [64, 80, 92],
                     highlight={(i, 0): color[h] for i, (h, _, _) in enumerate(rows, 1)})


@figure("audit_semantic_model", "paths", "Audit a semantic model",
        "A directed graph of the datasets of a chain of stores: sales joins to date by "
        "sale_date and to store by sale_store, and store joins to date by closing_date and to "
        "region by store_region. The two paths from sales to date, sale_date and sale_store "
        "then closing_date, are in the accent color. audit_semantic_model() returns a table of "
        "findings: the warning ambiguous_path for sales and date, in the accent color, then "
        "the information that store is a bridge and that no dataset reaches sales.")
def audit_semantic_model(s: Scene) -> None:
    g = _stores()
    audit = g.audit_semantic_model()
    rows = [(k, sev, ", ".join(d)) for k, sev, d in audit.select("kind", "severity",
                                                                    "datasets").rows()]
    assert rows == [("ambiguous_path", "warning", "sales, date"), ("bridge", "info", "store"),
                    ("unreached", "info", "sales")]

    left, right = compute(s, "g", "g.audit_semantic_model()")
    # Both paths in the accent color, the pair's ends soft, and store, on one of them, plain
    s.graph(place(STORES, left, unit=UNIT),
            [(a, b, {"weight": r, "style": "muted" if r == "store_region" else "accent"})
             for r, a, b, *_ in STORES_RELS],
            directed=True, labels=False, styles={"sales": "soft", "date": "soft"})
    for k, where in STORES_NAMES.items():
        _name(s, k, k, where)
    s.table_centered(right, [["kind", "severity", "datasets"], *[list(r) for r in rows]],
                     [100, 62, 82], highlight={(1, j): "accent" for j in range(3)})


# --- the concepts of an ontology -------------------------------------------------


PARTIES = """
version: 0.3.0.dev0
name: shop
concepts:
  - {name: PartyId, type: ValueType, extends: [Integer]}
  - name: Party
    type: EntityType
    identify_by: [id]
    relationships:
      - name: id
        verbalizes: ["{Party} has {PartyId}"]
        roles: [{concept: PartyId}]
  - {name: Person, type: EntityType, extends: [Party]}
  - {name: Company, type: EntityType, extends: [Party]}
  - {name: Customer, type: EntityType, extends: [Person]}
  - {name: Member, type: EntityType, extends: [Person]}
  - {name: VIP, type: EntityType, extends: [Customer, Member]}
"""

# A column for each depth, the roots on the left, so every EXTENDS edge points left
HIERARCHY = {"Party": (0, 0.45), "Integer": (0, 1.8), "Person": (1.7, 0), "Company": (1.7, 0.9),
             "PartyId": (1.7, 1.8), "Customer": (3.4, 0), "Member": (3.4, 0.9),
             "VIP": (5.1, 0.45)}
HIERARCHY_NAMES = {"Party": "n", "Integer": "s", "Person": "n", "Company": "s", "PartyId": "s",
                   "Customer": "n", "Member": "s", "VIP": "n"}


def _parties():
    import edgecase as ec

    return ec.from_ossie(PARTIES)


def _extends(g) -> list[tuple[str, str]]:
    return [(a, b) for a, b, rel in g.get_edge_df(labels=True).select("source", "target",
                                                                        "rel").iter_rows()
            if rel == "EXTENDS"]


def _named(box: Box) -> Box:
    """The box for a graph whose top row is named above and bottom row below."""
    return Box(box.x0, box.y0 + 12, box.x1, box.y1 - 10)


def _hierarchy_graph(s: Scene, box: Box, edges: list, styles: dict, on: set) -> None:
    """The shop's concepts, each EXTENDS edge accent if in `on`."""
    s.graph(place(HIERARCHY, _named(box), unit=UNIT),
            [(a, b, {"style": "accent"} if (a, b) in on else {}) for a, b in edges],
            directed=True, labels=False, styles=styles)
    for k, where in HIERARCHY_NAMES.items():
        _name(s, k, k, where)


def _by_distance(g, concept: str, up: bool, found: list) -> list:
    """Card lines grouping `found` by the EXTENDS edges between it and `concept`."""
    levels, seen, level = [], {concept}, [concept]
    step = g.supertypes if up else g.subtypes
    while level := list(dict.fromkeys(c for p in level for c in step(p, direct=True)
                                      if c not in seen)):
        seen.update(level)
        levels.append(level)
    assert [c for level in levels for c in level] == found
    return [(f"{n} edge{'s' if n > 1 else ' '}  {', '.join(level)}", "accent")
            for n, level in enumerate(levels, 1)]


@figure("supertypes", "traversal", "Supertypes",
        "The concepts of a shop's ontology, in columns by depth, each EXTENDS edge pointing left "
        "to the concept extended: Person and Company extend Party, Customer and Member extend "
        "Person, VIP extends Customer and Member, and the value type PartyId extends the "
        "built-in Integer. VIP is outlined, and following its edges reaches Customer and "
        "Member, then Person, then Party, in the accent color with the edges used. The card "
        "lists them nearest first: one edge away Customer and Member, two edges Person, three "
        "edges Party.")
def supertypes(s: Scene) -> None:
    g = _parties()
    found = g.supertypes("VIP")
    assert found == ["Customer", "Member", "Person", "Party"]
    edges = _extends(g)

    left, right = compute(s, "g", 'g.supertypes("VIP")')
    on = {(a, b) for a, b in edges if a in {"VIP", *found}}
    _hierarchy_graph(s, left, edges, {"VIP": "soft", **{k: "accent" for k in found}}, on)
    s.card_centered(right, _by_distance(g, "VIP", True, found), title="nearest first")


@figure("subtypes", "traversal", "Subtypes",
        "The concepts of a shop's ontology, in columns by depth, each EXTENDS edge pointing left "
        "to the concept extended: Person and Company extend Party, Customer and Member extend "
        "Person, VIP extends Customer and Member, and the value type PartyId extends the "
        "built-in Integer. Party is outlined, and following its edges back reaches Person and "
        "Company, then Customer and Member, then VIP, in the accent color with the edges used; "
        "PartyId and Integer aren't reached. The card lists them nearest first.")
def subtypes(s: Scene) -> None:
    g = _parties()
    found = g.subtypes("Party")
    assert found == ["Person", "Company", "Customer", "Member", "VIP"]
    edges = _extends(g)

    left, right = compute(s, "g", 'g.subtypes("Party")')
    on = {(a, b) for a, b in edges if b in {"Party", *found}}
    _hierarchy_graph(s, left, edges, {"Party": "soft", **{k: "accent" for k in found}}, on)
    s.card_centered(right, _by_distance(g, "Party", False, found), title="nearest first")


@figure("concept_hierarchy", "traversal", "Concept hierarchy",
        "The concepts of a shop's ontology, each EXTENDS edge pointing left to the concept "
        "extended, in a column for each depth, each in its own color and tinted region: the "
        "roots Party and the built-in Integer at depth 0 (accent), Person, Company and PartyId "
        "at 1 (teal), Customer and Member at 2 (violet), and VIP at 3 (gold). The table lists "
        "each concept, its depth and its parents, VIP's being Customer and Member.")
def concept_hierarchy(s: Scene) -> None:
    g = _parties()
    table = g.concept_hierarchy()
    rows = table.select("concept", "depth", "parents").rows()
    assert rows == [("Party", 0, []), ("Integer", 0, []), ("PartyId", 1, ["Integer"]),
                    ("Person", 1, ["Party"]), ("Company", 1, ["Party"]),
                    ("Customer", 2, ["Person"]), ("Member", 2, ["Person"]),
                    ("VIP", 3, ["Customer", "Member"])]

    left, right = compute(s, "g", "g.concept_hierarchy()")
    colors = ("accent", "g2", "g3", "g4")
    depth = {c: d for c, d, _ in rows}
    _hierarchy_graph(s, left, _extends(g), {c: colors[d] for c, d in depth.items()}, set())
    for d, color in enumerate(colors):
        s.hull([c for c in HIERARCHY if depth[c] == d], color)
    s.table_centered(right, [["concept", "depth", "parents"],
                             *[[c, str(d), ", ".join(p) or "—"] for c, d, p in rows]],
                     [72, 48, 120], row_h=18,
                     highlight={(i, 0): colors[d] for i, (_, d, _) in enumerate(rows, 1)})


SLIPS = """
version: 0.3.0.dev0
name: shop
concepts:
  - {name: PartyId, type: ValueType, extends: [Integer]}
  - {name: Email, type: ValueType, extends: [String]}
  - name: Party
    type: EntityType
    identify_by: [id]
    relationships:
      - {name: id, verbalizes: ["{Party} has {PartyId}"],
         roles: [{concept: PartyId}]}
  - {name: Person, type: EntityType, extends: [Party]}
  - {name: Customer, type: EntityType, extends: [Person, Party]}
  - {name: Product, type: EntityType}
  - name: Order
    type: EntityType
    relationships:
      - name: sold
        verbalizes: ["{Order} sold {Product} to {Customer}"]
        roles: [{concept: Product}, {concept: Customer, name: buyer}]
"""

SLIPS_POS = {"Party": (0, 0.9), "Person": (1.7, 0), "Customer": (3.4, 0), "Order": (1.7, 0.9),
             "Order.sold": (3.4, 0.9), "Product": (5.1, 0.9), "PartyId": (0, 1.8),
             "Integer": (1.7, 1.8), "Email": (3.4, 1.8), "String": (5.1, 1.8)}
SLIPS_NAMES = {"Party": "w", "Person": "n", "Customer": "n", "Order": "s", "Order.sold": "s",
               "Product": "s", "PartyId": "s", "Integer": "s", "Email": "s", "String": "s"}


@figure("audit_ontology", "paths", "Audit an ontology",
        "The concepts of a shop's ontology: Customer extends Person, which extends Party, and "
        "extends Party directly too, by an edge in teal; the relationship Order.sold, a node, "
        "joins an order to a product and to a customer, its buyer, by that edge in the accent "
        "color; the value types PartyId and Email extend the built-in Integer and String. "
        "Product and Order are in the accent color, and Email in teal. audit_ontology() returns "
        "a table of findings: the warnings no_identifier for Product and for Order, and "
        "verbalization_mismatch for Order.sold, in the accent color, then the information "
        "redundant_extends for Customer and unused_value_type for Email, in teal.")
def audit_ontology(s: Scene) -> None:
    import edgecase as ec

    g = ec.from_ossie(SLIPS)
    audit = g.audit_ontology()
    rows = audit.select("kind", "severity", "concepts").rows()
    assert rows == [("no_identifier", "warning", ["Product"]),
                    ("no_identifier", "warning", ["Order"]),
                    ("verbalization_mismatch", "warning", ["Order", "Product", "Customer"]),
                    ("redundant_extends", "info", ["Customer", "Party", "Person"]),
                    ("unused_value_type", "info", ["Email"])]
    edges = g.get_edge_df(labels=True).select("source", "target", "name").rows()

    left, right = compute(s, "g", "g.audit_ontology()")
    styles = {"Product": "accent", "Order": "accent", "Order.sold": "accent", "Email": "g2"}
    s.graph(place(SLIPS_POS, _named(left), unit=UNIT),
            [(a, b, {"style": "accent"} if name == "buyer"
              else {"style": "g2"} if (a, b) == ("Customer", "Party") else {})
             for a, b, name in edges], directed=True, labels=False, styles=styles)
    for k, where in SLIPS_NAMES.items():
        _name(s, k, k, where)
    # The role's name, beside its short edge
    a, b = s.nodes["Order.sold"], s.nodes["Customer"]
    s.text(a.x + 6, (a.y + b.y) / 2 + 4, "buyer", size=SIZE_NOTE, anchor="start",
           color="accent", role="weight")
    color = {"warning": "accent", "info": "g2"}
    s.table_centered(right, [["kind", "concepts"],
                             *[[k, c[0] + (", …" if len(c) > 1 else "")] for k, _, c in rows]],
                     [156, 88],
                     highlight={(i, j): color[sev] for i, (_, sev, _) in enumerate(rows, 1)
                                for j in range(2)})


PETS = """
version: 0.3.0.dev0
name: pets
concepts:
  - name: Pet
    type: EntityType
    identify_by: [name]
    relationships:
      - {name: name, roles: [{concept: String}], multiplicity: ManyToOne,
         verbalizes: ["{Pet} has name- {String}"]}
      - {name: owner, roles: [{concept: Person}], multiplicity: ManyToOne,
         verbalizes: ["{Pet} has owner- {Person}"]}
  - {name: Cat, type: EntityType, extends: [Pet]}
  - {name: Dog, type: EntityType, extends: [Pet]}
  - {name: Person, type: EntityType}
"""

PETS_POS = {"Cat": (0, 0), "Dog": (0, 1.4), "Pet": (1.5, 0.7), "Person": (3, 0.7)}
PETS_NAMES = {"Cat": "n", "Dog": "s", "Pet": "n", "Person": "n"}


@figure("verbalize", "querying", "Verbalize an ontology",
        "The concepts of an ontology of pets: Cat and Dog extend Pet, and Pet's relationship "
        "owner leads to Person, by an edge in the accent color; Pet also has a name, a String. "
        "verbalize() returns the ontology as sentences: Each Pet is identified by its name. Pet "
        "has name String. Each Pet has at most one name String. Pet has owner Person. Each Pet "
        "has at most one owner Person (these two in the accent color). Each Cat is a Pet. Each "
        "Dog is a Pet.")
def verbalize(s: Scene) -> None:
    import edgecase as ec

    g = ec.from_ossie(PETS)
    rows = g.verbalize().select("relationship", "sentence").rows()
    assert [sentence for _, sentence in rows] == [
        "Each Pet is identified by its name.", "Pet has name String.",
        "Each Pet has at most one name String.", "Pet has owner Person.",
        "Each Pet has at most one owner Person.", "Each Cat is a Pet.", "Each Dog is a Pet."]
    edges = g.get_edge_df(labels=True).select("source", "target", "rel").rows()

    left, right = transform(s, "g", "g.verbalize()")
    s.graph(place(PETS_POS, _named(left), unit=UNIT),
            [(a, b, {"style": "accent"} if rel == "owner" else {}) for a, b, rel in edges],
            directed=True, labels=False)
    for k, where in PETS_NAMES.items():
        _name(s, k, k, where)
    # The relationship's name above its edge, and the value Pet holds below Pet
    a, b = s.nodes["Pet"], s.nodes["Person"]
    s.text((a.x + b.x) / 2, a.y - 8, "owner", size=SIZE_NOTE, anchor="middle", color="accent",
           role="weight")
    s.text(a.x, a.y + a.r + 18, "name: String", size=SIZE_NOTE, anchor="middle", role="weight")
    s.card_centered(right, [(sentence, "accent") if rel == "Pet.owner" else sentence
                            for rel, sentence in rows])


HR = """
version: 0.3.0.dev0
name: hr
concepts:
  - name: Department
    type: EntityType
    identify_by: [code]
    relationships:
      - {name: code, roles: [{concept: String}], verbalizes: ["{Department} has {String}"]}
  - name: Employee
    type: EntityType
    identify_by: [nr]
    relationships:
      - {name: nr, roles: [{concept: Integer}], verbalizes: ["{Employee} has {Integer}"]}
      - {name: works_in, roles: [{concept: Department}], multiplicity: ManyToOne,
         verbalizes: ["{Employee} works in {Department}"]}
      - {name: reports_to, roles: [{concept: Employee, name: manager}], multiplicity: ManyToOne,
         verbalizes: ["{Employee} reports to {Employee:manager}"]}
"""

HR_MAPPING = """
version: 0.3.0.dev0
name: hr_mapping
ontology_ref: {name: hr}
semantic_model_ref: {name: hr_tables}
concept_mappings:
  - concept: Employee
    link_mappings:
      - object_mapping: {expression: EMPLOYEE.NR}
        children:
          - {relationship: works_in, object_mapping: {expression: EMPLOYEE.DEPT}}
          - {relationship: reports_to, object_mapping: {expression: EMPLOYEE.MANAGER}}
"""

HR_ROWS = [(1, "ENG", None), (2, "ENG", 1), (3, "OPS", 1)]
HR_POS = {"Employee:2": (0, 0), "Employee:1": (1.6, 0), "Employee:3": (3.2, 0),
          "Department:ENG": (0.8, 1.5), "Department:OPS": (2.8, 1.5)}
HR_NAMES = {"Employee:1": "n", "Employee:2": "n", "Employee:3": "n", "Department:ENG": "s",
            "Department:OPS": "s"}


@figure("materialize", "mutation", "Materialize an ontology",
        "Before: a table of employees, EMPLOYEE, with the columns NR, DEPT and MANAGER: "
        "employee 1 in ENG with no manager, employee 2 in ENG reporting to 1, that row in the "
        "accent color, and employee 3 in OPS reporting to 1. After materialize(), with a "
        "mapping of the columns onto an ontology of employees and departments, a directed graph "
        "of the objects: the nodes Employee:1, Employee:2, Employee:3, Department:ENG and "
        "Department:OPS, a works_in edge from each employee to their department and a "
        "reports_to edge from employees 2 and 3 to employee 1; employee 2's two edges are in "
        "the accent color.")
def materialize(s: Scene) -> None:
    import edgecase as ec
    import polars as pl

    table = pl.DataFrame(HR_ROWS, schema=["NR", "DEPT", "MANAGER"], orient="row")
    g = ec.materialize(HR_MAPPING, {"EMPLOYEE": table}, ontology=HR)
    edges = g.get_edge_df(labels=True).select("source", "target", "rel").rows()
    assert sorted(g.get_node_df()["label"]) == sorted(HR_POS)
    assert len(edges) == 5 and g.is_directed()

    left, right = transform(s, "EMPLOYEE", "ec.materialize(mapping, tables)")
    rows = [["NR", "DEPT", "MANAGER"],
            *[[str(nr), dept, "" if manager is None else str(manager)]
              for nr, dept, manager in HR_ROWS]]
    s.table_centered(left, rows, [50, 60, 80], highlight={(2, j): "accent" for j in range(3)})
    # The works_in labels sit on their edges; the reports_to edges are too short for theirs,
    # which go above them
    s.graph(place(HR_POS, _named(right), unit=UNIT),
            [(a, b, {**({"weight": rel} if rel == "works_in" else {}),
                     **({"style": "accent"} if a == "Employee:2" else {})})
             for a, b, rel in edges], directed=True, labels=False)
    for k, where in HR_NAMES.items():
        _name(s, k, k, where)
    for a, b, rel in edges:
        if rel == "reports_to":
            x = (s.nodes[a].x + s.nodes[b].x) / 2
            s.text(x, s.nodes[a].y - 8, rel, size=SIZE_NOTE, anchor="middle", role="weight",
                   color="accent" if a == "Employee:2" else "ink")


# An extraction of the HR graph with two slips: employee 2 works in both departments, and
# employee 3 reports to a department
SLIPPED = [("Employee:2", "Employee:1", "reports_to"), ("Employee:1", "Department:ENG", "works_in"),
           ("Employee:2", "Department:ENG", "works_in"),
           ("Employee:2", "Department:OPS", "works_in"),
           ("Employee:3", "Department:OPS", "reports_to")]
SLIPPED_POS = {"Employee:1": (0, 0), "Employee:2": (1.6, 0), "Employee:3": (3.2, 0),
               "Department:ENG": (0.5, 1.5), "Department:OPS": (2.7, 1.5)}


@figure("validate", "querying", "Validate a graph",
        "A directed graph of employees and departments: Employee:1 and Employee:2 work in "
        "Department:ENG and Employee:2 reports to Employee:1, while Employee:2 also works in "
        "Department:OPS, both of its works_in edges in the accent color, and Employee:3 reports "
        "to Department:OPS, by an edge in teal. validate() returns a table of violations of the "
        "ontology: multiplicity on Employee:2, which works in two departments where the "
        "ontology allows one, in the accent color, then endpoint on the edge from Employee:3 to "
        "Department:OPS, which isn't an Employee, in teal.")
def validate(s: Scene) -> None:
    import edgecase as ec

    g = ec.Graph(directed=True)
    for label in SLIPPED_POS:
        concept, key = label.split(":")
        g.add_node(label, type=concept, **({"nr": int(key)} if key.isdigit() else {"code": key}))
    for a, b, rel in SLIPPED:
        g.add_edge(a, b, rel=rel)
    found = g.validate(HR).select("rule", "node", "source", "target").rows()
    assert found == [("multiplicity", "Employee:2", None, None),
                     ("endpoint", None, "Employee:3", "Department:OPS")], found

    left, right = compute(s, "g", "g.validate(ontology)")
    style = {("Employee:2", "Department:ENG"): "accent", ("Employee:2", "Department:OPS"): "accent",
             ("Employee:3", "Department:OPS"): "g2"}
    s.graph(place(SLIPPED_POS, _named(left), unit=UNIT),
            [(a, b, {"style": style[(a, b)]} if (a, b) in style else {}) for a, b, _ in SLIPPED],
            directed=True, labels=False)
    for k, where in HR_NAMES.items():
        _name(s, k, k, where)
    # The reports_to labels: above the short edge, and right of the long one
    a, b = s.nodes["Employee:2"], s.nodes["Employee:1"]
    s.text((a.x + b.x) / 2, a.y - 8, "reports_to", size=SIZE_NOTE, anchor="middle",
           role="weight")
    a, b = s.nodes["Employee:3"], s.nodes["Department:OPS"]
    s.text((a.x + b.x) / 2 + 8, (a.y + b.y) / 2 + 4, "reports_to", size=SIZE_NOTE,
           anchor="start", color="g2", role="weight")
    s.table_centered(right, [["rule", "where"], ["multiplicity", "Employee:2"],
                             ["endpoint", "Employee:3 → OPS"]],
                     [96, 128],
                     highlight={**{(1, j): "accent" for j in range(2)},
                                **{(2, j): "g2" for j in range(2)}})


# A family of three generations, whose ontology derives each person's ancestors from their
# parents
FAMILY = """
version: 0.3.0.dev0
name: family
concepts:
  - name: Person
    type: EntityType
    relationships:
      - {name: parent_of, roles: [{concept: Person, name: child}],
         verbalizes: ["{Person} is a parent of {Person:child}"]}
      - name: ancestor_of
        roles: [{concept: Person, name: descendant}]
        verbalizes: ["{Person} is an ancestor of {Person:descendant}"]
        derived_by: ["Person.parent_of(descendant)", "Person.ancestor_of.parent_of(descendant)"]
"""
FAMILY_POS = {"Ann": (0, 0), "Bo": (1.6, 0), "Cy": (3.2, 0)}
# The derived edges, as arcs above the parent_of edges: low for a parent, high for Ann to Cy
FAMILY_ARCS = {("Ann", "Bo"): -16, ("Bo", "Cy"): -16, ("Ann", "Cy"): -46}


@figure("derive", "mutation", "Derive from an ontology",
        "Before: a directed graph of three people, Ann, Bo and Cy, with a parent_of edge from "
        "Ann to Bo and from Bo to Cy. After derive(), with an ontology whose rules derive "
        "ancestor_of from parent_of, the same graph with three ancestor_of edges, as arcs in "
        "the accent color above the others: Ann to Bo and Bo to Cy, from each parent, and a "
        "higher arc from Ann to Cy, from the two steps between them.")
def derive(s: Scene) -> None:
    import edgecase as ec

    g = ec.Graph(directed=True)
    for name in FAMILY_POS:
        g.add_node(name, type="Person")
    g.add_edge("Ann", "Bo", rel="parent_of").add_edge("Bo", "Cy", rel="parent_of")
    edges = g.derive(FAMILY).get_edge_df(labels=True)
    found = edges.filter(edges["rel"] == "ancestor_of").select("source", "target").rows()
    assert sorted(found) == sorted(FAMILY_ARCS), found

    left, right = transform(s, "g", "g.derive(ontology)")
    for box, prefix, arcs in ((left, "l.", {}), (right, "r.", FAMILY_ARCS)):
        s.graph(place(FAMILY_POS, box, unit=UNIT),
                [("Ann", "Bo"), ("Bo", "Cy"),
                 *[(a, b, {"style": "accent", "bend": k}) for (a, b), k in arcs.items()]],
                directed=True, labels=False, prefix=prefix)
        for name in FAMILY_POS:
            _name(s, prefix + name, name, "s")
        for a, b in (("Ann", "Bo"), ("Bo", "Cy")):
            x = (s.nodes[prefix + a].x + s.nodes[prefix + b].x) / 2
            s.text(x, s.nodes[prefix + a].y + 16, "parent_of", size=SIZE_NOTE, anchor="middle",
                   role="weight")
        if arcs:
            a, b = s.nodes[prefix + "Ann"], s.nodes[prefix + "Cy"]
            s.text((a.x + b.x) / 2, a.y - 60, "ancestor_of", size=SIZE_NOTE, anchor="middle",
                   color="accent", role="weight")
