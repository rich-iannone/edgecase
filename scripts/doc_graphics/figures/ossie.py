"""Apache Ossie semantic models ↔ graph (`transform`).

from_ossie() and to_ossie() go between a shop's semantic model and the
directed graph of its datasets and relationships, each edge leading from the
many side to the one side and labeled with the field it joins on. The model
is drawn as its relationships table (from, to, and the field), as the
relationships are what become edges. The relationship read into an edge, or
the edge added to the graph and written out as a relationship, is `accent`
on both sides.
"""

from core import SIZE_NOTE, Box, Scene, figure, place, transform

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
