"""The force layout shared with the viewer (W2 of the visualization plan): the Rust simulation
against the viewer's `simulation()` in `viewer.js`, run side by side from the same start, in two
dimensions and three, and the multilevel layout that runs it on ever coarser graphs."""

import json
import math
import random
import shutil
import subprocess
from pathlib import Path

import pytest
from edgecase import svg_renderer
from edgecase._core import ForceSimulation, force_layout

NODE = shutil.which("node")

# The viewer's simulation, told what a script of operations says, giving each step's positions
_RUN = """
const scripts = JSON.parse(require("fs").readFileSync(process.argv[2], "utf8"));
const out = scripts.map(({ init, ops }) => {
  const sim = simulation({ ...init, n: init.x.length, m: init.src.length });
  const seen = [];
  for (const [op, ...args] of ops) {
    if (op === "step") {
      const r = sim.step(...args);
      const cols = r.z ? [r.x, r.y, r.z] : [r.x, r.y];
      seen.push([...cols.map((c) => Array.from(c)), r.alpha, r.settled]);
    } else sim[op](...args);
  }
  return seen;
});
console.log(JSON.stringify(out));
"""


def _viewer(scripts, tmp_path):
    """Each script's steps, as the viewer's simulation gives them, in 64-bit floats"""
    js = (Path(svg_renderer.__file__).parent / "static" / "viewer.js").read_text()
    start = js.index("function simulation(init) {")
    body = js[start : js.index("\n}\n", start) + 2]
    # The viewer hands its positions on in 32 bits; the comparison is of all 64
    for single in (
        "const x = new Float32Array(n), y = new Float32Array(n);",
        "const z = three ? new Float32Array(n) : null;",
    ):
        assert body.count(single) == 1
        body = body.replace(single, single.replace("Float32", "Float64"))
    (tmp_path / "sim.cjs").write_text(body + _RUN)
    (tmp_path / "scripts.json").write_text(json.dumps(scripts))
    run = subprocess.run(
        [NODE, tmp_path / "sim.cjs", tmp_path / "scripts.json"],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(run.stdout)


def _rust(script):
    """The script's steps, as the Rust simulation gives them"""
    init = script["init"]
    sim = ForceSimulation(
        init["x"],
        init["y"],
        init["r"] if isinstance(init["r"], list) else [init["r"]],
        init["src"],
        init["tgt"],
        tuple(init["frame"]),
        cluster=init["cluster"],
        groups=init["groups"],
        forces=init["forces"],
        alpha=init["alpha"],
        z=init["z"],
    )
    seen = []
    for op, *args in script["ops"]:
        if op == "step":
            seen.append(list(sim.step(*args)))
        elif op == "pin" and args[1] is None:
            sim.pin(args[0])
        elif op == "size":
            sim.size(args[0] if isinstance(args[0], list) else [args[0]])
        else:
            getattr(sim, op)(*args)
    return seen


def _init(x, y, src, tgt, *, z=None, r=6, cluster=None, groups=0, forces=None, alpha=0.1):
    return {
        "x": x,
        "y": y,
        "z": z,
        "r": r,
        "src": src,
        "tgt": tgt,
        "frame": [0, 0, 600, 400],
        "cluster": cluster,
        "groups": groups,
        "forces": forces or {},
        "alpha": alpha,
    }


def _ring():
    """test_viewer.py's ring of 40 with chords and a self-loop, from a circle, two nodes on one
    point"""
    n, src, tgt = 40, [], []
    for i in range(n):
        src.append(i)
        tgt.append((i + 1) % n)
        if i % 5 == 0:
            src.append(i)
            tgt.append((i + 13) % n)
    src.append(3)
    tgt.append(3)
    x = [300 + 200 * math.cos(i / 6) for i in range(n)]
    y = [200 + 150 * math.sin(i / 6) for i in range(n)]
    x[7], y[7] = x[8], y[8]
    return x, y, src, tgt


def _random(n, m, seed):
    """A sparse random graph of `n` nodes and `m` edges, at random in the frame"""
    rng = random.Random(seed)
    x = [rng.uniform(0, 600) for _ in range(n)]
    y = [rng.uniform(0, 400) for _ in range(n)]
    src = [rng.randrange(n) for _ in range(m)]
    tgt = [rng.randrange(n) for _ in range(m)]
    return x, y, src, tgt


def _grid(side):
    """A grid of `side` by `side`, each node level with others on both axes, so that repulsion
    needs the jiggle, joined row by row"""
    n = side * side
    x = [float(20 * (i % side)) for i in range(n)]
    y = [float(20 * (i // side)) for i in range(n)]
    src = list(range(n - 1))
    tgt = list(range(1, n))
    return x, y, src, tgt


def _depths(n):
    """Depths for `_ring()`'s nodes, the two on one point at one depth too"""
    z = [80 * math.sin(i / 4) for i in range(n)]
    z[7] = z[8]
    return z


def _scripts(three=False):
    x, y, src, tgt = _ring()
    z = _depths(40) if three else None
    halves = [1 + i % 2 for i in range(40)]
    settle = [["step", 1000]]
    # The ring's places, turned, for "place"
    again = [y, x, z[::-1]] if three else [y, x]
    scripts = {
        # From the warm start, each tick seen
        "ring": {"init": _init(x, y, src, tgt, z=z), "ops": [["step", 1]] * 250},
        "from scratch": {"init": _init(x, y, src, tgt, z=z, alpha=1), "ops": settle},
        "every force": {
            "init": _init(
                x,
                y,
                src,
                tgt,
                z=z,
                r=[2 + i % 7 for i in range(40)],
                cluster=halves,
                groups=2,
                forces={
                    "collision": 1,
                    "cluster": True,
                    "cluster_strength": 0.5,
                    "gravity": 0.6,
                    "repulsion": 2,
                    "link_strength": 0.5,
                    "link_distance": 14,
                    "friction": 0.7,
                },
            ),
            "ops": [["step", 1]] * 40 + settle,
        },
        "pinned and held": {
            "init": _init(x, y, src, tgt, z=z),
            "ops": [["pin", 0, 100, 50, *([-40] if three else [])], ["hold", True], ["step", 400]]
            + [["pin", 5, 500, 300, *([60] if three else [])], ["step", 30], ["hold", False]]
            + [["pin", 0, None], ["step", 1000]],
        },
        "forces changed and placed again": {
            "init": _init(x, y, src, tgt, z=z, cluster=halves, groups=2),
            "ops": [["step", 50], ["set", {"gravity": 1, "link_distance": 20, "cluster": True}]]
            + [["heat", 0.3], ["step", 60], ["size", 12], ["set", {"collision": 0.7}]]
            + [["place", *again], ["heat", 0.2], ["step", 1000]],
        },
    }
    # Large enough for the threads, with nodes on one point and some edges' ends too, and in 3D
    # some level in depth alone
    x, y, src, tgt = _random(3000, 9000, seed=7)
    z = [random.Random(i).uniform(-200, 200) for i in range(3000)] if three else None
    for i in range(0, 300, 3):
        x[i + 1], y[i + 1] = x[i], y[i]
        if three:
            z[i + 1] = z[i]
            z[i + 302] = z[i + 301]
    # In 3D, the nodes larger, as they are farther apart, for as many to collide
    r = 12 if three else 3
    scripts["random 3000"] = {
        "init": _init(x, y, src + [0], tgt + [1], z=z, alpha=1, r=r, forces={"collision": 0.5}),
        "ops": [["step", 1]] * 5 + [["step", 60]],
    }
    # In 3D, on a plane, as the viewer's 2D layout is before its depths are jiggled
    x, y, src, tgt = _grid(30)
    z = [0.0] * 900 if three else None
    scripts["grid of 900"] = {
        "init": _init(x, y, src, tgt, z=z, alpha=1, forces={"collision": 0.5} if three else None),
        "ops": [["step", 1]] * 30,
    }
    return scripts


@pytest.mark.skipif(NODE is None, reason="needs node")
@pytest.mark.parametrize("three", [False, True], ids=["2D", "3D"])
def test_the_rust_simulation_gives_the_viewers_positions_to_the_bit(three, tmp_path):
    scripts = _scripts(three)
    viewer = _viewer(list(scripts.values()), tmp_path)
    for (name, script), theirs in zip(scripts.items(), viewer):
        ours = _rust(script)
        assert len(ours) == len(theirs), name
        for k, (a, b) in enumerate(zip(ours, theirs)):
            # The positions, the heat and whether it has settled, all exactly
            assert a == b, f"{name}, step {k}"
    # The runs went where they were meant to: settled, or held running, and in 3D off the plane
    by_name = dict(zip(scripts, viewer))
    assert by_name["from scratch"][-1][-1] and by_name["every force"][-1][-1]
    assert not by_name["pinned and held"][0][-1] and by_name["pinned and held"][-1][-1]
    assert len(by_name["ring"][0]) == (5 if three else 4)
    if three:
        assert max(map(abs, by_name["grid of 900"][-1][2])) > 1


def test_the_rust_simulation_settles_alike_each_time():
    x, y, src, tgt = _ring()

    def run():
        sim = ForceSimulation(x, y, [6], src, tgt, (0, 0, 600, 400))
        ticks = 0
        while True:
            out = sim.step(1)
            ticks += 1
            if out[3]:
                return ticks, out

    first, second = run(), run()
    # About 200 ticks from the warm start of 0.1, the same each time
    assert first == second and first[0] == 200
    assert all(math.isfinite(v) for v in first[1][0] + first[1][1])


def test_a_pinned_node_stays_put_in_the_scenes_units():
    x, y, src, tgt = _ring()
    sim = ForceSimulation(x, y, [6], src, tgt, (0, 0, 600, 400))
    sim.pin(0, 100, 50)
    sim.hold(True)
    xs, ys, alpha, settled = sim.step(400)
    assert (xs[0], ys[0]) == (pytest.approx(100), pytest.approx(50))
    assert not settled and alpha == pytest.approx(0.3, abs=1e-3)
    sim.hold(False)
    sim.pin(0)
    assert sim.step(1000)[3]


def test_the_rust_simulation_checks_what_it_is_given():
    x, y, src, tgt = _ring()
    with pytest.raises(ValueError, match="unknown force 'spin'"):
        ForceSimulation(x, y, [6], src, tgt, (0, 0, 600, 400), forces={"spin": 1})
    with pytest.raises(ValueError, match="must be finite"):
        ForceSimulation(x, y, [6], src, tgt, (0, 0, 600, 400), forces={"gravity": math.nan})
    with pytest.raises(ValueError, match="an edge's end, 40, is not one of the 40 nodes"):
        ForceSimulation(x, y, [6], src + [40], tgt + [0], (0, 0, 600, 400))
    with pytest.raises(ValueError, match="src has 50 ends and tgt 49"):
        ForceSimulation(x, y, [6], src + [1], tgt, (0, 0, 600, 400))
    with pytest.raises(ValueError, match="r has 2 radii for 40 nodes"):
        ForceSimulation(x, y, [6, 7], src, tgt, (0, 0, 600, 400))
    with pytest.raises(ValueError, match="a node's group, 3, is past the 2 groups"):
        ForceSimulation(x, y, [6], src, tgt, (0, 0, 600, 400), cluster=[3] * 40, groups=2)
    sim = ForceSimulation(x, y, [6], src, tgt, (0, 0, 600, 400))
    with pytest.raises(ValueError, match="node 40 is not one of the 40"):
        sim.pin(40, 1, 2)
    with pytest.raises(ValueError, match="a pin needs both x and y, and no z"):
        sim.pin(1, 2)
    with pytest.raises(ValueError, match="z is for a simulation in three dimensions"):
        sim.place(x, y, x)
    with pytest.raises(ValueError, match="x has 40 values and z 39"):
        ForceSimulation(x, y, [6], src, tgt, (0, 0, 600, 400), z=[0.0] * 39)
    deep = ForceSimulation(x, y, [6], src, tgt, (0, 0, 600, 400), z=[0.0] * 40)
    with pytest.raises(ValueError, match="a pin needs x, y and z"):
        deep.pin(1, 2, 3)
    with pytest.raises(ValueError, match="a simulation in three dimensions needs z"):
        deep.place(x, y)


def _stress(n, src, tgt, cols, pivots=40):
    """The normalized stress of a layout given by axis, from a few nodes' shortest paths, at the
    scale that suits best"""
    nbrs = [[] for _ in range(n)]
    for s, t in zip(src, tgt):
        nbrs[s].append(t)
        nbrs[t].append(s)
    r = []
    for p in random.Random(0).sample(range(n), pivots):
        hops = {p: 0}
        frontier = [p]
        while frontier:
            nxt = []
            for u in frontier:
                for v in nbrs[u]:
                    if v not in hops:
                        hops[v] = hops[u] + 1
                        nxt.append(v)
            frontier = nxt
        for v, d in hops.items():
            if d:
                r.append(math.dist([c[v] for c in cols], [c[p] for c in cols]) / d)
    scale = sum(r) / sum(x * x for x in r)
    return sum((scale * x - 1) ** 2 for x in r) / len(r)


def test_the_multilevel_layout_unfolds_a_grid_that_a_single_level_crumples():
    # A lattice of 40 by 40
    right = [i for i in range(1600) if i % 40 < 39]
    down = list(range(1560))
    src, tgt = right + down, [i + 1 for i in right] + [i + 40 for i in down]
    ml, sizes = force_layout(1600, src, tgt, seed=1)
    single, one = force_layout(1600, src, tgt, seed=1, levels=False)
    # About halved at each level, down to a few dozen nodes
    assert sizes[0] == 1600 and sizes[-1] <= 40 and len(sizes) > 5
    assert all(b < a for a, b in zip(sizes, sizes[1:]))
    assert one == [1600]
    assert all(math.isfinite(v) for c in ml for v in c)
    # About 0.02 against 0.25 for seeds 1 to 5
    assert _stress(1600, src, tgt, ml) < 0.05 and _stress(1600, src, tgt, single) > 0.15


def test_the_multilevel_layout_is_the_same_for_a_seed_in_two_or_three_dimensions():
    _, _, src, tgt = _random(3000, 6000, 2)
    for dim in (2, 3):
        cols, sizes = force_layout(3000, src, tgt, dim=dim, seed=5)
        assert (cols, sizes) == force_layout(3000, src, tgt, dim=dim, seed=5)
        assert len(cols) == dim and all(len(c) == 3000 for c in cols)
    assert force_layout(3000, src, tgt, seed=5) != force_layout(3000, src, tgt, seed=6)


def test_the_multilevel_layout_checks_what_it_is_given():
    _, _, src, tgt = _ring()
    with pytest.raises(ValueError, match="src has 50 ends and tgt 49"):
        force_layout(40, src + [1], tgt)
    with pytest.raises(ValueError, match="an edge's end, 40, is not one of the 40 nodes"):
        force_layout(40, src + [40], tgt + [0])
    with pytest.raises(ValueError, match="cluster has 39 groups for 40 nodes"):
        force_layout(40, src, tgt, cluster=[1] * 39, groups=1)
    with pytest.raises(ValueError, match="a node's group, 3, is past the 2 groups"):
        force_layout(40, src, tgt, cluster=[3] * 40, groups=2)
    with pytest.raises(ValueError, match="radius has 2 radii for 40 nodes"):
        force_layout(40, src, tgt, radius=[1, 2])
    with pytest.raises(ValueError, match=r"warm must be in \(0, 1\], not 0"):
        force_layout(40, src, tgt, warm=0)
    with pytest.raises(ValueError, match="dim must be 2 or 3, not 4"):
        force_layout(40, src, tgt, dim=4)
    with pytest.raises(ValueError, match="unknown force 'spin'"):
        force_layout(40, src, tgt, forces={"spin": 1})
