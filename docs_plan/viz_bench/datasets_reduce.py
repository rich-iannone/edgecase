"""Measure plot(reduce=...) on the larger datasets, each case in its own subprocess.

Usage: python datasets_reduce.py OUT.jsonl [NAME ...]
"""

import gzip
import json
import resource
import subprocess
import sys
import time
import warnings

DATASETS = [
    "power_grid",
    "ca_grqc",
    "internet",
    "gnutella",
    "pgp",
    "wiki_vote",
    "physics",
    "condmat",
    "enron",
]
KINDS = ["communities", "core", "ego", "sample"]


def one(name: str, kind: str, backdrop: bool) -> dict:
    import edgecase as ec
    from edgecase.reduction import legend_note, reduced

    t = time.perf_counter()
    g = getattr(ec, name)()
    load_s = time.perf_counter() - t
    t = time.perf_counter()
    summary, note = reduced(g, kind)
    reduce_s = time.perf_counter() - t
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t = time.perf_counter()
        p = g.plot(seed=1, show_labels=False, reduce={"to": kind, "backdrop": backdrop})
        html = p._repr_html_()
        plot_s = time.perf_counter() - t
    raw = html.encode()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "graph": name,
        "kind": kind,
        "backdrop": backdrop,
        "n": g.count_nodes(),
        "m": g.count_edges(),
        "summary_n": summary.count_nodes(),
        "summary_m": summary.count_edges(),
        "note": [legend_note(g, note)["title"], *legend_note(g, note)["lines"]],
        # The backdrop is one image of its own
        "backend": "png" if html.count("<image") > int(backdrop) else "svg",
        "load_s": round(load_s, 2),
        "reduce_s": round(reduce_s, 2),
        "plot_s": round(plot_s, 2),
        "html_mb": round(len(raw) / 1e6, 3),
        "html_gz_mb": round(len(gzip.compress(raw, 6)) / 1e6, 3),
        "elements": html.count("<") - html.count("</"),
        "rss_mb": round(peak / 1e6 if sys.platform == "darwin" else peak / 1e3),
        "warnings": [str(w.message)[:80] for w in caught],
    }


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        print(json.dumps(one(sys.argv[2], sys.argv[3], sys.argv[4] == "1")))
        sys.exit(0)
    out = open(sys.argv[1], "w")
    for name in sys.argv[2:] or DATASETS:
        for kind in KINDS:
            for backdrop in (False, True):
                args = [sys.executable, __file__, "--one", name, kind, str(int(backdrop))]
                case = {"graph": name, "kind": kind, "backdrop": backdrop}
                try:
                    r = subprocess.run(args, capture_output=True, text=True, timeout=1800)
                    if r.returncode == 0:
                        line = r.stdout.strip().splitlines()[-1]
                    else:
                        line = json.dumps(case | {"error": r.stderr.strip().splitlines()[-1:]})
                except subprocess.TimeoutExpired:
                    line = json.dumps(case | {"error": "timeout"})
                print(line, flush=True)
                out.write(line + "\n")
                out.flush()
