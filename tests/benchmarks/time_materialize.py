"""Time `materialize()` and `Graph.validate()` on the flights tables, at sizes up to a million
flights.

Run it by hand (pytest doesn't collect it, being no test_ file):

    python tests/benchmarks/time_materialize.py [flights ...]

Each size is timed once, after a warm-up at the smallest, and the time to make the tables is
given apart.
"""

import sys
import time

import edgecase as ec


def main(sizes: list[int]) -> None:
    mapping = ec.ossie_example("flights.mapping")
    ontology = ec.ossie_example("flights.ontology")
    ec.materialize(mapping, ec.flights_tables(1_000))
    print(f"{'flights':>9}  {'tables':>8}  {'materialize':>11}  {'validate':>8}  {'nodes':>9}")
    for flights in sizes:
        start = time.perf_counter()
        tables = ec.flights_tables(flights)
        made = time.perf_counter() - start
        start = time.perf_counter()
        graph = ec.materialize(mapping, tables)
        built = time.perf_counter() - start
        start = time.perf_counter()
        graph.validate(ontology)
        checked = time.perf_counter() - start
        print(
            f"{flights:>9,}  {made:>7.2f}s  {built:>10.2f}s  {checked:>7.2f}s  "
            f"{graph.count_nodes():>9,}"
        )


if __name__ == "__main__":
    main([int(n) for n in sys.argv[1:]] or [10_000, 100_000, 1_000_000])
