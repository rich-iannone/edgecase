# Cypher corpus coverage

Written by `python scripts/cypher_corpus.py report`; see the script's docstring.

- Corpus: neo4j/text2cypher-2025v1, revision `d88b8a7d477c`, the train and test splits: 40,384 rows, 37,847 distinct queries.
- EdgeCase 0.1.0: each query parsed and planned by `Graph.match()` on an empty graph.

## Coverage

| | queries | share |
|---|--:|--:|
| run | 37,373 | 98.7% |
| blocked by missing features | 0 | 0.0% |
| need a feature left out on purpose | 66 | 0.2% |
| not Cypher | 401 | 1.1% |
| fail with no feature found | 7 | 0.0% |

A query that needs a feature left out on purpose, or that isn't Cypher, is counted there even if it lacks other features as well.

By source (a query in several sources counts in each):

| source | queries | run | blocked | left out | other |
|---|--:|--:|--:|--:|--:|
| synthetic, by language models | 19,078 | 99.7% | 0.0% | 0.3% | 0.0% |
| functional, by templates | 14,788 | 97.3% | 0.0% | 0.0% | 2.7% |
| text2cypher 2023 | 2,672 | 100.0% | 0.0% | 0.0% | 0.0% |
| crowdsourced | 396 | 100.0% | 0.0% | 0.0% | 0.0% |
| Cy-Spider | 376 | 100.0% | 0.0% | 0.0% | 0.0% |
| other Hugging Face sets | 264 | 100.0% | 0.0% | 0.0% | 0.0% |
| RAG evaluation | 263 | 100.0% | 0.0% | 0.0% | 0.0% |
| other | 24 | 29.2% | 0.0% | 70.8% | 0.0% |

## The order

No query is blocked by a missing feature: each one that fails uses a feature left out on purpose, isn't Cypher, or uses no feature the scanner knows.

## Left out on purpose, and not Cypher

The failing queries that use each:

| feature | kind | queries |
|---|---|--:|
| an unknown string escape, such as `\d` (Cypher writes `\\d`) | not Cypher | 401 |
| the APOC plugin (`apoc.*` functions and procedures) | out of scope | 49 |
| writing (`CREATE`, `MERGE`, `SET`, `DELETE`, `REMOVE`, `FOREACH`) | out of scope | 17 |

## Checks of the scanner

- False positives (a query that runs, with a feature found): 0 queries.
- Error before the features (a failing query whose error comes before the end of the item, in `RETURN`, `WITH` or a call, that the first feature found is in): 0 queries.
- Queries where the scanner got stuck somewhere: 0.
- Unclassified (failing with no feature found): 7 queries, by error (with the query's names taken out):
  - 2: ValueError: Cypher: can't divide the integer N by N; for Infinity or NaN, divide a float, as in toFloat(x) / N
  - 2: ValueError: Cypher: expected an expression, found '…'
  - 2: ValueError: Cypher: the WHERE of WITH sees only the columns of WITH, and `…` isn't one; list it in the WITH to use it
  - 1: ValueError: Cypher: …() takes no argument, not N
