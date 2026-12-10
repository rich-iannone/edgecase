# Cypher corpus coverage

Written by `python scripts/cypher_corpus.py report`; see the script's docstring.

- Corpus: neo4j/text2cypher-2025v1, revision `d88b8a7d477c`, the train and test splits: 40,384 rows, 37,847 distinct queries.
- EdgeCase 0.1.0: each query parsed and planned by `Graph.match()` on an empty graph.

## Coverage

| | queries | share |
|---|--:|--:|
| run | 35,807 | 94.6% |
| blocked by missing features | 1,571 | 4.2% |
| need a feature left out on purpose | 66 | 0.2% |
| not Cypher | 401 | 1.1% |
| fail with no feature found | 2 | 0.0% |

A query that needs a feature left out on purpose, or that isn't Cypher, is counted there even if it lacks other features as well.

By source (a query in several sources counts in each):

| source | queries | run | blocked | left out | other |
|---|--:|--:|--:|--:|--:|
| synthetic, by language models | 19,078 | 96.0% | 3.7% | 0.3% | 0.0% |
| functional, by templates | 14,788 | 91.9% | 5.4% | 0.0% | 2.7% |
| text2cypher 2023 | 2,672 | 99.1% | 0.9% | 0.0% | 0.0% |
| crowdsourced | 396 | 93.2% | 6.8% | 0.0% | 0.0% |
| Cy-Spider | 376 | 100.0% | 0.0% | 0.0% | 0.0% |
| other Hugging Face sets | 264 | 96.6% | 3.4% | 0.0% | 0.0% |
| RAG evaluation | 263 | 99.6% | 0.4% | 0.0% | 0.0% |
| other | 24 | 0.0% | 29.2% | 70.8% | 0.0% |

## The order

Each feature in turn is the one that lets the most more blocked queries run, given the ones above it. "Unblocks" counts those queries, "run" is the share of all queries that would run then, and "used by" counts the blocked queries that use the feature at all.

| # | feature | unblocks | run | used by |
|--:|---|--:|--:|--:|
| 1 | arithmetic and `+` concatenation (`+ - * / % ^`) | 340 | 95.5% | 374 |
| 2 | pattern properties that aren't literals or parameters (`(n {born: x})`) | 121 | 95.8% | 126 |
| 3 | `UNWIND` | 82 | 96.0% | 91 |
| 4 | list and map subscripts (`list[0]`, `n['key']`) | 51 | 96.2% | 855 |
| 5 | `any()` | 816 | 98.3% | 817 |
| 6 | pattern comprehensions (`[(a)-->(b) | b.name]`) | 31 | 98.4% | 31 |
| 7 | `all()` | 22 | 98.5% | 22 |
| 8 | relationships with both arrowheads (`<-[r]->`, the same as `-[r]-`) | 21 | 98.5% | 21 |
| 9 | list slices (`list[1..3]`) | 19 | 98.6% | 21 |
| 10 | list comprehensions (`[x IN list WHERE ... | ...]`) | 20 | 98.6% | 21 |
| 11 | `CASE` expressions | 16 | 98.7% | 18 |
| 12 | `CALL { }` subqueries | 12 | 98.7% | 12 |
| 13 | `reduce()` | 8 | 98.7% | 9 |
| 14 | a query that starts with `WITH` or `RETURN` | 6 | 98.7% | 6 |
| 15 | map projections (`n {.name, .born}`) | 2 | 98.8% | 2 |
| 16 | label expressions with `&`, `!`, `%` or parentheses | 2 | 98.8% | 2 |
| 17 | `CALL db.schema.visualization()` | 1 | 98.8% | 1 |
| 18 | parenthesized and quantified path patterns (`((a)-->(b)){1,3}`) | 1 | 98.8% | 1 |

One feature at a time misses those that are only used together: a query that needs two features is unblocked by neither alone. Of the blocked queries, 852 (54.2%) need more than one feature. The sets they need most often:

| features | queries |
|---|--:|
| `any()`; list and map subscripts (`list[0]`, `n['key']`) | 797 |
| arithmetic and `+` concatenation (`+ - * / % ^`); `CASE` expressions | 10 |
| arithmetic and `+` concatenation (`+ - * / % ^`); `reduce()` | 5 |
| arithmetic and `+` concatenation (`+ - * / % ^`); a query that starts with `WITH` or `RETURN` | 3 |
| arithmetic and `+` concatenation (`+ - * / % ^`); list comprehensions (`[x IN list WHERE ... | ...]`) | 3 |
| arithmetic and `+` concatenation (`+ - * / % ^`); pattern properties that aren't literals or parameters (`(n {born: x})`) | 3 |
| arithmetic and `+` concatenation (`+ - * / % ^`); list and map subscripts (`list[0]`, `n['key']`) | 3 |
| list comprehensions (`[x IN list WHERE ... | ...]`); list and map subscripts (`list[0]`, `n['key']`) | 2 |
| list slices (`list[1..3]`); `UNWIND` | 2 |
| list and map subscripts (`list[0]`, `n['key']`); pattern properties that aren't literals or parameters (`(n {born: x})`) | 2 |
| list and map subscripts (`list[0]`, `n['key']`); pattern comprehensions (`[(a)-->(b) | b.name]`) | 2 |
| list comprehensions (`[x IN list WHERE ... | ...]`); list slices (`list[1..3]`) | 2 |
| pattern comprehensions (`[(a)-->(b) | b.name]`); `UNWIND` | 1 |
| list comprehensions (`[x IN list WHERE ... | ...]`); `UNWIND` | 1 |
| arithmetic and `+` concatenation (`+ - * / % ^`); `reduce()`; list comprehensions (`[x IN list WHERE ... | ...]`) | 1 |

## Left out on purpose, and not Cypher

The failing queries that use each:

| feature | kind | queries |
|---|---|--:|
| an unknown string escape, such as `\d` (Cypher writes `\\d`) | not Cypher | 401 |
| the APOC plugin (`apoc.*` functions and procedures) | out of scope | 49 |
| writing (`CREATE`, `MERGE`, `SET`, `DELETE`, `REMOVE`, `FOREACH`) | out of scope | 17 |

## Checks of the scanner

- False positives (a query that runs, with a feature found): 7 queries.
  - pattern properties that aren't literals or parameters (`(n {born: x})`): 7
- Error before the features (a failing query whose error comes before the end of the item, in `RETURN`, `WITH` or a call, that the first feature found is in): 1 queries.
  - 1: ValueError: Cypher: expected an expression, found '…'
- Queries where the scanner got stuck somewhere: 0.
- Unclassified (failing with no feature found): 2 queries, by error (with the query's names taken out):
  - 1: ValueError: Cypher: expected an expression, found '…'
  - 1: ValueError: Cypher: the WHERE of WITH sees only the columns of WITH, and `…` isn't one; list it in the WITH to use it
