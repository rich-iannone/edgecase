# Cypher corpus coverage

Written by `python scripts/cypher_corpus.py report`; see the script's docstring.

- Corpus: neo4j/text2cypher-2025v1, revision `d88b8a7d477c`, the train and test splits: 40,384 rows, 37,847 distinct queries.
- EdgeCase 0.1.0: each query parsed and planned by `Graph.match()` on an empty graph.

## Coverage

| | queries | share |
|---|--:|--:|
| run | 34,623 | 91.5% |
| blocked by missing features | 2,755 | 7.3% |
| need a feature left out on purpose | 66 | 0.2% |
| not Cypher | 401 | 1.1% |
| fail with no feature found | 2 | 0.0% |

A query that needs a feature left out on purpose, or that isn't Cypher, is counted there even if it lacks other features as well.

By source (a query in several sources counts in each):

| source | queries | run | blocked | left out | other |
|---|--:|--:|--:|--:|--:|
| synthetic, by language models | 19,078 | 92.1% | 7.6% | 0.3% | 0.0% |
| functional, by templates | 14,788 | 89.1% | 8.2% | 0.0% | 2.7% |
| text2cypher 2023 | 2,672 | 98.9% | 1.1% | 0.0% | 0.0% |
| crowdsourced | 396 | 90.4% | 9.6% | 0.0% | 0.0% |
| Cy-Spider | 376 | 100.0% | 0.0% | 0.0% | 0.0% |
| other Hugging Face sets | 264 | 96.2% | 3.8% | 0.0% | 0.0% |
| RAG evaluation | 263 | 98.5% | 1.5% | 0.0% | 0.0% |
| other | 24 | 0.0% | 29.2% | 70.8% | 0.0% |

## The order

Each feature in turn is the one that lets the most more blocked queries run, given the ones above it. "Unblocks" counts those queries, "run" is the share of all queries that would run then, and "used by" counts the blocked queries that use the feature at all.

| # | feature | unblocks | run | used by |
|--:|---|--:|--:|--:|
| 1 | `date()` | 799 | 93.6% | 848 |
| 2 | arithmetic and `+` concatenation (`+ - * / % ^`) | 323 | 94.4% | 374 |
| 3 | `datetime()` | 308 | 95.3% | 333 |
| 4 | pattern properties that aren't literals or parameters (`(n {born: x})`) | 122 | 95.6% | 133 |
| 5 | `UNWIND` | 82 | 95.8% | 91 |
| 6 | list and map subscripts (`list[0]`, `n['key']`) | 48 | 95.9% | 855 |
| 7 | `any()` | 816 | 98.1% | 817 |
| 8 | `duration.between()` | 42 | 98.2% | 44 |
| 9 | pattern comprehensions (`[(a)-->(b) | b.name]`) | 31 | 98.3% | 31 |
| 10 | `all()` | 22 | 98.3% | 22 |
| 11 | relationships with both arrowheads (`<-[r]->`, the same as `-[r]-`) | 21 | 98.4% | 21 |
| 12 | map literals (`{key: value}`) in expressions | 20 | 98.4% | 35 |
| 13 | list slices (`list[1..3]`) | 19 | 98.5% | 21 |
| 14 | list comprehensions (`[x IN list WHERE ... | ...]`) | 20 | 98.5% | 21 |
| 15 | `CASE` expressions | 15 | 98.6% | 18 |
| 16 | `duration.inDays()` | 14 | 98.6% | 14 |
| 17 | `duration()` | 12 | 98.7% | 16 |
| 18 | `CALL { }` subqueries | 12 | 98.7% | 12 |
| 19 | `reduce()` | 8 | 98.7% | 9 |
| 20 | a query that starts with `WITH` or `RETURN` | 6 | 98.7% | 6 |
| 21 | `duration.inSeconds()` | 4 | 98.7% | 4 |
| 22 | `timestamp()` | 3 | 98.7% | 3 |
| 23 | map projections (`n {.name, .born}`) | 2 | 98.7% | 2 |
| 24 | label expressions with `&`, `!`, `%` or parentheses | 2 | 98.8% | 2 |
| 25 | `CALL db.schema.visualization()` | 1 | 98.8% | 1 |
| 26 | parenthesized and quantified path patterns (`((a)-->(b)){1,3}`) | 1 | 98.8% | 1 |
| 27 | `time()` | 1 | 98.8% | 1 |
| 28 | `duration.inMonths()` | 1 | 98.8% | 1 |

One feature at a time misses those that are only used together: a query that needs two features is unblocked by neither alone. Of the blocked queries, 927 (33.6%) need more than one feature. The sets they need most often:

| features | queries |
|---|--:|
| `any()`; list and map subscripts (`list[0]`, `n['key']`) | 797 |
| arithmetic and `+` concatenation (`+ - * / % ^`); `CASE` expressions | 10 |
| arithmetic and `+` concatenation (`+ - * / % ^`); `date()` | 10 |
| `datetime()`; `duration.between()` | 7 |
| `date()`; pattern properties that aren't literals or parameters (`(n {born: x})`) | 7 |
| map literals (`{key: value}`) in expressions; pattern properties that aren't literals or parameters (`(n {born: x})`) | 6 |
| arithmetic and `+` concatenation (`+ - * / % ^`); `date()`; `duration()`; map literals (`{key: value}`) in expressions | 5 |
| arithmetic and `+` concatenation (`+ - * / % ^`); `reduce()` | 5 |
| `date()`; `duration.between()` | 5 |
| arithmetic and `+` concatenation (`+ - * / % ^`); `datetime()`; `duration()` | 5 |
| `date()`; map literals (`{key: value}`) in expressions | 4 |
| `date()`; `duration.inDays()` | 4 |
| arithmetic and `+` concatenation (`+ - * / % ^`); list comprehensions (`[x IN list WHERE ... | ...]`) | 3 |
| arithmetic and `+` concatenation (`+ - * / % ^`); pattern properties that aren't literals or parameters (`(n {born: x})`) | 3 |
| arithmetic and `+` concatenation (`+ - * / % ^`); `date()`; `datetime()`; `duration()`; `timestamp()`; map literals (`{key: value}`) in expressions | 2 |

## Left out on purpose, and not Cypher

The failing queries that use each:

| feature | kind | queries |
|---|---|--:|
| an unknown string escape, such as `\d` (Cypher writes `\\d`) | not Cypher | 401 |
| the APOC plugin (`apoc.*` functions and procedures) | out of scope | 49 |
| writing (`CREATE`, `MERGE`, `SET`, `DELETE`, `REMOVE`, `FOREACH`) | out of scope | 17 |

## Checks of the scanner

- False positives (a query that runs, with a feature found): 0 queries.
- Error before the features (a failing query whose error comes before the end of the item, in `RETURN`, `WITH` or a call, that the first feature found is in): 1 queries.
  - 1: ValueError: Cypher: expected an expression, found '…'
- Queries where the scanner got stuck somewhere: 0.
- Unclassified (failing with no feature found): 2 queries, by error (with the query's names taken out):
  - 1: ValueError: Cypher: expected an expression, found '…'
  - 1: ValueError: Cypher: the WHERE of WITH sees only the columns of WITH, and `…` isn't one; list it in the WITH to use it
