# Cypher corpus coverage

Written by `python scripts/cypher_corpus.py report`; see the script's docstring.

- Corpus: neo4j/text2cypher-2025v1, revision `d88b8a7d477c`, the train and test splits: 40,384 rows, 37,847 distinct queries.
- EdgeCase 0.1.0: each query parsed and planned by `Graph.match()` on an empty graph.

## Coverage

| | queries | share |
|---|--:|--:|
| run | 31,983 | 84.5% |
| blocked by missing features | 5,395 | 14.3% |
| need a feature left out on purpose | 66 | 0.2% |
| not Cypher | 401 | 1.1% |
| fail with no feature found | 2 | 0.0% |

A query that needs a feature left out on purpose, or that isn't Cypher, is counted there even if it lacks other features as well.

By source (a query in several sources counts in each):

| source | queries | run | blocked | left out | other |
|---|--:|--:|--:|--:|--:|
| synthetic, by language models | 19,078 | 89.5% | 10.2% | 0.3% | 0.0% |
| functional, by templates | 14,788 | 75.2% | 22.1% | 0.0% | 2.7% |
| text2cypher 2023 | 2,672 | 96.1% | 3.9% | 0.0% | 0.0% |
| crowdsourced | 396 | 88.9% | 11.1% | 0.0% | 0.0% |
| Cy-Spider | 376 | 97.1% | 2.9% | 0.0% | 0.0% |
| other Hugging Face sets | 264 | 95.5% | 4.5% | 0.0% | 0.0% |
| RAG evaluation | 263 | 98.5% | 1.5% | 0.0% | 0.0% |
| other | 24 | 0.0% | 29.2% | 70.8% | 0.0% |

## The order

Each feature in turn is the one that lets the most more blocked queries run, given the ones above it. "Unblocks" counts those queries, "run" is the share of all queries that would run then, and "used by" counts the blocked queries that use the feature at all.

| # | feature | unblocks | run | used by |
|--:|---|--:|--:|--:|
| 1 | patterns in expressions (`WHERE (a)-->(b)`, `exists((a)-->())`) | 1,136 | 87.5% | 1,148 |
| 2 | `UNION` | 934 | 90.0% | 938 |
| 3 | `date()` | 796 | 92.1% | 848 |
| 4 | `COUNT { }`, `EXISTS { }` and `COLLECT { }` subqueries | 573 | 93.6% | 596 |
| 5 | arithmetic and `+` concatenation (`+ - * / % ^`) | 323 | 94.4% | 374 |
| 6 | `datetime()` | 308 | 95.3% | 333 |
| 7 | pattern properties that aren't literals or parameters (`(n {born: x})`) | 122 | 95.6% | 133 |
| 8 | `UNWIND` | 82 | 95.8% | 91 |
| 9 | list and map subscripts (`list[0]`, `n['key']`) | 48 | 95.9% | 855 |
| 10 | `any()` | 816 | 98.1% | 817 |
| 11 | `duration.between()` | 42 | 98.2% | 44 |
| 12 | pattern comprehensions (`[(a)-->(b) | b.name]`) | 31 | 98.3% | 31 |
| 13 | `all()` | 22 | 98.3% | 22 |
| 14 | relationships with both arrowheads (`<-[r]->`, the same as `-[r]-`) | 21 | 98.4% | 21 |
| 15 | map literals (`{key: value}`) in expressions | 20 | 98.4% | 35 |
| 16 | list slices (`list[1..3]`) | 19 | 98.5% | 21 |
| 17 | list comprehensions (`[x IN list WHERE ... | ...]`) | 20 | 98.5% | 21 |
| 18 | `CASE` expressions | 15 | 98.6% | 18 |
| 19 | `duration.inDays()` | 14 | 98.6% | 14 |
| 20 | `duration()` | 12 | 98.7% | 16 |
| 21 | `CALL { }` subqueries | 12 | 98.7% | 12 |
| 22 | `reduce()` | 8 | 98.7% | 9 |
| 23 | a query that starts with `WITH` or `RETURN` | 6 | 98.7% | 6 |
| 24 | `duration.inSeconds()` | 4 | 98.7% | 4 |
| 25 | `timestamp()` | 3 | 98.7% | 3 |
| 26 | map projections (`n {.name, .born}`) | 2 | 98.7% | 2 |
| 27 | label expressions with `&`, `!`, `%` or parentheses | 2 | 98.8% | 2 |
| 28 | `CALL db.schema.visualization()` | 1 | 98.8% | 1 |
| 29 | parenthesized and quantified path patterns (`((a)-->(b)){1,3}`) | 1 | 98.8% | 1 |
| 30 | `time()` | 1 | 98.8% | 1 |
| 31 | `duration.inMonths()` | 1 | 98.8% | 1 |

One feature at a time misses those that are only used together: a query that needs two features is unblocked by neither alone. Of the blocked queries, 966 (17.9%) need more than one feature. The sets they need most often:

| features | queries |
|---|--:|
| `any()`; list and map subscripts (`list[0]`, `n['key']`) | 797 |
| arithmetic and `+` concatenation (`+ - * / % ^`); `date()` | 10 |
| arithmetic and `+` concatenation (`+ - * / % ^`); `CASE` expressions | 9 |
| `datetime()`; `duration.between()` | 7 |
| `date()`; pattern properties that aren't literals or parameters (`(n {born: x})`) | 7 |
| pattern properties that aren't literals or parameters (`(n {born: x})`); `COUNT { }`, `EXISTS { }` and `COLLECT { }` subqueries | 6 |
| map literals (`{key: value}`) in expressions; pattern properties that aren't literals or parameters (`(n {born: x})`) | 6 |
| patterns in expressions (`WHERE (a)-->(b)`, `exists((a)-->())`); `COUNT { }`, `EXISTS { }` and `COLLECT { }` subqueries | 5 |
| arithmetic and `+` concatenation (`+ - * / % ^`); `date()`; `duration()`; map literals (`{key: value}`) in expressions | 5 |
| arithmetic and `+` concatenation (`+ - * / % ^`); `COUNT { }`, `EXISTS { }` and `COLLECT { }` subqueries | 5 |
| arithmetic and `+` concatenation (`+ - * / % ^`); `reduce()` | 5 |
| `date()`; `duration.between()` | 5 |
| arithmetic and `+` concatenation (`+ - * / % ^`); `datetime()`; `duration()` | 5 |
| `datetime()`; `COUNT { }`, `EXISTS { }` and `COLLECT { }` subqueries | 4 |
| `date()`; map literals (`{key: value}`) in expressions | 4 |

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
