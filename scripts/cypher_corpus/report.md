# Cypher corpus coverage

Written by `python scripts/cypher_corpus.py report`; see the script's docstring.

- Corpus: neo4j/text2cypher-2025v1, revision `d88b8a7d477c`, the train and test splits: 40,384 rows, 37,847 distinct queries.
- EdgeCase 0.1.0: each query parsed and planned by `Graph.match()` on an empty graph.

## Coverage

| | queries | share |
|---|--:|--:|
| run | 29,591 | 78.2% |
| blocked by missing features | 7,787 | 20.6% |
| need a feature left out on purpose | 66 | 0.2% |
| not Cypher | 401 | 1.1% |
| fail with no feature found | 2 | 0.0% |

A query that needs a feature left out on purpose, or that isn't Cypher, is counted there even if it lacks other features as well.

By source (a query in several sources counts in each):

| source | queries | run | blocked | left out | other |
|---|--:|--:|--:|--:|--:|
| synthetic, by language models | 19,078 | 88.2% | 11.5% | 0.3% | 0.0% |
| functional, by templates | 14,788 | 60.8% | 36.5% | 0.0% | 2.7% |
| text2cypher 2023 | 2,672 | 96.0% | 4.0% | 0.0% | 0.0% |
| crowdsourced | 396 | 88.6% | 11.4% | 0.0% | 0.0% |
| Cy-Spider | 376 | 97.1% | 2.9% | 0.0% | 0.0% |
| other Hugging Face sets | 264 | 93.6% | 6.4% | 0.0% | 0.0% |
| RAG evaluation | 263 | 98.5% | 1.5% | 0.0% | 0.0% |
| other | 24 | 0.0% | 29.2% | 70.8% | 0.0% |

## The order

Each feature in turn is the one that lets the most more blocked queries run, given the ones above it. "Unblocks" counts those queries, "run" is the share of all queries that would run then, and "used by" counts the blocked queries that use the feature at all.

| # | feature | unblocks | run | used by |
|--:|---|--:|--:|--:|
| 1 | `properties()` | 1,886 | 83.2% | 1,887 |
| 2 | patterns in expressions (`WHERE (a)-->(b)`, `exists((a)-->())`) | 1,136 | 86.2% | 1,148 |
| 3 | `UNION` | 934 | 88.6% | 938 |
| 4 | `date()` | 796 | 90.7% | 848 |
| 5 | `COUNT { }`, `EXISTS { }` and `COLLECT { }` subqueries | 572 | 92.3% | 596 |
| 6 | `datetime()` | 307 | 93.1% | 333 |
| 7 | `keys()` | 246 | 93.7% | 1,043 |
| 8 | arithmetic and `+` concatenation (`+ - * / % ^`) | 199 | 94.2% | 374 |
| 9 | `toFloat()` | 243 | 94.9% | 266 |
| 10 | pattern properties that aren't literals or parameters (`(n {born: x})`) | 120 | 95.2% | 133 |
| 11 | `UNWIND` | 76 | 95.4% | 91 |
| 12 | `split()` | 52 | 95.5% | 63 |
| 13 | list and map subscripts (`list[0]`, `n['key']`) | 45 | 95.7% | 855 |
| 14 | `any()` | 816 | 97.8% | 817 |
| 15 | `duration.between()` | 41 | 97.9% | 44 |
| 16 | pattern comprehensions (`[(a)-->(b) | b.name]`) | 31 | 98.0% | 31 |
| 17 | `abs()` | 30 | 98.1% | 31 |
| 18 | `toInteger()` | 26 | 98.2% | 35 |
| 19 | `substring()` | 25 | 98.2% | 26 |
| 20 | `all()` | 21 | 98.3% | 22 |
| 21 | relationships with both arrowheads (`<-[r]->`, the same as `-[r]-`) | 21 | 98.3% | 21 |
| 22 | map literals (`{key: value}`) in expressions | 20 | 98.4% | 35 |
| 23 | list slices (`list[1..3]`) | 19 | 98.4% | 21 |
| 24 | list comprehensions (`[x IN list WHERE ... | ...]`) | 20 | 98.5% | 21 |
| 25 | `CASE` expressions | 15 | 98.5% | 18 |
| 26 | `duration.inDays()` | 14 | 98.6% | 14 |
| 27 | `duration()` | 12 | 98.6% | 16 |
| 28 | `CALL { }` subqueries | 12 | 98.6% | 12 |
| 29 | `reduce()` | 7 | 98.6% | 9 |
| 30 | `floor()` | 7 | 98.7% | 7 |
| 31 | a query that starts with `WITH` or `RETURN` | 6 | 98.7% | 6 |
| 32 | `duration.inSeconds()` | 4 | 98.7% | 4 |
| 33 | `timestamp()` | 3 | 98.7% | 3 |
| 34 | `left()` | 3 | 98.7% | 3 |
| 35 | `range()` | 2 | 98.7% | 3 |
| 36 | map projections (`n {.name, .born}`) | 2 | 98.7% | 2 |
| 37 | label expressions with `&`, `!`, `%` or parentheses | 2 | 98.7% | 2 |
| 38 | `stDev()` | 2 | 98.7% | 2 |
| 39 | `coalesce()` | 2 | 98.7% | 2 |
| 40 | `round()` | 1 | 98.7% | 2 |
| 41 | `CALL db.schema.visualization()` | 1 | 98.7% | 1 |
| 42 | parenthesized and quantified path patterns (`((a)-->(b)){1,3}`) | 1 | 98.7% | 1 |
| 43 | `toString()` | 1 | 98.7% | 1 |
| 44 | `time()` | 1 | 98.7% | 1 |
| 45 | `startNode()` | 1 | 98.7% | 1 |
| 46 | `right()` | 1 | 98.7% | 1 |
| 47 | `percentileCont()` | 1 | 98.8% | 1 |
| 48 | `last()` | 1 | 98.8% | 1 |
| 49 | `head()` | 1 | 98.8% | 1 |
| 50 | `duration.inMonths()` | 1 | 98.8% | 1 |
| 51 | `sqrt()` | 0 | 98.8% | 1 |
| 52 | `ceil()` | 1 | 98.8% | 1 |

One feature at a time misses those that are only used together: a query that needs two features is unblocked by neither alone. Of the blocked queries, 1,108 (14.2%) need more than one feature. The sets they need most often:

| features | queries |
|---|--:|
| `any()`; `keys()`; list and map subscripts (`list[0]`, `n['key']`) | 797 |
| arithmetic and `+` concatenation (`+ - * / % ^`); `toFloat()` | 77 |
| arithmetic and `+` concatenation (`+ - * / % ^`); `abs()` | 22 |
| arithmetic and `+` concatenation (`+ - * / % ^`); `date()` | 10 |
| arithmetic and `+` concatenation (`+ - * / % ^`); `floor()` | 7 |
| arithmetic and `+` concatenation (`+ - * / % ^`); `CASE` expressions; `toFloat()` | 7 |
| `datetime()`; `duration.between()` | 7 |
| `date()`; pattern properties that aren't literals or parameters (`(n {born: x})`) | 7 |
| pattern properties that aren't literals or parameters (`(n {born: x})`); `COUNT { }`, `EXISTS { }` and `COLLECT { }` subqueries | 6 |
| map literals (`{key: value}`) in expressions; pattern properties that aren't literals or parameters (`(n {born: x})`) | 6 |
| patterns in expressions (`WHERE (a)-->(b)`, `exists((a)-->())`); `COUNT { }`, `EXISTS { }` and `COLLECT { }` subqueries | 5 |
| `substring()`; `toInteger()` | 5 |
| arithmetic and `+` concatenation (`+ - * / % ^`); `date()`; `duration()`; map literals (`{key: value}`) in expressions | 5 |
| `date()`; `duration.between()` | 5 |
| `split()`; `UNWIND` | 5 |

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
- Unclassified (failing with no feature found): 2 queries, by error (with the query's names taken out):
  - 1: ValueError: Cypher: expected an expression, found '…'
  - 1: ValueError: Cypher: the WHERE of WITH sees only the columns of WITH, and `…` isn't one; list it in the WITH to use it
