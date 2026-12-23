# Apache Ossie fixtures

These files are copied unchanged from [Apache Ossie](https://github.com/apache/ossie) (incubating),
at commit [`58478883eb6e9e2bd99dacda30a116de0c269cbb`][commit] (2026-12-22), where the spec is
version 0.3.0.dev0. They keep their paths in that repository. Ossie is licensed under the Apache
License 2.0; `LICENSE` and `NOTICE` are its own.

- `core-spec/ossie-schema.json`: the JSON Schema of semantic models, which `test_ossie.py` checks
  the reader's structural checks against.
- `examples/`: the example semantic models, ontologies and mappings. The semantic models
  (`minimal`, `renamed_fields`, `dataset_sources`, `flights.semantic_model`,
  `people.semantic_model`, `sap_business_partner.semantic_model`, `tpcds_semantic_model`, and the
  models inside `flights.yaml`) are read and round-tripped; the ontologies and mappings are
  documents the reader must turn down.
- `ontology/`: the JSON Schemas of ontologies and mappings.
- `compliance/wide_table/`: the compliance cases of the wide table interface (`.ost` scripts)
  and the retail and stores models they run on.

To update them, copy the same paths from a newer commit and change the commit above.

[commit]: https://github.com/apache/ossie/tree/58478883eb6e9e2bd99dacda30a116de0c269cbb
