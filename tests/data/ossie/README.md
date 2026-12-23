# Apache Ossie fixtures

These files, but for `converters/`, are copied unchanged from
[Apache Ossie](https://github.com/apache/ossie) (incubating), at commit
[`58478883eb6e9e2bd99dacda30a116de0c269cbb`][commit] (2026-12-22), where the spec is version
0.3.0.dev0. They keep their paths in that repository. Ossie is licensed under the Apache License
2.0; `LICENSE` and `NOTICE` are its own.

- `core-spec/ossie-schema.json`: the JSON Schema of semantic models, which `test_ossie.py` checks
  the reader's structural checks against.
- `examples/`: the example semantic models, ontologies and mappings. The semantic models
  (`minimal`, `renamed_fields`, `dataset_sources`, `flights.semantic_model`,
  `people.semantic_model`, `sap_business_partner.semantic_model`, `tpcds_semantic_model`, and the
  models inside `flights.yaml`) are read and round-tripped; the ontologies (`flights.yaml`
  among them) and the mappings are read and checked, each mapping against the ontology and the
  model it references.
- `ontology/`: the JSON Schemas of ontologies and mappings, which `test_ossie.py` checks the
  reader's structural checks of those documents against.
- `compliance/wide_table/`: the compliance cases of the wide table interface (`.ost` scripts)
  and the retail and stores models they run on.

To update them, copy the same paths from a newer commit and change the commit above.

[commit]: https://github.com/apache/ossie/tree/58478883eb6e9e2bd99dacda30a116de0c269cbb

## Converter output

`converters/nvidia/` holds the unchanged output of the NVIDIA Auto Ontology converter of
[Apache Ossie Converters](https://github.com/apache/ossie-converters) (`nvidia/`, version
0.1.0.dev0), at commit [`fb84844e4a24c2db009b94573c3584e628661fc1`][converters] (2026-12-21).
Its input and output are licensed under the Apache License 2.0 too, and its `NOTICE` reads the
same as `NOTICE` here.

- `sales.*`: the import of the converter's own sample,
  `nvidia/tests/fixtures/sales.auto_ontology.yaml`.
- `tpcds.*`: the import of the export of `examples/tpcds_semantic_model.yaml`, a round trip
  through Auto Ontology.

Each import is a semantic model, an ontology and a mapping, made from the `nvidia/` directory with

```sh
ossie-nvidia-auto-ontology export -i tpcds_semantic_model.yaml -o tpcds.auto_ontology.yaml
ossie-nvidia-auto-ontology import -i tpcds.auto_ontology.yaml -o tpcds.semantic_model.yaml \
  --ontology-output tpcds.ontology.yaml --mapping-output tpcds.mapping.yaml
```

and the same import for `sales`. To update them, run the converter from a newer commit and change
the commit above.

[converters]: https://github.com/apache/ossie-converters/tree/fb84844e4a24c2db009b94573c3584e628661fc1
