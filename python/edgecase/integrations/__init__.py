"""Graph stores for the frameworks that build applications on language models.

Each module serves one framework, which it needs as an optional extra:
`edgecase.integrations.langchain` needs `langchain-neo4j` (`pip install edgecase[langchain]`),
`edgecase.integrations.llamaindex` needs `llama-index-core` (`pip install edgecase[llamaindex]`),
and `edgecase.integrations.lightrag` needs `lightrag-hku` (`pip install edgecase[lightrag]`).
Importing `edgecase` doesn't import them.
"""
