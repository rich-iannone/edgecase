"""Graph stores for the frameworks that build applications on language models, and an MCP
server that gives a graph to the tools of an AI assistant.

Each module serves one framework, which it needs as an optional extra:
`edgecase.integrations.langchain` needs `langchain-neo4j` (`pip install edgecase[langchain]`),
`edgecase.integrations.llamaindex` needs `llama-index-core` (`pip install edgecase[llamaindex]`),
`edgecase.integrations.lightrag` needs `lightrag-hku` (`pip install edgecase[lightrag]`), and
`edgecase.integrations.mcp` needs the MCP SDK, `mcp` (`pip install edgecase[mcp]`). Importing
`edgecase` doesn't import them.
"""
