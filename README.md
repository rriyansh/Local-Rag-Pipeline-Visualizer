# Local RAG Pipeline Visualizer

A local-first starter for visualizing the major stages in a Retrieval-Augmented Generation (RAG) workflow: document ingestion, chunking, embeddings, retrieval, and answer generation.

## Goal

Make it easier to inspect what a local RAG pipeline is doing before connecting it to a vector store or LLM provider.

## Starter module

The included TypeScript module converts a list of documents into a simple visual pipeline model. It is dependency-free, so it can be connected to a React, SVG, or canvas interface later.

## Next steps

- Add a drag-and-drop document importer.
- Connect a local embedding model and vector store.
- Visualize retrieved chunks and citations.
- Add a local chat panel with grounded answers.
