# Changelog

## Unreleased

- Reject missing, malformed or incompatible Ollama embeddings before they reach
  vector diagnostics or index replacement.

## 0.1.0

- Split FAQ entries on whitespace-only separator lines and normalize LF, CRLF, and CR line endings before chunking.
- Document FAQ separators and test that editor formatting does not merge independent questions into one retrieval chunk.
