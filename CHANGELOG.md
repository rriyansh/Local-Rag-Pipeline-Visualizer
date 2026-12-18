# Changelog

## Unreleased

- Report malformed Ollama endpoints and invalid retrieval defaults clearly.
- Keep saved FAQ reads bounded and prevent re-indexing if the configured source
  cannot be loaded.
- Close provider streams after generation and leave partial batch usage
  unreported instead of showing an incomplete token total.

- Reject missing, malformed or incompatible Ollama embeddings before they reach
  vector diagnostics or index replacement.

## 0.1.0

- Split FAQ entries on whitespace-only separator lines and normalize LF, CRLF, and CR line endings before chunking.
- Document FAQ separators and test that editor formatting does not merge independent questions into one retrieval chunk.
