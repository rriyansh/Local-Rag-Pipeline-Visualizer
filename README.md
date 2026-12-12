# Local RAG Pipeline Visualizer

An educational retrieval-augmented generation (RAG) pipeline visualizer. Its dependency-free TypeScript starter describes five steps, from local document ingestion to answering with sources. A separate Python/Streamlit prototype explores a local Ollama workflow, but the current checkout does **not** run that prototype as-is.

[Portfolio case study and preview](https://iamreyansh.online/projects/local-rag-pipeline-visualizer)

## Architecture preview

![Five stage descriptors. A nonempty input marks ingest and chunk ready. Embed, retrieve, and answer remain idle in this starter.](docs/architecture.svg)

<details>
<summary>Expand the detailed workflow diagram</summary>

```mermaid
flowchart LR
    N["Document count"] --> M["createPipelineModel"]
    M --> I["Ingest: ready for nonzero count"]
    M --> C["Chunk: ready for nonzero count"]
    M --> E["Embed: idle"]
    M --> R["Retrieve: idle"]
    M --> A["Answer: idle"]
    I --> U["Caller renders descriptors"]
    C --> U
    E --> U
    R --> U
    A --> U
```

</details>

## What does the TypeScript starter do?

[`createPipelineModel(documentCount)`](src/pipeline.ts) returns an ordered array of nodes with a stable ID, label, readiness status and short explanation. Use that array as input for a React list, an SVG diagram or another interface.

| Stage | What the visualizer represents |
| --- | --- |
| Ingest | Input documents available locally |
| Chunk | Smaller passages that can be searched independently |
| Embed | Vector representations for similarity search |
| Retrieve | Relevant passages selected for a question |
| Answer | A response constructed from those selected passages |

```ts
import { createPipelineModel } from "./src/pipeline";

const stages = createPipelineModel(3);
console.table(stages.map(({ label, status, detail }) => ({ label, status, detail })));
```

Run this inside an existing TypeScript project; this repository does not include an npm package, a wired React app, or a development server for the module. The TypeScript starter models the stages only. It does not itself make model calls, parse documents, run embedding search, or generate citations.

## Preview the stage model without launching Streamlit

In an existing TypeScript project, import the module and run the example above. For a document count of `3`, the statuses should read `ready, ready, idle, idle, idle`; for `0`, all five should be idle. This checks the stage model only. There is no browser UI or bundled test runner for the TypeScript starter, and the wrapped Python test files are not runnable as checked in.

## Where is the local Ollama prototype?

- [`app.py`](app.py) describes the Streamlit UI and pipeline trace.
- [`ingest.py`](ingest.py) describes input processing and chunk preparation.
- [`rag.py`](rag.py) describes answer context and prompt assembly.
- [`llm.py`](llm.py) and [`vector_store.py`](vector_store.py) contain draft model and storage integrations.
- [`data/faq.txt`](data/faq.txt) contains example input; the [test source](tests/test_pipeline.py) describes expected behavior.

**Current checkout status:** several tracked Python files, including the app and test module, contain shell here-document wrapper lines. Python cannot import those files as written. Treat the Streamlit/Ollama code as a draft until that source is repaired and the tests and local model calls are verified. The portfolio preview is a visualization, not a live service or benchmark.
