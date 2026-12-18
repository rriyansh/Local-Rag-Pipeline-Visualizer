# Local RAG Pipeline Visualizer

An educational retrieval-augmented generation (RAG) pipeline visualizer. Its dependency-free TypeScript starter describes five steps, from local document ingestion to answering with sources. The Python/Streamlit app lets you index a small FAQ locally with Ollama and inspect how retrieved passages contribute to an answer.

[Portfolio case study and preview](https://iamreyansh.online/projects/local-rag-pipeline-visualizer)

## Technology stack

| Layer | Implementation |
| --- | --- |
| Local walkthrough | Python and Streamlit run the interactive FAQ demo in [`app.py`](app.py). |
| Embeddings and answers | [The Ollama client](llm.py) calls the configured embedding and chat models. Running live chat requires a reachable Ollama service and installed models; point it at a local endpoint to keep text on your machine. |
| Retrieval | [Chroma and NumPy](vector_store.py) provide vector storage and retrieval support; the application shows the evidence used to answer. |
| Stage model | [`src/pipeline.ts`](src/pipeline.ts) is dependency-free TypeScript for representing stage state. It does not run retrieval, generate answers, or ship a JavaScript UI. |

See [Python dependencies](requirements.txt) for the runtime installation.

## Pick the right entry point

| I want to… | Start here | Needs a model? |
| --- | --- | --- |
| Walk through a complete FAQ lookup in a browser | [Streamlit setup](#run-the-local-streamlit-app) | Yes, local Ollama chat and embedding models |
| Reuse the five stages in my own UI | [TypeScript starter](#what-does-the-typescript-starter-do) | No, this is only a stage model |
| Check a contribution before opening a PR | [Verification](#verification) | No model download |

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

In an existing TypeScript project, import the module and run the example above. For a document count of `3`, the statuses should read `ready, ready, idle, idle, idle`; for `0`, all five should be idle. The document count must be a non-negative safe integer; invalid values throw a `RangeError` instead of marking stages as ready. This checks the stage model only. There is no browser UI or bundled test runner for the TypeScript starter. Its outputs are separate from the Python/Streamlit app.

## Quickstart & Run Commands

```bash
git clone https://github.com/rriyansh/Local-Rag-Pipeline-Visualizer.git && cd Local-Rag-Pipeline-Visualizer
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
[ -f .env ] || cp .env.example .env
# Start your local Ollama service first for working chat and indexing.
ollama pull llama3.2:3b
ollama pull bge-m3
python -m streamlit run app.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501/. The Streamlit page can start without Ollama if you omit the two pull commands, but indexing and chat need both models. The TypeScript starter is a stage model, not a separate service.

## Run the local Streamlit app

Use Python 3.12 and [Ollama](https://ollama.com/). From the repository root, install the Python dependencies in a virtual environment:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
[ -f .env ] || cp .env.example .env
```

Keep the Ollama service running on the same machine. Pull the chat and embedding models, then launch the app:

```sh
ollama pull llama3.2:3b
ollama pull bge-m3
python -m streamlit run app.py
```

Open the local Streamlit URL, go to **Knowledge base**, and choose **Build index**. Then return to **Chat** and ask “How do I reset my password?” The checked-in FAQ is sample data, not policy or production data. Set `DATA_FILE` in `.env` if you intend to edit and save your own corpus; building the index from the editor can update that file. Local Chroma state is written to the ignored `chroma_db/` directory by default.

While generating, the app shows a progress message and keeps draft tokens off-screen until
the response finishes and passes its existing checks. Rejected or link-filtered drafts are
not shown in the token trace.

If Ollama is unavailable, the app renders a setup message rather than attempting to answer with a hosted model. The default Streamlit and Ollama addresses are loopback. Use `python doctor.py` to check configured services and model availability.

Separate FAQ entries with a blank line. Blank lines containing spaces or tabs also work, regardless of the editor’s line endings. See the [changelog](CHANGELOG.md) for release notes.

## Inspect a previous answer

After another question or a settings change, open **Pipeline for this answer**
below the answer to see recorded stages and timings. Use **Stage to inspect** to
open one stage, such as Retrieval, without expanding every chart and prompt
from conversation history. Stages that were not reached do not appear in the
selector. A closed inspector does not render any stage details.

### What an answer trace contains

The Cleaning stage includes the original question and the masked version so
you can compare them. Retrieval and Prompt may show FAQ passages. Review
those panels before sharing screenshots or logs, even if the generated answer
contains no personal details. Loopback Ollama is the default; opting into a
remote endpoint sends embeddings input and chat context to that server.

## Read a failed retrieval trace

If Ollama disconnects or the FAQ index needs rebuilding, Chat pauses new questions but keeps this session’s answers and pipeline traces available to review. Chat history is not saved after you close the session.

If a question ends without an answer, start with the last completed stage in the Streamlit trace. An embedding failure points to the local Ollama endpoint or embedding model; try `python doctor.py` before adjusting retrieval. If embedding finishes but no passages clear the relevance cutoff, check that the FAQ was indexed and actually contains an answer. The app returns a no-context response rather than calling the chat model with an empty set of relevant passages.

For a useful comparison, ask the same FAQ question twice, changing only the relevance cutoff. Compare which passages qualify before comparing the answers. Keep this experiment on the included sample data, not on a production corpus.

## Source map

- [`app.py`](app.py) describes the Streamlit UI and pipeline trace.
- [`ingest.py`](ingest.py) describes input processing and chunk preparation.
- [`rag.py`](rag.py) describes answer context and prompt assembly.
- [`llm.py`](llm.py) and [`vector_store.py`](vector_store.py) contain draft model and storage integrations.
- [`data/faq.txt`](data/faq.txt) contains example input; the [test source](tests/test_pipeline.py) describes expected behavior.

## Verification

```sh
python -m pip install -r requirements-dev.txt
python -m compileall -q *.py tests
python -m pytest -q
```

[GitHub Actions](.github/workflows/ci.yml) runs those Python checks and a separate Node 24 smoke check for the dependency-free TypeScript stage model. The jobs do not download Ollama models. To exercise actual inference, follow the Streamlit walkthrough with the sample FAQ; the portfolio preview is not a live service or benchmark.

### Check a custom FAQ before starting Streamlit

Run `DATA_FILE=/absolute/path/to/faqs.txt python doctor.py` from the repository root to check the file you plan to index. The `Configured FAQ corpus` check reads that path and validates the blocks using the ingestion parser. A missing or invalid corpus fails the check; a missing `.env` only warns because you can supply settings through the shell or use defaults. A valid corpus does not mean the Ollama checks passed: check the separate model status before starting the app.

**Editing the source file does not refresh search.** After changing an FAQ in
your editor, use **Build index** in the Knowledge base or run `python ingest.py`
to rebuild. Use the stored chunk count and retrieval self-test to confirm the
new index is ready instead of relying on the editor save alone.

### Embedding diagnostics

Ollama must return one finite, nonzero vector per input, with a consistent
size across batches. If a model or configured endpoint returns malformed
vectors, the pipeline reports which contract failed without printing the
vectors or replacing the existing index with a malformed build. Check your
configured embedding model and endpoint before retrying.
