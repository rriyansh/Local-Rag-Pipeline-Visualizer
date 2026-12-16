export type PipelineStage = "ingest" | "chunk" | "embed" | "retrieve" | "answer";

export interface PipelineNode {
  id: PipelineStage;
  label: string;
  status: "idle" | "ready";
  detail: string;
}

export function createPipelineModel(documentCount: number): PipelineNode[] {
  if (!Number.isSafeInteger(documentCount) || documentCount < 0) {
    throw new RangeError("documentCount must be a non-negative safe integer");
  }

  return [
    { id: "ingest", label: "Ingest", status: documentCount ? "ready" : "idle", detail: `${documentCount} document(s) available locally` },
    { id: "chunk", label: "Chunk", status: documentCount ? "ready" : "idle", detail: "Split documents into retrieval-friendly passages" },
    { id: "embed", label: "Embed", status: "idle", detail: "Create vector representations on demand" },
    { id: "retrieve", label: "Retrieve", status: "idle", detail: "Select the most relevant local chunks" },
    { id: "answer", label: "Answer", status: "idle", detail: "Generate a grounded response with citations" },
  ];
}
