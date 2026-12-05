# RAG against the machine

Question answering over the vLLM codebase: find the source spans that answer a question, then answer from them.

## Language

**Corpus**:
The files under `data/raw/` that questions are asked about.
_Avoid_: repository, dataset

**Chunk**:
A contiguous span of one **Corpus** file, at most the maximum chunk size long, that is retrieved as a whole.
_Avoid_: snippet, document, passage

**Index**:
Every **Chunk** of the **Corpus** together with the term statistics that rank them for a question. The `index` command builds one; search ranks its **Chunks**.
_Avoid_: search index, store, retriever
