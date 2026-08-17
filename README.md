# Local RAG

![Tests](https://github.com/Jayden04260/local-rag/actions/workflows/tests.yml/badge.svg)

Chat with a folder of your own documents (PDF/Markdown/text), fully
locally - no API key, no cloud LLM call, nothing leaves your machine.
Every answer cites which document chunk it came from, so you can check
it against the source instead of trusting it on faith.

## Why

Most "chat with your documents" demos call a hosted LLM API, which means
your documents' content gets sent to a third party on every question.
This runs the whole pipeline - embeddings and generation both - in-
process on your own machine.

## How it works

```
your documents (.txt/.md/.pdf)
        |
        v
  ingest.py -> chunking.py      (load + split into overlapping,
        |                        sentence-aware chunks)
        v
  embeddings.py                 (sentence-transformers, local model)
        |
        v
  retrieve.py                   (hand-rolled cosine-similarity search -
        |                        no vector-DB dependency)
        v
  rerank.py                     (cross-encoder re-ranks the candidates
        |                        cosine search pulled back)
        v
  llm.py                        (llama-cpp-python, local GGUF model)
        |
        v
  answer + cited source chunks
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Requires Python 3.10-3.12 (llama-cpp-python's prebuilt wheels don't
reliably cover the newest Python release yet - 3.11 is what this was
built and tested against).

### Download a model

This project doesn't ship a model - GGUF files are large (1-2GB+) and
not this repo's to redistribute. Download one and put it at
`models/model.gguf`:

- [Qwen2.5-1.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)
  (`qwen2.5-1.5b-instruct-q4_k_m.gguf`, ~1GB) - fast, good quality/size
  tradeoff for CPU, recommended default
- [Phi-3-mini-4k-instruct-GGUF](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf)
  (~2.3GB) - larger, more capable, slower per answer on CPU

```bash
# after downloading, rename/move it into place:
mkdir models
move path\to\downloaded-model.gguf models\model.gguf
```

The embedding model (`all-MiniLM-L6-v2`, ~80MB) and the re-ranker
(`cross-encoder/ms-marco-MiniLM-L-6-v2`, ~80MB) both download
automatically on first run via sentence-transformers - no manual step
needed for either. Pass `--no-rerank` to `run.py` to skip the re-ranker
and its download entirely.

### Optional: OCR for scanned PDFs

By default, a scanned or image-only PDF page produces no usable text -
there's nothing to extract, since the page is really just one embedded
image rather than encoded text. OCR support is an opt-in extra, not a
base dependency, because it needs the Tesseract OCR binary installed
system-wide - not something pip can install for you:

```bash
pip install -r requirements-ocr.txt
```

- Windows: install via the [UB-Mannheim Tesseract
  build](https://github.com/UB-Mannheim/tesseract/wiki) and make sure
  `tesseract.exe` is on your `PATH` (or set
  `pytesseract.pytesseract.tesseract_cmd` to its full path before
  running).
- macOS: `brew install tesseract`
- Linux: `apt install tesseract-ocr` (or your distro's equivalent)

Without this extra installed, PDF ingestion works exactly as before -
scanned pages are silently skipped rather than the run failing.

## Usage

```bash
python run.py --docs path\to\your\documents
```

Or double-click `run.bat` (creates a `.venv` and installs dependencies
on first run if one doesn't exist yet - `llama-cpp-python` may compile
from source, which can take 10-15 minutes the very first time). With no
`--docs` argument, it indexes the `docs\` folder in this project - drop
your files there and double-click again. To launch it from the Desktop
or Start Menu, make a shortcut pointing at `run.bat` with "Start in" set
to this folder. `local-rag.ico` is a matching icon if you want to set
one on that shortcut (right-click the shortcut -> Properties -> Change
Icon).

- Indexes every `.txt`/`.md`/`.pdf` file in that folder, including
  subfolders (hidden folders like `.git`/`.venv` are skipped)
- Drops you into an interactive loop - ask a question, get an answer
  plus the source chunks it was grounded in, type `quit` to exit

```
> What's the refund policy?
Refunds are available within 30 days of purchase, provided the item is
unused and in its original packaging.

Sources:
  [2] refund-policy.pdf (score: 0.81)
  [0] terms-of-service.md (score: 0.64)
```

## Design choices worth knowing

- **No vector-DB dependency.** At the scale this is meant for - a folder
  of personal documents, not a web-scale corpus - a plain numpy cosine-
  similarity search (`retrieve.py`) is fast enough and has no server to
  run. Swapping in FAISS/Chroma later would be a contained change if the
  corpus ever outgrows this.
- **Sentence-aware chunking with overlap**, not a fixed character cut -
  a chunk boundary landing mid-sentence would hand the LLM a fragment
  with no clear meaning. Overlap means a fact split across two sentences
  near a boundary is still fully present in at least one chunk.
- **Citations are mandatory, not optional.** The prompt template forces
  every context chunk to be labelled by its source, and the LLM is
  instructed to say it doesn't know rather than guess when the context
  doesn't contain the answer - the failure mode most "chat with your
  data" demos skip.
- **A retrieval-score gate backs up the prompt, instead of trusting it
  alone.** Manual testing found the LLM's self-policing inconsistent -
  asked about something absent from the docs, it sometimes admitted it
  didn't know and sometimes confidently hallucinated an answer. When the
  top retrieved chunk scores below `NO_ANSWER_THRESHOLD` (`rag.py`),
  generation is skipped entirely and the system abstains
  deterministically instead of gambling on the prompt holding. The
  threshold (0.25) isn't a guess - `eval_retrieval_gate.py` sweeps
  candidate cutoffs against a hand-labelled set of answerable/
  unanswerable questions and reports the correctly-classified count at
  each one; see that file's docstring for the full writeup, including
  the specific hallucination that prompted it.

  ```bash
  python eval_retrieval_gate.py
  ```

- **Retrieval ranking is measured too, not just the abstain decision.**
  `eval_retrieval_recall.py` checks a different question: when the
  correct document exists in the corpus, does it actually rank near the
  top of search results? It sweeps a few chunk_size/overlap configs and
  reports recall@1/2/4 and MRR per config - a real answer to the
  chunk-size/overlap tradeoff called out below, not just a guess.

  ```bash
  python eval_retrieval_recall.py
  ```

- **A cross-encoder re-ranks retrieved chunks before generation.**
  Cosine search embeds the query and each chunk independently, so it
  can miss the difference between a chunk that's topically similar and
  one that actually answers the question (see `eval/recall_docs/` -
  documents that deliberately share vocabulary make this failure mode
  concrete). `rerank.py` re-scores the top `RERANK_CANDIDATES` cosine
  results with a small cross-encoder before narrowing to the final
  `top_k` handed to the LLM. Benchmarked at well under a second for 8
  candidates once the model is loaded, so it doesn't meaningfully add to
  per-question latency - pass `--no-rerank` to `run.py` to disable it.
  `eval_retrieval_recall.py` reports recall/MRR before and after
  re-ranking for each chunk-size config, not just the latency number -
  on `eval/recall_docs/` it recovers the recall@1 dip that smaller
  chunk sizes introduce (0.92 -> 1.00).

## Testing

```bash
pip install -r requirements-dev.txt
pytest -v
```

Tests cover the pure-logic pieces (chunking, retrieval scoring) that
don't require a downloaded LLM - the same philosophy as this author's
other local-first projects: fast, no model download needed, runs in CI.

## Development

```bash
pip install -r requirements-dev.txt
ruff check .     # lint
pytest -v        # tests
```

## Limitations

- CPU inference on a small quantized model is not fast - expect several
  seconds per answer, not instant.
- Retrieval quality depends entirely on chunk size/overlap and the
  embedding model's fit for your documents' domain - measured for the
  small sample corpus this ships with (`eval_retrieval_recall.py`), but
  not re-validated against your own documents, which may behave
  differently at a larger scale or a more ambiguous/overlapping topic
  mix.
- PDF text extraction (`pypdf`) doesn't handle scanned/image-only PDFs
  by default - OCR is an opt-in extra (`requirements-ocr.txt`) that
  needs the Tesseract binary installed system-wide, see "Optional: OCR
  for scanned PDFs" above.
