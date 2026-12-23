# Multimodal RAG Lab

A small, inspectable LlamaIndex project for asking questions about PDF text, tables and page visuals. It runs locally in extractive mode. Optional OpenAI vision adds image descriptions at ingestion and grounded multimodal answers at query time.

## Architecture

1. **Ingest** — pdfplumber extracts page text and tables. Each page is also rendered to PNG, preserving embedded images and vector charts.
2. **Prepare** — Text is split into overlapping word chunks. Tables become Markdown. Page images become evidence nodes with surrounding text and, optionally, a vision-generated caption.
3. **Index** — LlamaIndex stores all evidence as text nodes in a persistent vector index. A deterministic local token-hashing embedding keeps the baseline offline.
4. **Retrieve** — A question is embedded with the same model. LlamaIndex ranks evidence by vector similarity and returns the top matches.
5. **Answer** — Extractive mode displays retrieved evidence. Vision mode sends the selected text, tables and associated page images to OpenAI for a cited answer.

The index and rendered images live together in the store directory. Source paths and page numbers are preserved in node metadata. Keep the store at its original location because image paths are absolute.

## Setup

Use Python 3.11 or newer. In PowerShell, from this directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
```

The supplied development environment uses a virtual environment with access to already installed system packages. A fresh environment as shown above installs the declared dependencies from your configured package index.

## Try the example

```powershell
.\.venv\Scripts\python.exe examples\make_sample.py
.\.venv\Scripts\python.exe -m multirag.cli ingest examples\output\sales.pdf --store storage\sales
.\.venv\Scripts\python.exe -m multirag.cli ask "What is North revenue?" --store storage\sales
```

The generated PDF contains selectable text, a ruled table and a raster chart. Try asking about the chart with vision enabled for visual interpretation.

## Vision mode

Set an OpenAI API key in your environment and opt in explicitly:

```powershell
$env:OPENAI_API_KEY = "your-key"
.\.venv\Scripts\python.exe -m multirag.cli ingest examples\output\sales.pdf --store storage\sales-vision --vision
.\.venv\Scripts\python.exe -m multirag.cli ask "Which quarter has the highest units sold?" --store storage\sales-vision --vision
```

Vision ingestion sends each page image to OpenAI for a caption. Vision answering sends retrieved evidence and associated page images. These requests incur provider charges and may disclose document contents. Use documents you are authorized to send. The default model is `gpt-4o-mini`, configurable when constructing `VisionClient` in Python. You can also use `--vision` only at query time with a locally built index, though captions improve image retrieval.

## Your own PDFs

```powershell
.\.venv\Scripts\python.exe -m multirag.cli ingest "C:\docs\report.pdf" "C:\docs\appendix.pdf" --store storage\reports --vision
.\.venv\Scripts\python.exe -m multirag.cli ask "What does the revenue chart show?" --store storage\reports --vision --top-k 5
```

Choose a new store directory for each ingestion. The CLI refuses to overwrite an existing index. Results include source paths, page numbers, modality and similarity scores. A score is a ranking signal and does not establish factual confidence.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Tests cover chunking, table formatting, deterministic embeddings, PDF extraction, persistence, retrieval and the vision handoff using a fake client. They require no API key or paid calls.

## Explore and improve the pipeline

- `src/multirag/extract.py` — Extraction, chunking and page rendering. Table detection works best on ruled tables. Scanned PDFs need OCR for text retrieval, which this lab does not include.
- `src/multirag/index.py` — LlamaIndex nodes, embedding and persistence. Token hashing is lexical and can miss paraphrases. Replace it with a semantic embedding model and rebuild the index to experiment.
- `src/multirag/answer.py` — Evidence formatting and optional vision generation. Page images are retrieved through their captions or page text, using a shared text index. There is no independent image embedding model.
- `src/multirag/cli.py` — Command-line interface.

For a learning exercise, compare retrieval with and without captions, vary `--top-k`, and record whether the correct page appears in the results. Then add a labeled question set and measure retrieval recall before changing the embedding model or chunk size. Extractive mode returns evidence verbatim and cannot interpret pixels. Complex layouts, small chart labels and merged table cells may require improved extraction or higher-resolution renders.
