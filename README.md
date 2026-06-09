# Local AI Document Processing System

## How to install dependencies

Make sure you have Python 3.9 or above. It is recommended to use a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

Then install the dependencies:

```bash
pip install pypdf sentence-transformers numpy faiss-cpu
```

---

## How to run locally

First put your PDF files inside the `data` folder.

**Step 1 — Classify documents and extract structured data:**
```bash
python main.py
```
This saves the results to `output.json` automatically.

**Step 2 — Search documents by meaning:**
```bash
python search.py
```
The first run will download the embedding model (~90MB). After that it works fully offline.

**Step 3 (Optional) — Local question answering:**
```bash
pip install transformers torch
python QA_local.py
```
Uses flan-t5-base (~300MB, downloads on first run) to answer questions based on the retrieved documents.

**Step 4 (Optional) — Full UI with all stages:**
```bash
pip install gradio
python app.py
```
Opens a browser with three tabs: Pipeline (live output of all stages), Search, and QA.

---

## Libraries and methods used

| Library | Purpose |
|---|---|
| `pypdf` | Extract text from PDF files |
| `sentence-transformers` | Encode documents and queries into vectors |
| `faiss-cpu` | Index vectors and run fast similarity search |
| `transformers` + `torch` | Local LLM (flan-t5-base) for question answering |
| `gradio` | Optional browser UI |

**Classification** uses keyword matching on extracted text. Each document is checked for category-specific terms like `invoice`, `account number`, or `experience` to assign it a class.

**Field extraction** uses line-by-line key-value parsing. Numeric fields like `total_amount` and `experience_years` are cast to their correct types (float and int).

**Semantic search** encodes all documents once using `all-MiniLM-L6-v2` (384-dimensional embeddings). At query time the query is encoded into the same space and FAISS finds the closest documents using L2 distance.
