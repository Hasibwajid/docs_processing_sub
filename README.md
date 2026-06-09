# Local AI Document Processing System

## How to install dependencies

Make sure you have Python 3.9 or above. It is recommended to use a virtual environment:

python -m venv venv
venv\Scripts\activate

Then install the dependencies:

pip install pypdf sentence-transformers numpy faiss-cpu


## How to run locally

First put your PDF files inside the data folder.

To classify documents and extract structured data run:
python main.py

This saves the results to output.json automatically.

To search documents by meaning run:
python search.py

The first run will download the embedding model (~90MB). After that it works fully offline.

To run the optional local question answering workflow run:
python QA_local.py

This uses flan-t5-base (~300MB, downloads on first run) to answer questions based on the retrieved documents. It requires transformers and torch to be installed:
pip install transformers torch

To run the full UI with all stages in one place run:
```python app.py```

This opens a browser with three tabs: Pipeline (run all stages with live output), Search (semantic search), and QA (ask questions answered by the local LLM). Requires gradio:
pip install gradio


## Libraries and methods used

pypdf is used to read and extract text from PDF files.

sentence-transformers with the all-MiniLM-L6-v2 model is used to convert document text into vectors for semantic search. faiss-cpu is used to index those vectors and run fast similarity search. At query time the query is encoded into a vector and faiss finds the closest document vectors using L2 distance.

Classification is done using keyword matching on the extracted text. Each document is checked for category-specific terms like invoice, account number, or experience to assign it a class.

Field extraction uses line-by-line key-value parsing. Numeric fields like total_amount and experience_years are converted to their proper types (float and int).
