from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from pathlib import Path
import faiss

DATA_DIR = Path("data")

# load model once, reused for both indexing and querying
model = SentenceTransformer('all-MiniLM-L6-v2')


def extract_text(pdf_path):
    reader = PdfReader(str(pdf_path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


# read all PDFs and collect their raw text
names, texts = [], []
for pdf_file in sorted(DATA_DIR.glob("*.pdf")):
    try:
        text = extract_text(pdf_file)
        if text.strip():
            names.append(pdf_file.name)
            texts.append(text)
    except Exception:
        pass

# encode all documents into vectors
embeddings = model.encode(texts, convert_to_numpy=True).astype("float32")

# build faiss index using L2 distance, flat means exact search no approximation
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)


def search(query, top_k=5):
    query_vec = model.encode([query], convert_to_numpy=True).astype("float32")

    # faiss returns distances and indices of closest vectors
    distances, indices = index.search(query_vec, top_k)

    print(f"\nResults for: '{query}'")
    for dist, idx in zip(distances[0], indices[0]):
        print(f"  {names[idx]}  (distance: {dist:.4f})")
        print(f"    ...{texts[idx][:120].strip()}...")


if __name__ == "__main__":
    search("Find all documents mentioning payments due in January")
    search("electricity usage high consumption")
    search("candidate with 5 years experience")
