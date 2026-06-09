import gradio as gr
import json
from pathlib import Path
from pypdf import PdfReader

from main import classify_document, parse_key_values, extract_fields
from search import model as embed_model, names, texts, index
from QA_local import ask

DATA_DIR = Path("data")


def extract_text(pdf_path):
    reader = PdfReader(str(pdf_path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def run_pipeline():
    out = ""

    # stage 1: ingest
    out += "STAGE 1 — Ingest & Extract Text\n"
    out += "-" * 40 + "\n"
    yield out

    all_pdfs = sorted(DATA_DIR.glob("*.pdf"))
    out += f"Found {len(all_pdfs)} PDF files in data/\n\n"
    yield out

    documents = {}
    for pdf_file in all_pdfs:
        try:
            text = extract_text(pdf_file)
            documents[pdf_file.name] = text
            preview = text[:80].replace("\n", " ").strip()
            out += f"[OK] {pdf_file.name} — {len(text)} chars\n     {preview}...\n\n"
        except Exception:
            documents[pdf_file.name] = ""
            out += f"[FAIL] {pdf_file.name} — unreadable\n\n"
        yield out

    # stage 2: classify
    out += "\nSTAGE 2 — Classify Documents\n"
    out += "-" * 40 + "\n"
    yield out

    classifications = {}
    for name, text in documents.items():
        cls = classify_document(text) if text.strip() else "Unclassifiable"
        classifications[name] = cls
        out += f"  {name:30s} -> {cls}\n"
        yield out

    # stage 3: extract structured fields
    out += "\nSTAGE 3 — Extract Structured Fields\n"
    out += "-" * 40 + "\n"
    yield out

    output = {}
    for name, text in documents.items():
        cls = classifications[name]
        if text.strip():
            data = parse_key_values(text)
            fields = extract_fields(cls, text, data)
        else:
            fields = {}
        output[name] = {"class": cls, **fields}

        if fields:
            out += f"\n{name}:\n"
            for k, v in {"class": cls, **fields}.items():
                out += f"    {k}: {v}\n"
        else:
            out += f"\n{name}: class = {cls}, no fields extracted\n"
        yield out

    Path("output.json").write_text(json.dumps(output, indent=2, ensure_ascii=False))
    out += "\noutput.json saved.\n"
    yield out

    # stage 4: retrieval system
    out += "\nSTAGE 4 — Semantic Retrieval System\n"
    out += "-" * 40 + "\n"
    out += f"FAISS index ready — {len(names)} documents indexed\n"
    out += "Model: all-MiniLM-L6-v2 (384-dimensional embeddings)\n"
    out += "You can now use the search and QA tabs below.\n"
    yield out


def run_search(query):
    if not query.strip():
        return "Please enter a search query."

    query_vec = embed_model.encode([query], convert_to_numpy=True).astype("float32")
    distances, indices = index.search(query_vec, 5)

    result = f"Results for: '{query}'\n\n"
    for dist, idx in zip(distances[0], indices[0]):
        result += f"  {names[idx]}\n"
        result += f"  distance: {dist:.4f}\n"
        result += f"  {texts[idx][:150].strip()}\n"
        result += "\n"
    return result


def run_qa(question):
    if not question.strip():
        return "", ""

    answer, retrieved = ask(question)
    docs_text = "\n".join(retrieved)
    return answer, docs_text


with gr.Blocks(title="Document AI Pipeline") as demo:
    gr.Markdown("# Local Document AI Pipeline")

    with gr.Tab("Pipeline"):
        gr.Markdown("Run the full pipeline step by step. Watch each stage complete in real time.")
        run_btn = gr.Button("Run Pipeline")
        pipeline_out = gr.Textbox(label="Pipeline output", lines=30, max_lines=50)
        run_btn.click(fn=run_pipeline, outputs=pipeline_out)

    with gr.Tab("Search"):
        gr.Markdown("Search documents by meaning using semantic similarity.")
        search_input = gr.Textbox(label="Search query", placeholder="e.g. electricity usage high consumption")
        search_btn = gr.Button("Search")
        search_out = gr.Textbox(label="Results", lines=15)
        search_btn.click(fn=run_search, inputs=search_input, outputs=search_out)
        gr.Examples(
            examples=[
                ["electricity usage high consumption"],
                ["candidate with 5 years experience"],
                ["invoice from GlobalTech"],
                ["utility bill February"],
                ["resume with email and phone"],
            ],
            inputs=search_input,
        )

    with gr.Tab("QA (Bonus)"):
        gr.Markdown(
            "Ask a question in plain English. The system retrieves the most relevant documents "
            "and passes them to a local LLM (flan-t5-base) to generate an answer.\n\n"
            "Note: flan-t5-base is a small 300MB model. It works well for direct factual questions "
            "but may give incomplete answers for complex queries or when the answer is not directly "
            "stated in the documents. For better results use a larger model like Mistral 7B."
        )
        qa_input = gr.Textbox(label="Your question", placeholder="e.g. Who has the most years of experience?")
        gr.Examples(
            label="Try one of these questions",
            examples=[
                ["Which utility bill has the highest amount due?"],
                ["Who has the most years of experience?"],
                ["What is the total amount of invoice 1003?"],
                ["What is the account number of the February utility bill?"],
                ["Which company issued invoice 1005?"],
            ],
            inputs=qa_input,
        )
        qa_btn = gr.Button("Ask")
        qa_answer = gr.Textbox(label="Answer")
        qa_sources = gr.Textbox(label="Retrieved documents")
        qa_btn.click(fn=run_qa, inputs=qa_input, outputs=[qa_answer, qa_sources])

demo.launch()
