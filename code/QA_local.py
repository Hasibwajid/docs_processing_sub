from transformers import T5ForConditionalGeneration, T5Tokenizer

# reuse everything from search.py, no need to reload PDFs or rebuild the index
from search import model as embed_model, names, texts, index

# load flan-t5 directly since pipeline("text2text-generation") was removed in newer transformers
print("Loading QA model...")
tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-base")
qa_model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-base")


def ask(question, top_k=3):
    # step 1: find the most relevant documents for the question
    query_vec = embed_model.encode([question], convert_to_numpy=True).astype("float32")
    distances, indices = index.search(query_vec, top_k)

    retrieved = [f"{names[idx]}  (distance: {dist:.4f})" for dist, idx in zip(distances[0], indices[0])]

    # step 2: combine retrieved text as context for the LLM
    context = "\n\n".join(texts[idx][:400] for idx in indices[0])

    # step 3: pass context + question to the local LLM
    prompt = f"Answer the question based on the context below.\n\nContext:\n{context}\n\nQuestion: {question}"
    inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
    outputs = qa_model.generate(**inputs, max_new_tokens=150)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return answer, retrieved


if __name__ == "__main__":
    answer, docs = ask("Which utility bill has the highest amount due?")
    print("Retrieved:", docs)
    print("Answer:", answer)
