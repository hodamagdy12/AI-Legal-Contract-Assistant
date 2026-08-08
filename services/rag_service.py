import numpy as np
import truststore


EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def split_pages_into_chunks(pages, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []

    for page in pages:
        page_number = page["page_number"]
        text = " ".join(page["text"].split())

        if not text:
            continue

        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    {
                        "chunk_id": len(chunks),
                        "page_number": page_number,
                        "text": chunk_text,
                    }
                )

            if end == len(text):
                break

            start = end - overlap

    return chunks


def _load_embedding_model():
    truststore.inject_into_ssl()

    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def build_rag_index(pages):
    import faiss

    chunks = split_pages_into_chunks(pages)
    if not chunks:
        raise ValueError("No text chunks could be created from the uploaded contract.")

    model = _load_embedding_model()
    chunk_texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(
        chunk_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    embeddings = np.asarray(embeddings, dtype="float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return {
        "index": index,
        "chunks": chunks,
        "embedding_model": model,
        "embedding_model_name": EMBEDDING_MODEL_NAME,
    }


def retrieve_relevant_chunks(rag_index_data, question, top_k=3):
    if not rag_index_data:
        raise ValueError("The RAG index is not ready. Please upload a PDF first.")

    index = rag_index_data["index"]
    chunks = rag_index_data["chunks"]
    model = rag_index_data["embedding_model"]

    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    question_embedding = np.asarray(question_embedding, dtype="float32")

    scores, indices = index.search(question_embedding, min(top_k, len(chunks)))

    results = []
    for score, chunk_index in zip(scores[0], indices[0]):
        if chunk_index == -1:
            continue

        chunk = chunks[chunk_index].copy()
        chunk["score"] = float(score)
        results.append(chunk)

    return results
