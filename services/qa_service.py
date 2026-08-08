from groq import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError

from services.rag_service import retrieve_relevant_chunks
from services.summarization_service import _create_chat_completion, _get_api_key, _raise_groq_error


MISSING_INFORMATION_MESSAGE = "I could not find this information in the uploaded contract."

_rag_index_data = None


def set_rag_index(rag_index_data):
    global _rag_index_data
    _rag_index_data = rag_index_data


def answer_question(question):
    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    if not _rag_index_data:
        raise ValueError("The RAG index is not ready. Please upload a PDF first.")

    retrieved_chunks = retrieve_relevant_chunks(_rag_index_data, question, top_k=3)
    if not retrieved_chunks:
        return {"answer": MISSING_INFORMATION_MESSAGE, "sources": []}

    context = "\n\n".join(
        f"Page {chunk['page_number']}:\n{chunk['text']}" for chunk in retrieved_chunks
    )

    prompt = f"""
Use only the retrieved contract context to answer the question.
If the answer is not clearly present in the context, answer exactly:
{MISSING_INFORMATION_MESSAGE}

Question:
{question}

Retrieved contract context:
{context}
"""

    api_key = _get_api_key()

    try:
        response = _create_chat_completion(
            api_key=api_key,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a legal question answering assistant. Answer only from "
                        "the uploaded contract context. Never invent information. If "
                        "information is missing, say so. Answer in clear English."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            max_completion_tokens=700,
        )
    except RateLimitError as error:
        _raise_groq_error("Groq API rate limit error", error)
    except (APIConnectionError, APITimeoutError) as error:
        _raise_groq_error("Groq connection error", error)
    except APIStatusError as error:
        _raise_groq_error("Groq API status error", error)
    except Exception as error:
        _raise_groq_error("Unexpected Groq error", error)

    answer = response.choices[0].message.content
    if not answer or not answer.strip():
        answer = MISSING_INFORMATION_MESSAGE

    source_pages = sorted({chunk["page_number"] for chunk in retrieved_chunks})

    return {
        "answer": answer.strip(),
        "sources": source_pages,
    }
