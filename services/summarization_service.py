import os
import ssl
import traceback

import httpx
import truststore
from dotenv import find_dotenv, load_dotenv
from groq import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError, Groq


MODEL_NAME = "llama-3.3-70b-versatile"


SUMMARY_PROMPTS = {
    "Short Summary": (
        "Write one short paragraph. Focus on the main purpose, parties, duration, "
        "and important obligations."
    ),
    "Detailed Summary": (
        "Use clear headings. Include parties, purpose, duration, payment, obligations, "
        "termination, confidentiality, liability, and governing law when available."
    ),
    "Key Points": (
        "Return concise bullet points. Include only the most important contract information."
    ),
}


def _get_api_key():
    env_path = find_dotenv(usecwd=True)
    env_loaded = load_dotenv(env_path) if env_path else load_dotenv()
    api_key = os.getenv("GROQ_API_KEY", "").strip()

    print(f"python-dotenv loaded .env file: {env_loaded}", flush=True)
    print(f"GROQ_API_KEY is not empty: {bool(api_key)}", flush=True)

    if not api_key:
        raise ValueError("Missing API key. GROQ_API_KEY is empty or not set.")

    return api_key


def _print_groq_error(action, error):
    print(f"{action} failed: {type(error).__name__}: {error}", flush=True)
    traceback.print_exception(type(error), error, error.__traceback__)


def _raise_groq_error(action, error):
    _print_groq_error(action, error)
    raise RuntimeError(f"{action} failed: {type(error).__name__}: {error}") from error


def _create_chat_completion(api_key, messages, max_completion_tokens):
    ssl_context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

    with httpx.Client(verify=ssl_context, timeout=60) as http_client:
        client = Groq(api_key=api_key, http_client=http_client)
        return client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.2,
            max_completion_tokens=max_completion_tokens,
        )


def test_groq_connection():
    api_key = _get_api_key()

    try:
        response = _create_chat_completion(
            api_key=api_key,
            messages=[{"role": "user", "content": "Say Hello"}],
            max_completion_tokens=20,
        )
    except RateLimitError as error:
        _raise_groq_error("Groq API rate limit error", error)
    except (APIConnectionError, APITimeoutError) as error:
        _raise_groq_error("Groq connection error", error)
    except APIStatusError as error:
        _raise_groq_error("Groq API status error", error)
    except Exception as error:
        _raise_groq_error("Unexpected Groq error", error)

    message = response.choices[0].message.content
    if not message or not message.strip():
        raise RuntimeError("Groq connection test returned an empty response.")

    return message.strip()


def generate_summary(text, summary_type):
    api_key = _get_api_key()

    if not text or not text.strip():
        raise ValueError("Empty contract text. Please upload a PDF with extractable text first.")

    if summary_type not in SUMMARY_PROMPTS:
        raise ValueError("Invalid summary type selected.")

    prompt = f"""
Summarize only the uploaded contract text below.
Do not invent missing information.
Preserve important dates, amounts, parties, obligations, duration, termination conditions, and governing law.
Clearly say when important information is not found.

Summary type instructions:
{SUMMARY_PROMPTS[summary_type]}

Contract text:
{text}
"""

    try:
        response = _create_chat_completion(
            api_key=api_key,
            messages=[
                {
                    "role": "system",
                    "content": "You are a careful legal contract summarization assistant.",
                },
                {"role": "user", "content": prompt},
            ],
            max_completion_tokens=1200,
        )
    except RateLimitError as error:
        _raise_groq_error("Groq API rate limit error", error)
    except (APIConnectionError, APITimeoutError) as error:
        _raise_groq_error("Groq connection error", error)
    except APIStatusError as error:
        _raise_groq_error("Groq API status error", error)
    except Exception as error:
        _raise_groq_error("Unexpected Groq error", error)

    summary = response.choices[0].message.content
    if not summary or not summary.strip():
        raise RuntimeError("Groq returned an empty summary. Please try again.")

    return summary.strip()
