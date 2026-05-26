"""
ai_service.py
Uses Groq (free, fast) as the LLM provider via OpenAI-compatible API.
Falls back to OpenAI or Anthropic if configured.
"""

import os
from dotenv import load_dotenv
from backend.rag.retriever import retrieve_context

load_dotenv()

LLM_PROVIDER     = os.getenv("LLM_PROVIDER", "groq").lower()
GROQ_API_KEY     = os.getenv("GROQ_API_KEY", "")
OPENAI_API_KEY   = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY= os.getenv("ANTHROPIC_API_KEY", "")
LLM_MODEL        = os.getenv("LLM_MODEL", "llama3-8b-8192")
BUSINESS_NAME    = os.getenv("BUSINESS_NAME", "Our Company")

SYSTEM_PROMPT = f"""You are a helpful AI assistant for {BUSINESS_NAME}.
You answer questions using the provided document context.

Rules:
- Answer ONLY based on the given context. Do not make up information.
- If the context doesn't contain the answer, say: "I don't have information about that in the available documents. Please contact support for assistance."
- Be concise, professional, and friendly.
- When referencing information, mention the source document when possible.
"""


def _ask_groq(question: str, context: str) -> str:
    """Groq uses the OpenAI SDK with a different base_url — completely free."""
    from openai import OpenAI

    client = OpenAI(
        api_key=GROQ_API_KEY,
        base_url="https://api.groq.com/openai/v1",
    )

    user_message = (
        f"Context from documents:\n{context}\n\nQuestion: {question}"
        if context else question
    )

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ],
        temperature=0.2,
        max_tokens=800,
    )
    return response.choices[0].message.content.strip()


def _ask_openai(question: str, context: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)
    user_message = (
        f"Context from documents:\n{context}\n\nQuestion: {question}"
        if context else question
    )
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ],
        temperature=0.2,
        max_tokens=800,
    )
    return response.choices[0].message.content.strip()


def _ask_anthropic(question: str, context: str) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    user_message = (
        f"Context from documents:\n{context}\n\nQuestion: {question}"
        if context else question
    )
    message = client.messages.create(
        model=LLM_MODEL,
        max_tokens=800,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )
    return message.content[0].text.strip()


def ask_ai(
    question: str,
    session_id: str = "default",
    use_uploaded: bool = True,
    use_business_docs: bool = True,
) -> str:
    """Retrieve context from vector DB → send to LLM → return answer."""
    context = retrieve_context(
        query=question,
        session_id=session_id,
        use_uploaded=use_uploaded,
        use_business_docs=use_business_docs,
    )

    if LLM_PROVIDER == "groq":
        return _ask_groq(question, context)
    elif LLM_PROVIDER == "anthropic":
        return _ask_anthropic(question, context)
    else:
        return _ask_openai(question, context)


def get_ai_status() -> dict:
    return {
        "status": "running",
        "provider": LLM_PROVIDER,
        "model": LLM_MODEL,
        "business_name": BUSINESS_NAME,
    }