"""
ai_service.py
Question answering on top of retrieval, with short conversation memory.

Flow for each question:
  1. If the user has asked earlier questions, rewrite the new one into a
     standalone question ("and for AC class?" -> "What is the cancellation
     charge for AC class?") so retrieval has enough to search with.
  2. Retrieve the most relevant chunks for that standalone question.
  3. Send the chunks, the recent conversation and the question to the LLM,
     which must answer only from the chunks.
"""

import re
from collections import defaultdict, deque

from openai import OpenAI

from backend.config import (
    LLM_PROVIDER, LLM_MODEL, GROQ_API_KEY, OPENAI_API_KEY,
    BUSINESS_NAME, MEMORY_TURNS,
)
from backend.rag.retriever import retrieve, format_context

NO_ANSWER = "I don't have information about that in the available documents."

SYSTEM_PROMPT = f"""You are {BUSINESS_NAME}, an assistant that answers questions using company documents.

Rules:
- Answer ONLY from the document context provided. Never use outside knowledge.
- If the context does not contain the answer, reply exactly: "{NO_ANSWER}"
- Be concise and specific. Keep numbers, amounts and conditions exactly as written.
- The context is split into numbered passages. After each fact, cite the passage it came from
  in square brackets, e.g. "Returns are accepted within 10 days [2]." Cite only passages you used.
"""

REWRITE_PROMPT = """Rewrite the user's latest question so it makes sense on its own, without the conversation.
Replace words like "it", "them", "that" and "what about" with the exact topic from the conversation.
If the question is already complete, return it unchanged. Return only the rewritten question.

Examples (topics unrelated to the documents, only to show the format):
Conversation: User asked about the delivery time for furniture orders.
Latest question: And for electronics?
Rewritten: What is the delivery time for electronics orders?

Conversation: User asked how many vacation days managers get.
Latest question: Can they be cashed out?
Rewritten: Can unused vacation days for managers be cashed out?

Conversation:
{history}

Latest question: {question}
Rewritten:"""


def _client() -> OpenAI:
    # Groq exposes an OpenAI-compatible API, so the same SDK works for both
    if LLM_PROVIDER == "groq":
        return OpenAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")
    return OpenAI(api_key=OPENAI_API_KEY)


def _chat(messages: list[dict], max_tokens: int = 1500) -> str:
    extra = {}
    if "gpt-oss" in LLM_MODEL:
        # gpt-oss is a reasoning model: keep reasoning short so it doesn't use up the token budget
        extra["reasoning_effort"] = "low"
    resp = _client().chat.completions.create(
        model=LLM_MODEL, messages=messages, temperature=0.1, max_tokens=max_tokens, **extra,
    )
    return (resp.choices[0].message.content or "").strip()


# session_id -> recent {"role", "content"} messages (kept in memory only)
_memory: dict[str, deque] = defaultdict(lambda: deque(maxlen=MEMORY_TURNS * 2))


def reset_memory(session_id: str):
    _memory.pop(session_id, None)


def rewrite_question(question: str, history: list[dict]) -> str:
    if not history:
        return question
    # Answers can be long; the questions and the start of each answer are enough context
    convo = "\n".join(f"{m['role'].title()}: {m['content'][:300]}" for m in history)
    rewritten = _chat(
        [{"role": "user", "content": REWRITE_PROMPT.format(history=convo, question=question)}],
        max_tokens=1000,
    )
    rewritten = rewritten.strip().strip('"').splitlines()[0].strip() if rewritten.strip() else ""
    if rewritten.lower().startswith("rewritten:"):
        rewritten = rewritten[len("rewritten:"):].strip()
    return rewritten or question


def cite_sources(answer: str, hits: list[dict]) -> tuple[str, list[dict]]:
    """
    Keep only the passages the answer cites ([1], [2] ...). Citations that point to the
    same document page are merged and renumbered 1, 2, 3 in order of first use.
    Returns the renumbered answer and its sources.
    """
    page_number = {}   # (source, page) -> new citation number
    sources = []

    def renumber(match):
        n = int(match.group(1))
        if not 1 <= n <= len(hits):
            return ""                      # drop citations to passages that don't exist
        h = hits[n - 1]
        key = (h["source"], h["page"])
        if key not in page_number:
            page_number[key] = len(page_number) + 1
            sources.append({"n": page_number[key], "source": h["source"], "page": h["page"]})
        return f"[{page_number[key]}]"

    answer = re.sub(r"\[(\d+)\]", renumber, answer)
    answer = re.sub(r"(\[\d+\])(?:\s*\1)+", r"\1", answer)   # "[1] [1]" -> "[1]"
    if not sources and hits:               # model forgot to cite: show the best match
        sources = [{"n": 1, "source": hits[0]["source"], "page": hits[0]["page"]}]
    return answer, sources


def answer_question(
    question: str,
    session_id: str,
    use_business_docs: bool = True,
    use_uploaded: bool = True,
    remember: bool = True,
) -> dict:
    history = list(_memory[session_id])
    standalone = rewrite_question(question, history)

    hits = retrieve(standalone, session_id, use_business_docs, use_uploaded)

    if not hits:
        answer = NO_ANSWER
    else:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history]
        messages.append({
            "role": "user",
            "content": f"Document context:\n{format_context(hits)}\n\nQuestion: {standalone}",
        })
        answer = _chat(messages)

    refused = NO_ANSWER.lower().rstrip(".") in answer.lower()

    sources = []
    if not refused:
        answer, sources = cite_sources(answer, hits)

    if remember:
        _memory[session_id].append({"role": "user", "content": question})
        _memory[session_id].append({"role": "assistant", "content": answer})

    return {
        "answer": answer,
        "sources": sources,
        "standalone_question": standalone,
        "retrieved": hits,
        "refused": refused,
    }


def get_ai_status() -> dict:
    return {"provider": LLM_PROVIDER, "model": LLM_MODEL, "business_name": BUSINESS_NAME}