"""
eval/run_eval.py
Evaluates BizAssist on a fixed test set (eval/questions.json) built from the
documents in knowledge_base/ and samples/.

Run from the project root:
    python -m eval.run_eval                 # retrieval + answer quality (needs GROQ_API_KEY)
    python -m eval.run_eval --retrieval-only  # no API calls

What it measures
  1. Retrieval, for several chunk sizes: is the passage that contains the
     answer among the retrieved chunks? (hit@1, hit@3, hit@5, MRR)
  2. Answer accuracy: an LLM judge compares each answer with a reference answer.
  3. Refusals: questions the documents cannot answer should get
     "I don't have information..." instead of a made-up answer.
  4. Follow-ups: retrieval for questions like "And for a microwave?",
     with and without rewriting them into standalone questions.
"""

import argparse
import json
import os
import re
import time

import chromadb

from backend.config import BASE_DIR, CHUNK_SIZE, CHUNK_OVERLAP
from backend.rag.ingest import build_chunks
from backend.rag.store import embedding_fn

EVAL_DIR = os.path.join(BASE_DIR, "eval")
DOC_DIRS = [os.path.join(BASE_DIR, "knowledge_base"), os.path.join(BASE_DIR, "samples")]
CHUNK_CONFIGS = [(500, 50), (300, 50), (CHUNK_SIZE, CHUNK_OVERLAP), (100, 20)]
EVAL_SESSION = "eval_run"
CALL_GAP = 2.5   # seconds between LLM calls, to stay inside Groq's free rate limit


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def pdf_paths() -> list[str]:
    paths = []
    for d in DOC_DIRS:
        if os.path.isdir(d):
            paths += [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith(".pdf")]
    return paths


def rank_of_evidence(chunks: list[str], evidence: list[str]) -> int | None:
    """1-based position of the first retrieved chunk containing any evidence phrase."""
    ev = [norm(e) for e in evidence]
    for i, chunk in enumerate(chunks, start=1):
        c = norm(chunk)
        if any(e in c for e in ev):
            return i
    return None


def retrieval_scores(ranks: list[int | None]) -> dict:
    n = len(ranks)
    hit = lambda k: sum(1 for r in ranks if r is not None and r <= k) / n
    mrr = sum(1 / r for r in ranks if r is not None and r <= 5) / n
    return {"hit@1": hit(1), "hit@3": hit(3), "hit@5": hit(5), "mrr": mrr}


# ── 1. Retrieval across chunk sizes ─────────────────────────────────────────
def eval_retrieval(questions: list[dict]) -> list[dict]:
    client = chromadb.EphemeralClient()
    rows = []
    for size, overlap in CHUNK_CONFIGS:
        name = f"eval_{size}_{overlap}"
        col = client.get_or_create_collection(name, embedding_function=embedding_fn,
                                              metadata={"hnsw:space": "cosine"})
        for path in pdf_paths():
            docs, metas, ids = build_chunks(path, size, overlap)
            col.add(documents=docs, metadatas=metas, ids=ids)

        ranks, words = [], []
        for q in questions:
            res = col.query(query_texts=[q["question"]], n_results=5)
            chunks = res["documents"][0]
            ranks.append(rank_of_evidence(chunks, q["evidence"]))
            words.append(sum(len(c.split()) for c in chunks))

        rows.append({
            "chunk_size": size, "overlap": overlap, "chunks": col.count(),
            **retrieval_scores(ranks),
            "avg_context_words": round(sum(words) / len(words)),
            "missed": [q["id"] for q, r in zip(questions, ranks) if r is None],
        })
        client.delete_collection(name)
    return rows


# ── 2–4. Answer quality, refusals and follow-ups (uses the real pipeline) ──
JUDGE_PROMPT = """You are grading an assistant's answer against a reference answer.

Question: {question}
Reference answer: {reference}
Assistant's answer: {answer}

Grade CORRECT if the answer contains the key facts of the reference and does not contradict it.
Grade PARTIAL if it is incomplete but not wrong. Grade INCORRECT if it is wrong, missing or a refusal.
Reply with one word: CORRECT, PARTIAL or INCORRECT."""


def with_retry(fn, *args, **kwargs):
    for attempt in range(4):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            wait = 10 * (attempt + 1)
            print(f"   API error ({e.__class__.__name__}), retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError("API kept failing; try again later.")


def eval_answers(data: dict) -> dict:
    from backend.ai_service import answer_question, reset_memory, _chat
    from backend.rag.ingest import ingest_upload
    from backend.rag.retriever import retrieve
    from backend.rag.store import client, session_collection_name

    # Index all eval documents into a temporary collection
    for path in pdf_paths():
        ingest_upload(path, EVAL_SESSION)

    def ask(question, remember=False):
        out = with_retry(answer_question, question, EVAL_SESSION,
                         use_business_docs=False, use_uploaded=True, remember=remember)
        time.sleep(CALL_GAP)
        return out

    try:
        # Answer accuracy
        graded = []
        for q in data["answerable"]:
            out = ask(q["question"])
            verdict = with_retry(_chat, [{"role": "user", "content": JUDGE_PROMPT.format(
                question=q["question"], reference=q["reference"], answer=out["answer"])}], max_tokens=400)
            time.sleep(CALL_GAP)
            verdict = re.sub(r"[^A-Z]", "", verdict.upper()) or "INCORRECT"
            cited = any(s["source"] == q["source"] for s in out["sources"])
            graded.append({"id": q["id"], "verdict": verdict, "refused": out["refused"],
                           "cited_correct_doc": cited, "answer": out["answer"]})
            print(f"   {q['id']:<4} {verdict:<9} {q['question']}")

        # Refusals on questions the documents cannot answer
        refusals = []
        for question in data["out_of_scope"]:
            out = ask(question)
            refusals.append({"question": question, "refused": out["refused"], "answer": out["answer"]})
            print(f"   {'refused' if out['refused'] else 'ANSWERED':<9} {question}")

        # Follow-up questions: raw vs rewritten retrieval
        follow = []
        for f in data["follow_ups"]:
            reset_memory(EVAL_SESSION)
            ask(f["first"], remember=True)
            raw_hits = retrieve(f["follow_up"], EVAL_SESSION, False, True)
            out = ask(f["follow_up"], remember=True)
            follow.append({
                "follow_up": f["follow_up"],
                "rewritten": out["standalone_question"],
                "raw_rank": rank_of_evidence([h["text"] for h in raw_hits], f["evidence"]),
                "rewritten_rank": rank_of_evidence([h["text"] for h in out["retrieved"]], f["evidence"]),
            })
            print(f"   '{f['follow_up']}' -> '{out['standalone_question']}'")
        reset_memory(EVAL_SESSION)
    finally:
        client.delete_collection(session_collection_name(EVAL_SESSION))

    n = len(graded)
    return {
        "answer_accuracy": sum(g["verdict"] == "CORRECT" for g in graded) / n,
        "answer_correct_or_partial": sum(g["verdict"] in ("CORRECT", "PARTIAL") for g in graded) / n,
        "false_refusals": sum(g["refused"] for g in graded),
        "cited_correct_doc": sum(g["cited_correct_doc"] for g in graded) / n,
        "refusal_rate_out_of_scope": sum(r["refused"] for r in refusals) / len(refusals),
        "follow_up_hit@5_raw": sum(f["raw_rank"] is not None for f in follow) / len(follow),
        "follow_up_hit@5_rewritten": sum(f["rewritten_rank"] is not None for f in follow) / len(follow),
        "details": {"answers": graded, "out_of_scope": refusals, "follow_ups": follow},
    }


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true", help="skip the LLM-based checks")
    args = parser.parse_args()

    data = json.load(open(os.path.join(EVAL_DIR, "questions.json"), encoding="utf-8"))
    qs = data["answerable"]
    print(f"Test set: {len(qs)} answerable, {len(data['out_of_scope'])} out-of-scope, "
          f"{len(data['follow_ups'])} follow-up questions\n")

    print("1) Retrieval by chunk size (top 5 chunks)")
    retrieval = eval_retrieval(qs)
    print(f"{'chunk/overlap':<15}{'chunks':>7}{'hit@1':>8}{'hit@3':>8}{'hit@5':>8}{'MRR':>7}{'ctx words':>11}")
    for r in retrieval:
        mark = "  <- current setting" if (r["chunk_size"], r["overlap"]) == (CHUNK_SIZE, CHUNK_OVERLAP) else ""
        print(f"{str(r['chunk_size']) + '/' + str(r['overlap']):<15}{r['chunks']:>7}{pct(r['hit@1']):>8}"
              f"{pct(r['hit@3']):>8}{pct(r['hit@5']):>8}{r['mrr']:>7.3f}{r['avg_context_words']:>11}{mark}")

    results = {"retrieval": retrieval}

    if not args.retrieval_only:
        print("\n2) Answers, refusals and follow-ups (calls the LLM, takes a few minutes)")
        gen = eval_answers(data)
        results["generation"] = gen
        print("\nSummary")
        print(f"  Answer accuracy (judge: CORRECT)     {pct(gen['answer_accuracy'])}")
        print(f"  Correct or partially correct          {pct(gen['answer_correct_or_partial'])}")
        print(f"  Answerable questions wrongly refused  {gen['false_refusals']} of {len(qs)}")
        print(f"  Correct document cited                {pct(gen['cited_correct_doc'])}")
        print(f"  Out-of-scope questions refused        {pct(gen['refusal_rate_out_of_scope'])}")
        print(f"  Follow-up hit@5 without rewriting     {pct(gen['follow_up_hit@5_raw'])}")
        print(f"  Follow-up hit@5 with rewriting        {pct(gen['follow_up_hit@5_rewritten'])}")

    out_path = os.path.join(EVAL_DIR, "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nFull results saved to {os.path.relpath(out_path, BASE_DIR)}")


if __name__ == "__main__":
    main()