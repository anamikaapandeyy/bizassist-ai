# BizAssist

BizAssist answers questions from a company's documents. Employees or customers ask in plain language ("Can unused casual leave be carried forward?") and get a short answer with numbered citations pointing to the exact document and page. Users can also upload their own PDF and ask about it.

It is a retrieval-augmented generation (RAG) app: a FastAPI backend, a ChromaDB vector store, local sentence embeddings and GPT-OSS 120B served by Groq. (The project first used Llama 3.3 70B; Groq retired that model in August 2026, so it was migrated to Groq's recommended replacement.)

![Asking a question with cited sources](screenshots/ss1.png)

![Follow-up question rewritten using the conversation](screenshots/ss2.png)

![Uploading a PDF and asking about it](screenshots/ss3.png)

## How it works

```mermaid
flowchart LR
    A[PDFs] --> B[Text per page - pypdf]
    B --> C[180-word chunks, 40-word overlap]
    C --> D[Embeddings - all-MiniLM-L6-v2]
    D --> E[(ChromaDB)]
    Q[Question + recent chat] --> R[Rewrite follow-up as standalone question]
    R --> S[Top 5 chunks by cosine similarity]
    E --> S
    S --> L[GPT-OSS 120B on Groq]
    L --> O[Answer with numbered citations]
```

1. **Ingestion.** Each PDF is read page by page and split into overlapping 180-word chunks, so every chunk keeps its page number. Chunks are embedded locally with `all-MiniLM-L6-v2` and stored in ChromaDB. Company documents go into one collection; each user's uploads go into a separate collection for that session only.
2. **Follow-up questions.** The last 4 exchanges are kept per session. A follow-up like "And for a microwave?" is first rewritten into a standalone question ("What is the warranty on a microwave?"), because retrieval cannot work with the short form alone.
3. **Retrieval.** The 5 most similar chunks are retrieved from the selected sources (company documents, the user's files, or both).
4. **Answering.** The chunks are numbered and sent to the LLM with instructions to answer only from them and cite the passage after each fact. If the documents do not contain the answer, it replies that it does not have that information instead of guessing. The interface shows only the pages the answer actually cites.

### Why 180-word chunks

`all-MiniLM-L6-v2` only reads the first 256 word-pieces (about 190 words) of any text. The original version used 500-word chunks, so more than half of every chunk was never embedded and could not be found by search. Chunks are now kept under that limit. The evaluation below compares chunk sizes.

## Evaluation

`eval/questions.json` contains a fixed test set built from the sample documents:

- **38 answerable questions**, each with the phrase that contains the answer and a reference answer
- **10 out-of-scope questions** the documents cannot answer (for example, "Who is the CEO?")
- **6 follow-up conversations** ("How many casual leaves do I get?" then "Can I carry them forward?")

Run it with `python -m eval.run_eval` (or `--retrieval-only` to skip LLM calls). It reports:

| Metric | Result |
|---|---|
| Answer accuracy (LLM judge vs reference) | **94.7%** (36 of 38); 97.4% correct or partly correct |
| Out-of-scope questions correctly refused | **100%** (10 of 10) |
| Answer cites the correct document | 94.7% |
| Retrieval hit@5 / hit@1 | 97.4% / 73.7% |
| Follow-up retrieval hit@5, without → with rewriting | **50% → 100%** |

**Chunk size comparison** (same questions, top 5 chunks retrieved):

| Chunk / overlap (words) | Chunks | hit@1 | hit@5 | MRR | Context sent to LLM |
|---|---|---|---|---|---|
| 500 / 50 (original) | 10 | 71.1% | 100% | 0.838 | 1,566 words |
| 300 / 50 | 15 | 73.7% | 97.4% | 0.849 | 1,166 words |
| **180 / 40 (current)** | 25 | 73.7% | 97.4% | **0.849** | **770 words** |
| 100 / 20 | 41 | 76.3% | 94.7% | 0.842 | 461 words |

180-word chunks match the best ranking quality (MRR) while sending about half as much text to the LLM as 500-word chunks, which makes answers faster and cheaper. 500-word chunks always contain the answer somewhere in the top 5, but rank it first less often.

One answerable question ("What happens if I arrive late more than three times in a month?") is still wrongly refused. Answer accuracy is graded by the same LLM against the reference answers, so treat it as an estimate. Full per-question results are saved to `eval/results.json`.

## Privacy of uploads

Each browser tab gets its own random session. A user's uploaded PDFs are indexed in a collection for that session only, so other users can never see or search them. Uploads are temporary: when the tab is refreshed or closed the browser asks the server to delete them, and as a backup the server deletes any session that has been inactive for 60 minutes. Leftover uploads are also cleared when the server restarts.

## Sample data

`knowledge_base/` holds three policy documents (returns and warranty, leave and attendance, onboarding and IT security) for **Larkspur Home Appliances, a fictional company** created as sample data for this project. `samples/` has the public IRCTC cancellation and refund rules, useful for trying the upload feature. To use your own documents, replace the PDFs in `knowledge_base/`.

## Run locally

```bash
git clone https://github.com/anamikaapandeyy/bizassist-ai.git
cd bizassist-ai
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your Groq API key, then start the server:

```bash
python -m uvicorn backend.main:app --port 8000
```

Open http://127.0.0.1:8000. On Windows, `start.bat` does the same and opens the browser.

## Deploy

The `Dockerfile` packages the app, its dependencies and the embedding model into one container that runs on any Docker host (for example Render, a VPS, or a paid Hugging Face Space). Set `GROQ_API_KEY` as an environment variable on the host. The vector index is rebuilt from `knowledge_base/` on every start.

## Project structure

```
bizassist-ai/
├── backend/
│   ├── main.py            # FastAPI routes: chat, upload, documents, reset
│   ├── ai_service.py      # Follow-up rewriting, memory, prompting, citations
│   ├── config.py          # Paths and settings
│   └── rag/
│       ├── store.py       # ChromaDB client and embedding function
│       ├── ingest.py      # PDF -> page-aware chunks -> vector store
│       └── retriever.py   # Similarity search per source
├── frontend/index.html    # Chat interface (HTML, CSS, JavaScript)
├── eval/                  # Test set and evaluation script
├── knowledge_base/        # Company documents indexed at startup
├── samples/               # Example PDF for uploads
├── Dockerfile
└── requirements.txt
```

## Limitations

- Scanned (image-only) PDFs are not supported because there is no OCR.
- Conversation memory and uploads are temporary by design and reset when the server restarts.
- Tables in PDFs are read as plain text, which can lose their structure.
- The evaluation set is small (54 questions) and built from the sample documents.

## Tech stack

Python, FastAPI, ChromaDB, sentence-transformers, Groq (GPT-OSS 120B), HTML/CSS/JavaScript, Docker
