# BizAssist AI — Business Intelligence Platform

BizAssist AI is a flexible, context-aware Retrieval-Augmented Generation (RAG) assistant. While specifically engineered to streamline business intelligence by allowing organizations to build a secure knowledge base from company documents, it operates as a powerful, multi-purpose document analysis tool. Users can upload any complex PDF (business records, technical documentation, study guides, or DSA cheat sheets) to instantly chunk, index, and query their data with precise source-attribution.

## Key Features

* **Advanced RAG Pipeline:** Automates PDF parsing, text chunking, embedding generation, and vector retrieval.

* **Smart Context Switching:** Toggle smoothly between specific business knowledge, custom user uploads, or a combination of both.

* **Blazing Fast Inference:** Integrated with the Groq API running `llama-3.3-70b-versatile` for near-instantaneous, high-accuracy responses.

* **Source Attribution:** Responses clearly cite the specific documents utilized (e.g., *According to "document_name.pdf"...*) to prevent AI hallucinations.

* **Clean Dashboard UI:** An intuitive, modern dark-mode chat interface for easy document tracking and conversation management.

## Project Structure

* `backend/` - Core FastAPI/Python orchestration layer.
  * `rag/ingest.py` - Handles document processing, chunking, and indexing.
  * `rag/retriever.py` - Manages vector similarity searches and context matching.
  * `ai_service.py` - Orchestrates the LLM prompt construction and Groq API calls.

* `frontend/` - Responsive web interface (`index.html`) serving the chat dashboard.

* `.env.example` - Template for secure environment credentials.

## 🛠️ Setup & Installation Instructions

Follow these steps in order to set up your local environment, install the dependencies, configure your application credentials, and launch the platform.

### Step 1: Initialize the Virtual Environment

Create and activate an isolated Python environment to keep dependencies clean:
```bash
# Create the environment folder
python -m venv venv

# Activate on Windows (PowerShell/CMD):
.\venv\Scripts\activate

# Activate on Mac/Linux:
source venv/bin/activate
```

### Step 2: Install Project Requirements

Install the necessary backend framework libraries, AI pipeline orchestrators, and interface requirements:
```bash
pip install -r requirements.txt
```


### Step 3: Configure Environment Variables

Create a file explicitly named .env in the root project directory (alongside .env.example) and configure your platform credentials:
```bash
LLM_PROVIDER=groq
GROQ_API_KEY=your_actual_groq_key_here
LLM_MODEL=llama-3.3-70b-versatile
BUSINESS_NAME=BizAssist AI
```

### Step 4: Run the Platform

Launch the backend engines and serve the client-side user interface dashboard locally:
```bash
# Option A: Execute via the pre-configured Windows startup batch script
./start.bat
# Option B: Run directly using the primary Python script
python backend/main.py
```
