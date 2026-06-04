# Clinical Trial Document Agent

An agentic RAG system for clinical trial document Q&A, built with **LangGraph + FastAPI + ChromaDB**.

## Stack
| Layer | Tech |
|---|---|
| Agentic orchestration | LangGraph (ReAct loop) |
| LLM | GPT-4o-mini via LangChain |
| Embeddings | OpenAI text-embedding-3-small |
| Vector store | ChromaDB (persistent) |
| Backend API | FastAPI |
| PDF parsing | pdfplumber |

## How it works

```
User question
     │
     ▼
 [agent node]  ◄──────────────────┐
  LLM decides:                    │
  • call search_documents?        │
  • call summarize_document?  [tool node]
  • answer directly?              │
     │                            │
     ├── tool call? ──────────────┘
     │
     └── final answer → user
```

The LangGraph graph has two nodes: `agent` (LLM) and `tools` (tool executor).
A conditional edge routes tool calls through `tools` and back to `agent` until
the LLM produces a plain response with no tool calls.

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add clinical PDFs to /data
#    (any trial protocol, CSR, or 10-K will work for testing)

# 3. Start the API
cd backend
uvicorn main:app --reload --port 8000

# 4. Open frontend/index.html in your browser
#    Enter your OpenAI key → Initialize → Upload PDF → Ask questions
```

## Resume bullet (suggested)

> Built a LangGraph-orchestrated agentic RAG pipeline with FastAPI backend and ChromaDB vector store
> for clinical trial document Q&A; agent autonomously selects retrieval vs. summarization tools
> in a ReAct loop, with full source citation per response.

## Project structure

```
clinical-agent/
├── backend/
│   ├── agent.py      # LangGraph graph, tools, ChromaDB logic
│   └── main.py       # FastAPI routes
├── frontend/
│   └── index.html    # Chat UI
├── data/             # Drop PDFs here
├── chroma_db/        # Auto-created on first ingest
└── requirements.txt
```
