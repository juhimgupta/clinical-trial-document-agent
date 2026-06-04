"""
Clinical Trial Document Agent
------------------------------
Uses LangGraph to orchestrate a ReAct-style agentic loop over clinical documents.

Pipeline:
  1. User asks a clinical question
  2. Agent decides: search documents (RAG), summarize, or answer directly
  3. LangGraph manages the tool-call loop until the agent returns a final answer

Tools available to the agent:
  - search_documents : RAG retrieval from ChromaDB
  - summarize_document : returns a high-level summary of indexed docs
"""

import os
import chromadb
import pdfplumber
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

# ── Config ─────────────────────────────────────────────────────────────────────

DATA_DIR   = Path(__file__).parent.parent / "data"
CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"
COLLECTION = "clinical_docs"

# ── State ──────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    """
    The state passed between nodes in the LangGraph graph.
    `messages` accumulates the full conversation + tool call history.
    add_messages is a reducer that appends new messages rather than replacing.
    """
    messages: Annotated[list, add_messages]


# ── ChromaDB helpers ───────────────────────────────────────────────────────────

_chroma_client = None
_embeddings = None

def get_chroma_collection(api_key: str):
    """Lazy-load ChromaDB collection."""
    global _chroma_client, _embeddings
    _chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    _embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
    return _chroma_client.get_or_create_collection(COLLECTION)


def ingest_pdfs(api_key: str, force_reload: bool = False) -> dict:
    """
    Parse PDFs from /data, embed each page, store in ChromaDB.
    Same pattern as your SEC RAG project — page-level chunking with pdfplumber.
    """
    pdf_files = list(DATA_DIR.glob("*.pdf"))
    if not pdf_files:
        return {"status": "error", "message": f"No PDFs found in {DATA_DIR}"}

    collection = get_chroma_collection(api_key)

    if force_reload:
        _chroma_client.delete_collection(COLLECTION)
        collection = _chroma_client.get_or_create_collection(COLLECTION)

    if collection.count() > 0 and not force_reload:
        return {
            "status": "loaded",
            "message": f"Loaded existing index ({collection.count()} chunks)",
            "files": [f.name for f in pdf_files],
        }

    documents, metadatas, ids = [], [], []
    for pdf_path in pdf_files:
        with pdfplumber.open(str(pdf_path)) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text and text.strip():
                    documents.append(text)
                    metadatas.append({"file": pdf_path.name, "page": str(i + 1)})
                    ids.append(f"{pdf_path.stem}_p{i+1}")

    # Embed in batches of 100
    embeddings_list = _embeddings.embed_documents(documents)
    for i in range(0, len(documents), 100):
        collection.add(
            documents=documents[i:i+100],
            embeddings=embeddings_list[i:i+100],
            metadatas=metadatas[i:i+100],
            ids=ids[i:i+100],
        )

    return {
        "status": "ingested",
        "message": f"Ingested {len(documents)} pages",
        "files": [f.name for f in pdf_files],
    }


# ── Tools (what the agent can call) ───────────────────────────────────────────

# We use a module-level variable to pass the api_key into tools
# (LangGraph tools can't take extra constructor args easily)
_current_api_key = None

@tool
def search_documents(query: str) -> str:
    """
    Search the indexed clinical documents for information relevant to the query.
    Use this when the question requires specific data from a clinical trial document.
    Returns the top 4 most relevant passages with file and page citations.
    """
    if _current_api_key is None:
        return "Error: engine not initialized."

    collection = get_chroma_collection(_current_api_key)
    if collection.count() == 0:
        return "No documents are indexed yet. Please upload and ingest a PDF first."

    query_embedding = _embeddings.embed_query(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(4, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    passages = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        score = round(1 - dist, 3)  # cosine similarity
        passages.append(
            f"[{meta['file']} — page {meta['page']} | relevance: {score}]\n{doc[:600]}"
        )

    return "\n\n---\n\n".join(passages) if passages else "No relevant passages found."


@tool
def summarize_document() -> str:
    """
    Return a high-level summary of what clinical documents are currently indexed.
    Use this when the user asks what documents are available or wants an overview.
    """
    if _current_api_key is None:
        return "Error: engine not initialized."

    collection = get_chroma_collection(_current_api_key)
    if collection.count() == 0:
        return "No documents indexed."

    # Sample first page of each unique file for the summary
    results = collection.get(include=["documents", "metadatas"])
    files_seen = {}
    for doc, meta in zip(results["documents"], results["metadatas"]):
        fname = meta["file"]
        if fname not in files_seen and meta["page"] == "1":
            files_seen[fname] = doc[:400]

    summary_parts = [f"**{fname}** (first page excerpt):\n{excerpt}"
                     for fname, excerpt in files_seen.items()]
    return "\n\n".join(summary_parts) if summary_parts else "No document content found."


# ── LangGraph graph ────────────────────────────────────────────────────────────

TOOLS = [search_documents, summarize_document]
SYSTEM_PROMPT = """You are a clinical research assistant with access to indexed clinical trial documents.

When answering questions:
- Use search_documents to find specific data, outcomes, or protocol details
- Use summarize_document when asked what documents are available
- Always cite the file name and page number when referencing document content
- If the answer isn't in the documents, say so clearly — do not fabricate data
- Be precise and use clinical terminology appropriately"""


def build_agent(api_key: str):
    """
    Build and compile the LangGraph agent graph.

    Graph structure:
        [START] → agent_node → (tool_call?) → tool_node → agent_node → ... → [END]

    The agent_node runs the LLM. If it calls a tool, tool_node executes it
    and loops back. If it returns a plain message, we route to END.
    """
    global _current_api_key
    _current_api_key = api_key

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        api_key=api_key,
        temperature=0.1,
    ).bind_tools(TOOLS)

    tool_node = ToolNode(TOOLS)

    def agent_node(state: AgentState):
        """Call the LLM with the current message history."""
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        response = llm.invoke(messages)
        return {"messages": [response]}

    def should_continue(state: AgentState):
        """Route: if last message has tool calls → tools, else → END."""
        last = state["messages"][-1]
        if hasattr(last, "tool_calls") and last.tool_calls:
            return "tools"
        return END

    # ── Build the graph ────────────────────────────────────────────────────────
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")  # after tool execution, loop back to agent

    return graph.compile()


def run_agent(question: str, api_key: str) -> dict:
    """
    Run a single question through the agent. Returns the final answer + tool trace.
    """
    agent = build_agent(api_key)
    result = agent.invoke({"messages": [HumanMessage(content=question)]})

    # Extract final answer (last message)
    final = result["messages"][-1].content

    # Build tool call trace for transparency
    trace = []
    for msg in result["messages"]:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                trace.append({"tool": tc["name"], "input": tc["args"]})

    return {"answer": final, "tool_trace": trace, "steps": len(result["messages"])}
