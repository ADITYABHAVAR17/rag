"""
Agentic RAG with LangGraph (PDF + Persistent Local Embeddings)
--------------------------------------------------------------
- Uses Ollama for embeddings (local)
- Uses Chroma for persistent vector storage
- Avoids re-embedding on every run
"""

# =========================
# Imports
# =========================
import os
from typing import Literal

from pydantic import BaseModel, Field

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition


# =========================
# CONFIG
# =========================
PDF_DIR = "./pdfs"                 # Folder containing PDFs
CHROMA_DIR = "./chroma_store"      # Persistent vector DB
EMBED_MODEL = "nomic-embed-text"   # Ollama embedding model

# =========================
# 1. Load PDFs
# =========================
def load_pdfs(pdf_dir: str):
    docs = []
    for file in os.listdir(pdf_dir):
        if file.lower().endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(pdf_dir, file))
            docs.extend(loader.load())
    return docs


# =========================
# 2. Vector Store (Persistent)
# =========================
embedding = OllamaEmbeddings(model=EMBED_MODEL)

if os.path.exists(CHROMA_DIR):
    print("✅ Loading existing vector store (no re-embedding)")
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embedding,
    )
else:
    print("⚡ Creating vector store and embedding PDFs (one-time)")
    raw_docs = load_pdfs(PDF_DIR)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(raw_docs)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory=CHROMA_DIR,
    )

    vectorstore.persist()
    print(f"✅ Embedded {len(chunks)} chunks and saved to disk")

retriever = vectorstore.as_retriever()


# =========================
# 3. Retriever Tool
# =========================
@tool
def retrieve_docs(query: str) -> str:
    """Retrieve relevant PDF content."""
    docs = retriever.invoke(query)
    return "\n\n".join(d.page_content for d in docs)


# =========================
# 4. Models (LLM)
# =========================
llm = init_chat_model("gpt-4.1", temperature=0)
grader_llm = init_chat_model("gpt-4.1", temperature=0)


# =========================
# 5. Nodes
# =========================
def generate_query_or_respond(state: MessagesState):
    response = llm.bind_tools([retrieve_docs]).invoke(state["messages"])
    return {"messages": [response]}


GRADE_PROMPT = """
You are grading whether the retrieved context is relevant.

Context:
{context}

Question:
{question}

Answer only: yes or no.
"""


class GradeDocuments(BaseModel):
    binary_score: str = Field(description="yes or no")


def grade_documents(
    state: MessagesState,
) -> Literal["generate_answer", "rewrite_question"]:
    question = state["messages"][0].content
    context = state["messages"][-1].content

    prompt = GRADE_PROMPT.format(question=question, context=context)

    result = grader_llm.with_structured_output(GradeDocuments).invoke(
        [{"role": "user", "content": prompt}]
    )

    return "generate_answer" if result.binary_score == "yes" else "rewrite_question"


def rewrite_question(state: MessagesState):
    question = state["messages"][0].content
    response = llm.invoke(
        [{"role": "user", "content": f"Rewrite this question better:\n{question}"}]
    )
    return {"messages": [HumanMessage(content=response.content)]}


def generate_answer(state: MessagesState):
    question = state["messages"][0].content
    context = state["messages"][-1].content

    prompt = f"""
Answer the question using the context.
Max 3 sentences.

Question:
{question}

Context:
{context}
"""
    response = llm.invoke([{"role": "user", "content": prompt}])
    return {"messages": [response]}


# =========================
# 6. Build Graph
# =========================
workflow = StateGraph(MessagesState)

workflow.add_node(generate_query_or_respond)
workflow.add_node("retrieve", ToolNode([retrieve_docs]))
workflow.add_node(rewrite_question)
workflow.add_node(generate_answer)

workflow.add_edge(START, "generate_query_or_respond")

workflow.add_conditional_edges(
    "generate_query_or_respond",
    tools_condition,
    {"tools": "retrieve", END: END},
)

workflow.add_conditional_edges("retrieve", grade_documents)

workflow.add_edge("rewrite_question", "generate_query_or_respond")
workflow.add_edge("generate_answer", END)

graph = workflow.compile()


# =========================
# 7. Run
# =========================
if __name__ == "__main__":
    query = "What does the document say about reward hacking?"

    for step in graph.stream(
        {"messages": [{"role": "user", "content": query}]}
    ):
        for node, output in step.items():
            print(f"\n--- Node: {node} ---")
            output["messages"][-1].pretty_print()
