# RAG Pipeline — AI Research Paper Q&A

A production-style Retrieval-Augmented Generation (RAG) pipeline that answers questions 
about AI research papers using LangChain, ChromaDB, HuggingFace Embeddings, and Groq LLM.

---

## What This Project Does

Loads 3 landmark AI research papers from the web, chunks and embeds them into a local 
vector database, and answers natural language questions by retrieving relevant context 
and passing it to an LLM — no hallucination, grounded answers only.

**Papers used:**
- Attention is All You Need (Transformers)
- RAG — Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks
- LLaMA 2

---

## Architecture & Flow
PDFs (via URL)
↓
PyPDFLoader → raw text pages
↓
RecursiveCharacterTextSplitter → 500-char chunks, 50-char overlap
↓
HuggingFace Embeddings (all-MiniLM-L6-v2) → vectors
↓
ChromaDB → stores and indexes vectors locally
↓
User Question → also embedded → vector similarity search → top-k chunks retrieved
↓
create_stuff_documents_chain → chunks + question stuffed into prompt
↓
Groq LLM (LLaMA 3.3 70b) → generates grounded answer
---

## Tech Stack & Why Each Tool

| Tool | Why |
|---|---|
| LangChain (LCEL) | Orchestrates the pipeline — connects retriever, prompt, LLM |
| ChromaDB | Local vector database — stores embeddings, does similarity search |
| HuggingFace all-MiniLM-L6-v2 | Free, fast, local embedding model — no API cost |
| Groq + LLaMA 3.3 70b | Free LLM API with very fast inference |
| PyPDFLoader + PyMuPDF | Reliable PDF text extraction on Windows |
| RecursiveCharacterTextSplitter | Splits on natural boundaries (paragraphs → sentences → words) |

---

## Key Concepts

**Chunking:** LLMs can't read 100-page PDFs at once. We split into 500-character 
chunks so the LLM only receives relevant pieces.

**Embeddings:** Each chunk is converted into a vector (list of numbers) that captures 
its meaning. Similar meaning = similar vectors.

**Vector Similarity Search:** When you ask a question, it's also embedded. ChromaDB 
finds the chunks whose vectors are closest to your question vector — not keyword 
matching, but meaning matching.

**Stuffing:** `create_stuff_documents_chain` literally "stuffs" the retrieved chunks 
into the prompt alongside the question. Simple and effective for small k values.

**k parameter:** Controls how many chunks are retrieved. k=4 means top 4 most 
relevant chunks. Higher k = more context but slower and noisier.

---

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/rag-pipeline.git
cd rag-pipeline

# 2. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your Groq API key
# Create a .env file:
# GROQ_API_KEY=your_key_here

# 5. Run
python rag_pipeline.py
```

---

## Debugging Lessons Learned

**1. Windows file lock error (PermissionError WinError 32)**
- Problem: PyPDFLoader kept a file handle open. Windows won't delete open files.
- Fix: `del loader` before `os.unlink()` to explicitly release the handle.
- Lesson: Linux/Mac tutorials often miss this — always test on your actual OS.

**2. LangChain deprecation — old vs new chains**
- Problem: `RetrievalQA.from_chain_type()` no longer works in modern LangChain.
- Fix: Switched to LCEL pattern — `create_retrieval_chain()` + `create_stuff_documents_chain()`
- Lesson: LangChain moves fast. Always check the version and use LCEL pattern going forward.

**3. Input/output key changes**
- Old: `chain.invoke({"query": ...})` → `result["result"]`
- New: `chain.invoke({"input": ...})` → `result["answer"]`, `result["context"]`

---

## Interview Q&A

**Q: Walk me through your RAG pipeline.**

"I load PDFs from URLs using PyPDFLoader, split them into 500-character chunks using 
RecursiveCharacterTextSplitter, and embed each chunk using HuggingFace's all-MiniLM-L6-v2 
model. These vectors are stored in ChromaDB. At query time, the user's question is also 
embedded, and ChromaDB performs vector similarity search to retrieve the top-k most 
relevant chunks. Those chunks are stuffed into a prompt alongside the question and sent 
to Groq's LLaMA model, which generates a grounded answer."

---

**Q: Why RAG instead of just asking the LLM directly?**

"LLMs have a knowledge cutoff and can hallucinate. RAG grounds the answer in real 
documents — the LLM can only answer from what was retrieved. It also lets you update 
the knowledge base without retraining the model."

---

**Q: What is an embedding?**

"A vector — a list of numbers — that represents the meaning of a piece of text. 
The embedding model is trained so that similar meanings produce similar vectors. 
This is what allows semantic search rather than keyword matching."

---

**Q: What is ChromaDB and why did you use it?**

"ChromaDB is a local vector database. It stores embeddings and performs fast similarity 
search. I used it because it runs locally with no setup — no cloud account needed. 
In production you'd use something like Pinecone or Weaviate for scale."

---

**Q: What is chunk size and overlap? Why does it matter?**

"Chunk size controls how much text each piece contains. Too large — the LLM gets 
irrelevant noise. Too small — you lose context. Overlap ensures that sentences split 
across chunk boundaries don't lose meaning. I used 500 chars with 50 overlap as a 
starting point — it's a parameter worth tuning per use case."

---

**Q: What debugging did you do on this project?**

"Two issues. First, a Windows file lock error — PyPDFLoader kept a file handle open 
and Windows wouldn't let me delete the temp file. Fixed by explicitly deleting the 
loader object before calling os.unlink(). Second, LangChain had deprecated 
RetrievalQA.from_chain_type — I migrated to the modern LCEL pattern using 
create_retrieval_chain and create_stuff_documents_chain."

---

**Q: What is the difference between ChromaDB and FAISS?**

"Both are vector stores for similarity search. ChromaDB is a full database — it 
persists to disk, has metadata filtering, and is easier to set up. FAISS is a 
Facebook library — extremely fast and memory-efficient, but purely in-memory by 
default and lower level. For a local project ChromaDB is simpler. For high-performance 
production search, FAISS is often preferred."

---

**Q: What would you improve in this pipeline?**

"Several things — add metadata filtering so I can search by paper title, implement 
reranking to improve retrieval quality, add a conversational memory so follow-up 
questions work, and evaluate retrieval quality using RAGAS metrics."

---

## What I'd Build Next

- Add conversational memory (multi-turn Q&A)
- Metadata filtering by paper title
- Reranking with a cross-encoder
- RAGAS evaluation for retrieval quality
- Swap ChromaDB for Pinecone for cloud deployment
