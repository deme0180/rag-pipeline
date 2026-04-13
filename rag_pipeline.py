import os
import requests
import tempfile
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# Use modern HuggingFaceEmbeddings (BGE works here too)
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
#editted imports from Gemini below
from langchain_classic.chains import retrieval_qa
# from langchain_classic.chains import retrieval
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain #Added _classic
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

#  1. PDF Sources (fetched from WEB, no local storage needed)
PDF_URLS = [
    "https://arxiv.org/pdf/1706.03762",  # Attention is all you need
    "https://arxiv.org/pdf/2005.11401",  # RAG original paper
    "https://arxiv.org/pdf/2307.09288"   # LLaMA 2 paper
]

def load_pdfs_from_urls(urls):
    docs = []
    for url in urls:
        print(f"Fetching:{url}")
        response = requests.get(url)

        # Use a context manager to handle the temp file creation
        with tempfile.NamedTemporaryFile(delete=False, suffix= ".pdf") as f:
            f.write(response.content)
            tmp_path = f.name

        try:
            # 1. Load the PDF while the file is definitely closed from writing
            loader = PyPDFLoader(tmp_path)
            loaded = loader.load()
            docs.extend(loaded)
            # 2. Explicitly clear the loader reference to help release the file handle
            del loader

        finally:
            # 3. Move the unlink (delete) OUTSIDE the 'with' block and into a 'finally'
            # This ensures the file is closed before Windows tries to delete it
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        print(f"Total pages loaded: {len(docs)}")
    return docs

# ── 2. CHUNK ──
def chunk_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500,
        chunk_overlap = 50
    )
    chunks = splitter.split_documents(docs)
    print(f"Total Chunks: {len(chunks)}")
    return chunks

# ── 3. EMBED + STORE IN CHROMADB ──
def build_vectorstore(chunks):
    print("Building embeddings (this takes 1-2 mins first time)...")
    embeddings = HuggingFaceBgeEmbeddings(model_name = "all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(
        documents= chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    print("Vectorstore ready.")
    return vectorstore

# ── 4. BUILD RAG CHAIN ──
# error from Claude
# def build_rag_chain(vectorstore):
#     llm = ChatGroq(
#         model = "llama-3.3-70b-versatile",
#         api_key=os.getenv("GROQ_API_KEY")
#     )
#     retriever = vectorstore.as_retriever(search_kwargs = {"k": 4})
#     chain = retrieval_qa_chain.from_chain_type(
#         llm = llm,
#         retriever = retriever,
#         return_source_documents = True
#     )
#     return chain

def build_rag_chain(vectorstore):
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY")
    )

    # Define a system prompt for the modern chain...from GEMINI
    system_prompt = (
        "Use the given context to answer the question. "
        "If you don't know the answer, say you don't know. "
        "Context: {context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"), # Note: New chains use "input", not "query"
    ])

    # retriever from claude did not work, version error or old module
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    # 1. Create the chain that combines the docs (QA logic)
    # This now comes from langchain_classic.chains.combine_documents
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    # 2. Create the final retrieval chain linking retriever and QA logic
    # This now comes from langchain_classic.chains
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    # # 1. Use the 'RetrievalQA' class name here, not the module name
    # chain = retrieval_qa.from_chain_type(
    #     llm=llm,
    #     retriever=retriever,
    #     return_source_documents=True,
    #     chain_type="stuff" # 2. Explicitly add the chain_type (usually 'stuff')
    # )
    return rag_chain

# ── 5. ASK QUESTIONS ──
#since using modern chain retrieval, need to correct syntax for ask section as well:

def ask(chain, question):
    print(f"\nQ: {question}")
    
    # CHANGE: Use "input" instead of "query"
    result = chain.invoke({"input": question})
    
    # CHANGE: Modern chains return "answer" and "context"
    print(f"A: {result['answer']}")
    print(f"\nSources used: {len(result['context'])} chunks")
    
# def ask(chain, question):
#     print(f"\nQ: {question}")
#     result = chain.invoke({"query": question})
#     print(f"A: {result['result']}")
#     print(f"\nSources used: {len(result['source_documents'])} chunks")

# ── MAIN ──
if __name__ == "__main__":
    docs = load_pdfs_from_urls(PDF_URLS)
    chunks = chunk_documents(docs)
    vectorstore = build_vectorstore(chunks)
    chain = build_rag_chain(vectorstore)

    ask(chain, "What is the attention mechanism?")
    ask(chain, "How does RAG retrieve documents?")
    ask(chain, "What are the key differences between RAG and fine-tuning?")