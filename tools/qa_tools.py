"""
Q&A tools:
  1. search_local_documents - RAG over everything in /data (pdf, docx, pptx, md, txt)
  2. search_web - Wikipedia first, DuckDuckGo as a second free fallback (no API key)

A small FAISS vector store (built with a free local HuggingFace embedding
model - no API key, downloads once from Hugging Face Hub) is built the first
time and cached on disk in /vector_store, then reused.
"""
import os
import glob
import concurrent.futures
from langchain_core.tools import tool
from config import DATA_DIR, VECTOR_STORE_DIR

WEB_SEARCH_TIMEOUT_SECONDS = 4

_VECTORSTORE = None  # lazy-loaded singleton


# ---------------------------------------------------------------------------
# Document loading
# ---------------------------------------------------------------------------

def _load_txt_or_md(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _load_pdf(path):
    from pypdf import PdfReader
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _load_docx(path):
    import docx
    doc = docx.Document(path)
    return "\n".join(p.text for p in doc.paragraphs)


def _load_pptx(path):
    from pptx import Presentation
    prs = Presentation(path)
    chunks = []
    for slide in prs.slides:
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                chunks.append(shape.text)
    return "\n".join(chunks)


_LOADERS = {
    ".txt": _load_txt_or_md,
    ".md": _load_txt_or_md,
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".pptx": _load_pptx,
}


def _load_all_documents():
    docs = []
    for path in glob.glob(os.path.join(DATA_DIR, "**", "*"), recursive=True):
        ext = os.path.splitext(path)[1].lower()
        loader = _LOADERS.get(ext)
        if not loader:
            continue
        try:
            text = loader(path)
        except Exception as e:
            print(f"[qa_tools] Skipping {path}: {e}")
            continue
        if text and text.strip():
            docs.append({"source": os.path.basename(path), "text": text})
    return docs


def _get_vectorstore():
    global _VECTORSTORE
    if _VECTORSTORE is not None:
        return _VECTORSTORE

    index_exists = os.path.exists(VECTOR_STORE_DIR)
    if index_exists:
        # The model was already downloaded when the index was first built, so
        # skip HuggingFaceEmbeddings' network check to the HF Hub on every
        # load - that unauthenticated check was what made every local-doc
        # lookup take 1-2+ minutes instead of being instant from cache.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_core.documents import Document

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    if index_exists:
        _VECTORSTORE = FAISS.load_local(
            VECTOR_STORE_DIR, embeddings, allow_dangerous_deserialization=True
        )
        return _VECTORSTORE

    raw_docs = _load_all_documents()
    if not raw_docs:
        return None

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    lc_docs = []
    for d in raw_docs:
        for chunk in splitter.split_text(d["text"]):
            lc_docs.append(Document(page_content=chunk, metadata={"source": d["source"]}))

    _VECTORSTORE = FAISS.from_documents(lc_docs, embeddings)
    os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
    _VECTORSTORE.save_local(VECTOR_STORE_DIR)
    return _VECTORSTORE


def rebuild_vectorstore():
    """Call this if you add/change files in /data - deletes the cached index."""
    import shutil
    global _VECTORSTORE
    _VECTORSTORE = None
    if os.path.exists(VECTOR_STORE_DIR):
        shutil.rmtree(VECTOR_STORE_DIR)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def make_qa_tools():
    @tool
    def search_local_documents(question: str) -> str:
        """Search the local /data folder (pdf, docx, pptx, md, txt files) for an
        answer to the question. ALWAYS try this tool first before search_web."""
        store = _get_vectorstore()
        if store is None:
            return "NO_LOCAL_DOCS: the data folder has no readable documents yet."
        results = store.similarity_search(question, k=4)
        if not results:
            return "NOT_FOUND: no relevant local content found."
        chunks = []
        for r in results:
            src = r.metadata.get("source", "unknown")
            chunks.append(f"[{src}]: {r.page_content}")
        return "Relevant local content:\n" + "\n---\n".join(chunks)

    @tool
    def search_web(question: str) -> str:
        """Search Wikipedia and, if needed, DuckDuckGo for a general-knowledge
        question. Use this ONLY if search_local_documents did not have the answer."""
        # Wikipedia/DuckDuckGo have no built-in timeout and can occasionally
        # hang for many seconds, so bound the whole lookup with a hard cutoff.
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = executor.submit(_search_web_impl, question)
        try:
            return future.result(timeout=WEB_SEARCH_TIMEOUT_SECONDS)
        except concurrent.futures.TimeoutError:
            return "Web search took too long and was skipped - answer using only what you already know, or say you don't know."
        finally:
            executor.shutdown(wait=False)

    return [search_local_documents, search_web]


def _search_web_impl(question: str) -> str:
    # Try Wikipedia first (free, no key)
    try:
        import wikipedia
        wikipedia.set_lang("en")
        summary = wikipedia.summary(question, sentences=3, auto_suggest=True)
        return f"From Wikipedia: {summary}"
    except Exception:
        pass

    # Fallback: DuckDuckGo instant answers (free, no key)
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(question, max_results=3))
        if results:
            snippets = [f"{r['title']}: {r['body']}" for r in results]
            return "From the web:\n" + "\n".join(snippets)
    except Exception as e:
        return f"Could not search the web right now ({e})."

    return "Sorry, I could not find an answer on Wikipedia or the web."
