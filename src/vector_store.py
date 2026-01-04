# from langchain.embeddings import OpenAIEmbeddings
# from langchain.vectorstores import FAISS
# from src.config import OPENAI_API_KEY

# def build_vector_store(chunks):
#     """
#     Transforme les morceaux de documents en vecteurs (embeddings) et les indexe dans une base FAISS.
#     """
#     embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
#     return FAISS.from_documents(chunks, embeddings)

# V2

import os
import hashlib
import json
from typing import List
from langchain_community.vectorstores import FAISS
from langchain.schema import Document

def _fingerprint_docs(docs_path: str) -> str:
    """
    Empreinte simple: noms + tailles + mtime des PDFs.
    Suffisant pour décider si on rebuild l'index.
    """
    items = []
    for fn in sorted(os.listdir(docs_path)):
        if fn.lower().endswith(".pdf"):
            p = os.path.join(docs_path, fn)
            st = os.stat(p)
            items.append(f"{fn}|{st.st_size}|{int(st.st_mtime)}")
    raw = "||".join(items).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()

def build_or_load_vector_store(
    chunks: List[Document],
    embeddings,
    docs_path: str,
    index_path: str,
    force_rebuild: bool = False
):
    os.makedirs(index_path, exist_ok=True)
    meta_path = os.path.join(index_path, "index_meta.json")
    faiss_dir = os.path.join(index_path, "faiss_index")

    current_fp = _fingerprint_docs(docs_path)
    old_fp = None
    if os.path.exists(meta_path):
        try:
            old_fp = json.load(open(meta_path, "r", encoding="utf-8")).get("fingerprint")
        except Exception:
            old_fp = None

    can_load = os.path.isdir(faiss_dir) and os.path.exists(os.path.join(faiss_dir, "index.faiss"))

    if (not force_rebuild) and can_load and old_fp == current_fp:
        return FAISS.load_local(faiss_dir, embeddings, allow_dangerous_deserialization=True)

    # rebuild
    vs = FAISS.from_documents(chunks, embeddings)
    os.makedirs(faiss_dir, exist_ok=True)
    vs.save_local(faiss_dir)

    json.dump({"fingerprint": current_fp}, open(meta_path, "w", encoding="utf-8"), indent=2)
    return vs
