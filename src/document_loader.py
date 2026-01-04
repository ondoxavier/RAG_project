# import os
# from langchain.document_loaders import PyPDFLoader
# from langchain.text_splitter import CharacterTextSplitter
# from src.config import DATA_PATH, CHUNK_SIZE, CHUNK_OVERLAP

# def load_documents():
#     """
#     Charge tous les fichiers PDF du dossier data/docs/ en tant que documents bruts.
#     """
#     docs = []
#     for file in os.listdir(DATA_PATH):
#         if file.endswith(".pdf"):
#             loader = PyPDFLoader(os.path.join(DATA_PATH, file))
#             docs.extend(loader.load())
#     return docs

# def split_documents(docs):
#     """
#     Découpe les documents en morceaux de texte pour faciliter la recherche sémantique.
#     """
#     splitter = CharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
#     return splitter.split_documents(docs)



# V2

import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from src.config import CHUNK_SIZE, CHUNK_OVERLAP

def load_documents(data_path: str):
    docs = []
    for fn in os.listdir(data_path):
        if fn.lower().endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(data_path, fn))
            pages = loader.load()  # metadata: {"source": "...", "page": 0-based}
            docs.extend(pages)
    return docs

def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_documents(docs)

    # ✅ Normaliser metadata pour sources/citations
    for c in chunks:
        src = c.metadata.get("source", "")
        c.metadata["file"] = os.path.basename(src) if src else "unknown"
        # PyPDFLoader donne souvent page 0-based → on passe en 1-based
        if "page" in c.metadata and c.metadata["page"] is not None:
            c.metadata["page"] = int(c.metadata["page"]) + 1
        else:
            c.metadata["page"] = -1

    return chunks
