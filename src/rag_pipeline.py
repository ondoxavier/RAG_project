from src.config import validate_config, EMBEDDINGS_PROVIDER

def get_embeddings():
    if EMBEDDINGS_PROVIDER == "hf":
        from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    raise RuntimeError("Mets EMBEDDINGS_PROVIDER=hf dans .env")

def init_rag():
    validate_config()
    return get_embeddings()

