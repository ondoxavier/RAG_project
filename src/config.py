# import os
# from dotenv import load_dotenv

# # Charger les variables d’environnement (clé API)
# load_dotenv()

# # Répertoire des PDF
# DATA_PATH = "data/docs"

# # Clé API OpenAI
# OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# # Paramètres du découpage de texte
# CHUNK_SIZE = 1000
# CHUNK_OVERLAP = 150



import os
from dotenv import load_dotenv

load_dotenv()

# Paths
DATA_PATH = os.getenv("DATA_PATH", "data/docs")
INDEX_PATH = os.getenv("INDEX_PATH", "data/faiss_index")

# Chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# Providers
EMBEDDINGS_PROVIDER = os.getenv("EMBEDDINGS_PROVIDER", "openai").lower()
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()

# Models
EMBEDDINGS_MODEL = os.getenv("EMBEDDINGS_MODEL", "text-embedding-3-small")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

# Retrieval / rerank
TOP_K = int(os.getenv("TOP_K", "4"))
FETCH_K = int(os.getenv("FETCH_K", "20"))
USE_RERANK = os.getenv("USE_RERANK", "true").lower() == "true"
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

def validate_config():
    if EMBEDDINGS_PROVIDER == "openai" or LLM_PROVIDER == "openai":
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY manquante. Mets-la dans .env (ou passe en provider HF/local).")
