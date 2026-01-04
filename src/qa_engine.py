
# from langchain.chat_models import ChatOpenAI
# from langchain.chains import RetrievalQA
# from src.config import OPENAI_API_KEY

# def build_qa_chain(vector_store):
#     """
#     Crée la chaîne de question/réponse en combinant GPT et le moteur de recherche.
#     """
#     retriever = vector_store.as_retriever()
#     llm = ChatOpenAI(openai_api_key=OPENAI_API_KEY, temperature=0)
#     return RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# def ask_question(chain, question):
#     """
#     Pose une question et retourne la réponse générée.
#     """
#     return chain.run(question)


# V2
from typing import List, Tuple

from openai import OpenAI
from langchain.schema import Document

from src.config import (
    OPENAI_API_KEY,
    LLM_MODEL,
    TOP_K,
    FETCH_K,
    USE_RERANK,
    RERANK_MODEL
)

# =====================================================
# 🔁 Retriever builder
# =====================================================
def build_retriever(vector_store, top_k: int = TOP_K, fetch_k: int = FETCH_K):
    """
    Retriever FAISS
    - fetch_k: nb de candidats initiaux
    - top_k: nb final (avant rerank)
    """
    return vector_store.as_retriever(
        search_type="mmr",  # ✅ mieux que similarity brute
        search_kwargs={"k": top_k, "fetch_k": fetch_k}
    )

# =====================================================
# 🔥 Reranking local (CrossEncoder)
# =====================================================
def rerank_documents_local(
    query: str,
    docs: List[Document],
    model_name: str,
    top_n: int
) -> List[Document]:
    """
    Rerank 100% local avec sentence-transformers CrossEncoder.
    """
    from sentence_transformers import CrossEncoder

    if not docs:
        return []

    ce = CrossEncoder(model_name)
    pairs = [(query, d.page_content) for d in docs]
    scores = ce.predict(pairs)

    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [d for _, d in ranked[:top_n]]

# =====================================================
# 🧠 Prompt builder
# =====================================================
def build_prompt(question: str, context_docs: List[Document]) -> str:
    blocks = []
    for i, d in enumerate(context_docs, 1):
        meta = d.metadata or {}
        file_ = meta.get("file", "unknown")
        page_ = meta.get("page", "N/A")
        content = d.page_content.strip()

        blocks.append(
            f"[SOURCE {i}] (file={file_}, page={page_})\n{content}"
        )

    context = "\n\n".join(blocks)

    prompt = f"""
Tu es un assistant RAG spécialisé dans l'analyse de documents internes.
Règles strictes:
- Réponds UNIQUEMENT avec les informations présentes dans les SOURCES.
- Si l'info n'est pas dans les sources, réponds: "Je ne trouve pas l'information dans les documents fournis."
- Sois clair, factuel, et concis.
- Termine par des citations format: [file p.page].

QUESTION:
{question}

SOURCES:
{context}

RÉPONSE:
"""
    return prompt.strip()

# =====================================================
# 🤖 OpenAI call (SDK officiel) — Option A
# =====================================================
def call_openai(prompt: str) -> str:
    client = OpenAI(api_key=OPENAI_API_KEY)

    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "Tu es un assistant RAG. Réponds uniquement à partir des sources."},
            {"role": "user", "content": prompt},
        ],
        temperature=0
    )
    return resp.choices[0].message.content.strip()

# =====================================================
# ✅ Main QA function
# =====================================================
def ask_question_openai(
    retriever,
    question: str,
    use_rerank: bool = USE_RERANK,
    rerank_model: str = RERANK_MODEL,
    top_k: int = TOP_K
) -> Tuple[str, List[Document]]:
    """
    Pipeline:
    1) Retrieve (MMR)
    2) (Optional) Rerank local
    3) Answer with OpenAI official SDK
    Returns: answer, source_docs
    """
    # 1) Retrieve
    docs = retriever.get_relevant_documents(question)

    if not docs:
        return "Je ne trouve pas d'information dans les documents fournis.", []

    # 2) Optional local rerank
    if use_rerank:
        try:
            docs = rerank_documents_local(question, docs, model_name=rerank_model, top_n=top_k)
        except Exception as e:
            # Si rerank plante, on continue sans rerank
            print(f"⚠️ Rerank désactivé (erreur): {e}")
            docs = docs[:top_k]
    else:
        docs = docs[:top_k]

    # 3) Prompt + LLM
    prompt = build_prompt(question, docs)
    answer = call_openai(prompt)

    return answer, docs
