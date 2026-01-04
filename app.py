# import streamlit as st
# import os
# from src.document_loader import load_documents, split_documents
# from src.vector_store import build_vector_store
# from src.qa_engine import build_qa_chain, ask_question
# from src.config import DATA_PATH

# # 🔧 Configuration de l'application
# st.set_page_config(page_title="🧠 Assistant RAG - Chatbot PDF", layout="centered")

# # 💠 Titre de l'application
# st.markdown("""
#     <h2 style='text-align: center;'>🧠 Assistant Intelligent RAG</h2>
#     <p style='text-align: center; color:gray;'>Posez vos questions à partir de documents PDF internes</p>
# """, unsafe_allow_html=True)

# # 📁 Étape 1 : Upload des fichiers PDF
# with st.expander("📂 Uploader vos documents PDF"):
#     uploaded_files = st.file_uploader(
#         "Ajoutez vos fichiers ici", type="pdf", accept_multiple_files=True
#     )
#     if uploaded_files:
#         for file in uploaded_files:
#             with open(os.path.join(DATA_PATH, file.name), "wb") as f:
#                 f.write(file.read())
#         st.success("✅ Fichiers enregistrés dans 'data/docs'.")

# # 🧠 Étape 2 : Indexation et préparation du chatbot
# if st.button("⚙️ Lancer l’indexation et activer le Chatbot"):
#     with st.spinner("⏳ Chargement et indexation des documents..."):
#         docs = load_documents()
#         chunks = split_documents(docs)
#         vector_store = build_vector_store(chunks)
#         qa_chain = build_qa_chain(vector_store)
#         st.session_state.qa_chain = qa_chain
#         st.session_state.chat_history = []

# # 💬 Étape 3 : Interface de chat conversationnel
# if "qa_chain" in st.session_state:

#     st.markdown("---")
#     st.markdown("### 💬 Discussion avec l'assistant")

#     # Affichage de l'historique du chat
#     for role, msg in st.session_state.chat_history:
#         if role == "user":
#             st.markdown(f"""
#                 <div style='
#                     background:#f0f0f0;
#                     padding:10px;
#                     border-radius:8px;
#                     margin-bottom:5px;
#                     color:black;
#                 '>
#                     <b>👤 Vous :</b><br>{msg}
#                 </div>
#             """, unsafe_allow_html=True)
#         else:
#             st.markdown(f"""
#                 <div style='
#                     background:#e6f2ff;
#                     padding:10px;
#                     border-radius:8px;
#                     margin-bottom:10px;
#                     color:#004085;
#                 '>
#                     <b>🤖 Assistant :</b><br>{msg}
#                 </div>
#             """, unsafe_allow_html=True)

#     # Saisie de la question utilisateur (formulaire avec validation)
#     with st.form("chat_form", clear_on_submit=True):
#         user_input = st.text_input("Posez votre question :", "")
#         submitted = st.form_submit_button("Envoyer")

#     # Traitement de la question
#     if submitted and user_input:
#         with st.spinner("✍️ Rédaction de la réponse..."):
#             answer = ask_question(st.session_state.qa_chain, user_input)
#             st.session_state.chat_history.append(("user", user_input))
#             st.session_state.chat_history.append(("assistant", answer))


#V2
import os
import base64
import tempfile
import streamlit as st

from src.config import DATA_PATH, INDEX_PATH, TOP_K, FETCH_K, USE_RERANK, RERANK_MODEL
from src.document_loader import load_documents, split_documents
from src.vector_store import build_or_load_vector_store
from src.qa_engine import build_retriever, ask_question_openai
from src.rag_pipeline import init_rag
from src.pdf_highlighter import highlight_snippet_to_png

# 🔧 Configuration de l'app
st.set_page_config(page_title="🧠 RAG Assistant V2", layout="wide")

# ===== Header
st.markdown(
    """
    <h2 style='text-align:center;'>🧠 Assistant Intelligent RAG — V2</h2>
    <p style='text-align:center;color:gray;'>
        Chat multi-tours • citations • sources • surlignage PDF • cache FAISS
    </p>
    """,
    unsafe_allow_html=True
)

# ===== Session init
if "ready" not in st.session_state:
    st.session_state.ready = False
if "history" not in st.session_state:
    st.session_state.history = []
if "retriever" not in st.session_state:
    st.session_state.retriever = None

# ===== Sidebar actions
with st.sidebar:
    st.subheader("⚙️ Paramètres")
    st.write(f"TOP_K={TOP_K} | FETCH_K={FETCH_K}")
    st.write(f"RERANK={USE_RERANK} | model={RERANK_MODEL}")

    force_rebuild = st.checkbox("Forcer la réindexation", value=False)
    show_all_pdfs = st.checkbox("Afficher tous les PDF après réponse", value=False)

# ===== Upload PDFs
with st.expander("📂 Uploader vos documents PDF"):
    uploaded_files = st.file_uploader("Ajoutez vos fichiers ici", type="pdf", accept_multiple_files=True)
    if uploaded_files:
        os.makedirs(DATA_PATH, exist_ok=True)
        for f in uploaded_files:
            with open(os.path.join(DATA_PATH, f.name), "wb") as out:
                out.write(f.read())
        st.success("✅ PDFs ajoutés dans data/docs.")

# ===== Build / Load RAG
col1, col2 = st.columns([1, 1])

with col1:
    if st.button("⚙️ Activer / (Re)charger le RAG", use_container_width=True):
        with st.spinner("Initialisation RAG + index FAISS..."):
            # ✅ Embeddings uniquement (HF) - Option A
            embeddings = init_rag()

            docs = load_documents(DATA_PATH)
            chunks = split_documents(docs)

            vs = build_or_load_vector_store(
                chunks=chunks,
                embeddings=embeddings,
                docs_path=DATA_PATH,
                index_path=INDEX_PATH,
                force_rebuild=force_rebuild
            )

            retriever = build_retriever(vs, top_k=TOP_K, fetch_k=FETCH_K)
            st.session_state.retriever = retriever
            st.session_state.ready = True
            st.session_state.history = []

        st.success("✅ Assistant prêt ! Vous pouvez poser vos questions.")

with col2:
    if st.button("🧹 Réinitialiser la conversation", use_container_width=True):
        st.session_state.history = []
        st.success("Conversation réinitialisée.")

# ===== Stop if not ready
st.markdown("---")
st.markdown("### 💬 Discussion")

if not st.session_state.ready or st.session_state.retriever is None:
    st.info("Clique d'abord sur **Activer / (Re)charger le RAG**.")
    st.stop()

# ===== Display history (noir / bleu)
for role, msg in st.session_state.history:
    if role == "user":
        st.markdown(
            f"""
            <div style='background:#f0f0f0;padding:10px;border-radius:8px;margin:6px 0;color:black;'>
                <b>👤 Vous :</b><br>{msg}
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"""
            <div style='background:#e6f2ff;padding:10px;border-radius:8px;margin:6px 0;color:#004085;'>
                <b>🤖 Assistant :</b><br>{msg}
            </div>
            """,
            unsafe_allow_html=True
        )

# ===== Chat input
with st.form("chat_form", clear_on_submit=True):
    user_input = st.text_input("Posez votre question :")
    submitted = st.form_submit_button("Envoyer")

# ===== Handle question
if submitted and user_input:
    with st.spinner("🔎 Recherche + génération..."):
        answer, source_docs = ask_question_openai(
            retriever=st.session_state.retriever,
            question=user_input,
            use_rerank=USE_RERANK,
            rerank_model=RERANK_MODEL,
            top_k=TOP_K
        )

    # Sauvegarder dans l'historique
    st.session_state.history.append(("user", user_input))
    st.session_state.history.append(("assistant", answer))

    # ===== Sources + Preview + Highlight
    st.markdown("#### 🟨 Sources utilisées (avec surlignage)")

    for i, d in enumerate(source_docs, 1):
        meta = d.metadata or {}
        file_ = meta.get("file", "unknown")
        page_ = int(meta.get("page", -1)) if meta.get("page") is not None else -1
        snippet = d.page_content.strip()

        st.markdown(f"**Source {i}** — `{file_}` — page **{page_}**")
        st.info(snippet[:900] + ("..." if len(snippet) > 900 else ""))

        pdf_path = os.path.join(DATA_PATH, file_)

        if os.path.exists(pdf_path) and page_ > 0:
            # 1) Highlight image
            with tempfile.TemporaryDirectory() as td:
                out_png = os.path.join(td, f"hl_{i}.png")
                found = highlight_snippet_to_png(pdf_path, page_, snippet, out_png)

                if os.path.exists(out_png):
                    caption = (
                        f"{file_} — page {page_} "
                        + ("(surlignage trouvé)" if found else "(surlignage approx/non trouvé)")
                    )
                    st.image(out_png, caption=caption, use_column_width=True)

            # 2) Optional PDF inline
            with st.expander(f"📄 Voir le PDF complet — {file_}", expanded=False):
                with open(pdf_path, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("utf-8")
                st.markdown(
                    f"<iframe src='data:application/pdf;base64,{b64}' width='100%' height='550px'></iframe>",
                    unsafe_allow_html=True
                )

    # Option: afficher tous les PDFs après réponse
    if show_all_pdfs:
        st.markdown("#### 📚 Tous les PDF du dossier data/docs")
        for fn in sorted(os.listdir(DATA_PATH)):
            if fn.lower().endswith(".pdf"):
                st.markdown(f"**{fn}**")
                pdf_path = os.path.join(DATA_PATH, fn)
                with open(pdf_path, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("utf-8")
                st.markdown(
                    f"<iframe src='data:application/pdf;base64,{b64}' width='100%' height='450px'></iframe>",
                    unsafe_allow_html=True
                )

    # Refresh (si supporté)
    if hasattr(st, "rerun"):
        st.rerun()
