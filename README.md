rag_project/
├── src/
│   ├── rag_pipeline.py          # Code principal RAG
│   ├── document_loader.py       # Chargement et découpage des documents
│   ├── vector_store.py          # Indexation FAISS
│   ├── qa_engine.py             # Chaîne de question/réponse
│   └── config.py                # Chemins, paramètres (API, chunks, etc.)
├── data/
│   └── docs/                    # Dossiers des documents PDF, DOCX…
├── .env                         # Variables d’environnement (clé OpenAI)
├── app.py                       # interface streamlit
├── README.md                    # Documentation du projet
└── requirements.txt             # Librairies à installer


