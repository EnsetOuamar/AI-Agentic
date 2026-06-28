"""
config.py
=========
Configuration centralisée du système Agentic RAG.
Toutes les constantes et paramètres sont définis ici.
"""

import os
from dotenv import load_dotenv

# Charger les variables d'environnement depuis .env
load_dotenv()

# ─────────────────────────────────────────────
# LLM Configuration (Groq)
# ─────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
LLM_TEMPERATURE = 0.0          # 0 = déterministe, plus reproductible
LLM_MAX_TOKENS = 1024

# ─────────────────────────────────────────────
# Embeddings Configuration (HuggingFace, local)
# ─────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # 384 dimensions, rapide et précis
EMBEDDING_DEVICE = "cpu"                # "cuda" si GPU disponible

# ─────────────────────────────────────────────
# Vector Store Configuration (ChromaDB)
# ─────────────────────────────────────────────
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
CHROMA_COLLECTION_NAME = "informatique_docs"
RETRIEVER_K = 4                         # Nombre de documents récupérés

# ─────────────────────────────────────────────
# Document Processing
# ─────────────────────────────────────────────
DOCS_DIR = os.getenv("DOCS_DIR", "./docs")
CHUNK_SIZE = 500                        # Taille de chaque chunk en caractères
CHUNK_OVERLAP = 50                      # Chevauchement entre chunks

# ─────────────────────────────────────────────
# Agent Configuration
# ─────────────────────────────────────────────
MAX_ITERATIONS = 5                      # Nombre max d'itérations de l'agent
RELEVANCE_THRESHOLD = 0.5              # Seuil de pertinence des documents

# ─────────────────────────────────────────────
# Evaluation Configuration
# ─────────────────────────────────────────────
EVAL_OUTPUT_DIR = "./outputs"
