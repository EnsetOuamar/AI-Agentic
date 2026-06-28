"""
vectorstore.py
==============
Module de construction de la base documentaire vectorielle.
Responsabilités :
  1. Chargement des documents depuis le répertoire /docs
  2. Découpage en chunks (RecursiveCharacterTextSplitter)
  3. Vectorisation avec HuggingFace Embeddings (local, gratuit)
  4. Stockage et persistance dans ChromaDB
"""

import os
from typing import List

from langchain_community.document_loaders import TextLoader, DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from config import (
    DOCS_DIR, CHUNK_SIZE, CHUNK_OVERLAP,
    EMBEDDING_MODEL, EMBEDDING_DEVICE,
    CHROMA_PERSIST_DIR, CHROMA_COLLECTION_NAME,
    RETRIEVER_K
)


# ─────────────────────────────────────────────
# 1. Initialisation des embeddings
# ─────────────────────────────────────────────

def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Retourne le modèle d'embeddings HuggingFace.
    Le modèle all-MiniLM-L6-v2 produit des vecteurs de 384 dimensions.
    Il est téléchargé automatiquement au premier appel.
    """
    print(f"[Embeddings] Chargement du modèle : {EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": EMBEDDING_DEVICE},
        encode_kwargs={"normalize_embeddings": True}   # cosine similarity
    )
    return embeddings


# ─────────────────────────────────────────────
# 2. Chargement des documents
# ─────────────────────────────────────────────

def load_documents(docs_dir: str = DOCS_DIR) -> List[Document]:
    """
    Charge tous les fichiers .txt et .pdf depuis le répertoire docs/.
    Retourne une liste de Documents LangChain.
    """
    documents = []

    if not os.path.exists(docs_dir):
        raise FileNotFoundError(f"Répertoire introuvable : {docs_dir}")

    # Chargement des fichiers .txt
    for filename in os.listdir(docs_dir):
        filepath = os.path.join(docs_dir, filename)

        if filename.endswith(".txt"):
            print(f"[Loader] Chargement TXT : {filename}")
            loader = TextLoader(filepath, encoding="utf-8")
            documents.extend(loader.load())

        elif filename.endswith(".pdf"):
            print(f"[Loader] Chargement PDF : {filename}")
            loader = PyPDFLoader(filepath)
            documents.extend(loader.load())

    print(f"[Loader] Total documents chargés : {len(documents)}")
    return documents


# ─────────────────────────────────────────────
# 3. Découpage en chunks
# ─────────────────────────────────────────────

def split_documents(documents: List[Document]) -> List[Document]:
    """
    Découpe les documents en chunks de taille fixe avec chevauchement.
    Le chevauchement permet de ne pas perdre le contexte entre deux chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    print(f"[Splitter] Total chunks créés : {len(chunks)}")
    return chunks


# ─────────────────────────────────────────────
# 4. Construction / chargement du vectorstore
# ─────────────────────────────────────────────

def build_vectorstore(force_rebuild: bool = False) -> Chroma:
    """
    Construit ou charge la base vectorielle ChromaDB.
    
    - Si la base existe déjà et force_rebuild=False : charge depuis le disque
    - Sinon : crée la base en vectorisant tous les documents
    
    Args:
        force_rebuild: Si True, recrée la base même si elle existe déjà
    
    Returns:
        Instance Chroma prête à l'emploi
    """
    embeddings = get_embeddings()

    # Vérifier si la base existe déjà
    if os.path.exists(CHROMA_PERSIST_DIR) and not force_rebuild:
        print(f"[VectorStore] Chargement de la base existante : {CHROMA_PERSIST_DIR}")
        vectorstore = Chroma(
            collection_name=CHROMA_COLLECTION_NAME,
            persist_directory=CHROMA_PERSIST_DIR,
            embedding_function=embeddings
        )
        count = vectorstore._collection.count()
        print(f"[VectorStore] {count} chunks chargés depuis ChromaDB")
        return vectorstore

    # Créer la base depuis zéro
    print("[VectorStore] Construction de la base vectorielle...")
    documents = load_documents()
    chunks = split_documents(documents)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=CHROMA_COLLECTION_NAME,
        persist_directory=CHROMA_PERSIST_DIR
    )
    print(f"[VectorStore] Base créée avec {len(chunks)} chunks")
    return vectorstore


# ─────────────────────────────────────────────
# 5. Retriever
# ─────────────────────────────────────────────

def get_retriever(vectorstore: Chroma):
    """
    Retourne un retriever configuré pour récupérer les K documents
    les plus similaires à une requête.
    """
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": RETRIEVER_K}
    )
    return retriever


# ─────────────────────────────────────────────
# Test rapide
# ─────────────────────────────────────────────
if __name__ == "__main__":
    vs = build_vectorstore()
    retriever = get_retriever(vs)
    results = retriever.invoke("Qu'est-ce qu'un réseau de neurones ?")
    print(f"\n[Test] {len(results)} documents récupérés pour la requête test")
    for i, doc in enumerate(results):
        print(f"  Doc {i+1}: {doc.page_content[:100]}...")
