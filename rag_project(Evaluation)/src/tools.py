"""
tools.py
========
Définition des outils disponibles pour l'agent Agentic RAG.
Chaque outil est une fonction Python décorée avec @tool de LangChain.

Outils disponibles :
  1. recherche_documents  : récupère des chunks depuis ChromaDB
  2. recherche_web        : effectue une recherche DuckDuckGo
  3. summarize_context    : résume un ensemble de documents trop longs
  4. verifier_pertinence  : évalue si les documents répondent à la question
"""

from typing import List
from langchain.tools import tool
from langchain_core.documents import Document


# ─────────────────────────────────────────────
# Référence globale au vectorstore
# (injectée depuis graph.py après initialisation)
# ─────────────────────────────────────────────
_vectorstore = None

def set_vectorstore(vs):
    """Injecte le vectorstore dans ce module."""
    global _vectorstore
    _vectorstore = vs


# ─────────────────────────────────────────────
# Outil 1 : Recherche dans la base documentaire
# ─────────────────────────────────────────────

@tool
def recherche_documents(query: str) -> str:
    """
    Recherche les documents les plus pertinents dans la base vectorielle ChromaDB
    en utilisant la similarité cosinus entre l'embedding de la requête et les chunks.
    
    Utiliser cet outil quand : la question concerne le domaine documentaire (IA, ML, NLP, RAG).
    
    Args:
        query: La question ou le sujet à rechercher
    
    Returns:
        Les passages les plus pertinents trouvés dans les documents
    """
    if _vectorstore is None:
        return "Erreur : la base vectorielle n'est pas initialisée."

    try:
        # Récupérer les 4 chunks les plus similaires
        results: List[Document] = _vectorstore.similarity_search(query, k=4)

        if not results:
            return "Aucun document pertinent trouvé pour cette requête."

        # Formater les résultats
        formatted = []
        for i, doc in enumerate(results):
            source = doc.metadata.get("source", "Document inconnu")
            source_name = source.split("/")[-1] if "/" in source else source
            formatted.append(
                f"--- Document {i+1} (source: {source_name}) ---\n"
                f"{doc.page_content}"
            )

        return "\n\n".join(formatted)

    except Exception as e:
        return f"Erreur lors de la recherche : {str(e)}"


# ─────────────────────────────────────────────
# Outil 2 : Recherche Web (DuckDuckGo)
# ─────────────────────────────────────────────

@tool
def recherche_web(query: str) -> str:
    """
    Effectue une recherche sur le web via DuckDuckGo pour obtenir des informations
    récentes ou non disponibles dans la base documentaire.
    
    Utiliser cet outil quand : la question porte sur des événements récents,
    des actualités, ou des sujets absents de la base documentaire.
    
    Args:
        query: La requête de recherche web
    
    Returns:
        Les résultats de recherche web résumés
    """
    try:
        from duckduckgo_search import DDGS

        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=3):
                results.append(
                    f"Titre: {r.get('title', 'N/A')}\n"
                    f"Extrait: {r.get('body', 'N/A')}\n"
                    f"URL: {r.get('href', 'N/A')}"
                )

        if not results:
            return "Aucun résultat trouvé sur le web."

        return "Résultats web :\n\n" + "\n\n".join(results)

    except Exception as e:
        return f"Erreur lors de la recherche web : {str(e)}"


# ─────────────────────────────────────────────
# Outil 3 : Résumé de contexte long
# ─────────────────────────────────────────────

@tool
def resumer_contexte(texte: str) -> str:
    """
    Résume un texte long pour en extraire les informations essentielles.
    Utiliser cet outil quand : le contexte récupéré est trop long ou redondant.
    
    Args:
        texte: Le texte à résumer
    
    Returns:
        Un résumé concis du texte
    """
    # Extraction simple des premières phrases significatives
    # (dans le vrai système, le LLM fait ce résumé)
    lignes = [l.strip() for l in texte.split('\n') if len(l.strip()) > 50]
    extrait = '\n'.join(lignes[:8])  # Garder les 8 lignes les plus longues
    return f"Résumé du contexte :\n{extrait}"


# ─────────────────────────────────────────────
# Outil 4 : Vérification de pertinence
# ─────────────────────────────────────────────

@tool
def verifier_pertinence(question_et_contexte: str) -> str:
    """
    Évalue si le contexte fourni est suffisamment pertinent pour répondre
    à la question posée. Retourne 'pertinent' ou 'non_pertinent'.
    
    Format d'entrée : "QUESTION: ... | CONTEXTE: ..."
    
    Utiliser cet outil quand : vous voulez savoir si les documents récupérés
    sont adaptés avant de générer une réponse.
    
    Args:
        question_et_contexte: La question et le contexte séparés par ' | '
    
    Returns:
        'pertinent' si le contexte répond à la question, 'non_pertinent' sinon
    """
    try:
        if " | " in question_et_contexte:
            parts = question_et_contexte.split(" | ", 1)
            question = parts[0].replace("QUESTION:", "").strip().lower()
            contexte = parts[1].replace("CONTEXTE:", "").strip().lower()
        else:
            return "non_pertinent"

        # Mots-clés de la question
        mots_question = set(question.split())
        mots_contexte = set(contexte.split())

        # Calculer l'intersection
        intersection = mots_question & mots_contexte
        score = len(intersection) / max(len(mots_question), 1)

        if score > 0.15:
            return f"pertinent (score de chevauchement: {score:.2f})"
        else:
            return f"non_pertinent (score de chevauchement: {score:.2f})"

    except Exception as e:
        return f"non_pertinent (erreur: {str(e)})"


# ─────────────────────────────────────────────
# Liste de tous les outils
# ─────────────────────────────────────────────

ALL_TOOLS = [
    recherche_documents,
    recherche_web,
    resumer_contexte,
    verifier_pertinence
]

TOOLS_BY_NAME = {tool.name: tool for tool in ALL_TOOLS}


if __name__ == "__main__":
    print("Outils disponibles :")
    for t in ALL_TOOLS:
        print(f"  - {t.name}: {t.description[:60]}...")
