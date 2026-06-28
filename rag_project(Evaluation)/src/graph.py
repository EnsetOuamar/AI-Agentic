"""
graph.py
========
Cœur du système Agentic RAG : implémentation du graphe LangGraph.

Architecture du graphe :
  START
    │
    ▼
  [retrieve]          ← Récupère les documents depuis ChromaDB
    │
    ▼
  [grade_documents]   ← Évalue la pertinence de chaque document
    │
    ├─── "pertinent" ──► [generate]    ← Génère la réponse finale
    │                         │
    └─── "web_search" ──► [web_search] ← Cherche sur le web
                              │
                              ▼
                          [generate]
                              │
                              ▼
                            END

Le State est un dictionnaire partagé entre tous les nœuds.
La mémoire est gérée par MemorySaver (checkpointing entre les tours).
"""

import os
import sys
from typing import TypedDict, Annotated, List, Optional
import operator

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# Import des modules locaux
sys.path.insert(0, os.path.dirname(__file__))
from config import (
    GROQ_API_KEY, GROQ_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS,
    RETRIEVER_K, CHROMA_PERSIST_DIR
)
from vectorstore import build_vectorstore, get_retriever
from tools import set_vectorstore, recherche_web


# ═══════════════════════════════════════════════════════════════
# 1. DÉFINITION DU STATE
# ═══════════════════════════════════════════════════════════════

class AgentState(TypedDict):
    """
    État partagé entre tous les nœuds du graphe.
    
    Champs :
        messages      : Historique complet de la conversation (Annotated + operator.add
                        permet l'accumulation automatique à chaque tour)
        question      : La question posée par l'utilisateur
        documents     : Les documents récupérés (chunks pertinents)
        generation    : La réponse générée par le LLM
        web_searched  : Booléen indiquant si une recherche web a été faite
        iterations    : Compteur d'itérations pour éviter les boucles infinies
    """
    messages: Annotated[List[BaseMessage], operator.add]
    question: str
    documents: List[str]
    generation: str
    web_searched: bool
    iterations: int


# ═══════════════════════════════════════════════════════════════
# 2. INITIALISATION DU LLM ET DU VECTORSTORE
# ═══════════════════════════════════════════════════════════════

def init_llm() -> ChatGroq:
    """Initialise le modèle LLM Groq."""
    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY manquant. "
            "Créez un fichier .env avec GROQ_API_KEY=API "
            "(clé gratuite sur https://console.groq.com)"
        )
    llm = ChatGroq(
        model=GROQ_MODEL,
        api_key=GROQ_API_KEY,
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS
    )
    print(f"[LLM] Modèle initialisé : {GROQ_MODEL}")
    return llm


# ═══════════════════════════════════════════════════════════════
# 3. DÉFINITION DES NŒUDS DU GRAPHE
# ═══════════════════════════════════════════════════════════════

def make_nodes(llm: ChatGroq, retriever):
    """
    Fabrique les fonctions de nœuds avec le LLM et le retriever injectés.
    Utilise le pattern closure pour encapsuler les dépendances.
    """

    # ── Nœud 1 : Récupération des documents ────────────────────

    def retrieve(state: AgentState) -> dict:
        """
        Nœud RETRIEVE :
        Reçoit la question depuis le state, interroge ChromaDB,
        retourne les K chunks les plus similaires.
        """
        print(f"\n[Nœud: retrieve] Question : {state['question'][:60]}...")
        question = state["question"]

        # Récupération via ChromaDB (similarité cosinus)
        docs = retriever.invoke(question)
        doc_contents = [doc.page_content for doc in docs]

        print(f"[Nœud: retrieve] {len(doc_contents)} documents récupérés")
        return {
            "documents": doc_contents,
            "iterations": state.get("iterations", 0) + 1
        }

    # ── Nœud 2 : Évaluation de la pertinence ───────────────────

    def grade_documents(state: AgentState) -> dict:
        """
        Nœud GRADE_DOCUMENTS :
        Utilise le LLM pour évaluer si chaque document récupéré
        est réellement pertinent pour répondre à la question.
        Filtre les documents non pertinents.
        """
        print(f"\n[Nœud: grade_documents] Évaluation de {len(state['documents'])} documents...")

        question = state["question"]
        documents = state["documents"]

        # Prompt de grading
        grade_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Tu es un évaluateur de pertinence de documents. "
             "Réponds UNIQUEMENT par 'oui' ou 'non'.\n"
             "Le document est-il pertinent pour répondre à la question ?"),
            ("human",
             "Question : {question}\n\nDocument : {document}\n\n"
             "Ce document est-il pertinent ? (oui/non)")
        ])

        filtered_docs = []
        for doc in documents:
            # Appel LLM pour chaque document
            chain = grade_prompt | llm
            response = chain.invoke({"question": question, "document": doc[:300]})
            grade = response.content.strip().lower()

            if "oui" in grade:
                filtered_docs.append(doc)
                print(f"  ✓ Document pertinent")
            else:
                print(f"  ✗ Document non pertinent — ignoré")

        print(f"[Nœud: grade_documents] {len(filtered_docs)}/{len(documents)} documents retenus")
        return {"documents": filtered_docs}

    # ── Nœud 3 : Recherche web ──────────────────────────────────

    def web_search_node(state: AgentState) -> dict:
        """
        Nœud WEB_SEARCH :
        Déclenché quand les documents locaux sont insuffisants.
        Effectue une recherche DuckDuckGo et ajoute les résultats
        aux documents existants.
        """
        print(f"\n[Nœud: web_search] Recherche web pour : {state['question'][:60]}...")

        result = recherche_web.invoke(state["question"])

        # Ajouter le résultat web aux documents existants
        updated_docs = state.get("documents", []) + [result]
        print(f"[Nœud: web_search] Résultat web ajouté aux documents")

        return {
            "documents": updated_docs,
            "web_searched": True
        }

    # ── Nœud 4 : Génération de la réponse ──────────────────────

    def generate(state: AgentState) -> dict:
        """
        Nœud GENERATE :
        Construit le prompt final avec le contexte documentaire,
        envoie au LLM et retourne la réponse générée.
        Met également à jour l'historique des messages.
        """
        print(f"\n[Nœud: generate] Génération de la réponse...")

        question = state["question"]
        documents = state["documents"]

        # Construire le contexte à partir des documents
        if documents:
            context = "\n\n---\n\n".join(documents[:4])  # Max 4 docs
        else:
            context = "Aucun document pertinent trouvé."

        # Prompt de génération
        rag_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Tu es un assistant expert en informatique et intelligence artificielle. "
             "Réponds à la question en te basant sur le contexte fourni. "
             "Si le contexte ne suffit pas, utilise tes connaissances générales. "
             "Réponds en français de manière claire, structurée et précise. "
             "Cite les concepts importants et explique-les si nécessaire."),
            ("human",
             "Contexte documentaire :\n{context}\n\n"
             "Question : {question}\n\n"
             "Réponse détaillée :")
        ])

        chain = rag_prompt | llm
        response = chain.invoke({"context": context, "question": question})
        generation = response.content

        print(f"[Nœud: generate] Réponse générée ({len(generation)} caractères)")

        # Mettre à jour l'historique des messages
        new_messages = [
            HumanMessage(content=question),
            AIMessage(content=generation)
        ]

        return {
            "generation": generation,
            "messages": new_messages
        }

    return retrieve, grade_documents, web_search_node, generate


# ═══════════════════════════════════════════════════════════════
# 4. EDGES CONDITIONNELS (DÉCISION)
# ═══════════════════════════════════════════════════════════════

def decide_after_grading(state: AgentState) -> str:
    """
    Fonction de routage après le nœud grade_documents.
    
    Décision :
      - Si aucun document pertinent ET pas encore de recherche web → "web_search"
      - Si itérations > max → "generate" (éviter boucle infinie)
      - Sinon → "generate"
    
    Returns:
        Nom du prochain nœud à exécuter
    """
    documents = state.get("documents", [])
    web_searched = state.get("web_searched", False)
    iterations = state.get("iterations", 0)

    print(f"\n[Décision] Docs disponibles: {len(documents)} | Web déjà cherché: {web_searched}")

    # Si aucun document et pas encore cherché sur le web
    if len(documents) == 0 and not web_searched:
        print("[Décision] → web_search (aucun document local pertinent)")
        return "web_search"

    # Sinon, générer la réponse
    print("[Décision] → generate")
    return "generate"


# ═══════════════════════════════════════════════════════════════
# 5. CONSTRUCTION DU GRAPHE LANGGRAPH
# ═══════════════════════════════════════════════════════════════

def build_graph():
    """
    Construit et compile le graphe LangGraph complet.
    
    Structure :
      retrieve → grade_documents → [décision] → generate → END
                                             ↘ web_search → generate → END
    
    Returns:
        app : Application compilée avec mémoire (MemorySaver)
        llm : Instance du LLM
    """
    print("\n" + "="*50)
    print("  Construction du graphe Agentic RAG")
    print("="*50)

    # Initialiser les composants
    llm = init_llm()
    vectorstore = build_vectorstore()
    set_vectorstore(vectorstore)          # Injecter dans tools.py
    retriever = get_retriever(vectorstore)

    # Créer les nœuds
    retrieve, grade_documents, web_search_node, generate = make_nodes(llm, retriever)

    # ── Créer le graphe ─────────────────────────────────────────
    workflow = StateGraph(AgentState)

    # Ajouter les nœuds
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("generate", generate)

    # Définir le point d'entrée
    workflow.set_entry_point("retrieve")

    # Ajouter les edges (connexions séquentielles)
    workflow.add_edge("retrieve", "grade_documents")

    # Edge conditionnel après le grading
    workflow.add_conditional_edges(
        "grade_documents",
        decide_after_grading,
        {
            "web_search": "web_search",
            "generate": "generate"
        }
    )

    # Après web_search → toujours generate
    workflow.add_edge("web_search", "generate")

    # Après generate → fin
    workflow.add_edge("generate", END)

    # ── Compiler avec mémoire ────────────────────────────────────
    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)

    print("\n[Graphe] Compilé avec succès !")
    print(f"  Nœuds : {list(workflow.nodes.keys())}")
    return app, llm


# ═══════════════════════════════════════════════════════════════
# 6. FONCTION D'INVOCATION
# ═══════════════════════════════════════════════════════════════

def invoke_agent(app, question: str, thread_id: str = "default") -> dict:
    """
    Invoque l'agent avec une question et retourne le résultat complet.
    
    Le thread_id permet de maintenir la mémoire de conversation :
    chaque thread_id correspond à une conversation distincte.
    
    Args:
        app        : L'application LangGraph compilée
        question   : La question posée par l'utilisateur
        thread_id  : Identifiant de la conversation (pour la mémoire)
    
    Returns:
        Dictionnaire avec 'generation', 'documents', 'web_searched', etc.
    """
    # Configuration de la mémoire
    config = {"configurable": {"thread_id": thread_id}}

    # État initial
    initial_state = {
        "messages": [],
        "question": question,
        "documents": [],
        "generation": "",
        "web_searched": False,
        "iterations": 0
    }

    # Invoquer le graphe
    result = app.invoke(initial_state, config=config)
    return result


# ═══════════════════════════════════════════════════════════════
# Test rapide
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app, llm = build_graph()

    # Visualiser le graphe (dans Jupyter)
    try:
        from IPython.display import Image, display
        display(Image(app.get_graph().draw_mermaid_png()))
    except Exception:
        print("[Graphe] Visualisation disponible dans Jupyter Notebook")

    # Test simple
    result = invoke_agent(app, "Qu'est-ce qu'un réseau de neurones ?")
    print("\n" + "="*50)
    print("RÉPONSE :")
    print(result["generation"])
