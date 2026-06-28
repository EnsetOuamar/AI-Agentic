"""
evaluation.py
=============
Module d'évaluation du système Agentic RAG.
Teste le système sur 20 questions (10 simples + 10 complexes)
et mesure : temps de réponse, longueur de réponse, documents utilisés.

Génère un rapport CSV et des graphiques matplotlib.
"""

import time
import os
import sys
import json
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Backend non-interactif

sys.path.insert(0, os.path.dirname(__file__))

from config import EVAL_OUTPUT_DIR
from graph import build_graph, invoke_agent


# ═══════════════════════════════════════════════════════════════
# 1. QUESTIONS D'ÉVALUATION
# ═══════════════════════════════════════════════════════════════

QUESTIONS_SIMPLES = [
    "Qu'est-ce qu'un réseau de neurones artificiel ?",
    "Définissez le Machine Learning.",
    "Qu'est-ce que le RAG ?",
    "Qu'est-ce qu'un Transformer en NLP ?",
    "Qu'est-ce que LangGraph ?",
    "Quelle est la différence entre un encodeur et un décodeur ?",
    "Qu'est-ce que ChromaDB ?",
    "Qu'est-ce que la rétropropagation (backpropagation) ?",
    "Qu'est-ce que l'apprentissage supervisé ?",
    "Qu'est-ce que le mécanisme d'attention dans les Transformers ?",
]

QUESTIONS_COMPLEXES = [
    "Comparez l'apprentissage supervisé et non supervisé en termes d'algorithmes, "
    "de cas d'usage et de limitations.",

    "Expliquez en détail comment fonctionne un système RAG agentique avec LangGraph, "
    "en décrivant chaque nœud du graphe et les décisions conditionnelles.",

    "Quelles sont les différences fondamentales entre un système RAG classique et "
    "un système Agentic RAG ? Quand faut-il choisir l'un plutôt que l'autre ?",

    "Décrivez l'évolution historique du traitement du langage naturel, depuis les "
    "systèmes à base de règles jusqu'aux LLMs modernes comme GPT-4.",

    "Comment LangGraph améliore-t-il les limitations de la méthode create_react_agent "
    "de LangChain ? Donnez des exemples concrets de cas d'usage avancés.",

    "Expliquez le problème du surapprentissage (overfitting) en Deep Learning : "
    "causes, détection et techniques de régularisation (Dropout, L1/L2, Early Stopping).",

    "Analysez les avantages et limitations des embeddings HuggingFace (all-MiniLM-L6-v2) "
    "par rapport aux embeddings OpenAI pour un système RAG en production.",

    "Décrivez une architecture complète de système RAG agentique pour un cas médical : "
    "quels documents utiliser, quels outils créer, comment gérer la mémoire ?",

    "Comment fonctionne le mécanisme Multi-Head Attention dans les Transformers ? "
    "Expliquez la formule mathématique et son intuition.",

    "Quelles sont les métriques pour évaluer un système RAG (Faithfulness, Answer Relevancy, "
    "Context Precision) et comment les améliorer ?",
]


# ═══════════════════════════════════════════════════════════════
# 2. ÉVALUATION HEURISTIQUE DE LA QUALITÉ
# ═══════════════════════════════════════════════════════════════

def evaluer_qualite(question: str, reponse: str, documents: list) -> dict:
    """
    Évaluation heuristique de la qualité de la réponse.
    
    Critères :
      - Longueur : réponse suffisamment détaillée ?
      - Pertinence : mots-clés de la question dans la réponse ?
      - Documents : au moins un document récupéré ?
    
    Returns:
        Dict avec score global (0-5) et scores détaillés
    """
    scores = {}

    # Score longueur (0-2 points)
    nb_mots = len(reponse.split())
    if nb_mots >= 150:
        scores["longueur"] = 2
    elif nb_mots >= 80:
        scores["longueur"] = 1
    else:
        scores["longueur"] = 0

    # Score pertinence (0-2 points) — mots-clés de la question dans la réponse
    mots_question = set(question.lower().split())
    mots_reponse = set(reponse.lower().split())
    # Exclure les mots vides courants
    stop_words = {"qu", "est", "ce", "un", "une", "le", "la", "les", "de", "du",
                  "en", "et", "ou", "à", "au", "?", "l", "d", "que", "quoi",
                  "comment", "quelles", "quels", "entre", "dans"}
    mots_question_filtres = mots_question - stop_words
    if mots_question_filtres:
        intersection = mots_question_filtres & mots_reponse
        ratio = len(intersection) / len(mots_question_filtres)
        if ratio >= 0.5:
            scores["pertinence"] = 2
        elif ratio >= 0.3:
            scores["pertinence"] = 1
        else:
            scores["pertinence"] = 0
    else:
        scores["pertinence"] = 1

    # Score documents (0-1 point)
    scores["documents"] = 1 if len(documents) > 0 else 0

    # Score global
    scores["total"] = scores["longueur"] + scores["pertinence"] + scores["documents"]
    scores["note_5"] = round((scores["total"] / 5) * 5, 1)

    return scores


# ═══════════════════════════════════════════════════════════════
# 3. BOUCLE D'ÉVALUATION PRINCIPALE
# ═══════════════════════════════════════════════════════════════

def run_evaluation(app, max_questions: int = None) -> pd.DataFrame:
    """
    Exécute l'évaluation complète sur les 20 questions.
    
    Args:
        app           : L'agent LangGraph compilé
        max_questions : Limiter le nombre de questions (pour les tests)
    
    Returns:
        DataFrame pandas avec tous les résultats
    """
    os.makedirs(EVAL_OUTPUT_DIR, exist_ok=True)
    results = []

    # Toutes les questions avec leur type
    all_questions = (
        [(q, "Simple") for q in QUESTIONS_SIMPLES] +
        [(q, "Complexe") for q in QUESTIONS_COMPLEXES]
    )

    if max_questions:
        all_questions = all_questions[:max_questions]

    print("\n" + "="*60)
    print(f"  ÉVALUATION : {len(all_questions)} questions")
    print("="*60)

    for i, (question, question_type) in enumerate(all_questions):
        print(f"\n[{i+1}/{len(all_questions)}] {question_type} : {question[:55]}...")

        # Mesurer le temps de réponse
        start_time = time.time()
        try:
            # Thread unique par question pour éviter les interférences
            result = invoke_agent(app, question, thread_id=f"eval_{i}")
            elapsed = time.time() - start_time

            generation = result.get("generation", "")
            documents = result.get("documents", [])
            web_searched = result.get("web_searched", False)

            # Évaluer la qualité
            qualite = evaluer_qualite(question, generation, documents)

            row = {
                "numero": i + 1,
                "type": question_type,
                "question": question,
                "reponse": generation,
                "nb_documents": len(documents),
                "web_utilise": web_searched,
                "temps_s": round(elapsed, 2),
                "nb_mots_reponse": len(generation.split()),
                "score_longueur": qualite["longueur"],
                "score_pertinence": qualite["pertinence"],
                "score_documents": qualite["documents"],
                "score_total_5": qualite["note_5"],
                "statut": "succès"
            }

        except Exception as e:
            elapsed = time.time() - start_time
            print(f"  ❌ Erreur : {str(e)[:80]}")
            row = {
                "numero": i + 1,
                "type": question_type,
                "question": question,
                "reponse": f"ERREUR: {str(e)}",
                "nb_documents": 0,
                "web_utilise": False,
                "temps_s": round(elapsed, 2),
                "nb_mots_reponse": 0,
                "score_longueur": 0,
                "score_pertinence": 0,
                "score_documents": 0,
                "score_total_5": 0,
                "statut": "erreur"
            }

        results.append(row)
        print(f"  ✓ Temps: {row['temps_s']}s | Docs: {row['nb_documents']} | Score: {row['score_total_5']}/5")

    df = pd.DataFrame(results)
    return df


# ═══════════════════════════════════════════════════════════════
# 4. GÉNÉRATION DES GRAPHIQUES
# ═══════════════════════════════════════════════════════════════

def generate_plots(df: pd.DataFrame, output_dir: str = EVAL_OUTPUT_DIR):
    """
    Génère et sauvegarde les graphiques d'évaluation :
      1. Temps de réponse par type de question
      2. Distribution des scores
      3. Nombre de documents utilisés
    """
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Évaluation du Système Agentic RAG", fontsize=15, fontweight='bold')

    colors = {"Simple": "#2196F3", "Complexe": "#FF5722"}

    # ── Graphique 1 : Temps de réponse ──────────────────────────
    ax1 = axes[0]
    for qtype, group in df.groupby("type"):
        ax1.scatter(
            group["numero"], group["temps_s"],
            label=qtype, color=colors.get(qtype, "gray"),
            s=80, alpha=0.8
        )
        ax1.axhline(
            group["temps_s"].mean(),
            color=colors.get(qtype, "gray"),
            linestyle="--", alpha=0.5,
            label=f"Moy. {qtype}: {group['temps_s'].mean():.1f}s"
        )
    ax1.set_xlabel("Numéro de question")
    ax1.set_ylabel("Temps (secondes)")
    ax1.set_title("Temps de réponse")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # ── Graphique 2 : Distribution des scores ───────────────────
    ax2 = axes[1]
    df_simple = df[df["type"] == "Simple"]["score_total_5"]
    df_complex = df[df["type"] == "Complexe"]["score_total_5"]

    x = range(len(df_simple))
    width = 0.35
    ax2.bar([i - width/2 for i in range(len(df_simple))],
            df_simple.values, width, label="Simple", color="#2196F3", alpha=0.8)
    ax2.bar([i + width/2 for i in range(len(df_complex))],
            df_complex.values, width, label="Complexe", color="#FF5722", alpha=0.8)
    ax2.set_xlabel("Indice de question")
    ax2.set_ylabel("Score (/5)")
    ax2.set_title("Scores de qualité par question")
    ax2.legend()
    ax2.set_ylim(0, 5.5)
    ax2.axhline(3, color="green", linestyle="--", alpha=0.5, label="Seuil acceptable")
    ax2.grid(True, alpha=0.3, axis='y')

    # ── Graphique 3 : Résumé statistique ────────────────────────
    ax3 = axes[2]
    stats = df.groupby("type").agg(
        temps_moyen=("temps_s", "mean"),
        score_moyen=("score_total_5", "mean"),
        docs_moyens=("nb_documents", "mean")
    ).reset_index()

    x = range(len(stats))
    metrics = ["temps_moyen", "score_moyen", "docs_moyens"]
    labels = ["Temps moy. (s)", "Score moy. (/5)", "Docs moy."]
    bar_colors = ["#9C27B0", "#4CAF50", "#FF9800"]

    for j, (metric, label, color) in enumerate(zip(metrics, labels, bar_colors)):
        offset = (j - 1) * 0.25
        ax3.bar(
            [i + offset for i in x],
            stats[metric], 0.22,
            label=label, color=color, alpha=0.8
        )

    ax3.set_xticks(range(len(stats)))
    ax3.set_xticklabels(stats["type"])
    ax3.set_title("Résumé par type de question")
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "evaluation_results.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Eval] Graphique sauvegardé : {plot_path}")
    return plot_path


# ═══════════════════════════════════════════════════════════════
# 5. SAUVEGARDE ET RAPPORT
# ═══════════════════════════════════════════════════════════════

def save_results(df: pd.DataFrame, output_dir: str = EVAL_OUTPUT_DIR):
    """Sauvegarde les résultats en CSV et JSON."""
    os.makedirs(output_dir, exist_ok=True)

    # CSV complet
    csv_path = os.path.join(output_dir, "evaluation_results.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[Eval] CSV sauvegardé : {csv_path}")

    # JSON résumé
    summary = {
        "total_questions": len(df),
        "questions_simples": len(df[df["type"] == "Simple"]),
        "questions_complexes": len(df[df["type"] == "Complexe"]),
        "temps_moyen_total": round(df["temps_s"].mean(), 2),
        "temps_moyen_simple": round(df[df["type"] == "Simple"]["temps_s"].mean(), 2),
        "temps_moyen_complexe": round(df[df["type"] == "Complexe"]["temps_s"].mean(), 2),
        "score_moyen_total": round(df["score_total_5"].mean(), 2),
        "score_moyen_simple": round(df[df["type"] == "Simple"]["score_total_5"].mean(), 2),
        "score_moyen_complexe": round(df[df["type"] == "Complexe"]["score_total_5"].mean(), 2),
        "taux_web_utilise": round(df["web_utilise"].mean() * 100, 1),
        "docs_moyens": round(df["nb_documents"].mean(), 2),
        "taux_succes": round((df["statut"] == "succès").mean() * 100, 1)
    }

    json_path = os.path.join(output_dir, "evaluation_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[Eval] Résumé JSON sauvegardé : {json_path}")

    return summary


def print_summary(summary: dict):
    """Affiche un résumé formaté des résultats."""
    print("\n" + "="*60)
    print("  RÉSUMÉ DE L'ÉVALUATION")
    print("="*60)
    print(f"  Questions testées     : {summary['total_questions']}")
    print(f"  Taux de succès        : {summary['taux_succes']}%")
    print(f"  Score moyen global    : {summary['score_moyen_total']}/5")
    print(f"  Score moyen Simples   : {summary['score_moyen_simple']}/5")
    print(f"  Score moyen Complexes : {summary['score_moyen_complexe']}/5")
    print(f"  Temps moyen global    : {summary['temps_moyen_total']}s")
    print(f"  Temps moyen Simples   : {summary['temps_moyen_simple']}s")
    print(f"  Temps moyen Complexes : {summary['temps_moyen_complexe']}s")
    print(f"  Web search utilisé    : {summary['taux_web_utilise']}% des questions")
    print(f"  Documents moy/question: {summary['docs_moyens']}")
    print("="*60)


# ═══════════════════════════════════════════════════════════════
# 6. POINT D'ENTRÉE
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\nConstruction de l'agent...")
    app, llm = build_graph()

    print("\nDémarrage de l'évaluation...")
    df = run_evaluation(app)

    summary = save_results(df)
    print_summary(summary)

    plot_path = generate_plots(df)

    print(f"\n✓ Évaluation terminée. Résultats dans : {EVAL_OUTPUT_DIR}/")
