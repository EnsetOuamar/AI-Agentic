# 🤖 Agentic RAG avec LangGraph

> Système RAG agentique pour le domaine Informatique/IA  
> Master IIBDCC — Évaluation de Fin de Module  
> Encadrant : Prof. RETAL Sara

---

## 📋 Description

Ce projet implémente un système **RAG Agentique** complet utilisant **LangGraph** pour orchestrer
un agent intelligent capable de répondre à des questions complexes sur l'IA et le Machine Learning.

Contrairement à un RAG classique, l'agent peut :
- **Raisonner** sur la pertinence des documents récupérés
- **Décider** d'effectuer une recherche web si les documents locaux sont insuffisants
- **Mémoriser** le contexte conversationnel entre les tours
- **Choisir** parmi 4 outils selon le besoin

---

## 🏗️ Architecture du Graphe

```
START
  │
  ▼
[retrieve]          ← ChromaDB similarity search
  │
  ▼
[grade_documents]   ← LLM évalue la pertinence
  │
  ├── pertinent ──► [generate] ──► END
  │
  └── non pertinent ──► [web_search] ──► [generate] ──► END
```

---

## 📁 Structure du Projet

```
rag_project/
├── docs/                          # Base documentaire (5 fichiers .txt)
│   ├── reseaux_neurones.txt
│   ├── machine_learning.txt
│   ├── rag_systems.txt
│   ├── nlp_transformers.txt
│   └── langchain_langgraph.txt
├── src/
│   ├── config.py                  # Configuration centralisée
│   ├── vectorstore.py             # ChromaDB + HuggingFace embeddings
│   ├── tools.py                   # 4 outils pour l'agent
│   ├── graph.py                   # Graphe LangGraph complet
│   └── evaluation.py              # Évaluation sur 20 questions
├── notebooks/
│   └── agentic_rag.ipynb          # Notebook principal
├── outputs/                       # Résultats générés
│   ├── evaluation_results.csv
│   ├── evaluation_summary.json
│   ├── evaluation_results.png
│   └── graph_visualization.png
├── .env.example                   # Template variables d'environnement
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

### 1. Cloner le dépôt
```bash
git clone https://github.com/VOTRE_USERNAME/agentic-rag-langgraph.git
cd agentic-rag-langgraph
```

### 2. Installer les dépendances
```bash
pip install -r requirements.txt
```

### 3. Configurer la clé API Groq
```bash
cp .env.example .env
# Éditer .env et ajouter votre clé Groq (gratuite sur https://console.groq.com)
```

### 4. Lancer le notebook
```bash
cd notebooks
jupyter notebook agentic_rag.ipynb
```

---

## 🛠️ Technologies Utilisées

| Composant | Technologie | Raison |
|-----------|-------------|--------|
| LLM | Groq (Llama 3.1-8b) | Rapide, gratuit, API simple |
| Embeddings | HuggingFace all-MiniLM-L6-v2 | Local, gratuit, 384 dims |
| Vector Store | ChromaDB | Légère, persistante, open-source |
| Orchestration | LangGraph | Graphe personnalisable, mémoire |
| Recherche web | DuckDuckGo | Gratuit, sans inscription |

---

## 🔧 Outils de l'Agent

1. **`recherche_documents`** — Similarité cosinus dans ChromaDB
2. **`recherche_web`** — DuckDuckGo pour les informations récentes  
3. **`resumer_contexte`** — Condense un contexte trop long
4. **`verifier_pertinence`** — Évalue si le contexte répond à la question

---

## 📊 Résultats de l'Évaluation

20 questions testées (10 simples + 10 complexes) :

| Métrique | Questions Simples | Questions Complexes |
|----------|-------------------|---------------------|
| Score moyen | /5 | /5 |
| Temps moyen | s | s |
| Docs utilisés (moy.) | | |

*(Résultats complets dans `outputs/evaluation_results.csv`)*

---

## 📖 Base Documentaire

Domaine : **Informatique / Intelligence Artificielle**

5 documents couvrant :
- Réseaux de neurones artificiels
- Machine Learning (supervisé, non supervisé, renforcement)
- Systèmes RAG (classique et agentique)
- NLP et Transformers (BERT, GPT, attention)
- LangChain et LangGraph

---

## 🚀 Utilisation Rapide

```python
from src.graph import build_graph, invoke_agent

# Construire l'agent
app, llm = build_graph()

# Poser une question
result = invoke_agent(app, "Qu'est-ce que le Deep Learning ?")
print(result["generation"])
```

---

## 📝 Livrables

- ✅ Code source complet sur GitHub
- ✅ Notebook Jupyter documenté
- ✅ Rapport PDF (4 pages)
- ✅ Vidéo de démonstration (2 min)
