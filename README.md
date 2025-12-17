# 📚 Assistant RAG - Documents Intelligents

Application locale de type **RAG (Retrieval-Augmented Generation)** utilisant **Ollama** avec le modèle `llama3.2:1b`.

## 🎯 Fonctionnalités

- ✅ Upload de documents multiformats (PDF, DOCX, TXT, MD, JSON, HTML)
- ✅ Indexation automatique avec vectorisation (FAISS + Sentence Transformers)
- ✅ Recherche sémantique dans les documents
- ✅ Réponses basées UNIQUEMENT sur le contenu des documents
- ✅ Citation des sources dans les réponses
- ✅ Interface web moderne avec Streamlit

## 📋 Prérequis

### 1. Ollama
Ollama doit être installé et en cours d'exécution sur votre machine.

```bash
# Installer Ollama (https://ollama.ai)
# Puis télécharger le modèle
ollama pull llama3.2:1b

# Lancer le serveur (si pas déjà actif)
ollama serve
```

### 2. Python 3.8+
Assurez-vous d'avoir Python 3.8 ou supérieur installé.

## 🚀 Installation

### Option 1: Installation rapide

```bash
# Naviguer vers le dossier
cd rag_assistant

# Créer un environnement virtuel (recommandé)
python -m venv venv

# Activer l'environnement virtuel
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Installer les dépendances
pip install -r requirements.txt
```

### Option 2: Installation manuelle

```bash
pip install streamlit requests PyPDF2 python-docx sentence-transformers faiss-cpu numpy
```

## ▶️ Lancement

```bash
# Assurez-vous qu'Ollama est lancé (ollama serve)
# Puis lancez l'application
streamlit run app.py
```

L'application s'ouvrira automatiquement dans votre navigateur à l'adresse: `http://localhost:8501`

## 📖 Guide d'utilisation

### Étape 1: Charger des documents

1. Dans la **barre latérale** gauche, cliquez sur "Browse files"
2. Sélectionnez un ou plusieurs fichiers (PDF, DOCX, TXT, MD, JSON, HTML)
3. Cliquez sur le bouton **"🔄 Indexer les documents"**
4. Attendez que l'indexation soit terminée (indicateur vert ✅)

### Étape 2: Poser des questions

1. Une fois les documents indexés, tapez votre question dans le champ en bas
2. L'assistant recherchera les passages pertinents et générera une réponse
3. Cliquez sur "📖 Sources utilisées" pour voir d'où vient l'information

### Comportement de l'assistant

| Situation | Comportement |
|-----------|--------------|
| **Aucun document chargé** | L'assistant affiche un message d'attente et ne répond pas aux questions |
| **Documents chargés** | L'assistant répond en se basant uniquement sur les documents |
| **Information introuvable** | L'assistant indique clairement qu'il ne trouve pas l'information |

## ⚙️ Configuration

Les paramètres sont configurables dans la section "⚙️ Paramètres avancés" de la barre latérale:

| Paramètre | Défaut | Description |
|-----------|--------|-------------|
| `model` | llama3.2:1b | Modèle Ollama à utiliser |
| `temperature` | 0.2 | Contrôle la créativité (bas = plus factuel) |
| `num_predict` | 512 | Nombre max de tokens générés |
| `top_k_results` | 5 | Nombre de chunks récupérés pour le contexte |

## 📁 Formats supportés

| Format | Extension | Bibliothèque |
|--------|-----------|--------------|
| PDF | `.pdf` | PyPDF2 |
| Word | `.docx` | python-docx |
| Texte | `.txt` | built-in |
| Markdown | `.md` | built-in |
| JSON | `.json`, `.jsonl` | built-in |
| HTML | `.html`, `.htm` | regex (basique) |

> ⚠️ Note: Le format `.doc` (ancien Word) n'est pas supporté. Convertissez en `.docx`.

## 🔧 Personnalisation

### Modifier les paramètres par défaut

Éditez les constantes au début de `app.py`:

```python
OLLAMA_CONFIG = {
    "model": "llama3.2:1b",
    "temperature": 0.2,
    "num_predict": 512,
    "top_k": 40,
    "top_p": 0.9,
    "base_url": "http://localhost:11434"
}

RAG_CONFIG = {
    "chunk_size": 500,
    "chunk_overlap": 50,
    "top_k_results": 5,
    "embedding_model": "all-MiniLM-L6-v2"
}
```

### Modifier le message sans documents

Modifiez la variable `NO_DOCUMENT_MESSAGE` dans `app.py`.

## 🐛 Résolution de problèmes

### "Ollama non lancé"
```bash
# Lancez Ollama dans un terminal
ollama serve
```

### "Modèle non trouvé"
```bash
# Téléchargez le modèle
ollama pull llama3.2:1b
```

### "Dépendances manquantes"
```bash
pip install --upgrade sentence-transformers faiss-cpu PyPDF2 python-docx
```

### "Erreur d'extraction PDF"
Certains PDFs sont protégés ou utilisent des polices spéciales. Essayez:
- De convertir le PDF avec un autre outil
- D'utiliser un PDF différent

## 📊 Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Interface Streamlit                   │
├─────────────────────────────────────────────────────────┤
│  Upload Files  │  Chat Input  │  Response Display       │
└───────┬────────┴──────┬───────┴──────────┬──────────────┘
        │               │                   │
        ▼               │                   │
┌───────────────┐       │                   │
│ Text Extract  │       │                   │
│ (PDF/DOCX/..) │       │                   │
└───────┬───────┘       │                   │
        │               │                   │
        ▼               │                   │
┌───────────────┐       │                   │
│ Chunking      │       │                   │
│ (split text)  │       │                   │
└───────┬───────┘       │                   │
        │               │                   │
        ▼               ▼                   │
┌───────────────┐ ┌───────────────┐         │
│ Embeddings    │ │ Query Embed   │         │
│ (SentenceTF)  │ │ (SentenceTF)  │         │
└───────┬───────┘ └───────┬───────┘         │
        │                 │                 │
        ▼                 ▼                 │
┌─────────────────────────────┐             │
│       FAISS Index           │             │
│   (similarity search)       │             │
└─────────────┬───────────────┘             │
              │                             │
              ▼                             │
┌─────────────────────────────┐             │
│    Build RAG Prompt         │             │
│ (context + question)        │             │
└─────────────┬───────────────┘             │
              │                             │
              ▼                             │
┌─────────────────────────────┐             │
│      Ollama API             │             │
│   (llama3.2:1b)             │─────────────┘
└─────────────────────────────┘
```

## 📝 Licence

Ce projet est fourni à des fins éducatives.

---

**Auteur**: Saad Bendahou  
**Version**: 1.0.0



