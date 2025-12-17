# ============================================================
# APPLICATION RAG - Assistant de Documents
# Utilise Ollama (llama3.2:1b) avec vectorisation FAISS
# ============================================================

import streamlit as st
import requests
import json
import os
import tempfile
from typing import List, Dict, Tuple, Optional
import hashlib

# ============================================================
# CONFIGURATION DU MODÈLE OLLAMA
# Modifiez ces paramètres selon vos besoins
# ============================================================
OLLAMA_CONFIG = {
    "model": "llama3.2:1b",      # Modèle Ollama à utiliser
    "temperature": 0.2,          # Température basse pour réponses stables (RAG)
    "num_predict": 512,          # Nombre max de tokens générés
    "top_k": 40,                 # Top-K sampling
    "top_p": 0.9,                # Top-P (nucleus) sampling
    "base_url": "http://localhost:11434"  # URL du serveur Ollama
}

# Configuration RAG
RAG_CONFIG = {
    "chunk_size": 500,           # Taille des chunks en caractères
    "chunk_overlap": 50,         # Chevauchement entre chunks
    "top_k_results": 5,          # Nombre de chunks à récupérer
    "embedding_model": "all-MiniLM-L6-v2"  # Modèle d'embedding
}

# Message affiché quand aucun document n'est chargé
NO_DOCUMENT_MESSAGE = """
Bonjour, je suis un assistant spécialisé pour t'aider à résumer, expliquer et clarifier le contenu des documents que tu m'envoies (PDF, DOC, TXT, JSON, etc.).

Pour le moment, **aucun document n'est chargé**.

Merci d'importer un ou plusieurs fichiers dans la barre latérale, puis je pourrai t'aider à :
- 📄 **Résumer** tes documents
- ❓ **Répondre** à des questions sur leur contenu  
- 💡 **Expliquer** des passages complexes
- 📋 **Structurer** les informations importantes
"""

# ============================================================
# IMPORTS POUR LE TRAITEMENT DES DOCUMENTS
# ============================================================
try:
    import PyPDF2
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

try:
    from docx import Document as DocxDocument
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    import faiss
    import numpy as np
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False

# ============================================================
# CONFIGURATION DE LA PAGE STREAMLIT
# ============================================================
st.set_page_config(
    page_title="📚 Assistant RAG - Documents",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CSS PERSONNALISÉ
# ============================================================
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(180deg, #0f0f23 0%, #1a1a3e 50%, #0f0f23 100%);
        background-attachment: fixed;
    }
    
    .main .block-container {
        background: rgba(20, 20, 40, 0.95);
        border-radius: 20px;
        padding: 2rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
        border: 1px solid rgba(100, 149, 237, 0.2);
    }
    
    [data-testid="stSidebar"] {
        background: #1e1e3f;
        border-right: 1px solid #3d3d6b;
    }
    
    [data-testid="stSidebar"] * { color: #e0e0e0 !important; }
    [data-testid="stSidebar"] h1, h2, h3 { color: #ffffff !important; }
    
    h1 { 
        color: #6495ED !important; 
        text-align: center; 
        text-shadow: 0 0 20px rgba(100, 149, 237, 0.3);
    }
    
    [data-testid="stChatMessage"] {
        background: rgba(30, 30, 60, 0.8);
        border-radius: 15px;
        padding: 1rem;
        margin-bottom: 1rem;
        border-left: 4px solid #6495ED;
    }
    
    [data-testid="stChatInput"] {
        border: 2px solid #6495ED;
        border-radius: 25px;
    }
    
    .status-card {
        background: rgba(100, 149, 237, 0.1);
        border: 1px solid rgba(100, 149, 237, 0.3);
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    
    .status-loaded {
        background: rgba(76, 175, 80, 0.15);
        border-color: rgba(76, 175, 80, 0.4);
    }
    
    .status-empty {
        background: rgba(255, 152, 0, 0.15);
        border-color: rgba(255, 152, 0, 0.4);
    }
    
    .doc-chip {
        display: inline-block;
        background: rgba(100, 149, 237, 0.2);
        border: 1px solid rgba(100, 149, 237, 0.5);
        border-radius: 20px;
        padding: 0.3rem 0.8rem;
        margin: 0.2rem;
        font-size: 0.85rem;
    }
    
    .source-box {
        background: rgba(100, 149, 237, 0.1);
        border-left: 3px solid #6495ED;
        padding: 0.8rem;
        margin: 0.5rem 0;
        border-radius: 0 8px 8px 0;
        font-size: 0.9rem;
    }
    
    .welcome-card {
        background: rgba(100, 149, 237, 0.08);
        border: 1px solid rgba(100, 149, 237, 0.3);
        border-radius: 15px;
        padding: 1.5rem;
        text-align: center;
        margin: 1rem 0;
    }
    
    [data-testid="stSidebar"] .stButton > button {
        background: linear-gradient(135deg, #6495ED, #4169E1);
        color: white !important;
        border: none;
        border-radius: 8px;
        width: 100%;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    [data-testid="stSidebar"] .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(100, 149, 237, 0.4);
    }
    </style>
""", unsafe_allow_html=True)


# ============================================================
# EXTRACTION DE TEXTE DES DOCUMENTS
# ============================================================

def extract_text_from_pdf(file) -> Tuple[str, Dict]:
    """Extrait le texte d'un fichier PDF."""
    if not PDF_AVAILABLE:
        return "", {"error": "PyPDF2 non installé"}
    
    text = ""
    metadata = {"pages": 0, "filename": file.name}
    
    try:
        pdf_reader = PyPDF2.PdfReader(file)
        metadata["pages"] = len(pdf_reader.pages)
        
        for page_num, page in enumerate(pdf_reader.pages, 1):
            page_text = page.extract_text() or ""
            if page_text.strip():
                text += f"\n[Page {page_num}]\n{page_text}\n"
    except Exception as e:
        metadata["error"] = str(e)
    
    return text, metadata


def extract_text_from_docx(file) -> Tuple[str, Dict]:
    """Extrait le texte d'un fichier DOCX."""
    if not DOCX_AVAILABLE:
        return "", {"error": "python-docx non installé"}
    
    text = ""
    metadata = {"paragraphs": 0, "filename": file.name}
    
    try:
        # Sauvegarder temporairement le fichier
        with tempfile.NamedTemporaryFile(delete=False, suffix='.docx') as tmp:
            tmp.write(file.getvalue())
            tmp_path = tmp.name
        
        doc = DocxDocument(tmp_path)
        paragraphs = []
        
        for para in doc.paragraphs:
            if para.text.strip():
                paragraphs.append(para.text)
        
        metadata["paragraphs"] = len(paragraphs)
        text = "\n\n".join(paragraphs)
        
        # Nettoyer le fichier temporaire
        os.unlink(tmp_path)
    except Exception as e:
        metadata["error"] = str(e)
    
    return text, metadata


def extract_text_from_txt(file) -> Tuple[str, Dict]:
    """Extrait le texte d'un fichier TXT ou MD."""
    metadata = {"filename": file.name, "lines": 0}
    
    try:
        text = file.getvalue().decode('utf-8')
        metadata["lines"] = len(text.split('\n'))
    except UnicodeDecodeError:
        try:
            text = file.getvalue().decode('latin-1')
            metadata["lines"] = len(text.split('\n'))
        except Exception as e:
            text = ""
            metadata["error"] = str(e)
    
    return text, metadata


def extract_text_from_json(file) -> Tuple[str, Dict]:
    """Extrait le texte d'un fichier JSON."""
    metadata = {"filename": file.name}
    
    try:
        content = file.getvalue().decode('utf-8')
        data = json.loads(content)
        
        # Convertir le JSON en texte lisible
        def json_to_text(obj, prefix=""):
            """Convertit récursivement un objet JSON en texte."""
            lines = []
            if isinstance(obj, dict):
                for key, value in obj.items():
                    if isinstance(value, (dict, list)):
                        lines.append(f"{prefix}{key}:")
                        lines.extend(json_to_text(value, prefix + "  "))
                    else:
                        lines.append(f"{prefix}{key}: {value}")
            elif isinstance(obj, list):
                for i, item in enumerate(obj):
                    if isinstance(item, (dict, list)):
                        lines.append(f"{prefix}[{i}]:")
                        lines.extend(json_to_text(item, prefix + "  "))
                    else:
                        lines.append(f"{prefix}- {item}")
            else:
                lines.append(f"{prefix}{obj}")
            return lines
        
        text = "\n".join(json_to_text(data))
        metadata["type"] = type(data).__name__
    except Exception as e:
        text = ""
        metadata["error"] = str(e)
    
    return text, metadata


def extract_text_from_html(file) -> Tuple[str, Dict]:
    """Extrait le texte d'un fichier HTML (basique)."""
    metadata = {"filename": file.name}
    
    try:
        content = file.getvalue().decode('utf-8')
        # Nettoyage basique des balises HTML
        import re
        # Supprimer les scripts et styles
        content = re.sub(r'<script[^>]*>.*?</script>', '', content, flags=re.DOTALL | re.IGNORECASE)
        content = re.sub(r'<style[^>]*>.*?</style>', '', content, flags=re.DOTALL | re.IGNORECASE)
        # Supprimer les balises
        text = re.sub(r'<[^>]+>', ' ', content)
        # Nettoyer les espaces multiples
        text = re.sub(r'\s+', ' ', text).strip()
    except Exception as e:
        text = ""
        metadata["error"] = str(e)
    
    return text, metadata


def extract_text(file) -> Tuple[str, Dict]:
    """Extrait le texte d'un fichier selon son extension."""
    filename = file.name.lower()
    
    if filename.endswith('.pdf'):
        return extract_text_from_pdf(file)
    elif filename.endswith('.docx'):
        return extract_text_from_docx(file)
    elif filename.endswith('.doc'):
        return "", {"error": "Format .doc non supporté. Convertissez en .docx", "filename": file.name}
    elif filename.endswith(('.txt', '.md')):
        return extract_text_from_txt(file)
    elif filename.endswith('.json') or filename.endswith('.jsonl'):
        return extract_text_from_json(file)
    elif filename.endswith(('.html', '.htm')):
        return extract_text_from_html(file)
    else:
        # Essayer comme fichier texte
        return extract_text_from_txt(file)


# ============================================================
# DÉCOUPAGE EN CHUNKS
# ============================================================

def split_into_chunks(text: str, filename: str, 
                      chunk_size: int = RAG_CONFIG["chunk_size"], 
                      overlap: int = RAG_CONFIG["chunk_overlap"]) -> List[Dict]:
    """
    Découpe le texte en chunks avec métadonnées.
    Chaque chunk contient: text, filename, chunk_id
    """
    chunks = []
    
    if not text.strip():
        return chunks
    
    # Nettoyer le texte
    text = text.strip()
    
    # Découper en chunks avec chevauchement
    start = 0
    chunk_id = 0
    
    while start < len(text):
        end = start + chunk_size
        
        # Essayer de couper à une fin de phrase ou de mot
        if end < len(text):
            # Chercher le dernier point, retour à la ligne ou espace
            for sep in ['. ', '\n', ' ']:
                last_sep = text.rfind(sep, start, end)
                if last_sep > start + chunk_size // 2:
                    end = last_sep + 1
                    break
        
        chunk_text = text[start:end].strip()
        
        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "filename": filename,
                "chunk_id": chunk_id,
                "start_char": start,
                "end_char": end
            })
            chunk_id += 1
        
        # Avancer avec chevauchement
        start = end - overlap if end < len(text) else len(text)
    
    return chunks


# ============================================================
# VECTORISATION ET INDEX FAISS
# ============================================================

@st.cache_resource
def load_embedding_model():
    """Charge le modèle d'embeddings (mis en cache)."""
    if not EMBEDDINGS_AVAILABLE:
        return None
    try:
        model = SentenceTransformer(RAG_CONFIG["embedding_model"])
        return model
    except Exception as e:
        st.error(f"Erreur chargement modèle embeddings: {e}")
        return None


def create_faiss_index(chunks: List[Dict], embedding_model) -> Tuple[any, List[Dict]]:
    """
    Crée un index FAISS à partir des chunks.
    Retourne l'index et la liste des chunks (pour la correspondance).
    """
    if not EMBEDDINGS_AVAILABLE or embedding_model is None:
        return None, chunks
    
    if not chunks:
        return None, []
    
    # Extraire les textes
    texts = [chunk["text"] for chunk in chunks]
    
    # Générer les embeddings
    embeddings = embedding_model.encode(texts, show_progress_bar=False)
    embeddings = np.array(embeddings).astype('float32')
    
    # Créer l'index FAISS
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    
    return index, chunks


def search_similar_chunks(query: str, index, chunks: List[Dict], 
                          embedding_model, top_k: int = RAG_CONFIG["top_k_results"]) -> List[Dict]:
    """
    Recherche les chunks les plus similaires à la requête.
    """
    if index is None or embedding_model is None or not chunks:
        return []
    
    # Générer l'embedding de la requête
    query_embedding = embedding_model.encode([query])
    query_embedding = np.array(query_embedding).astype('float32')
    
    # Rechercher dans l'index
    k = min(top_k, len(chunks))
    distances, indices = index.search(query_embedding, k)
    
    # Récupérer les chunks correspondants
    results = []
    for i, idx in enumerate(indices[0]):
        if idx < len(chunks):
            chunk = chunks[idx].copy()
            chunk["score"] = float(distances[0][i])
            results.append(chunk)
    
    return results


# ============================================================
# APPEL À OLLAMA
# ============================================================

def call_ollama(prompt: str, system_prompt: str = "", stream: bool = True):
    """
    Appelle l'API Ollama pour générer une réponse.
    Supporte le streaming pour une meilleure UX.
    """
    url = f"{OLLAMA_CONFIG['base_url']}/api/chat"
    
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    
    payload = {
        "model": OLLAMA_CONFIG["model"],
        "messages": messages,
        "stream": stream,
        "options": {
            "temperature": OLLAMA_CONFIG["temperature"],
            "num_predict": OLLAMA_CONFIG["num_predict"],
            "top_k": OLLAMA_CONFIG["top_k"],
            "top_p": OLLAMA_CONFIG["top_p"]
        }
    }
    
    try:
        response = requests.post(url, json=payload, stream=stream, timeout=120)
        response.raise_for_status()
        
        if stream:
            for line in response.iter_lines():
                if line:
                    data = json.loads(line)
                    if "message" in data:
                        yield data["message"].get("content", "")
                    if data.get("done"):
                        break
        else:
            data = response.json()
            yield data.get("message", {}).get("content", "")
            
    except requests.exceptions.ConnectionError:
        yield "❌ **Erreur de connexion**: Ollama n'est pas démarré.\n\nExécutez `ollama serve` dans un terminal."
    except requests.exceptions.Timeout:
        yield "❌ **Timeout**: La requête a pris trop de temps. Réessayez."
    except Exception as e:
        yield f"❌ **Erreur**: {str(e)}"


def build_rag_prompt(query: str, context_chunks: List[Dict]) -> Tuple[str, str]:
    """
    Construit le prompt pour le RAG avec le contexte des documents.
    Retourne (system_prompt, user_prompt).
    """
    # Construire le contexte à partir des chunks
    context_parts = []
    for i, chunk in enumerate(context_chunks, 1):
        source = chunk.get("filename", "Document inconnu")
        text = chunk.get("text", "")
        context_parts.append(f"[Source: {source}]\n{text}")
    
    context = "\n\n---\n\n".join(context_parts)
    
    system_prompt = """Tu es un assistant expert qui répond aux questions UNIQUEMENT en te basant sur les documents fournis.

RÈGLES STRICTES:
1. Base TOUJOURS ta réponse sur les extraits de documents fournis ci-dessous
2. Si l'information n'est pas dans les documents, dis-le clairement: "Je ne trouve pas cette information dans les documents fournis."
3. N'invente JAMAIS d'informations
4. Cite la source (nom du fichier) quand tu donnes une information
5. Structure ta réponse de manière claire (titres, listes si nécessaire)
6. Sois pédagogique et précis

FORMAT DE RÉPONSE:
- Commence par répondre directement à la question
- Cite les sources entre parenthèses
- Si tu résumes, structure avec des titres"""

    user_prompt = f"""EXTRAITS DES DOCUMENTS:

{context}

---

QUESTION DE L'UTILISATEUR:
{query}

---

Réponds en te basant UNIQUEMENT sur les extraits ci-dessus. Si tu ne trouves pas l'information, dis-le clairement."""

    return system_prompt, user_prompt


# ============================================================
# INITIALISATION DU SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "documents" not in st.session_state:
    st.session_state.documents = {}  # {filename: {"text": ..., "metadata": ...}}

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None

if "documents_indexed" not in st.session_state:
    st.session_state.documents_indexed = False


# ============================================================
# SIDEBAR - UPLOAD ET GESTION DES DOCUMENTS
# ============================================================

with st.sidebar:
    st.markdown("# 📚 Assistant RAG")
    st.markdown("*Documents intelligents*")
    
    st.markdown("---")
    
    # === UPLOAD DE FICHIERS ===
    st.markdown("### 📁 Charger des documents")
    
    uploaded_files = st.file_uploader(
        "Formats supportés: PDF, DOCX, TXT, MD, JSON, HTML",
        type=['pdf', 'docx', 'txt', 'md', 'json', 'jsonl', 'html', 'htm'],
        accept_multiple_files=True,
        key="file_uploader"
    )
    
    # === BOUTON D'INDEXATION ===
    if uploaded_files:
        if st.button("🔄 Indexer les documents", type="primary"):
            with st.spinner("Traitement en cours..."):
                # Charger le modèle d'embeddings
                embedding_model = load_embedding_model()
                
                if not EMBEDDINGS_AVAILABLE or embedding_model is None:
                    st.error("⚠️ Embeddings non disponibles. Installez sentence-transformers et faiss-cpu.")
                else:
                    # Réinitialiser
                    st.session_state.documents = {}
                    st.session_state.chunks = []
                    all_chunks = []
                    
                    progress_bar = st.progress(0)
                    
                    for i, file in enumerate(uploaded_files):
                        # Extraire le texte
                        text, metadata = extract_text(file)
                        
                        if text.strip():
                            st.session_state.documents[file.name] = {
                                "text": text,
                                "metadata": metadata
                            }
                            
                            # Découper en chunks
                            file_chunks = split_into_chunks(text, file.name)
                            all_chunks.extend(file_chunks)
                        else:
                            st.warning(f"⚠️ {file.name}: Aucun texte extrait")
                            if "error" in metadata:
                                st.error(f"   → {metadata['error']}")
                        
                        progress_bar.progress((i + 1) / len(uploaded_files))
                    
                    if all_chunks:
                        # Créer l'index FAISS
                        st.session_state.faiss_index, st.session_state.chunks = create_faiss_index(
                            all_chunks, embedding_model
                        )
                        st.session_state.documents_indexed = True
                        st.success(f"✅ {len(st.session_state.documents)} document(s) indexé(s) ({len(all_chunks)} chunks)")
                    else:
                        st.error("❌ Aucun texte n'a pu être extrait des documents.")
    
    st.markdown("---")
    
    # === STATUT DES DOCUMENTS ===
    st.markdown("### 📊 Statut")
    
    if st.session_state.documents_indexed and st.session_state.documents:
        st.markdown(f"""
        <div class="status-card status-loaded">
            <strong>✅ Documents chargés</strong><br>
            📄 {len(st.session_state.documents)} fichier(s)<br>
            🧩 {len(st.session_state.chunks)} chunks indexés
        </div>
        """, unsafe_allow_html=True)
        
        # Liste des documents
        st.markdown("**Documents:**")
        for doc_name in st.session_state.documents.keys():
            st.markdown(f"<span class='doc-chip'>📄 {doc_name}</span>", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="status-card status-empty">
            <strong>⚠️ Aucun document</strong><br>
            Importez des fichiers ci-dessus
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # === PARAMÈTRES ===
    with st.expander("⚙️ Paramètres avancés"):
        st.markdown("**Modèle Ollama:**")
        new_model = st.text_input("Modèle", value=OLLAMA_CONFIG["model"], key="model_input")
        if new_model != OLLAMA_CONFIG["model"]:
            OLLAMA_CONFIG["model"] = new_model
        
        st.markdown("**Génération:**")
        OLLAMA_CONFIG["temperature"] = st.slider(
            "Température", 0.0, 1.0, OLLAMA_CONFIG["temperature"], 0.1
        )
        OLLAMA_CONFIG["num_predict"] = st.slider(
            "Max tokens", 128, 2048, OLLAMA_CONFIG["num_predict"], 64
        )
        
        st.markdown("**RAG:**")
        RAG_CONFIG["top_k_results"] = st.slider(
            "Chunks à récupérer", 1, 10, RAG_CONFIG["top_k_results"], 1
        )
    
    st.markdown("---")
    
    # === ACTIONS ===
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Effacer chat"):
            st.session_state.messages = []
            st.rerun()
    with col2:
        if st.button("🔄 Reset tout"):
            st.session_state.messages = []
            st.session_state.documents = {}
            st.session_state.chunks = []
            st.session_state.faiss_index = None
            st.session_state.documents_indexed = False
            st.rerun()


# ============================================================
# INTERFACE PRINCIPALE
# ============================================================

st.markdown("# 📚 Assistant RAG - Documents")
st.markdown("##### *Posez des questions sur vos documents*")

# === MESSAGE DE BIENVENUE ===
if not st.session_state.messages:
    if st.session_state.documents_indexed:
        st.markdown("""
        <div class="welcome-card">
            <h3 style="color: #6495ED;">✅ Documents prêts!</h3>
            <p style="color: #a5d6a7;">
                Vos documents sont indexés. Posez vos questions!
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="welcome-card">
            <h3 style="color: #FFA726;">📁 En attente de documents</h3>
            <p style="color: #e0e0e0;">
                Importez vos fichiers dans la barre latérale pour commencer.
            </p>
        </div>
        """, unsafe_allow_html=True)

# === AFFICHAGE DES MESSAGES ===
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        # Afficher les sources si disponibles
        if msg["role"] == "assistant" and "sources" in msg:
            with st.expander("📖 Sources utilisées"):
                for source in msg["sources"]:
                    st.markdown(f"""
                    <div class="source-box">
                        <strong>📄 {source['filename']}</strong><br>
                        <small>{source['text'][:200]}...</small>
                    </div>
                    """, unsafe_allow_html=True)


# ============================================================
# GESTION DES QUESTIONS
# ============================================================

if prompt := st.chat_input("Posez votre question sur les documents..."):
    # Ajouter le message utilisateur
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)
    
    with st.chat_message("assistant"):
        # === CAS 1: AUCUN DOCUMENT CHARGÉ ===
        if not st.session_state.documents_indexed or not st.session_state.documents:
            response = NO_DOCUMENT_MESSAGE
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
        
        # === CAS 2: DOCUMENTS DISPONIBLES - RAG ===
        else:
            placeholder = st.empty()
            
            # Charger le modèle d'embeddings
            embedding_model = load_embedding_model()
            
            if embedding_model is None:
                response = "❌ Erreur: Modèle d'embeddings non disponible."
                placeholder.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
            else:
                # Rechercher les chunks pertinents
                with st.spinner("🔍 Recherche dans les documents..."):
                    relevant_chunks = search_similar_chunks(
                        prompt, 
                        st.session_state.faiss_index,
                        st.session_state.chunks,
                        embedding_model,
                        top_k=RAG_CONFIG["top_k_results"]
                    )
                
                if not relevant_chunks:
                    response = "Je n'ai pas trouvé d'information pertinente dans les documents fournis pour répondre à cette question."
                    placeholder.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                else:
                    # Construire le prompt RAG
                    system_prompt, user_prompt = build_rag_prompt(prompt, relevant_chunks)
                    
                    # Générer la réponse avec streaming
                    response = ""
                    for chunk in call_ollama(user_prompt, system_prompt):
                        response += chunk
                        placeholder.markdown(response + "▌")
                    
                    placeholder.markdown(response)
                    
                    # Sauvegarder avec les sources
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": response,
                        "sources": relevant_chunks
                    })
                    
                    # Afficher les sources
                    with st.expander("📖 Sources utilisées"):
                        for source in relevant_chunks:
                            st.markdown(f"""
                            <div class="source-box">
                                <strong>📄 {source['filename']}</strong><br>
                                <small>{source['text'][:200]}...</small>
                            </div>
                            """, unsafe_allow_html=True)


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

# Vérification des dépendances
missing_deps = []
if not PDF_AVAILABLE:
    missing_deps.append("PyPDF2")
if not DOCX_AVAILABLE:
    missing_deps.append("python-docx")
if not EMBEDDINGS_AVAILABLE:
    missing_deps.append("sentence-transformers / faiss-cpu")

if missing_deps:
    st.warning(f"⚠️ Dépendances manquantes: {', '.join(missing_deps)}. Certaines fonctionnalités peuvent être limitées.")

st.markdown(
    f"""<div style='text-align: center; color: #666; font-size: 0.8rem;'>
    Assistant RAG | Modèle: {OLLAMA_CONFIG['model']} | 
    {len(st.session_state.documents)} document(s) | {len(st.session_state.chunks)} chunks
    </div>""",
    unsafe_allow_html=True
)



