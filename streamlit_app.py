import streamlit as st
import requests
import json
import time

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(
    page_title="SAV Assistant AI",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- DESIGN PREMIUM CSS ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .stApp {
        background: radial-gradient(circle at top right, #1e293b, #0f172a);
        color: #f8fafc;
    }
    
    .main-card {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 24px;
        padding: 30px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
    }
    
    .bot-response {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
        padding: 20px;
        border-radius: 15px 15px 15px 0px;
        margin: 10px 0;
        box-shadow: 0 4px 15px rgba(16, 185, 129, 0.2);
    }
    
    .user-query {
        background: #334155;
        color: white;
        padding: 15px;
        border-radius: 15px 15px 0px 15px;
        margin: 10px 0;
        text-align: right;
        margin-left: auto;
        max-width: 80%;
    }
    
    .status-badge {
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
    }
    
    .badge-deterministic { background: #064e3b; color: #34d399; }
    .badge-generative { background: #4c1d95; color: #a78bfa; }
    </style>
""", unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/4712/4712035.png", width=100)
    st.title("Système de Contrôle")
    st.markdown("---")
    st.info("**Statut du Pipeline** : \n\n ✅ Données (Sprint 1)\n ✅ Baseline (Sprint 2)\n ✅ BERT/RoBERTa (Sprint 4)\n ✅ Hybride/Ollama (Sprint 5)\n 🚀 Interface (Sprint 6)")
    
    st.write("### Paramètres")
    confidence_threshold = st.slider("Seuil de Confiance", 0.0, 1.0, 0.60)
    
    if st.button("Réinitialiser la conversation"):
        st.session_state.messages = []
        st.rerun()

# --- MAIN UI ---
st.markdown("<div class='main-card'>", unsafe_allow_html=True)
st.title("🎙️ Assistant Vocal SAV Intelligent")
st.caption("Support multilingue avancé | Détection d'intentions hybride | Fallback LLM")

# Initialisation du chat
if "messages" not in st.session_state:
    st.session_state.messages = []

# Affichage de l'historique
for message in st.session_state.messages:
    if message["role"] == "user":
        st.markdown(f"<div class='user-query'>{message['content']}</div>", unsafe_allow_html=True)
    else:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(message["content"])
            if "meta" in message:
                st.caption(f"Intention: {message['meta']['intent']} | Confiance: {message['meta']['score']:.2f}")

# Zone d'entrée
st.markdown("### 🗣️ Parlez ou écrivez")
col1, col2 = st.columns([0.8, 0.2])

with col1:
    query = st.chat_input("Posez votre question ici...")

with col2:
    audio_file = st.file_uploader("", type=["wav", "mp3", "m4a"], label_visibility="collapsed")

# Gestion du texte issu de l'audio
if audio_file:
    with st.spinner("Transcription de votre voix..."):
        try:
            files = {"file": audio_file.getvalue()}
            stt_res = requests.post("http://localhost:8000/stt", files={"file": (audio_file.name, audio_file.getvalue())})
            if stt_res.status_code == 200:
                query = stt_res.json().get("text", "")
                st.info(f"Transcription : {query}")
            else:
                st.error("Erreur lors de la transcription audio.")
        except Exception as e:
            st.error(f"Erreur connexion STT : {e}")

if query:
    # Affichage utilisateur
    st.markdown(f"<div class='user-query'>{query}</div>", unsafe_allow_html=True)
    st.session_state.messages.append({"role": "user", "content": query})
    
    # Appel API Chat
    with st.spinner("L'IA réfléchit..."):
        try:
            response = requests.post("http://localhost:8000/chat", json={"text": query}, timeout=45)
            if response.status_code == 200:
                data = response.json()
                
                # Formatage de la réponse
                res_type = data.get("type", "unknown")
                intent = data.get("intent", "N/A")
                score = data.get("confidence", 0.0)
                ans_text = data.get("response", "Désolé, une erreur est survenue.")
                
                # Détection simple de langue pour le TTS
                def get_lang(t):
                    if any("\u0600" <= c <= "\u06FF" for c in t): return "ar"
                    # Simple heuristic: English keywords
                    if any(word in t.lower() for word in ["order", "shipping", "cancel", "thank"]): return "en"
                    return "fr"
                
                lang = get_lang(query)
                
                # Badge de type
                badge_class = "badge-deterministic" if "deterministic" in res_type else "badge-generative"
                label = "Réponse Officielle" if "deterministic" in res_type else "IA Générative"
                
                full_response = f"""
                <div class='bot-response'>
                    <span class='status-badge {badge_class}'>{label}</span><br><br>
                    {ans_text}
                </div>
                """
                
                st.markdown(full_response, unsafe_allow_html=True)
                
                # Vocalisation (TTS)
                try:
                    tts_res = requests.get(f"http://localhost:8000/tts?text={ans_text}&lang={lang}")
                    if tts_res.status_code == 200:
                        st.audio(tts_res.content, format="audio/mp3", autoplay=True)
                except:
                    pass

                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": full_response,
                    "meta": {"intent": intent, "score": score}
                })
                
            else:
                st.error(f"Erreur API: {response.status_code}")
        except Exception as e:
            st.error(f"Impossible de contacter le serveur backend. Vérifiez que main_api.py est lancé. ({e})")

st.markdown("</div>", unsafe_allow_html=True)
