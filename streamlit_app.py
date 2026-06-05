import streamlit as st
import requests
import json
import time
import os
from streamlit_mic_recorder import mic_recorder

# --- CONFIGURATION DE L'API BACKEND ---
# Utilise la variable d'environnement BACKEND_URL si définie, sinon celle du Space HF
BACKEND_URL = os.getenv("BACKEND_URL", "https://aablaess-sav-ai-backend.hf.space").rstrip("/")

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
    st.markdown("""
        <div style="display: flex; justify-content: center; margin-bottom: 10px;">
            <img src="https://cdn-icons-png.flaticon.com/512/4712/4712035.png" width="80">
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<h1 style='text-align: center; margin-top: 0;'>Système de Contrôle</h1>", unsafe_allow_html=True)
    st.markdown("---")
    
    st.write("### Paramètres")
    confidence_threshold = 0.60
    st.write(f"Seuil de Confiance: **{confidence_threshold}**")
    
    if st.button("Réinitialiser la conversation"):
        st.session_state.messages = []
        st.session_state.recorder_id = 0
        st.rerun()

# --- INITIALISATION ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "recorder_id" not in st.session_state:
    st.session_state.recorder_id = 0

# --- HEADER ---
st.title("🎙️ Assistant Vocal SAV Intelligent")
st.caption("Support multilingue avancé | Détection d'intentions hybride | Fallback LLM")

# --- AFFICHAGE DE L'HISTORIQUE ---
for i, message in enumerate(st.session_state.messages):
    if message["role"] == "user":
        st.markdown(f"<div class='user-query'>{message['content']}</div>", unsafe_allow_html=True)
    else:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(message["content"], unsafe_allow_html=True)
            if "meta" in message:
                st.caption(f"Intention: {message['meta']['intent']} | Confiance: {message['meta']['score']:.2f}")
            
            # Gestion de l'audio si besoin
            if message.get("audio_needed") and i == len(st.session_state.messages) - 1:
                try:
                    tts_res = requests.get(f"{BACKEND_URL}/tts?text={message['plain_text']}&lang={message['lang']}")
                    if tts_res.status_code == 200:
                        st.audio(tts_res.content, format="audio/mp3", autoplay=True)
                        message["audio_needed"] = False # Ne pas rejouer
                except:
                    pass

# --- ZONE DE MICRO (Bas de page) ---
st.markdown("<div style='text-align: center; margin-top: 50px; margin-bottom: 20px;'>", unsafe_allow_html=True)
st.write("### 🎙️ Appuyez pour parler")
audio_data = mic_recorder(
    start_prompt="Démarrer la communication vocale",
    stop_prompt="Terminer et écouter la réponse",
    key=f"recorder_{st.session_state.recorder_id}"
)
st.markdown("</div>", unsafe_allow_html=True)

# --- TRAITEMENT DES DONNÉES ---
if audio_data:
    with st.spinner("L'IA réfléchit..."):
        try:
            # 1. STT
            files = {"file": ("recording.wav", audio_data['bytes'], "audio/wav")}
            stt_res = requests.post(f"{BACKEND_URL}/stt", files=files)
            if stt_res.status_code == 200:
                query = stt_res.json().get("text", "").strip()
                if query:
                    st.session_state.messages.append({"role": "user", "content": query})
                    
                    # 2. Chat API
                    history = []
                    for m in st.session_state.messages[:-1]: # Exclure le dernier message utilisateur qui va dans 'text'
                        history.append({"role": m["role"], "content": m.get("plain_text", m["content"])})
                    
                    payload = {"text": query, "history": history[-10:]}
                    response = requests.post(f"{BACKEND_URL}/chat", json=payload, timeout=45)
                    
                    if response.status_code == 200:
                        data = response.json()
                        ans_text = data.get("response", "")
                        
                        # Formatage HTML
                        badge_class = "badge-deterministic" if "deterministic" in data.get("type", "") else "badge-generative"
                        label = "Réponse Officielle" if "deterministic" in data.get("type", "") else "IA Générative"
                        full_html = f"""
                        <div class='bot-response'>
                            <span class='status-badge {badge_class}'>{label}</span><br><br>
                            {ans_text}
                        </div>
                        """
                        
                        st.session_state.messages.append({
                            "role": "assistant", 
                            "content": full_html,
                            "plain_text": ans_text,
                            "meta": {"intent": data.get("intent", "N/A"), "score": data.get("confidence", 0.0)},
                            "audio_needed": True,
                            "lang": data.get("language", "fr")
                        })
                        
                        st.session_state.recorder_id += 1
                        st.rerun() # On rerun pour que le message apparaisse AU-DESSUS du micro
        except Exception as e:
            st.error(f"Erreur : {e}")

# Espacement final pour le scroll
st.markdown("<div style='margin-bottom: 100px;'></div>", unsafe_allow_html=True)
