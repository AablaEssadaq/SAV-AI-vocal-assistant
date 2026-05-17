import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
from datetime import datetime

# --- CONFIGURATION ---
st.set_page_config(
    page_title="SAV Admin Monitoring",
    page_icon="📊",
    layout="wide"
)

# --- STYLE PREMIUM ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .stMetric {
        background: rgba(30, 41, 59, 0.4);
        padding: 20px;
        border-radius: 15px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        transition: transform 0.3s ease;
        min-height: 160px; /* Forcer la même taille pour toutes les cartes */
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    
    .stMetric:hover {
        transform: translateY(-5px);
        background: rgba(30, 41, 59, 0.6);
    }
    
    .main-title {
        background: linear-gradient(90deg, #60a5fa, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 3rem;
        margin-bottom: 0;
    }
    
    .chart-container {
        background: rgba(15, 23, 42, 0.5);
        padding: 20px;
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    </style>
""", unsafe_allow_html=True)

# --- DATA LOADING ---
from database import engine
from sqlalchemy import inspect

def load_data():
    try:
        inspector = inspect(engine)
        if "interactions" in inspector.get_table_names():
            df = pd.read_sql_table("interactions", engine)
            if not df.empty:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                # Le code utilise la colonne 'type', on s'assure de la renommer si elle s'appelle res_type dans la BDD
                if 'res_type' in df.columns:
                    df = df.rename(columns={'res_type': 'type'})
                return df
    except Exception as e:
        st.error(f"Erreur de connexion à la base de données : {e}")
        
    return pd.DataFrame(columns=["timestamp", "query", "intent", "score", "type", "lang", "response"])

df = load_data()

# --- HEADER ---
st.markdown("<h1 class='main-title'>📊 Dashboard de Supervision SAV AI</h1>", unsafe_allow_html=True)
st.write("Analyse en temps réel des interactions, intentions et performances du modèle hybride.")

if df.empty:
    st.warning("Aucune donnée disponible pour le moment. Lancez quelques requêtes sur l'interface client !")
else:
    # --- TOP METRICS ---
    st.markdown("<br>", unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    
    with m1:
        st.metric("Volume Total", f"{len(df)} 💬")
    
    with m2:
        avg_conf = df['score'].mean()
        st.metric("Confiance Globale", f"{avg_conf:.1%}", delta=f"{(avg_conf-0.8):.1%}" if avg_conf > 0.8 else None)
    
    with m3:
        fallback_count = df[df['type'].str.contains('fallback', case=False)].shape[0]
        fallback_rate = fallback_count / len(df)
        st.metric("Taux de Fallback", f"{fallback_rate:.1%}", delta=f"-{fallback_rate:.1%}", delta_color="inverse")
        
    with m4:
        top_lang = df['lang'].mode()[0].upper() if not df['lang'].empty else "N/A"
        st.metric("Langue Dominante", top_lang)

    st.markdown("---")

    # --- CHARTS ROW 1 ---
    row1_c1, row1_c2 = st.columns([1.2, 0.8])

    with row1_c1:
        st.markdown("#### 🎯 Top Intentions Clients")
        intent_counts = df['intent'].value_counts().reset_index()
        intent_counts.columns = ['Intent', 'Count']
        fig_intents = px.bar(intent_counts, x='Count', y='Intent', orientation='h', 
                             color='Count', color_continuous_scale='Turbo',
                             template="plotly_dark", height=400)
        fig_intents.update_layout(margin=dict(l=20, r=20, t=20, b=20), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_intents, use_container_width=True)

    with row1_c2:
        st.markdown("#### 🌍 Répartition des Langues")
        lang_counts = df['lang'].value_counts().reset_index()
        lang_counts.columns = ['Langue', 'Nombre']
        fig_lang = px.pie(lang_counts, values='Nombre', names='Langue', hole=0.6,
                          color_discrete_sequence=px.colors.sequential.RdBu,
                          template="plotly_dark", height=400)
        fig_lang.update_layout(margin=dict(l=20, r=20, t=20, b=20), paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_lang, use_container_width=True)

    # --- CHARTS ROW 2 ---
    row2_c1, row2_c2 = st.columns([1.2, 0.8])

    with row2_c1:
        st.markdown("#### 📈 Évolution de la Confiance (Tendance)")
        # Lissage des données pour un graphe plus "continu"
        df_time = df.sort_values('timestamp')
        fig_conf = px.area(df_time, x='timestamp', y='score',
                           labels={'score': 'Confiance', 'timestamp': 'Date'},
                           template="plotly_dark", height=400)
        fig_conf.update_traces(line_color='#60a5fa', fillcolor='rgba(96, 165, 250, 0.2)', line_width=2)
        fig_conf.update_layout(margin=dict(l=20, r=20, t=20, b=20), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_conf, use_container_width=True)

    with row2_c2:
        st.markdown("#### ⚙️ Moteur de Réponse")
        engine_counts = df['type'].apply(lambda x: "Fallback LLM" if "fallback" in str(x).lower() else "NLU Déterministe").value_counts().reset_index()
        engine_counts.columns = ['Moteur', 'Count']
        fig_engine = px.pie(engine_counts, values='Count', names='Moteur', hole=0.6,
                            color_discrete_sequence=['#10b981', '#8b5cf6'],
                            template="plotly_dark", height=400)
        fig_engine.update_layout(margin=dict(l=20, r=20, t=20, b=20), paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_engine, use_container_width=True)

    # --- PAGINATED LOGS ---
    st.markdown("---")
    st.subheader("📑 Historique détaillé des Interactions")
    
    # Barre de recherche
    search = st.text_input("🔍 Rechercher un mot-clé (commande, intention, erreur...)", placeholder="Ex: annuler commande...")
    
    if search:
        df_filtered = df[df.apply(lambda row: search.lower() in str(row).lower(), axis=1)]
    else:
        df_filtered = df

    df_filtered = df_filtered.sort_values(by='timestamp', ascending=False)
    
    # Logique de Pagination
    items_per_page = 10
    total_items = len(df_filtered)
    total_pages = max(1, (total_items - 1) // items_per_page + 1)
    
    # Sélecteur de page aligné à gauche
    col_p1, col_p2 = st.columns([1, 3])
    with col_p1:
        page_num = st.number_input(f"Page (1 - {total_pages})", min_value=1, max_value=total_pages, step=1, value=1)
    
    start_idx = (page_num - 1) * items_per_page
    end_idx = start_idx + items_per_page
    
    st.write(f"Affichage des messages **{start_idx + 1}** à **{min(end_idx, total_items)}** sur **{total_items}**")
    
    st.dataframe(
        df_filtered.iloc[start_idx:end_idx],
        use_container_width=True,
        column_config={
            "score": st.column_config.ProgressColumn("Confiance", format="%.2f", min_value=0, max_value=1),
            "timestamp": "Date & Heure",
            "query": "Message Client",
            "intent": "Intention",
            "type": "Moteur",
            "lang": "Langue",
            "response": "Réponse de l'Assistant"
        }
    )

# --- SIDEBAR REFRESH ---
with st.sidebar:
    st.title("⚙️ Contrôle")
    st.markdown("---")
    time_now = datetime.now().strftime("%H:%M:%S")
    st.caption(f"Dernière mise à jour : {time_now}")
    if st.button("Actualiser les données 🔄", use_container_width=True):
        st.rerun()
    
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.info("""
    **Note :** Le dashboard analyse les logs stockés en temps réel dans la base de données PostgreSQL. 
    Les données sont rafraîchies à chaque action sur l'interface.
    """)
