# 🎙️ Assistant Vocal SAV IA - Multilingue & Hybride

Ce projet est un assistant vocal intelligent conçu pour automatiser le support client (SAV). Il utilise une architecture hybride combinant des modèles NLU déterministes (XLM-RoBERTa) et de l'IA générative (Llama-3 via Groq) pour offrir des réponses précises et naturelles.

## 🚀 Fonctionnalités Clés
- **Routage Hybride** : Classification des intentions via un modèle local et passage au LLM (Groq) en cas de basse confiance.
- **Support Multilingue** : Détection automatique et réponse en Français, Anglais et Arabe.
- **Interface Vocale** : Interaction via microphone (STT) et synthèse vocale (TTS) de haute qualité.
- **Dashboard Admin** : Monitoring en temps réel des KPIs (confiance, langues, volume de logs).
- **Suite de Tests** : Tests unitaires et d'intégration automatisés avec Pytest.

---

## 🛠️ Configuration et Installation

### 1. Prérequis
- Python 3.10 ou supérieur.
- Une clé API Groq (disponible gratuitement sur [Groq Cloud](https://console.groq.com/)).

### 2. Installation du projet
```bash
# Cloner le projet (si ce n'est pas déjà fait)
git clone https://github.com/AablaEssadaq/SAV-AI-vocal-assistant.git
cd SAV-AI-vocal-assistant

# Créer un environnement virtuel
python -m venv venv

# Activer l'environnement
# Sur Windows :
.\venv\Scripts\activate
# Sur Mac/Linux :
source venv/bin/activate

# Installer les dépendances
pip install -r requirements.txt
```

### 3. Variables d'environnement
Créez un fichier `.env` à la racine du projet et ajoutez votre clé API ainsi que vos identifiants de base de données PostgreSQL :
```env
GROQ_API_KEY=votre_cle_api_ici
DATABASE_URL=postgresql://utilisateur:motdepasse@localhost:5432/nom_de_la_base
```

### 4. Configuration du Modèle Local NLU (⚠️ Important)
Le dossier `models/` contenant le modèle d'intelligence artificielle entraîné (XLM-RoBERTa) n'est pas inclus sur GitHub en raison de la taille volumineuse des fichiers.
Pour pouvoir exécuter ce projet localement, vous devez :
1. Créer un dossier `models/xlmr_final/` à la racine du projet.
2. Y placer les fichiers de modèle entraîné (`model.safetensors`, `config.json`,`tokenizer_config.json`, `tokenizer.json`) ainsi que le fichier d'encodage `label_encoder.pkl`.

---

## 🏃 Exécution du Projet

Pour faire fonctionner l'ensemble du système, vous devez lancer trois terminaux séparés (avec le `venv` activé) :

### Étape 1 : Lancer le Backend (API)
Le backend gère l'intelligence, le STT et le TTS.
```bash
python main_api.py
```

### Étape 2 : Lancer l'Interface Client (Chatbot)
```bash
streamlit run streamlit_app.py
```

### Étape 3 : Lancer le Dashboard Admin (Supervision)
```bash
streamlit run admin_dashboard.py --server.port 8502
```

---

## 🧪 Tests de Qualité
Pour vérifier que tout le système est opérationnel (NLU + API), lancez la suite de tests :
```bash
python -m pytest
```

---

## 📁 Structure du Projet
- `main_api.py` : Serveur FastAPI central.
- `streamlit_app.py` : Interface utilisateur vocale.
- `admin_dashboard.py` : Outil de monitoring des performances.
- `hybrid_router.py` : Logique de décision (XLM-R vs LLM).
- `database.py` : Configuration de la base de données PostgreSQL et modèles SQLAlchemy.
- `models/` : Dossier contenant le modèle NLP XLM-Roberta entraîné et le label encoder.
- `tests/` : Suite de tests automatisés.
