FROM python:3.10-slim

# Configuration des variables d'environnement pour Python et le cache Hugging Face
ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/tmp/huggingface \
    TRANSFORMERS_CACHE=/tmp/huggingface

# Installer les dépendances système nécessaires
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Créer un utilisateur non-root (obligatoire/fortement conseillé pour Hugging Face Spaces)
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:${PATH}"

WORKDIR /home/user/app

# Copier et installer les dépendances Python
COPY --chown=user:user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Copier le reste du code de l'application
COPY --chown=user:user . .

# Créer le répertoire temporaire pour les fichiers audio de transition
RUN mkdir -p temp_audio

# Exposer le port par défaut de Hugging Face Spaces
EXPOSE 7860

# Lancer l'API FastAPI avec Uvicorn
CMD ["uvicorn", "main_api:app", "--host", "0.0.0.0", "--port", "7860"]
