import pytest
import os
import sys
from fastapi.testclient import TestClient

# Ajouter le répertoire parent au path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main_api import app

client = TestClient(app)

def test_read_root():
    """Vérifie que l'API est accessible (si un endpoint / existe)."""
    # Si vous n'avez pas de route '/', ce test échouera, c'est normal.
    response = client.get("/")
    assert response.status_code in [200, 404]

def test_chat_response():
    """Teste l'endpoint principal de chat."""
    payload = {
        "text": "Bonjour assistant",
        "history": []
    }
    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    
    data = response.json()
    assert "response" in data
    assert "intent" in data
    assert "type" in data

def test_chat_with_history():
    """Teste le chat avec un historique de conversation."""
    payload = {
        "text": "Et pour ma commande ?",
        "history": [
            {"role": "user", "content": "Bonjour"},
            {"role": "assistant", "content": "Bonjour ! Comment puis-je vous aider ?"}
        ]
    }
    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    assert "response" in response.json()

def test_tts_endpoint():
    """Vérifie que l'endpoint TTS génère bien un flux audio."""
    response = client.get("/tts?text=Test&lang=fr")
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/mpeg"
