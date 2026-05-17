from fastapi import FastAPI, HTTPException, UploadFile, File, Depends
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session
from hybrid_router import HybridRouter
from database import engine, Base, InteractionLog, get_db
import uvicorn
import os
import edge_tts
import asyncio
import uuid
import shutil
from datetime import datetime
from dotenv import load_dotenv

# Create tables in PostgreSQL
Base.metadata.create_all(bind=engine)

# Load environment variables (API Keys)
load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="AI Voice Assistant SAV - Backend",
    description="API pour le routage hybride XLM-RoBERTa + Ollama Fallback",
    version="1.0.0"
)

# Load the Hybrid Router (XLM-R + Ollama logic)
print("Initializing Hybrid Router...")
router = HybridRouter()

# Whisper is now handled via Groq API in /stt for better performance

# Temporary directory for audio files
TEMP_DIR = "temp_audio"
os.makedirs(TEMP_DIR, exist_ok=True)

def log_interaction(db: Session, query: str, intent: str, score: float, res_type: str, lang: str, response: str):
    """Save interaction to PostgreSQL for admin monitoring."""
    try:
        db_log = InteractionLog(
            timestamp=datetime.now(),
            query=query,
            intent=intent,
            score=score,
            res_type=res_type,
            lang=lang,
            response=response
        )
        db.add(db_log)
        db.commit()
    except Exception as e:
        print(f"Logging error: {e}")

class ChatRequest(BaseModel):
    text: str
    history: list = None

@app.get("/")
async def root():
    return {"status": "online", "message": "API Assistant Vocal SAV opérationnelle"}

@app.post("/chat")
async def chat(request: ChatRequest, db: Session = Depends(get_db)):
    """
    Endpoint principal pour traiter une requête texte.
    Retourne l'intention détectée, le score de confiance et la réponse (déterministe ou générative).
    """
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Le texte ne peut pas être vide")
    
    try:
        print(f"Processing query: {request.text}")
        result = router.process_query(request.text, history=request.history)
        
        # Log the interaction for the Admin Dashboard
        log_interaction(
            db=db,
            query=request.text,
            intent=result.get("intent", "unknown"),
            score=result.get("confidence", 0.0),
            res_type=result.get("type", "unknown"),
            lang=result.get("language", "fr"),
            response=result.get("response", "")
        )
        
        return result
    except Exception as e:
        print(f"Error in /chat: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/stt")
async def speech_to_text(file: UploadFile = File(...)):
    """Convertit un fichier audio en texte via l'API Whisper de Groq (Rapide et sans FFmpeg local)."""
    temp_path = os.path.join(TEMP_DIR, f"{uuid.uuid4()}_{file.filename}")
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    try:
        print(f"Transcribing audio via Groq Cloud: {temp_path}")
        with open(temp_path, "rb") as audio_file:
            transcription = router.client.audio.transcriptions.create(
                model="whisper-large-v3-turbo", 
                file=audio_file
            )
        return {"text": transcription.text}
    except Exception as e:
        print(f"Erreur STT Groq: {e}")
        raise HTTPException(status_code=500, detail=f"Erreur STT: {str(e)}")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.get("/tts")
async def text_to_speech(text: str, lang: str = "fr"):
    """Génère un fichier audio à partir du texte via Edge-TTS."""
    voices = {
        "fr": "fr-FR-DeniseNeural",
        "en": "en-US-GuyNeural",
        "ar": "ar-SA-ZariyahNeural"
    }
    voice = voices.get(lang, "fr-FR-DeniseNeural")
    output_path = os.path.join(TEMP_DIR, f"tts_{uuid.uuid4()}.mp3")
    
    try:
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(output_path)
        return FileResponse(output_path, media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur TTS: {str(e)}")

if __name__ == "__main__":
    # Run the API server
    uvicorn.run(app, host="0.0.0.0", port=8000)
