from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from hybrid_router import HybridRouter
import uvicorn
import os

# Initialize FastAPI app
app = FastAPI(
    title="AI Voice Assistant SAV - Backend",
    description="API pour le routage hybride XLM-RoBERTa + Ollama Fallback",
    version="1.0.0"
)

# Load the Hybrid Router (XLM-R + Ollama logic)
print("Initializing Hybrid Router...")
router = HybridRouter()

class ChatRequest(BaseModel):
    text: str

@app.get("/")
async def root():
    return {"status": "online", "message": "API Assistant Vocal SAV opérationnelle"}

@app.post("/chat")
async def chat(request: ChatRequest):
    """
    Endpoint principal pour traiter une requête texte.
    Retourne l'intention détectée, le score de confiance et la réponse (déterministe ou générative).
    """
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Le texte ne peut pas être vide")
    
    try:
        print(f"Processing query: {request.text}")
        result = router.process_query(request.text)
        return result
    except Exception as e:
        print(f"Error in /chat: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    # Run the API server
    uvicorn.run(app, host="0.0.0.0", port=8000)
