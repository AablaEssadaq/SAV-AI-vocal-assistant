import os
import json
import pickle
import torch
import requests
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class HybridRouter:
    def __init__(self, model_path="models/xlmr_final", encoder_path="Sprint 4/results xlm-roberta/label_encoder.pkl", responses_path="responses.json"):
        print("Loading NLU Model...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.device = torch.device("cpu") # Force CPU to avoid CUDA kernel incompatibility
        self.model.to(self.device).eval()

        print("Loading Label Encoder...")
        with open(encoder_path, 'rb') as f:
            self.le = pickle.load(f)
        
        print("Loading Predefined Responses...")
        with open(responses_path, 'r', encoding='utf-8') as f:
            self.responses = json.load(f)

        self.threshold = 0.60
        self.ollama_url = "http://localhost:11434/api/generate"
        self.ollama_model = "llama3"

    def is_relevant_to_sav(self, query):
        """Asks Ollama if the query is related to e-commerce support."""
        print(f"Validating context relevance via Ollama...")
        prompt = f"""Détermine si la requête suivante concerne le support client (SAV) d'un site e-commerce (commandes, factures, retours, livraisons, compte client).
Réponds uniquement par OUI ou NON.

Requête: "{query}"
Réponse:"""
        
        try:
            response = requests.post(self.ollama_url, json={
                "model": self.ollama_model,
                "prompt": prompt,
                "stream": False
            }, timeout=30)
            
            if response.status_code == 200:
                answer = response.json().get('response', "").strip().upper()
                return "OUI" in answer
            return True # Default to True if API fails to avoid blocking
        except Exception as e:
            print(f"Warning: Relevance check failed ({e}). Proceeding to NLU.")
            return True

    def predict_intent(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
            confidence, predicted_idx = torch.max(probabilities, dim=-1)
        
        intent = self.le.inverse_transform([predicted_idx.item()])[0]
        return intent, confidence.item()

    def get_ollama_fallback(self, query):
        print(f"Handling query via Ollama ({self.ollama_model})...")
        prompt = f"""Tu es un assistant SAV intelligent. 
Réponds de manière professionnelle et courtoise. 
SI LA QUESTION EST HORS-SUJET (ex: météo, culture), réponds poliment que tu es là pour aider avec les commandes et le SAV.
RÉPONDS IMPÉRATIVEMENT DANS LA MÊME LANGUE QUE LE CLIENT (FR/EN/AR).

Client: {query}
Assistant:"""
        
        try:
            response = requests.post(self.ollama_url, json={
                "model": self.ollama_model,
                "prompt": prompt,
                "stream": False
            }, timeout=30)
            
            if response.status_code == 200:
                return response.json().get('response', "Désolé, je ne peux pas traiter votre requête.")
            return f"Erreur Ollama: {response.status_code}"
        except Exception as e:
            return f"Erreur connection Ollama: {str(e)}"

    def process_query(self, text):
        # Step 1: Relevance Check (Gating)
        if not self.is_relevant_to_sav(text):
            print("Relevance check: NO (Out of Scope)")
            # Route immediately to Ollama for out-of-scope reply
            llm_response = self.get_ollama_fallback(text)
            return {
                "type": "generative_fallback (OOD)",
                "intent": "out_of_scope",
                "confidence": 0.0,
                "response": llm_response
            }

        # Step 2: Intent Classification
        intent, score = self.predict_intent(text)
        print(f"Detected Intent: {intent} (Confidence: {score:.2f})")

        if score >= self.threshold:
            # Deterministic Branch
            response = self.responses.get(intent, "Désolé, je n'ai pas de réponse prédéfinie.")
            return {
                "type": "deterministic",
                "intent": intent,
                "confidence": score,
                "response": response
            }
        else:
            # Low confidence branch
            llm_response = self.get_ollama_fallback(text)
            return {
                "type": "generative_fallback (Low Confidence)",
                "intent": intent,
                "confidence": score,
                "response": llm_response
            }

if __name__ == "__main__":
    router = HybridRouter()
    
    test_queries = [
        "J'aimerais annuler ma commande 12345",
        "Comment puis-je modifier mon adresse ?",
        "Fait-il beau à Casablanca aujourd'hui ?", # Target: Out of scope
        "Qui est le président de la France ?", # Target: Out of scope
        "Bonjour, j'ai un souci mais je ne sais pas comment expliquer." # Ambiguous
    ]

    for i, q in enumerate(test_queries):
        print(f"\n--- Test {i+1} ---")
        print(f"Query: {q}")
        try:
            result = router.process_query(q)
            print(f"Type: {result['type']} | Intent: {result['intent']}")
            print(f"Final Response: {result['response'][:150]}...")
        except Exception as e:
            print(f"Error during test: {str(e)}")
