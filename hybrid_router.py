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

    def predict_intent(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
            confidence, predicted_idx = torch.max(probabilities, dim=-1)
        
        intent = self.le.inverse_transform([predicted_idx.item()])[0]
        return intent, confidence.item()

    def get_ollama_fallback(self, query):
        print(f"Confidence low. Falling back to Ollama ({self.ollama_model})...")
        prompt = f"""Tu es un assistant SAV (Service Après-Vente) intelligent. 
Réponds avec professionnalisme et courtoisie à la demande du client. 
RÉPONDS IMPÉRATIVEMENT DANS LA MÊME LANGUE QUE LE CLIENT.

Client: {query}
Assistant:"""
        
        try:
            response = requests.post(self.ollama_url, json={
                "model": self.ollama_model,
                "prompt": prompt,
                "stream": False
            }, timeout=30)
            
            if response.status_code == 200:
                return response.json().get('response', "Désolé, je ne peux pas traiter votre requête pour le moment.")
            else:
                return f"Erreur Ollama: {response.status_code}"
        except Exception as e:
            return f"Erreur connection Ollama: {str(e)}"

    def process_query(self, text):
        intent, score = self.predict_intent(text)
        print(f"Detected Intent: {intent} (Confidence: {score:.2f})")

        if score >= self.threshold:
            # Deterministic Branch
            response = self.responses.get(intent, "Désolé, je n'ai pas de réponse prédéfinie pour cette intention.")
            return {
                "type": "deterministic",
                "intent": intent,
                "confidence": score,
                "response": response
            }
        else:
            # Generative Fallback Branch
            llm_response = self.get_ollama_fallback(text)
            return {
                "type": "generative_fallback",
                "intent": intent,
                "confidence": score,
                "response": llm_response
            }

if __name__ == "__main__":
    # Test cases
    router = HybridRouter()
    
    test_queries = [
        "I want to cancel my order please", # High confidence target
        "Comment puis-je modifier mon adresse de livraison ?", # High confidence target (FR)
        "هل يمكنني الحصول على فاتورة؟", # High confidence target (AR)
        "What is the weather like today?", # Low confidence target (Out of scope)
        "Bonjour, j'ai un problème étrange avec ma boîte mais je ne sais pas quoi." # Ambiguous
    ]

    for i, q in enumerate(test_queries):
        print(f"\n--- Test {i+1} ---")
        try:
            result = router.process_query(q)
            # Safe print for the response
            print(f"Type: {result['type']} | Intent: {result['intent']} | Score: {result['confidence']:.2f}")
            print(f"Response (Snippet): {result['response'][:100]}...")
        except Exception as e:
            print(f"Error during test: {str(e)}")
