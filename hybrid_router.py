import os
import json
import pickle
import torch
import requests
import re
from openai import OpenAI
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

# Load env variables at the top level
load_dotenv()

class HybridRouter:
    def __init__(self, model_path="aablaess/SAV-xlm-Roberta", encoder_path="aablaess/SAV-xlm-Roberta", responses_path="responses.json"):
        print("Loading NLU Model...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.device = torch.device("cpu")
        self.model.to(self.device).eval()

        print("Loading Label Encoder...")
        # Si encoder_path est un identifiant de dépôt Hugging Face (contient '/') et n'est pas un chemin local existant
        if "/" in encoder_path and not os.path.exists(encoder_path):
            print(f"Downloading label_encoder.pkl from Hugging Face repo {encoder_path}...")
            resolved_encoder_path = hf_hub_download(repo_id=encoder_path, filename="label_encoder.pkl")
        else:
            resolved_encoder_path = encoder_path

        with open(resolved_encoder_path, 'rb') as f:
            self.le = pickle.load(f)
        
        print("Loading Predefined Responses...")
        with open(responses_path, 'r', encoding='utf-8') as f:
            self.responses = json.load(f)

        self.threshold = 0.60
        
        # Configuration API Groq (Ultra-rapide et gratuit)
        self.api_key = os.getenv("GROQ_API_KEY")
        self.client = OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=self.api_key
        )
        self.llm_model = "llama-3.3-70b-versatile"

    def analyze_query_context(self, query):
        """Detects SAV relevance and language using Groq API with high precision."""
        print(f"Analyzing context via Groq API...")
        prompt = f"""You are a Customer Support Routing Expert. Analyze this user query:
"{query}"

Return a strict JSON object:
{{
  "is_sav": boolean,
  "language": "fr" | "en" | "ar",
  "reason": "short explanation"
}}
Rules:
- is_sav: true if it's about orders, returns, support, or general help.
- language: Detect the language of the query. Be very precise (fr, en, or ar).
- If the query is off-topic (weather, general knowledge), set is_sav to false."""
        
        try:
            response = self.client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"}
            )
            data = json.loads(response.choices[0].message.content)
            return data
        except Exception as e:
            print(f"Warning: Context check failed ({e}).")
            return {"is_sav": True, "language": "fr"} # Default fallback

    def predict_intent(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
            confidence, predicted_idx = torch.max(probabilities, dim=-1)
        
        intent = self.le.inverse_transform([predicted_idx.item()])[0]
        return intent, confidence.item()

    def get_llm_fallback(self, query, history=None, lang="fr"):
        print(f"Handling fallback via Groq API...")
        
        # Construction des messages avec historique
        messages = [
            {"role": "system", "content": f"Tu es un assistant SAV intelligent, poli et professionnel. RÉPONDS IMPÉRATIVEMENT EN {lang.upper()}. Si la question est hors-sujet, explique poliment que tu ne traites que le support client."}
        ]
        
        if history:
            messages.extend(history)
            
        messages.append({"role": "user", "content": query})
        
        try:
            response = self.client.chat.completions.create(
                model=self.llm_model,
                messages=messages,
                max_tokens=300
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Désolé, j'ai rencontré une erreur technique. ({str(e)})"

    def translate_response(self, text, target_lang):
        """Traduit une réponse prédéfinie vers la langue cible via Groq."""
        if target_lang == "en":
            return text
            
        print(f"Translating response to {target_lang}...")
        prompt = f"""Traduis le message SAV suivant en {target_lang.upper()}. 
Garde un ton professionnel. Ne change pas le sens.

Message: {text}
Traduction:"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500
            )
            return response.choices[0].message.content
        except:
            return text

    def clean_response(self, text):
        """Remplace les variables {{ }} par des termes génériques plus propres."""
        replacements = {
            r"\{\{Order Number\}\}": "votre commande",
            r"\{\{Refund Amount\}\}": "votre remboursement",
            r"\{\{Delivery Date\}\}": "votre livraison",
            r"\{\{Customer Name\}\}": "cher client",
            r"\{\{Order ID\}\}": "votre commande"
        }
        for pattern, replacement in replacements.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        return text

    def process_query(self, text, history=None):
        # Étape 1 : Analyse de contexte et langue
        context = self.analyze_query_context(text)
        lang = context.get("language", "fr")

        if not context.get("is_sav", True):
            print(f"Relevance check: NO (Out of Scope) - Lang: {lang}")
            llm_response = self.get_llm_fallback(text, history=history, lang=lang)
            return {
                "type": "generative_fallback (OOD)",
                "intent": "out_of_scope",
                "confidence": 0.0,
                "response": llm_response,
                "language": lang
            }

        # Étape 2 : Classification d'intention
        intent, score = self.predict_intent(text)
        print(f"Detected Intent: {intent} (Confidence: {score:.2f})")

        if score >= self.threshold:
            # Branche "Intelligence Assistée" (Conformité Cahier des Charges : Raisonnement)
            print(f"Generating intelligent response for intent: {intent}...")
            
            # On récupère la base de connaissance pour cette intention
            kb_info = self.responses.get(intent, "Traiter la demande du client avec professionnalisme.")
            
            # On demande au LLM de raisonner et de répondre simplement
            messages = [
                {"role": "system", "content": f"Tu es un assistant SAV intelligent. BASE DE CONNAISSANCE POUR CETTE INTENTION ({intent}) : '{kb_info}'. CONSIGNES : 1. Analyse la requête et l'historique. 2. Utilise la base de connaissance pour donner une réponse CORRECTE et SIMPLE. 3. Sois naturel et aide RÉELLEMENT le client. 4. Réponds UNIQUEMENT en {lang.upper()}. 5. Sois concis."}
            ]
            
            if history:
                messages.extend(history)
            
            messages.append({"role": "user", "content": text})
            
            try:
                response = self.client.chat.completions.create(
                    model=self.llm_model,
                    messages=messages,
                    max_tokens=400
                )
                final_ans = response.choices[0].message.content
            except:
                # Fallback de secours si l'IA échoue
                final_ans = self.clean_response(kb_info)

            return {
                "type": "intelligent_deterministic",
                "intent": intent,
                "confidence": score,
                "response": final_ans,
                "language": lang
            }
        else:
            # Branche Fallback LLM
            llm_response = self.get_llm_fallback(text, history=history, lang=lang)
            return {
                "type": "generative_fallback (Low Confidence)",
                "intent": intent,
                "confidence": score,
                "response": llm_response,
                "language": lang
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
