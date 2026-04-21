import pandas as pd
import json
import os
import pickle

def prepare_assets():
    csv_path = "dataset_multilingual_complete.csv"
    output_json = "responses.json"
    encoder_path = os.path.join("Sprint 4", "results xlm-roberta", "label_encoder.pkl")
    
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return

    print(f"Reading {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # We want a mapping of intent -> one sample response
    # In this dataset, responses for the same intent are often similar templates.
    # We take the first one found for each intent.
    mapping = df.drop_duplicates(subset=['intent']).set_index('intent')['response'].to_dict()
    
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(mapping, f, ensure_ascii=False, indent=4)
    
    print(f"Successfully created {output_json} with {len(mapping)} intents.")

    # Check labels
    if os.path.exists(encoder_path):
        with open(encoder_path, 'rb') as f:
            le = pickle.load(f)
            print(f"Loaded label encoder with classes: {le.classes_}")

if __name__ == "__main__":
    prepare_assets()
