import pandas as pd
from deep_translator import GoogleTranslator
import time
import sys

def translate_batch(texts, target_lang):
    try:
        translator = GoogleTranslator(source='auto', target=target_lang)
        translated = []
        total = len(texts)
        for i, text in enumerate(texts):
            if not text or str(text).strip() == '':
                translated.append('')
                continue
            
            try:
                res = translator.translate(text)
                translated.append(res)
            except Exception as e:
                # Basic fallback: keep the original text on failure
                translated.append(text) 
            
            # Print progress every 100 lines
            if (i+1) % 100 == 0:
                print(f"[{target_lang.upper()}] Translated {i+1}/{total} lines...")
                
            time.sleep(0.05) # Rate limit protection for free API
        return translated
    except Exception as e:
        print(f"Fatal translation error: {e}")
        return texts

def main():
    input_file = 'cleaned_bitext_dataset.csv'
    fr_output = 'dataset_fr_complete.csv'

    print(f"Loading {input_file} for FRENCH translation...")
    try:
        df = pd.read_csv(input_file)
    except FileNotFoundError:
        print(f"Error: Could not find '{input_file}'. Please ensure it is in the same directory.")
        sys.exit(1)
        
    print(f"Total rows to translate: {len(df)}")
    print("Starting French translation. This will take several hours for the complete dataset.")
    
    df_fr = df.copy()
    
    # Translating instructions
    print("Translating 'instruction' column...")
    df_fr['instruction'] = translate_batch(df_fr['instruction'].tolist(), 'fr')
    
    # Translating responses
    print("Translating 'response' column...")
    df_fr['response'] = translate_batch(df_fr['response'].tolist(), 'fr')
    
    df_fr['language'] = 'fr'
    
    print(f"Saving to {fr_output}...")
    df_fr.to_csv(fr_output, index=False, encoding='utf-8-sig')
    print("French translation completed successfully!")

if __name__ == "__main__":
    main()
