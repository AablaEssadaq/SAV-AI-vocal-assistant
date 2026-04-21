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
    ar_output = 'dataset_ar_complete.csv'

    print(f"Loading {input_file} for ARABIC translation...")
    try:
        df = pd.read_csv(input_file)
    except FileNotFoundError:
        print(f"Error: Could not find '{input_file}'. Please ensure it is in the same directory.")
        sys.exit(1)
        
    print(f"Total rows to translate: {len(df)}")
    print("Starting Arabic translation. This will take several hours for the complete dataset.")
    
    df_ar = df.copy()
    
    # Translating instructions
    print("Translating 'instruction' column...")
    df_ar['instruction'] = translate_batch(df_ar['instruction'].tolist(), 'ar')
    
    # Translating responses
    print("Translating 'response' column...")
    df_ar['response'] = translate_batch(df_ar['response'].tolist(), 'ar')
    
    df_ar['language'] = 'ar'
    
    print(f"Saving to {ar_output}...")
    df_ar.to_csv(ar_output, index=False, encoding='utf-8-sig')
    print("Arabic translation completed successfully!")

if __name__ == "__main__":
    main()
