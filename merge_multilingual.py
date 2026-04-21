import pandas as pd
import sys
import os

def main():
    en_file = 'cleaned_bitext_dataset.csv'
    fr_file = 'dataset_fr_complete.csv'
    ar_file = 'dataset_ar_complete.csv'
    multi_output = 'dataset_multilingual_complete.csv'

    print("Checking for all 3 required datasets...")
    
    missing_files = []
    for file in [en_file, fr_file, ar_file]:
        if not os.path.exists(file):
            missing_files.append(file)
            
    if missing_files:
        print(f"Error: Missing the following files: {', '.join(missing_files)}")
        print("Please ensure your teammates have finished generating 'dataset_fr_complete.csv' and 'dataset_ar_complete.csv', and put them in this folder.")
        sys.exit(1)

    print("Loading datasets...")
    df_en = pd.read_csv(en_file)
    df_fr = pd.read_csv(fr_file)
    df_ar = pd.read_csv(ar_file)

    # Ensure English has the language column
    df_en['language'] = 'en'
    
    # Ensure all datasets have roughly the same number of rows to avoid merging partial files accidentally
    len_en = len(df_en)
    if not (abs(len(df_fr) - len_en) < 100 and abs(len(df_ar) - len_en) < 100):
        print(f"WARNING: The datasets have different row counts (EN: {len_en}, FR: {len(df_fr)}, AR: {len(df_ar)}). Are you sure the translations finished completely?")
        response = input("Do you want to proceed with the merge anyway? (y/n): ")
        if response.lower() != 'y':
            print("Aborting merge.")
            sys.exit(0)

    print("Merging datasets into one multilingual file...")
    df_multi = pd.concat([df_en, df_fr, df_ar], ignore_index=True)
    
    print(f"Saving to {multi_output}...")
    df_multi.to_csv(multi_output, index=False, encoding='utf-8-sig')
    
    print(f"Success! Multilingual dataset created with {len(df_multi)} total rows.")

if __name__ == "__main__":
    main()
