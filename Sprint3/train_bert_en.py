import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import evaluate
import numpy as np

# Load data
print("Loading English dataset...")
df = pd.read_csv('cleaned_bitext_dataset.csv')

# Drop missing values
df = df.dropna(subset=['instruction', 'intent'])

# Map labels
labels = df['intent'].unique().tolist()
label2id = {label: i for i, label in enumerate(labels)}
id2label = {i: label for i, label in enumerate(labels)}
df['label'] = df['intent'].map(label2id)

train_df, val_df = train_test_split(df[['instruction', 'label']], test_size=0.2, random_state=42)
train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)

model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize_function(examples):
    return tokenizer(examples['instruction'], padding='max_length', truncation=True, max_length=128)

tokenized_train = train_dataset.map(tokenize_function, batched=True)
tokenized_val = val_dataset.map(tokenize_function, batched=True)

model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(labels), id2label=id2label, label2id=label2id)

metric = evaluate.load("accuracy")
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels)

training_args = TrainingArguments(
    output_dir="./results_en",
    eval_strategy="epoch", # for older transformers version, or eval_strategy="epoch" for newer
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    fp16=True, # Mixed precision optimization for speed
    load_best_model_at_end=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    compute_metrics=compute_metrics,
)

if __name__ == "__main__":
    print("Starting Training for English BERT...")
    trainer.train()
    
    # Save the final best model
    model_path = "./best_model_en"
    trainer.save_model(model_path)
    tokenizer.save_pretrained(model_path)
    print(f"English BERT Training Completed and saved to {model_path}.")
