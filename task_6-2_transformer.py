import sys
import numpy as np
import pandas as pd
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    Trainer, 
    TrainingArguments
)
from sklearn.metrics import accuracy_score, classification_report, f1_score

# --- KONFIGURACJA ---
DATA_DIR = Path("data/task_6-2")
TRAIN_TEXT = DATA_DIR / "training_set_clean_only_text.txt"
TRAIN_TAGS = DATA_DIR / "training_set_clean_only_tags.txt"

TEST_DIR = Path("data/task6_test/Task6/task 02")
TEST_TEXT = TEST_DIR / "test_set_only_text.txt"
TEST_TAGS = TEST_DIR / "test_set_only_tags.txt"

OUTPUT_FILE = Path("output/task_6-2_bert_predictions.txt")
MODEL_NAME = "allegro/herbert-base-cased"
TRAINED_MODEL_DIR = Path("./trained_model_task2") 
NUM_LABELS = 3  # 0: Neutral, 1: Cyberbullying, 2: Hate Speech

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Task2Dataset(Dataset):
    def __init__(self, encodings, labels=None):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

    def __len__(self):
        return len(self.encodings['input_ids'])

class WeightedTrainer(Trainer):
    def __init__(self, class_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights)
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    micro_f1 = f1_score(labels, preds, average='micro')
    macro_f1 = f1_score(labels, preds, average='macro')
    acc = accuracy_score(labels, preds)
    return {'accuracy': acc, 'micro_f1': micro_f1, 'macro_f1': macro_f1}

def load_text_data(path):
    if not path.exists():
        sys.exit(f"Błąd: Nie znaleziono pliku {path}")
    return path.read_text(encoding="utf-8").splitlines()

def model_exists(model_dir):
    """Sprawdza czy w katalogu istnieje wytrenowany model"""
    model_dir = Path(model_dir)
    config_file = model_dir / "config.json"
    model_file = model_dir / "pytorch_model.bin"
    model_file_safetensors = model_dir / "model.safetensors"
    
    return model_dir.exists() and config_file.exists() and (model_file.exists() or model_file_safetensors.exists())

def main():
    print(f"Używane urządzenie: {device}")
    
    # 1. Wczytanie danych
    print("--- 1. Wczytywanie danych ---")
    train_texts = load_text_data(TRAIN_TEXT)
    train_labels = np.loadtxt(TRAIN_TAGS, dtype=int)

    # Obliczenie wag dla 3 klas
    classes, counts = np.unique(train_labels, return_counts=True)
    total = len(train_labels)
    n_classes = len(classes)
    
    weights = []
    print("Rozkład klas:")
    for cls, count in zip(classes, counts):
        w = total / (n_classes * count)
        weights.append(w)
        print(f"  Klasa {cls}: {count} wystąpień (Waga: {w:.2f})")
    
    if len(weights) < 3:
        weights = [1.0, 1.0, 1.0]

    # 2. Sprawdzenie czy model już istnieje
    if model_exists(TRAINED_MODEL_DIR):
        print(f"\n--- Model znaleziony w {TRAINED_MODEL_DIR} - ładowanie ---")
        tokenizer = AutoTokenizer.from_pretrained(TRAINED_MODEL_DIR)
        model = AutoModelForSequenceClassification.from_pretrained(TRAINED_MODEL_DIR)
        model.to(device)
        print("Model załadowany pomyślnie!")
    else:
        print(f"\n--- Brak modelu w {TRAINED_MODEL_DIR} - rozpoczynam trening ---")
        
        # 2a. Tokenizacja
        print(f"--- 2. Tokenizacja ({MODEL_NAME}) ---")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=128)
        train_dataset = Task2Dataset(train_encodings, train_labels)

        # 3. Model
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_LABELS)
        model.to(device)

        # 4. Konfiguracja treningu
        training_args = TrainingArguments(
            output_dir='./results_task2',
            num_train_epochs=4,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=32,
            warmup_steps=300,
            weight_decay=0.01,
            logging_dir='./logs_task2',
            logging_steps=50,
            save_strategy="no",
            learning_rate=2e-5,
            fp16=True if torch.cuda.is_available() else False,
            use_cpu=not torch.cuda.is_available()
        )

        trainer = WeightedTrainer(
            class_weights=weights,
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            compute_metrics=compute_metrics
        )

        # 5. Trening
        print("\n--- 3. Rozpoczynam trening (3 klasy) ---")
        trainer.train()
        
        # 6. Zapisanie modelu
        print(f"\n--- 4. Zapisywanie wytrenowanego modelu do {TRAINED_MODEL_DIR} ---")
        TRAINED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(TRAINED_MODEL_DIR)
        tokenizer.save_pretrained(TRAINED_MODEL_DIR)
        print("Model zapisany pomyślnie!")

    # 7. Predykcja
    if TEST_TEXT.exists():
        print("\n--- Generowanie predykcji ---")
        test_texts = load_text_data(TEST_TEXT)
        test_encodings = tokenizer(test_texts, truncation=True, padding=True, max_length=128)
        test_dataset = Task2Dataset(test_encodings)

        # Trainer do predykcji
        prediction_args = TrainingArguments(
            output_dir='./results_task2',
            per_device_eval_batch_size=32,
            fp16=True if device.type == 'cuda' else False,
        )
        
        trainer = Trainer(
            model=model,
            args=prediction_args
        )

        predictions = trainer.predict(test_dataset)
        preds = np.argmax(predictions.predictions, axis=-1)

        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT_FILE.write_text("\n".join(map(str, preds)), encoding="utf-8")
        
        if TEST_TAGS.exists():
            y_test_true = np.loadtxt(TEST_TAGS, dtype=int)
            print("\n" + "="*40)
            print("WYNIKI TRANSFORMER (TASK 6-2):")
            print("="*40)
            print(classification_report(y_test_true, preds, 
                                        target_names=['Neutral', 'Cyberbullying', 'HateSpeech'], 
                                        digits=4))
    
    print("\nGotowe.")

if __name__ == "__main__":
    main()