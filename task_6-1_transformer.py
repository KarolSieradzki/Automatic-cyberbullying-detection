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
    TrainingArguments,
    TrainerCallback
)
from sklearn.metrics import accuracy_score, classification_report, f1_score

# --- KONFIGURACJA ---
DATA_DIR = Path("data/task_6-1")
TRAIN_TEXT = DATA_DIR / "training_set_clean_only_text.txt"
TRAIN_TAGS = DATA_DIR / "training_set_clean_only_tags.txt"

TEST_DIR = Path("data/task6_test/Task6/task 01")
TEST_TEXT = TEST_DIR / "test_set_clean_only_text.txt"
TEST_TAGS = TEST_DIR / "test_set_clean_only_tags.txt"

OUTPUT_FILE = Path("output/task_6-1_bert_predictions.txt")
MODEL_NAME = "allegro/herbert-base-cased"
TRAINED_MODEL_DIR = Path("./trained_model")

# Wykrywanie urządzenia (GPU/CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Używane urządzenie: {device}")

# --- KLASA DATASET ---
class HateSpeechDataset(Dataset):
    def __init__(self, encodings, labels=None):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.encodings['input_ids'])

# --- CUSTOM TRAINER DO OBSŁUGI WAG KLAS ---
class WeightedTrainer(Trainer):
    def __init__(self, class_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Przekazujemy wagi na odpowiednie urządzenie (GPU/CPU)
        self.class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Wyciągamy etykiety
        labels = inputs.get("labels")
        # Forward pass
        outputs = model(**inputs)
        logits = outputs.get("logits")
        
        # Definiujemy funkcję straty z wagami
        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights)
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        
        return (loss, outputs) if return_outputs else loss

# --- METRYKI ---
def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average='binary') # F1 dla klasy pozytywnej (szkodliwe)
    return {'accuracy': acc, 'f1_harmful': f1}

def load_text_data(path):
    if not path.exists():
        sys.exit(f"Błąd: Nie znaleziono pliku {path}")
    return path.read_text(encoding="utf-8").splitlines()

def model_exists(model_dir):
    """Sprawdza czy w katalogu istnieje wytrenowany model"""
    model_dir = Path(model_dir)
    # Sprawdzamy czy istnieją kluczowe pliki modelu
    config_file = model_dir / "config.json"
    model_file = model_dir / "pytorch_model.bin"
    model_file_safetensors = model_dir / "model.safetensors"
    
    return model_dir.exists() and config_file.exists() and (model_file.exists() or model_file_safetensors.exists())

def main():
    # 1. Wczytanie danych
    print("--- 1. Wczytywanie danych ---")
    train_texts = load_text_data(TRAIN_TEXT)
    train_labels = np.loadtxt(TRAIN_TAGS, dtype=int)

    # Obliczenie wag dla klas (Handling Imbalance)
    neg_count = np.sum(train_labels == 0)
    pos_count = np.sum(train_labels == 1)
    total = len(train_labels)
    
    # Wzór: total / (liczebność_klasy * liczba_klas)
    weight_0 = total / (2 * neg_count)
    weight_1 = total / (2 * pos_count)
    class_weights = [weight_0, weight_1]
    
    print(f"Liczebność: Neutralne={neg_count}, Szkodliwe={pos_count}")
    print(f"Obliczone wagi: {class_weights}")

    # 2. Sprawdzenie czy model już istnieje
    if model_exists(TRAINED_MODEL_DIR):
        print(f"\n--- Model znaleziony w {TRAINED_MODEL_DIR} - ładowanie ---")
        tokenizer = AutoTokenizer.from_pretrained(TRAINED_MODEL_DIR)
        model = AutoModelForSequenceClassification.from_pretrained(TRAINED_MODEL_DIR)
        model.to(device)
        print("Model załadowany pomyślnie!")
    else:
        print(f"\n--- Brak modelu w {TRAINED_MODEL_DIR} - rozpoczynam trening ---")
        
        # 2a. Tokenizacja (HerBERT)
        print(f"--- 2. Tokenizacja ({MODEL_NAME}) ---")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        
        train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=128)
        train_dataset = HateSpeechDataset(train_encodings, train_labels)

        # 3. Model
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
        model.to(device)

        # 4. Konfiguracja treningu
        training_args = TrainingArguments(
            output_dir='./results',
            num_train_epochs=3,
            
            # BATCH SIZE - kluczowe dla szybkości
            per_device_train_batch_size=32,
            gradient_accumulation_steps=2,
            
            # PRECYZJA - największy boost wydajności
            fp16=True,
            
            # OPTYMALIZATOR
            optim="adamw_torch_fused",
            learning_rate=3e-3,
            weight_decay=0.01,
            
            # DATALOADER
            dataloader_num_workers=4,
            dataloader_pin_memory=True,
            
            # LOGGING & SAVING
            logging_dir='./logs',
            logging_steps=100,
            eval_strategy="no",
            save_strategy="no",
            
            # INNE
            warmup_steps=0,
            remove_unused_columns=True,
            ddp_find_unused_parameters=False,
            use_cpu=False
        )

        # Używamy naszego Custom Trainera z wagami
        trainer = WeightedTrainer(
            class_weights=class_weights,
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            compute_metrics=compute_metrics
        )

        # 5. Trening
        print("\n--- 3. Rozpoczynam trening (może to chwilę potrwać) ---")
        trainer.train()
        
        # 6. Zapisanie modelu
        print(f"\n--- 4. Zapisywanie wytrenowanego modelu do {TRAINED_MODEL_DIR} ---")
        TRAINED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(TRAINED_MODEL_DIR)
        tokenizer.save_pretrained(TRAINED_MODEL_DIR)
        print("Model zapisany pomyślnie!")

    # 7. Ewaluacja / Predykcja
    if TEST_TEXT.exists():
        print("\n--- Generowanie predykcji ---")
        test_texts = load_text_data(TEST_TEXT)
        test_encodings = tokenizer(test_texts, truncation=True, padding=True, max_length=128)
        test_dataset = HateSpeechDataset(test_encodings)

        # Tworzymy trainer tylko do predykcji (bez treningu)
        prediction_args = TrainingArguments(
            output_dir='./results',
            per_device_eval_batch_size=32,
            fp16=True if device.type == 'cuda' else False,
        )
        
        trainer = Trainer(
            model=model,
            args=prediction_args
        )

        # Predykcja
        predictions = trainer.predict(test_dataset)
        preds = np.argmax(predictions.predictions, axis=-1)

        # Zapis wyników
        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT_FILE.write_text("\n".join(map(str, preds)), encoding="utf-8")
        print(f"Zapisano wyniki do: {OUTPUT_FILE}")

        # Jeśli mamy tagi testowe, wyświetlamy raport
        if TEST_TAGS.exists():
            print("\n" + "="*40)
            print("WYNIKI OSTATECZNE (TRANSFORMER - HerBERT):")
            print("="*40)
            y_test_true = np.loadtxt(TEST_TAGS, dtype=int)
            
            print(classification_report(y_test_true, preds, target_names=['Neutralne', 'Szkodliwe'], digits=4))
    
    print("\nGotowe.")

if __name__ == "__main__":
    main()