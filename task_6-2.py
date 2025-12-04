import re
import sys
from pathlib import Path
from typing import List

import numpy as np
import spacy
from spacy.lang.pl import Polish
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.base import BaseEstimator, TransformerMixin

# --- KONFIGURACJA ŚCIEŻEK (BEZ "CLEAN" W NAZWIE) ---
DATA_DIR = Path("data/task_6-2")
TRAIN_TEXT = DATA_DIR / "training_set_clean_only_text.txt"
TRAIN_TAGS = DATA_DIR / "training_set_clean_only_tags.txt"

TEST_DIR = Path("data/task6_test/Task6/task 02")
TEST_TEXT = TEST_DIR / "test_set_only_text.txt"
TEST_TAGS = TEST_DIR / "test_set_only_tags.txt"

OUTPUT_FILE = Path("output/task_6-2_predictions.txt")
SPACY_MODEL = "pl_core_news_lg"

# --- CECHY DLA HATE SPEECH (KLASA 2) ---
# Słowa wskazujące na politykę, grupy etniczne, religijne, LGBT itp.
HATE_SPEECH_KEYWORDS = {
    "żyd", "zyd", "muzułman", "ciapat", "uchodź", "uchodz", "czarnuch", "murzyn",
    "pedal", "pedał", "lgbt", "lewack", "lewak", "prawak", "pis", "po", "platform",
    "tusk", "kaczynsk", "kaczor", "duda", "polityk", "komuch", "ubek", "narod", 
    "polska", "polsk", "niemiec", "rusk", "ukrain", "bander"
}

# --- CECHY DLA CYBERBULLYINGU (KLASA 1) ---
# Zaimki wskazujące na bezpośredni zwrot do adresata (2 os. l.poj.)
DIRECT_ATTACK_KEYWORDS = {
    "ty", "ciebie", "cię", "cie", "tobie", "twoj", "twój", "twoja", "twoje", 
    "ci", "weź", "idz", "idź", "spadaj", "zamknij", "ryj", "morda"
}

class DictionaryFeatureExtractor(BaseEstimator, TransformerMixin):
    """Zlicza wystąpienia słów z podanych słowników."""
    def fit(self, x, y=None):
        return self

    def transform(self, texts):
        features = []
        for text in texts:
            text_lower = text.lower()
            
            # Cecha 1: Czy zawiera słownictwo grupowe/polityczne (Hate Speech)?
            hs_count = sum(1 for word in HATE_SPEECH_KEYWORDS if word in text_lower)
            
            # Cecha 2: Czy zawiera zwroty bezpośrednie (Cyberbullying)?
            cb_count = sum(1 for word in DIRECT_ATTACK_KEYWORDS if word in text_lower)
            
            # Cecha 3: Długość tekstu (HS często bywa dłuższy, CB to często krótki 'pocisk')
            length = len(text)
            
            features.append([hs_count, cb_count, length])
        return np.array(features)

def clean_text(text: str) -> str:
    """Standardowe czyszczenie, ale zostawiamy kontekst."""
    text = re.sub(r"\\", "", text)
    text = re.sub(r"^RT\s+", "", text)
    text = re.sub(r"(@\w+\s*)+", " MENTION ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"[^\w\s]", " ", text) # Usuwamy interpunkcję
    text = re.sub(r"\s+", " ", text).strip()
    return text

def preprocess_data(texts: List[str]) -> List[str]:
    print(f"Przetwarzanie {len(texts)} tekstów...")
    # Tutaj upraszczamy - brak lematyzacji spacy dla szybkości, 
    # bazujemy na n-gramach znakowych i formach słów.
    return [clean_text(t) for t in texts]

def main():
    if not TRAIN_TEXT.exists() or not TRAIN_TAGS.exists():
        sys.exit(f"BŁĄD: Brakuje plików w {DATA_DIR}. Sprawdź nazwy plików.")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    print("--- 1. Wczytywanie danych ---")
    X_train_raw = TRAIN_TEXT.read_text(encoding="utf-8").splitlines()
    y_train = np.loadtxt(TRAIN_TAGS, dtype=int)
    X_train = preprocess_data(X_train_raw)

    # --- BUDOWA PIPELINE ---
    # Używamy TF-IDF na znakach (bardzo skuteczne w polskim) oraz naszych słowników
    combined_features = FeatureUnion([
        ("word_tfidf", TfidfVectorizer(
            analyzer='word', ngram_range=(1, 3), min_df=3, max_features=10000
        )),
        ("char_tfidf", TfidfVectorizer(
            analyzer='char_wb', ngram_range=(3, 5), min_df=3, max_features=15000
        )),
        ("dictionaries", DictionaryFeatureExtractor())
    ])

    pipeline = Pipeline([
        ("features", combined_features),
        # multi_class='multinomial' jest kluczowe dla problemu 3-klasowego
        ("clf", LogisticRegression(
            C=1.0, 
            class_weight="balanced", 
            solver="lbfgs", 
            multi_class="multinomial",
            max_iter=2000
        ))
    ])

    print("\n--- 2. Trening (Klasyczny) ---")
    pipeline.fit(X_train, y_train)

    if TEST_TEXT.exists():
        print(f"\n--- 3. Ewaluacja ---")
        X_test_raw = TEST_TEXT.read_text(encoding="utf-8").splitlines()
        X_test = preprocess_data(X_test_raw)
        
        y_pred = pipeline.predict(X_test)
        
        OUTPUT_FILE.write_text("\n".join(map(str, y_pred)), encoding="utf-8")
        
        if TEST_TAGS.exists():
            y_test_true = np.loadtxt(TEST_TAGS, dtype=int)
            print("\n" + "="*40)
            print("WYNIKI KLASYCZNE (TASK 6-2):")
            print("="*40)
            
            # Micro-F1 jest główną metryką w tym zadaniu
            micro_f1 = f1_score(y_test_true, y_pred, average='micro')
            macro_f1 = f1_score(y_test_true, y_pred, average='macro')
            
            print(f"Micro F-score: {micro_f1:.4f}")
            print(f"Macro F-score: {macro_f1:.4f}")
            print("\nRaport szczegółowy:")
            print(classification_report(y_test_true, y_pred, target_names=['Neutral', 'Cyberbullying', 'HateSpeech']))

if __name__ == "__main__":
    main()