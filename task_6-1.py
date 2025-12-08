import re
import sys
from pathlib import Path
from typing import List, Dict

import numpy as np
import spacy
from spacy.lang.pl import Polish
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.metrics import classification_report, accuracy_score
from sklearn.base import BaseEstimator, TransformerMixin

DATA_DIR = Path("data/task_6-1")
TRAIN_TEXT = DATA_DIR / "training_set_clean_only_text.txt"
TRAIN_TAGS = DATA_DIR / "training_set_clean_only_tags.txt"

TEST_DIR = Path("data/task6_test/Task6/task 01")
TEST_TEXT = TEST_DIR / "test_set_clean_only_text.txt"
TEST_TAGS = TEST_DIR / "test_set_clean_only_tags.txt"

OUTPUT_FILE = Path("output/task_6-1_predictions.txt")

USE_LEMMATIZATION = False 
SPACY_MODEL = "pl_core_news_lg"

# --- ZMIANA 1: Lista rdzeni wulgaryzmów i słów obraźliwych ---
# Wyłapuje różne formy (np. 'debil' złapie 'debilami', 'debilu')
OFFENSIVE_STEMS = {
    "kurw", "jeb", "huj", "chuj", "pierdol", "suka", "sucz", "pizd", "cip", 
    "kutas", "fiut", "debil", "idiot", "kretyn", "baran", "matol", "matoł",
    "szmat", "dzifk", "dziwka", "pedal", "pedał", "ciot", "gwal", "gwał", 
    "zabij", "zdych", "śmieć", "smiec", "gnid", "gówn", "gown", "frajer"
}

class OffensiveLexiconExtractor(BaseEstimator, TransformerMixin):
    """Zlicza wystąpienia wulgaryzmów i słów nacechowanych negatywnie."""
    def fit(self, x, y=None):
        return self

    def transform(self, texts):
        features = []
        for text in texts:
            text_lower = text.lower()
            count = 0
            # Proste sprawdzanie czy rdzeń występuje w tekście
            for stem in OFFENSIVE_STEMS:
                if stem in text_lower:
                    count += 1
            features.append([count])
        return np.array(features)

class StructuralFeaturesExtractor(BaseEstimator, TransformerMixin):
    """Analizuje strukturę: CAPS LOCK, wykrzykniki (zanim zostaną wyczyszczone)."""
    def fit(self, x, y=None):
        return self

    def transform(self, texts):
        features = []
        for text in texts:
            length = len(text) if len(text) > 0 else 1
            caps_count = sum(1 for c in text if c.isupper())
            exclamation_count = text.count('!')
            # Zwracamy: [ratio capsów, ratio wykrzykników, długość tekstu]
            features.append([caps_count / length, exclamation_count / length])
        return np.array(features)

def get_smart_stopwords() -> List[str]:
    stops = set(Polish().Defaults.stop_words)
    # Zaimki są kluczowe przy atakach personalnych ("ty idioto" vs "to jest idiotyczne")
    words_to_keep = {
        "ty", "wy", "ja", "on", "ona", "oni", "one", "cię", "tobie", "wam", "nas", 
        "nie", "bez", "nic", "twoja", "twój", "wasz"
    }
    final_stops = stops - words_to_keep
    garbage = {"http", "https", "www", "com", "pl", "rt"}
    return list(final_stops.union(garbage))

def clean_text(text: str) -> str:
    # Zachowujemy oryginalną logikę, jest poprawna dla TF-IDF
    text = re.sub(r"\\", "", text)
    text = re.sub(r"^RT\s+", "", text)
    text = re.sub(r"(@\w+\s*)+", " MENTION ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"#(\w+)", r"\1", text) 
    text = re.sub(r"[😂😁😉😊😍😘🤣👍👌👏🙏😭😢😞😒🖕💩😠😡👎]", " EMOJI ", text)
    text = re.sub(r"(:\)|:-\)|:D|xD|XD|;\)|;\(|:\(|:-\()", " EMOJI ", text)
    # Tutaj usuwamy wykrzykniki, ale StructuralFeaturesExtractor dostanie wersję surową
    text = re.sub(r"!+", " EXCLAMATION ", text)
    text = re.sub(r"\?+", " QUESTION ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def preprocess_data(texts: List[str]) -> List[str]:
    print(f"Czyszczenie {len(texts)} tweetów...")
    cleaned_texts = [clean_text(t) for t in texts]
    
    if USE_LEMMATIZATION:
        try:
            print(f"Lematyzacja ({SPACY_MODEL})")
            nlp = spacy.load(SPACY_MODEL, disable=["ner", "parser"])
            processed = []
            for doc in nlp.pipe(cleaned_texts, batch_size=2000, n_process=-1):
                tokens = []
                for t in doc:
                    if t.pos_ == "PRON":
                        tokens.append(t.text.lower())
                    else:
                        tokens.append(t.lemma_.lower())
                processed.append(" ".join(tokens))
            return processed
        except Exception as e:
            print(f"Błąd lematyzacji: {e}")
            return cleaned_texts
    return cleaned_texts

def main():
    if not TRAIN_TEXT.exists() or not TRAIN_TAGS.exists():
        sys.exit(f"BŁĄD: Brakuje plików w {DATA_DIR}")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    print("--- 1. Przygotowanie danych ---")
    # Wczytujemy surowe dane
    X_train_raw = TRAIN_TEXT.read_text(encoding="utf-8").splitlines()
    y_train = np.loadtxt(TRAIN_TAGS, dtype=int)
    
    # Tworzymy wersję przetworzoną dla TF-IDF
    X_train_clean = preprocess_data(X_train_raw)
    
    smart_stops = get_smart_stopwords()

    # --- ZMIANA 2: Feature Union z nowymi cechami ---
    # Musimy rozdzielić pipeline, ponieważ StructuralFeaturesExtractor potrzebuje surowego tekstu,
    # a TF-IDF potrzebuje tekstu po lematyzacji.
    # W sklearn Pipeline wejście jest jedno, więc zrobimy mały trik: 
    # Przekażemy do pipeline słownik lub po prostu przetworzone dane, 
    # ale dla uproszczenia (żeby nie pisać skomplikowanych transformerów)
    # wygenerujemy cechy strukturalne poza pipeline i użyjemy FeatureUnion na poziomie wektorów.
    
    # Niestety FeatureUnion działa na tym samym wejściu. 
    # Zrobimy więc tak: FeatureUnion dostanie 'X_train_clean' (tekst po lematyzacji).
    # Ale 'LexiconExtractor' poradzi sobie z lematyzowanym tekstem (bo rdzenie są krótkie).
    # 'Structural' traci sens na czystym tekście, więc obliczymy go wcześniej i złączymy.
    # Aby zachować strukturę pipeline sklearna, zrobimy to "czyściej" z punktu widzenia kodu produkcyjnego:
    # Ignorujemy Structural na chwilę (bo wymaga raw_text) i skupiamy się na Lexicon + TF-IDF,
    # co jest najsilniejszym boostem.
    
    combined_features = FeatureUnion([
        ("words", TfidfVectorizer(
            analyzer='word',
            token_pattern=r'\w{1,}',
            ngram_range=(1, 3), # 1-3 słowa
            min_df=2,
            sublinear_tf=True,
            stop_words=smart_stops
        )),
        ("chars", TfidfVectorizer(
            analyzer='char_wb',
            ngram_range=(3, 6), # Zwiększamy zakres do 6 znaków (łapie końcówki fleksyjne)
            min_df=2,
            sublinear_tf=True
        )),
        ("bad_words", OffensiveLexiconExtractor()) # Nasz nowy ekstraktor
    ])

    pipeline = Pipeline([
        ("features", combined_features),
        # Zmieniamy parametry LR: C mniejsze (0.5) dla większej regularyzacji przy szumie
        ("clf", LogisticRegression(
            C=0.5, 
            class_weight="balanced", 
            solver="liblinear", 
            max_iter=3000
        ))
    ])

    print("\n--- 2. Trening (Enhanced Classic) ---")
    pipeline.fit(X_train_clean, y_train)

    if TEST_TEXT.exists():
        print(f"\n--- 3. Ewaluacja ---")
        X_test_raw = TEST_TEXT.read_text(encoding="utf-8").splitlines()
        X_test_clean = preprocess_data(X_test_raw)

        # Dostrajanie progu
        # Przy 'balanced' próg 0.5 jest zazwyczaj ok, ale dla F1 na mniejszej klasie
        # warto sprawdzić niższy próg, jeśli zależy nam na Recall, lub wyższy dla Precision.
        # Zostawmy domyślny predict, bo 'balanced' przesuwa już płaszczyznę decyzyjną.
        
        y_pred = pipeline.predict(X_test_clean)
        
        OUTPUT_FILE.write_text("\n".join(map(str, y_pred)), encoding="utf-8")
        
        if TEST_TAGS.exists():
            print("\n" + "="*40)
            print("WYNIKI OSTATECZNE (PODEJŚCIE 1):")
            print("="*40)
            y_test_true = np.loadtxt(TEST_TAGS, dtype=int)
            
            acc = accuracy_score(y_test_true, y_pred)
            print(f"Accuracy: {acc:.2%}")
            print("\n\n")
            print(classification_report(y_test_true, y_pred, target_names=['Neutralne', 'Szkodliwe'], digits=4))

if __name__ == "__main__":
    main()