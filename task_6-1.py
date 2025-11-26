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
from sklearn.metrics import classification_report, accuracy_score

DATA_DIR = Path("data/task_6-1")
TRAIN_TEXT = DATA_DIR / "training_set_clean_only_text.txt"
TRAIN_TAGS = DATA_DIR / "training_set_clean_only_tags.txt"

TEST_DIR = Path("data/task6_test/Task6/task 01")
TEST_TEXT = TEST_DIR / "test_set_clean_only_text.txt"
TEST_TAGS = TEST_DIR / "test_set_clean_only_tags.txt"

OUTPUT_FILE = Path("output/task_6-1_predictions.txt")

USE_LEMMATIZATION = True 
SPACY_MODEL = "pl_core_news_lg"


# zostawiamy słowa które wskazują na atak personalny
def get_smart_stopwords() -> List[str]:
    stops = set(Polish().Defaults.stop_words)
    words_to_keep = {
        "ty", "wy", "ja", "on", "ona", "oni", "one", "cię", "tobie", "wam", "nas", 
        "nie", "bez", "nic"
    }
    final_stops = stops - words_to_keep
    garbage = {"http", "https", "www", "com", "pl", "rt"}
    return list(final_stops.union(garbage))




def clean_text(text: str) -> str:
    """
    1.  Usuwa techniczne znaki ucieczki (backslash '\').
    2.  Usuwa znacznik 'RT' (Retweet) znajdujący się na początku wpisu.
    3.  Normalizuje wzmianki: zamienia wszystkie '@nick' (i ich serie) na jeden token 'MENTION'.
    4.  Normalizuje linki: zamienia adresy URL (http/www) na token 'URL'.
    5.  Przetwarza hashtagi: usuwa znak '#', ale pozostawia treść hashtagu (np. '#polska' -> 'polska').
    6.  Normalizuje emoji obrazkowe: zamienia popularne emotikony (zarówno pozytywne jak i negatywne) na token 'EMOJI'.
    7.  Normalizuje emotikony tekstowe: zamienia 'XD', ':)', ':(' itp. na ten sam token 'EMOJI'.
    8.  Wykrywa krzyk: zamienia ciągi wykrzykników ('!' lub '!!!') na token 'EXCLAMATION'.
    9.  Wykrywa pytania: zamienia ciągi pytajników ('?' lub '???') na token 'QUESTION'.
    10. Usuwa pozostałe znaki specjalne i interpunkcję: pozostawia tylko litery (w tym polskie), cyfry i spacje.
    11. Redukuje białe znaki: zamienia wielokrotne spacje na pojedynczą i usuwa spacje z krawędzi tekstu.
    """


    text = re.sub(r"\\", "", text)
    text = re.sub(r"^RT\s+", "", text)
    text = re.sub(r"(@\w+\s*)+", " MENTION ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"#(\w+)", r"\1", text) 
    
    text = re.sub(r"[😂😁😉😊😍😘🤣👍👌👏🙏😭😢😞😒🖕💩😠😡👎]", " EMOJI ", text)
    text = re.sub(r"(:\)|:-\)|:D|xD|XD|;\)|;\(|:\(|:-\()", " EMOJI ", text)
    text = re.sub(r"!+", " EXCLAMATION ", text)
    text = re.sub(r"\?+", " QUESTION ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_data(texts: List[str]) -> List[str]:
    """
    czyszczenie tweetów i lematyzacja z wyjątkiem zaimków
    """
    
    # wyczyść każdy tweet
    print(f"Czyszczenie {len(texts)} tweetów...")
    texts = [clean_text(t) for t in texts]
    
    if USE_LEMMATIZATION:
        try:
            print(f"Lematyzacja ({SPACY_MODEL})")
            nlp = spacy.load(SPACY_MODEL, disable=["ner", "parser"])
            processed = []
            for doc in nlp.pipe(texts, batch_size=2000, n_process=-1):
                tokens = []
                for t in doc:
                    # zostawiamy zaimki które wskazują na atak personalny
                    if t.pos_ == "PRON":
                        tokens.append(t.text.lower())
                    else:
                        tokens.append(t.lemma_.lower())
                processed.append(" ".join(tokens))
            return processed
        except Exception as e:
            print(f"Błąd lematyzacji: {e}")
            return texts
    return texts

def main():
    if not TRAIN_TEXT.exists() or not TRAIN_TAGS.exists():
        sys.exit(f"BŁĄD: Brakuje plików w {DATA_DIR}")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)



    print("--- 1. Przygotowanie danych ---")
    X_train_raw = TRAIN_TEXT.read_text(encoding="utf-8").splitlines()
    y_train = np.loadtxt(TRAIN_TAGS, dtype=int)
    X_train = preprocess_data(X_train_raw)


    
    smart_stops = get_smart_stopwords()

    word_vectorizer = TfidfVectorizer(
        analyzer='word',         # analizujemy słowa
        token_pattern=r'\w{1,}', # ciąg co najmniej 1 znaku alfanumerycznego (łapie też krótkie słowa jak "w", "z")
        ngram_range=(1, 3),      # wyłapuje zwroty do 3 słów
        min_df=2,                # odrzuć słowa występujące rzadziej niż 2 razy
        sublinear_tf=True,       # logarytmiczne skalowanie ważności słowa
        stop_words=smart_stops   # usuń stopwords
    )

   
    char_vectorizer = TfidfVectorizer(
        analyzer='char_wb', # tworzy n-gramy znakowe, ale tylko w obrębie słów
        ngram_range=(3, 5), # Patrzy na trójki, czwórki i piątki liter
        min_df=2,           # odrzuć słowa występujące rzadziej niż 2 razy
        sublinear_tf=True   # logarytmiczne skalowanie ważności słowa
    )

    # łączymy oba podejścia
    combined_features = FeatureUnion([
        ("words", word_vectorizer),
        ("chars", char_vectorizer),
    ])

    pipeline = Pipeline([
        # transformujemy teksty do wektorów
        ("features", combined_features),
        # klasyfikator
        ("clf", LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", max_iter=2000))
    ])





    print("\n--- 2. Trening ---")
    pipeline.fit(X_train, y_train)

    if TEST_TEXT.exists():
        print(f"\n--- 3. Ewaluacja ---")
        X_test_raw = TEST_TEXT.read_text(encoding="utf-8").splitlines()
        X_test = preprocess_data(X_test_raw)

       
        # stosowanie niestandardowego progu decyzji
        # próg 0.45 dla szkodliwych tweetów
        CUSTOM_THRESHOLD = 0.45
        probs = pipeline.predict_proba(X_test)
        hate_probs = probs[:, 1]
        y_pred = (hate_probs >= CUSTOM_THRESHOLD).astype(int)
        
        y_pred = pipeline.predict(X_test)
        
        OUTPUT_FILE.write_text("\n".join(map(str, y_pred)), encoding="utf-8")
        
        if TEST_TAGS.exists():
            print("\n" + "="*40)
            print("WYNIKI OSTATECZNE:")
            print("="*40)
            y_test_true = np.loadtxt(TEST_TAGS, dtype=int)
            
            acc = accuracy_score(y_test_true, y_pred)
            print(f"Accuracy: {acc:.2%}")
            print("\n\n")
            print(classification_report(y_test_true, y_pred, target_names=['Neutralne', 'Szkodliwe'], digits=4))

if __name__ == "__main__":
    main()