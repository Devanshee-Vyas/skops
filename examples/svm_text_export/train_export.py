import argparse, json
from pathlib import Path
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
import skops.io as sio

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
MODEL_PATH = ART / "svm_text_classifier.skops"
LABELS_PATH = ART / "labels.json"

def toy():
    X = [
        "I absolutely loved it, fantastic product",
        "This is terrible and disappointing",
        "Works as expected, nothing special",
        "Horrible quality, will not buy again",
        "Great experience, super happy",
        "Mediocre performance, it's fine",
        "Awful support, very bad",
        "Excellent build, really good",
        "Neutral statement for testing",
        "Not good, not bad, just okay",
    ]
    y = [2,0,1,0,2,1,0,2,1,1]
    return X, y, ["negative","neutral","positive"]

def tweeteval():
    from datasets import load_dataset
    ds = load_dataset("tweet_eval", "sentiment")
    Xtr, ytr = ds["train"]["text"], ds["train"]["label"]
    Xv,  yv  = ds["validation"]["text"], ds["validation"]["label"]
    Xte, yte = ds["test"]["text"], ds["test"]["label"]
    labels = ["negative","neutral","positive"]
    return list(Xtr)+list(Xv), list(ytr)+list(yv), list(Xte), list(yte), labels

def pipeline(C=1.0, cv=5, method="sigmoid"):
    vec = TfidfVectorizer(lowercase=True, strip_accents="unicode",
                          ngram_range=(1,2), sublinear_tf=True,
                          min_df=1, max_df=1.0, stop_words="english")
    base = LinearSVC(dual="auto", class_weight="balanced", C=C, random_state=42)
    clf  = CalibratedClassifierCV(base, method=method, cv=cv)
    return Pipeline([("tfidf", vec), ("clf", clf)])

def run(a):
    if a.dataset == "toy":
        X, y, names = toy()
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
        (tr, te), = sss.split(X, y)
        Xtr = [X[i] for i in tr]; ytr = [y[i] for i in tr]
        Xte = [X[i] for i in te]; yte = [y[i] for i in te]
    else:
        Xtr, ytr, Xte, yte, names = tweeteval()

    from collections import Counter
    min_per_class = min(Counter(ytr).values())
    cv_auto = max(2, min(a.cv, min_per_class))

    model = pipeline(C=a.C, cv=cv_auto, method=a.calibration)
    model.fit(Xtr, ytr)
    yp = model.predict(Xte)
    print("cv used:", cv_auto)
    print("Macro-F1:", f1_score(yte, yp, average="macro"))
    print(classification_report(yte, yp, target_names=names, digits=3))

    sio.dump(model, MODEL_PATH)
    LABELS_PATH.write_text(json.dumps({i:n for i,n in enumerate(names)}), encoding="utf-8")
    print(MODEL_PATH); print(LABELS_PATH)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["toy","tweeteval"], default="toy")
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--cv", type=int, default=5)
    p.add_argument("--calibration", choices=["sigmoid","isotonic"], default="sigmoid")
    run(p.parse_args())
