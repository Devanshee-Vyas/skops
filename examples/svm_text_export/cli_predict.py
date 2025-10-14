import argparse, json, sys
from pathlib import Path
import numpy as np
import skops.io as sio

BASE_TRUST = [
    "sklearn.pipeline.Pipeline",
    "sklearn.feature_extraction.text._tfidf.TfidfVectorizer",
    "sklearn.svm._classes.LinearSVC",
    "numpy.ndarray",
    # inner calibrator classes that appear inside CalibratedClassifierCV:
    "sklearn.calibration._CalibratedClassifier",
    "sklearn.calibration._SigmoidCalibration",
    "sklearn.calibration._IsotonicCalibration",
    "sklearn.calibration.CalibratedClassifierCV",
]

def _trusted_from_file(p: Path):
    trust = set(BASE_TRUST)
    # Try new API
    try:
        untrusted = sio.get_untrusted_types(p)
        trust.update([d["type"] if isinstance(d, dict) and "type" in d else str(d) for d in untrusted])
    except TypeError:
        # Try audit()
        try:
            audit = sio.audit(p)
            if isinstance(audit, dict) and "unsafe_objects" in audit:
                trust.update([x["type"] for x in audit["unsafe_objects"] if isinstance(x, dict) and "type" in x])
        except Exception:
            pass
    return sorted(trust)

def load_model(p: Path):
    labels = json.loads((p.parent / "labels.json").read_text())
    trusted = _trusted_from_file(p)
    model = sio.load(p, trusted=trusted)
    return model, {int(k): v for k, v in labels.items()}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=str(Path(__file__).resolve().parent / "artifacts" / "svm_text_classifier.skops"))
    ap.add_argument("--show-proba", action="store_true")
    a = ap.parse_args()

    model, label_map = load_model(Path(a.model))
    lines = [ln.strip() for ln in sys.stdin if ln.strip()]
    if not lines:
        print("No input provided."); raise SystemExit(0)

    pred = model.predict(lines)
    proba = model.predict_proba(lines) if a.show_proba and hasattr(model, "predict_proba") else None

    for i, txt in enumerate(lines):
        label = label_map.get(int(pred[i]), str(pred[i]))
        if proba is not None:
            print(f"[{label}] {txt}  (confidence={float(np.max(proba[i])):.3f})")
        else:
            print(f"[{label}] {txt}")
