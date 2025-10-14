from pathlib import Path
import json, subprocess, sys

EX = Path(__file__).resolve().parents[1]
ART = EX / "artifacts"
MODEL = ART / "svm_text_classifier.skops"
LABELS = ART / "labels.json"

def test_train_export_toy():
    subprocess.check_call([sys.executable, str(EX/"train_export.py"), "--dataset", "toy"])
    assert MODEL.exists() and LABELS.exists()
    meta = json.load(open(LABELS))
    assert set(meta.values()) == {"negative","neutral","positive"}

def test_cli_predict_runs():
    p = subprocess.run(
        [sys.executable, str(EX/"cli_predict.py"), "--model", str(MODEL), "--show-proba"],
        input="I love this!\nThis is bad.\n",
        text=True, capture_output=True, check=True
    )
    s = p.stdout
    assert any(t in s for t in ("[positive]","[neutral]","[negative]"))
    assert "confidence=" in s
