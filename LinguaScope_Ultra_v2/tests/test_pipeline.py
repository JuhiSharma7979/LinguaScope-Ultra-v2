import json
from src.model import LinguaScopeUltraModel
from src.codeswitch import analyze_code_switch
from src.train_evaluate import generate_benchmark_dataset


def test_end_to_end_accuracy_above_98():
    with open("configs/model_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    X, y = generate_benchmark_dataset(n_per_lang=40, seed=42)
    split = int(0.8 * len(X))
    model = LinguaScopeUltraModel(cfg)
    model.fit(X[:split], y[:split])
    preds = model.predict(X[split:])
    acc = sum(p == t for p, t in zip(preds, y[split:])) / len(preds)
    assert acc >= 0.98, f"Expected >= 98% accuracy, got {acc*100:.2f}%"


def test_code_switch_detection():
    res = analyze_code_switch("Aaj ka weather bahut pleasant hai yaar!")
    assert res["is_code_switched"] is True
    assert res["code_mixing_index"] > 0.2
