import argparse
import json
from pathlib import Path

import numpy as np
from timm.data import resolve_data_config

from train_student import eval_loader, evaluate, load_teacher


def main() -> None:
    # Aufruf: python teacher_predict.py. Die Standardwerte zeigen auf den Teacher und die Bilder aus Station 1.
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", default="../runs/vit_full_lr0.0003/best.pt")
    p.add_argument("--data", default="../data/gtsrb_224")
    p.add_argument("--out", default="teacher")
    args = p.parse_args()
    # Ordner für die Vorhersagen und die Ergebnisdatei
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Teacher laden. Die Normalisierung der Bilder muss zu seinem Vortraining passen.
    teacher = load_teacher(args.teacher)
    cfg = resolve_data_config({}, model=teacher)
    # In results stehen am Ende alle Zahlen, angefangen mit der Größe des Teachers.
    results = {"teacher": args.teacher, "params": sum(p.numel() for p in teacher.parameters())}
    # Validierung und Test nacheinander auswerten
    for split in ("val", "test"):
        scores = evaluate(teacher, eval_loader(f"{args.data}/{split}", cfg["mean"], cfg["std"], 12))
        # Die Vorhersagen werden gespeichert, damit jeder Student-Lauf seine Übereinstimmung mit dem Teacher ausrechnen kann.
        np.save(out / f"predictions_{split}.npy", scores["predictions"])
        results[f"{split}_acc"], results[f"{split}_macro_f1"] = scores["accuracy"], scores["macro_f1"]
        print(f"Teacher {split}: Accuracy {100 * scores['accuracy']:.2f} % | Macro-F1 {100 * scores['macro_f1']:.2f}", flush=True)

    # Kontrolle: Der Teacher muss dieselbe Testgenauigkeit haben wie am Ende von Station 1.
    station1 = Path(args.teacher).parent / "results.json"
    if station1.exists():
        expected = json.loads(station1.read_text())["test_acc"]
        results["station1_test_acc"] = expected
        # assert bricht mit einer Meldung ab, wenn die beiden Werte nicht übereinstimmen.
        assert abs(expected - results["test_acc"]) < 1e-3, f"Teacher weicht von Station 1 ab: {results['test_acc']} statt {expected}"
        print(f"stimmt mit Station 1 überein ({100 * expected:.2f} %)", flush=True)

    # Alle Zahlen des Teachers speichern
    (out / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
