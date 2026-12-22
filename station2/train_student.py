import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score
from timm.data import resolve_data_config
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

NUM_CLASSES = 43   # GTSRB hat 43 Klassen
TEACHER_MODEL = "vit_base_patch16_224"   # Architektur des Teachers aus Station 1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="Name des Laufs, Ergebnisordner runs/<name>")
    # Architektur des Students, Name wie in timm
    p.add_argument("--student", default="vit_tiny_patch16_224")
    p.add_argument("--blocks", type=int, default=0, help="nur die ersten N Transformer-Blöcke des Students behalten, 0 = alle")
    p.add_argument("--scratch", action="store_true", help="Student ohne vortrainierte Gewichte starten")
    # Distillation: Loss = alpha * Cross-Entropy + (1 - alpha) * T² * KL-Divergenz zwischen Teacher und Student
    p.add_argument("--teacher", default=None, help="best.pt des Teachers aus Station 1, ohne Angabe wird ohne Teacher trainiert")
    p.add_argument("--alpha", type=float, default=1.0, help="Gewicht der Cross-Entropy, 1 = keine Distillation")
    p.add_argument("--temperature", type=float, default=1.0, help="Temperatur T für die weichen Ausgaben")
    p.add_argument("--label-fraction", type=float, default=1.0,
                   help="nur von diesem Anteil der Serien je Klasse werden die Labels benutzt")
    p.add_argument("--unlabeled", choices=["drop", "teacher"], default="drop",
                   help="Bilder ohne Label weglassen (drop) oder nur über den Teacher lernen (teacher)")
    # Einstellungen des Trainings, Standardwerte wie in Station 1
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    # Bilder aus Station 1 und Ordner für die Ergebnisse
    p.add_argument("--data", default="../data/gtsrb_224")
    p.add_argument("--out", default="runs")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--eval-every", type=int, default=1, help="Validierung nur jede N-te Epoche (und nach der letzten)")
    p.add_argument("--teacher-preds", default="teacher/predictions_test.npy",
                   help="Vorhersagen des Teachers auf dem Testset, für die Übereinstimmung mit dem Student")
    p.add_argument("--no-test", action="store_true", help="Testset nicht auswerten (für die Lernraten-Suche)")
    return p.parse_args()


def set_seed(seed: int) -> None:
    # Alle Zufallsquellen auf denselben Startwert setzen, damit ein Lauf wiederholbar ist.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_teacher(path: str) -> nn.Module:
    """Lädt das nachtrainierte ViT-B/16 aus Station 1. Es wird nur ausgewertet, nie trainiert."""
    model = timm.create_model(TEACHER_MODEL, pretrained=False, num_classes=NUM_CLASSES)
    # Die Gewichte stehen in der Datei best.pt, die das Training in Station 1 gespeichert hat.
    model.load_state_dict(torch.load(path, map_location="cpu")["state"])
    # Einfrieren: Für den Teacher werden keine Gradienten berechnet.
    for param in model.parameters():
        param.requires_grad = False
    # Auf die Grafikkarte und in den Eval-Modus
    return model.cuda().eval()


class WithLabelFlag(Dataset):
    """Gibt zu jedem Bild zusätzlich zurück, ob sein Label im Training benutzt werden darf."""

    def __init__(self, base: Dataset, labelled: list[bool]):
        self.base, self.labelled = base, labelled

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        # Bild und Label wie im ursprünglichen Datensatz, dazu True oder False
        image, label = self.base[index]
        return image, label, self.labelled[index]


def pick_tracks(samples: list, fraction: float, seed: int) -> set[int]:
    """Zieht je Klasse denselben Anteil ganzer Serien und gibt die Nummern ihrer Bilder zurück."""
    # Dateiname: <Serie>_<Bild>.png. Gleiche Auswahl wie bei den Läufen mit 10 % der Daten in Station 1.
    # Alle Bilder nach Klasse und Serie sammeln
    tracks = {}
    for index, (path, label) in enumerate(samples):
        tracks.setdefault((label, Path(path).name.split("_")[0]), []).append(index)
    # Je Klasse zufällig den gewünschten Anteil der Serien ziehen, mindestens eine
    rng = random.Random(seed)
    picked = set()
    for label in range(NUM_CLASSES):
        keys = sorted(key for key in tracks if key[0] == label)
        for key in rng.sample(keys, max(1, round(fraction * len(keys)))):
            picked.update(tracks[key])
    return picked


def eval_loader(folder: str, mean, std, workers: int) -> DataLoader:
    """DataLoader für Validierung oder Test: ohne Augmentierung und ohne Mischen."""
    # Nur in Zahlen umwandeln und normalisieren
    plain = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    return DataLoader(datasets.ImageFolder(folder, transform=plain), batch_size=256, shuffle=False,
                      num_workers=workers, pin_memory=True, persistent_workers=True)


def build_loaders(args: argparse.Namespace, mean, std):
    """Baut die DataLoader für Training, Validierung und Test."""
    # Split und Augmentierung wie in Station 1. Kein Spiegeln: links/rechts ändert die Klasse.
    augment = transforms.Compose([
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1),
                                interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    base = datasets.ImageFolder(f"{args.data}/train", transform=augment)
    assert len(base.classes) == NUM_CLASSES

    # Zu jedem Bild merken, ob sein Label benutzt werden darf. Ohne --label-fraction gilt das für alle.
    labelled = [True] * len(base)
    train = WithLabelFlag(base, labelled)
    if args.label_fraction < 1:
        picked = pick_tracks(base.samples, args.label_fraction, args.seed)
        if args.unlabeled == "drop":
            # Bilder ohne Label fallen ganz weg.
            train = Subset(train, sorted(picked))
        else:
            # Alle Bilder bleiben, aber nur die gezogenen Serien behalten ihr Label.
            labelled = [index in picked for index in range(len(base))]
            train = WithLabelFlag(base, labelled)
        print(f"Labels: {len(picked):,} von {len(base):,} Bildern, Bilder im Training: {len(train):,}", flush=True)
    # Zahl der Bilder mit Label, sie steht später in der Ergebnisdatei.
    n_labelled = sum(labelled) if args.unlabeled == "teacher" or args.label_fraction == 1 else len(train)

    # Fester Seed für die Reihenfolge der Bilder
    generator = torch.Generator().manual_seed(args.seed)
    # drop_last: der letzte, unvollständige Batch je Epoche fällt weg, so sind alle Batches gleich groß.
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, drop_last=True, generator=generator,
                              num_workers=args.workers, pin_memory=True, persistent_workers=True)
    # Validierung und Test: immer alle Bilder, ohne Augmentierung
    val_loader = eval_loader(f"{args.data}/val", mean, std, args.workers)
    test_loader = eval_loader(f"{args.data}/test", mean, std, args.workers)
    return train_loader, val_loader, test_loader, n_labelled


# Beim Auswerten werden keine Gradienten gebraucht, das spart Zeit und Speicher.
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> dict:
    """Accuracy und Macro-F1 auf einem Datensatz, dazu alle Vorhersagen."""
    model.eval()
    predictions, labels = [], []
    for images, target in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(images.cuda(non_blocking=True))
        # Vorhersage = Klasse mit dem höchsten Wert
        predictions.append(logits.argmax(1).cpu())
        labels.append(target)
    # Die Ergebnisse aller Batches zu einer Liste zusammenfügen
    predictions, labels = torch.cat(predictions).numpy(), torch.cat(labels).numpy()
    return {
        "accuracy": float((predictions == labels).mean()),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "predictions": predictions,
        "labels": labels,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    # Ergebnisordner des Laufs
    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)

    # Distillation gibt es nur, wenn ein Teacher angegeben ist und alpha kleiner als 1 ist.
    use_kd = args.teacher is not None and args.alpha < 1
    assert use_kd or args.unlabeled == "drop", "Bilder ohne Label lassen sich nur mit einem Teacher nutzen"

    # Vortrainierter Student aus timm (oder zufällig initialisiert), der Kopf bekommt 43 Ausgänge.
    student = timm.create_model(args.student, pretrained=not args.scratch, num_classes=NUM_CLASSES)
    if args.blocks:
        # Verkleinerungsreihe: nur die ersten Blöcke bleiben, ihre vortrainierten Gewichte auch.
        student.blocks = student.blocks[:args.blocks]
    student = student.cuda()
    # Mittelwert und Standardabweichung für die Normalisierung, passend zum Vortraining des Students
    cfg = resolve_data_config({}, model=student)
    teacher = None
    if use_kd:
        teacher = load_teacher(args.teacher)
        # Teacher und Student bekommen dasselbe Bild, das geht nur bei gleicher Normalisierung.
        teacher_cfg = resolve_data_config({}, model=teacher)
        assert (cfg["mean"], cfg["std"]) == (teacher_cfg["mean"], teacher_cfg["std"]), "Normalisierung von Teacher und Student weicht ab"
    train_loader, val_loader, test_loader, n_labelled = build_loaders(args, cfg["mean"], cfg["std"])

    # Größe des Students: Zahl aller Gewichte
    n_params = sum(p.numel() for p in student.parameters())
    depth = f" ({args.blocks} Blöcke)" if args.blocks else ""
    print(f"{args.name}: Student {args.student}{depth} mit {n_params:,} Parametern, "
          f"{'mit' if use_kd else 'ohne'} Distillation", flush=True)

    # Optimiert wird nur der Student. AdamW und Weight Decay wie in Station 1.
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_total = args.epochs * len(train_loader)
    steps_warmup = len(train_loader)  # eine Epoche linear hochfahren, danach Cosine

    # Verlauf der Lernrate: Der Faktor wird in jedem Schritt mit der Lernrate multipliziert.
    def lr_factor(step: int) -> float:
        # Warmup: linear von fast 0 auf 1
        if step < steps_warmup:
            return (step + 1) / steps_warmup
        # Danach Cosine: langsam von 1 auf 0
        progress = (step - steps_warmup) / max(1, steps_total - steps_warmup)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    temperature = args.temperature

    # Verlauf je Epoche und der bisher beste Stand
    history, best_acc, best_epoch, best_f1 = [], -1.0, -1, -1.0
    train_seconds = 0.0
    # Ab hier den höchsten Speicherbedarf der Grafikkarte messen (mit Distillation zählt der Teacher mit).
    torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, args.epochs + 1):
        # Nur der Student ist im Trainingsmodus, der Teacher bleibt im Eval-Modus.
        student.train()
        # Summen für die Mittelwerte dieser Epoche
        sums = {"loss": 0.0, "ce": 0.0, "kd": 0.0}
        correct, seen_labelled, seen = 0, 0, 0
        start = time.time()
        # labelled sagt je Bild, ob sein Label benutzt werden darf.
        for images, target, labelled in train_loader:
            images, target = images.cuda(non_blocking=True), target.cuda(non_blocking=True)
            labelled = labelled.cuda(non_blocking=True)
            # Gemischte Genauigkeit (bfloat16) spart Zeit und Speicher.
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = student(images)
                if use_kd:
                    with torch.no_grad():
                        # Der Teacher bekommt genau dasselbe augmentierte Bild wie der Student.
                        teacher_logits = teacher(images)
            # Die Loss-Terme werden in voller Genauigkeit gerechnet.
            logits = logits.float()
            # Cross-Entropy nur über die Bilder mit Label. Hat der Batch keines, ist dieser Teil 0.
            # Die 0 wird aus den Ausgaben gebildet, damit backward() trotzdem funktioniert.
            n_lab = int(labelled.sum())
            loss_ce = F.cross_entropy(logits[labelled], target[labelled]) if n_lab else logits.sum() * 0
            if use_kd:
                # Weiche Ausgaben mit Temperatur T. Der Faktor T² hält die Gradienten beider Terme in derselben Größenordnung.
                loss_kd = F.kl_div(F.log_softmax(logits / temperature, dim=1),
                                   F.softmax(teacher_logits.float() / temperature, dim=1),
                                   reduction="batchmean") * temperature ** 2
                # alpha gewichtet zwischen den Labels (Cross-Entropy) und dem Teacher (KL-Divergenz).
                loss = args.alpha * loss_ce + (1 - args.alpha) * loss_kd
            else:
                # Ohne Distillation zählt nur die Cross-Entropy.
                loss_kd = logits.sum() * 0
                loss = loss_ce
            # Ein Optimierungsschritt: alte Gradienten löschen, neue berechnen, Gewichte und Lernrate anpassen
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            # Mitzählen für die Ausgabe am Ende der Epoche
            sums["loss"] += loss.item() * len(target)
            sums["ce"] += loss_ce.item() * n_lab
            sums["kd"] += loss_kd.item() * len(target)
            correct += (logits.argmax(1)[labelled] == target[labelled]).sum().item()
            seen_labelled += n_lab
            seen += len(target)
        # Die Grafikkarte rechnet zeitversetzt. Erst warten, bis sie fertig ist, sonst stimmt die Zeitmessung nicht.
        torch.cuda.synchronize()
        epoch_seconds = time.time() - start
        train_seconds += epoch_seconds

        # Eine Zeile für history.csv
        row = {"epoch": epoch, "train_loss": sums["loss"] / seen, "train_ce": sums["ce"] / max(1, seen_labelled),
               "train_kd": sums["kd"] / seen, "train_acc": correct / max(1, seen_labelled),
               "val_acc": "", "val_macro_f1": "", "epoch_seconds": epoch_seconds}
        if epoch % args.eval_every and epoch != args.epochs:  # Epoche ohne Validierung
            history.append(row)
            print(f"Epoche {epoch:3d} | Loss {row['train_loss']:.4f} | Train {100 * row['train_acc']:.2f} % | {epoch_seconds:.0f} s", flush=True)
            continue

        # Nach der Epoche auf den Validierungsdaten prüfen
        val = evaluate(student, val_loader)
        row.update({"val_acc": val["accuracy"], "val_macro_f1": val["macro_f1"]})
        history.append(row)
        print(f"Epoche {epoch:3d} | Loss {row['train_loss']:.4f} | Train {100 * row['train_acc']:.2f} %"
              f" | Val {100 * val['accuracy']:.2f} % | F1 {100 * val['macro_f1']:.2f} | {epoch_seconds:.0f} s", flush=True)

        # Besten Stand nach Val-Accuracy speichern.
        if val["accuracy"] > best_acc:
            best_acc, best_epoch, best_f1 = val["accuracy"], epoch, val["macro_f1"]
            torch.save({"args": vars(args), "state": {k: v.cpu() for k, v in student.state_dict().items()}}, out / "best.pt")

    # Höchster Speicherbedarf der Grafikkarte in GB
    peak_gb = torch.cuda.max_memory_allocated() / 2**30

    # Kennzahlen des Laufs für results.json
    results = {
        "name": args.name, "args": vars(args), "student_params": n_params, "distillation": use_kd,
        "train_images": len(train_loader.dataset), "labelled_images": n_labelled, "epochs": args.epochs,
        "train_seconds_total": train_seconds, "train_seconds_per_epoch": train_seconds / args.epochs,
        "peak_gpu_gb": peak_gb, "best_epoch": best_epoch, "best_val_acc": best_acc, "best_val_macro_f1": best_f1,
    }

    # Das Testset wird nur einmal ausgewertet, mit dem besten Stand nach Val-Accuracy.
    if not args.no_test:
        student.load_state_dict(torch.load(out / "best.pt", map_location="cpu")["state"])
        test = evaluate(student, test_loader)
        # Konfusionsmatrix: Zeile = wahre Klasse, Spalte = vorhergesagte Klasse
        matrix = confusion_matrix(test["labels"], test["predictions"], labels=list(range(NUM_CLASSES)))
        np.savetxt(out / "confusion_test.csv", matrix, fmt="%d", delimiter=",")
        # Label und Vorhersage für jedes Testbild, daraus lässt sich später alles nachrechnen
        np.savetxt(out / "predictions_test.csv", np.stack([test["labels"], test["predictions"]], axis=1),
                   fmt="%d", delimiter=",", header="label,pred", comments="")
        results.update({
            "test_acc": test["accuracy"], "test_macro_f1": test["macro_f1"],
            "test_acc_per_class": (matrix.diagonal() / matrix.sum(1)).tolist(),
        })
        # Übereinstimmung mit dem Teacher: Anteil der Testbilder, bei denen beide dieselbe Klasse vorhersagen.
        if Path(args.teacher_preds).exists():
            results["agreement_with_teacher"] = float((np.load(args.teacher_preds) == test["predictions"]).mean())
        print(f"TEST | Accuracy {100 * test['accuracy']:.2f} % | Macro-F1 {100 * test['macro_f1']:.2f}"
              f" | wie Teacher {100 * results.get('agreement_with_teacher', float('nan')):.2f} % | beste Epoche {best_epoch}", flush=True)

    print(f"Zeit {train_seconds:.0f} s gesamt, {train_seconds / args.epochs:.0f} s je Epoche | Peak-GPU {peak_gb:.2f} GB", flush=True)

    # Alle Kennzahlen und Argumente des Laufs
    with open(out / "results.json", "w") as handle:
        json.dump(results, handle, indent=2)
    # Verlauf je Epoche: Loss, Trainings- und Val-Accuracy, Dauer
    with open(out / "history.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


if __name__ == "__main__":
    main()
