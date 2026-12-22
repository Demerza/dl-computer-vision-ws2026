import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from timm.data import resolve_data_config
from torch import nn
from torch.utils.data import DataLoader

from train_student import build_loaders, eval_loader, load_teacher, set_seed

TEMPERATURES = (1, 2, 4, 8)               # dieselben Werte wie im Raster der Distillation
SPEED_LIMITS = (0, 1, 2, 3, 4, 5, 7, 8)   # Tempo 20 bis 120, Klasse 6 ist das Ende von Tempo 80


@torch.no_grad()
def teacher_logits(teacher: nn.Module, loader: DataLoader) -> tuple[torch.Tensor, torch.Tensor]:
    """Rechnet alle Bilder durch den Teacher und gibt seine Ausgaben (Logits) und die Labels zurück."""
    logits, labels = [], []
    # batch[0] sind die Bilder, batch[1] die Labels. Der Trainings-Loader liefert noch einen dritten Wert, der hier nicht gebraucht wird.
    for batch in loader:
        # bfloat16 wie im Training, der Student bekommt genau diese Ausgaben.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = teacher(batch[0].cuda(non_blocking=True))
        logits.append(out.float().cpu())
        labels.append(batch[1])
    return torch.cat(logits), torch.cat(labels)


def describe(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    """Wie viel Wahrscheinlichkeit verteilt der Teacher neben seiner ersten Wahl, und wohin?"""
    speed = torch.tensor(SPEED_LIMITS)
    # Welche Bilder zeigen selbst ein Tempolimit?
    is_speed = torch.isin(labels, speed)
    # Erste Wahl des Teachers = Klasse mit dem höchsten Wert
    first = logits.argmax(1, keepdim=True)
    # Fehler: Bilder, bei denen die erste Wahl nicht das Label ist
    result = {"images": len(labels), "errors": int((first[:, 0] != labels).sum()), "temperatures": {}}
    for t in TEMPERATURES:
        # Softmax mit Temperatur: erst durch T teilen, dann in Wahrscheinlichkeiten umrechnen
        probs = F.softmax(logits.double() / t, dim=1)
        # Je Bild von der größten zur kleinsten Wahrscheinlichkeit sortieren
        ranked = probs.sort(dim=1, descending=True).values
        # Rest: alles außer der ersten Wahl
        rest = ranked[:, 1:].sum(1)
        # Tempolimits sehen sich ähnlich: Welcher Anteil vom Rest liegt bei ihnen auf den anderen Tempolimits?
        # Maske: True bei allen Tempolimit-Klassen, nur nicht bei der ersten Wahl des Bildes
        other_speed = torch.zeros_like(probs, dtype=torch.bool)
        other_speed[:, speed] = True
        other_speed.scatter_(1, first, False)
        # Wahrscheinlichkeit, die auf diesen anderen Tempolimits liegt
        on_speed = (probs * other_speed).sum(1)
        # Mittelwerte über alle Bilder, beim letzten Wert nur über die Bilder von Tempolimits
        result["temperatures"][f"{t:g}"] = {
            "top_prob": float(ranked[:, 0].mean()),
            "second_share_of_rest": float((ranked[:, 1] / rest).mean()),
            "speed_rest_on_speed": float((on_speed[is_speed] / rest[is_speed]).mean()),
        }
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", default="../runs/vit_full_lr0.0003/best.pt")
    p.add_argument("--data", default="../data/gtsrb_224")
    p.add_argument("--out", default="teacher")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    # build_loaders erwartet diese beiden Angaben: alle Bilder, alle mit Label
    p.set_defaults(label_fraction=1.0, unlabeled="drop")
    args = p.parse_args()
    # Fester Startwert, damit die Augmentierung bei jedem Aufruf gleich ausfällt
    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Teacher laden und die passende Normalisierung holen
    teacher = load_teacher(args.teacher)
    cfg = resolve_data_config({}, model=teacher)
    # Einmal eine Trainingsepoche mit Augmentierung, wie sie der Student sieht, einmal die Bilder ohne Augmentierung
    loaders = {
        "train_augmented": build_loaders(args, cfg["mean"], cfg["std"])[0],
        "train_plain": eval_loader(f"{args.data}/train", cfg["mean"], cfg["std"], args.workers),
    }
    # Beide Durchgänge auswerten und die Werte ausgeben
    results = {"teacher": args.teacher, "speed_limit_classes": list(SPEED_LIMITS)}
    for name, loader in loaders.items():
        results[name] = describe(*teacher_logits(teacher, loader))
        print(f"{name}: {results[name]['images']:,} Bilder, {results[name]['errors']} Fehler", flush=True)
        for t, row in results[name]["temperatures"].items():
            print(f"  T = {t}: erste Wahl {100 * row['top_prob']:.2f} % | zweite Wahl am Rest {100 * row['second_share_of_rest']:.1f} %"
                  f" | Tempolimits: Rest auf anderen Tempolimits {100 * row['speed_rest_on_speed']:.1f} %", flush=True)

    # Alles in eine JSON-Datei schreiben
    (out / "confidence.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
