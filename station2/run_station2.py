import csv
import json
import subprocess
import sys
from pathlib import Path

TEACHER = "../runs/vit_full_lr0.0003/best.pt"   # ViT-B/16, voll nachtrainiert, beste Val-Accuracy in Station 1
TINY, SMALL = "vit_tiny_patch16_224", "vit_small_patch16_224"   # die beiden Students, Namen wie in timm
RUNS = Path("runs")   # Ordner für die Ergebnisse aller Läufe


def start(command: list[str], log_path: Path) -> bool:
    """Führt einen Befehl aus und schreibt seine Ausgabe in eine Logdatei."""
    # Ordner für die Logdatei anlegen
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        # Alles in die Logdatei, Warnungen aber nicht auf den Bildschirm
        for line in process.stdout:
            log.write(line)
            if "Warning" not in line and "warn" not in line:
                print(line, end="", flush=True)
        # True, wenn der Befehl ohne Fehler zu Ende gelaufen ist
        return process.wait() == 0


def run(name: str, extra: list[str]) -> dict | None:
    """Startet einen Lauf (falls noch nicht fertig) und gibt results.json zurück, bei einem Fehler None."""
    result_file = RUNS / name / "results.json"
    # Fertige Läufe werden übersprungen, das Skript kann also jederzeit neu gestartet werden.
    if not result_file.exists():
        print(f"\n=== {name} ===", flush=True)
        command = [sys.executable, "train_student.py", "--name", name, "--out", str(RUNS)] + extra
        if not start(command, RUNS / name / "log.txt") or not result_file.exists():
            # Ein fehlgeschlagener Lauf bricht die Reihe nicht ab.
            print(f">>> {name}: FEHLER, siehe {RUNS / name / 'log.txt'}", flush=True)
            return None
    # Ergebnis einlesen und die wichtigsten Zahlen in einer Zeile ausgeben
    result = json.loads(result_file.read_text())
    test = f" | Test {100 * result['test_acc']:.2f} % | wie Teacher {100 * result.get('agreement_with_teacher', float('nan')):.2f} %" if "test_acc" in result else ""
    print(f">>> {name}: Val {100 * result['best_val_acc']:.2f} %{test} | beste Epoche {result['best_epoch']}", flush=True)
    return result


def sweep(prefix: str, base: list[str], lrs: list[float], epochs: int) -> float:
    """Lernraten-Suche ohne Distillation und ohne Testset, Auswahl nach Val-Accuracy."""
    scores = {}

    # Ein Suchlauf mit einer Lernrate, gemerkt wird seine beste Val-Accuracy.
    def one(lr: float) -> None:
        result = run(f"sweep/{prefix}_lr{lr:g}", base + ["--lr", f"{lr:g}", "--epochs", str(epochs), "--no-test"])
        if result:
            scores[lr] = result["best_val_acc"]

    for lr in lrs:
        one(lr)
    # Gewinnt der höchste Wert, wird einmal ein dreimal so hoher nachgetestet (Lehre aus Station 1).
    if scores and max(scores, key=scores.get) == max(lrs):
        one(3 * max(lrs))
    if not scores:
        # Alle Suchläufe fehlgeschlagen: mit dem mittleren Wert weitermachen, damit die Reihe nicht stehen bleibt.
        return sorted(lrs)[len(lrs) // 2]
    # Die Lernrate mit der besten Val-Accuracy gewinnt.
    best = max(scores, key=scores.get)
    print(f">>> Lernrate {prefix}: {best:g} ({ {f'{k:g}': round(100 * v, 2) for k, v in scores.items()} })", flush=True)
    return best


def kd(temperature: float, alpha: float) -> list[str]:
    """Argumente für einen Lauf mit Distillation: Teacher, Temperatur und Gewichtung."""
    return ["--teacher", TEACHER, "--temperature", f"{temperature:g}", "--alpha", f"{alpha:g}"]


def write_summary() -> int:
    """Schreibt alle Läufe mit Testergebnis nach runs/summary.csv und gibt ihre Anzahl zurück."""
    columns = ["name", "student", "blocks", "scratch", "distillation", "lr", "temperature", "alpha", "label_fraction", "unlabeled", "seed",
               "epochs", "student_params", "best_val_acc", "test_acc", "test_macro_f1", "agreement_with_teacher",
               "train_seconds_per_epoch", "peak_gpu_gb", "best_epoch"]
    rows = []
    # Alle results.json unter runs/ einlesen. Läufe ohne Testergebnis (Lernraten-Suche) bleiben draußen.
    for path in sorted(RUNS.rglob("results.json")):
        result = json.loads(path.read_text())
        if "test_acc" in result:
            # Ein Wert steht entweder direkt im Ergebnis oder bei den Argumenten des Laufs.
            rows.append([result.get(c, result["args"].get(c)) for c in columns])
    with open(RUNS / "summary.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    # Gewählte Lernraten, Temperatur und alpha, am Ende nach runs/auswahl.json
    chosen = {}

    # Vorhersagen des Teachers auf Val und Test, zugleich die Kontrolle, dass er wie in Station 1 abschneidet
    if not Path("teacher/results.json").exists():
        start([sys.executable, "teacher_predict.py", "--teacher", TEACHER], Path("teacher/log.txt"))

    # Lernrate für den vortrainierten ViT-Tiny. Dieselbe Lernrate gilt danach mit und ohne Distillation.
    lr_tiny = chosen["lr_tiny"] = sweep("tiny", ["--student", TINY], [1e-3, 3e-4, 1e-4], 3)
    tiny = ["--student", TINY, "--lr", f"{lr_tiny:g}"]

    # Block C: Temperatur und Gewichtung. Erst T bei alpha = 0,5, dann alpha bei der besten Temperatur.
    grid = {}
    for temperature in (1, 2, 4, 8):
        grid[(temperature, 0.5)] = run(f"tiny_kd_T{temperature:g}_a0.5_s0", tiny + kd(temperature, 0.5))
    # Beste Temperatur nach Val-Accuracy
    best_t = max((k for k in grid if grid[k]), key=lambda k: grid[k]["best_val_acc"])[0]
    for alpha in (0.0, 0.1, 0.9):
        grid[(best_t, alpha)] = run(f"tiny_kd_T{best_t:g}_a{alpha:g}_s0", tiny + kd(best_t, alpha))
    # Bestes Paar aus Temperatur und alpha, es gilt für alle weiteren Versuche.
    best_t, best_alpha = max((k for k in grid if grid[k]), key=lambda k: grid[k]["best_val_acc"])
    chosen["temperature"], chosen["alpha"] = best_t, best_alpha
    print(f">>> Distillation: T = {best_t:g}, alpha = {best_alpha:g}", flush=True)
    best_kd = kd(best_t, best_alpha)
    # Namensteil für die Läufe, zum Beispiel T4_a0.5
    tag = f"T{best_t:g}_a{best_alpha:g}"

    # Block A: der Pflichtvergleich, ViT-Tiny ohne und mit Distillation, je drei Startwerte
    for seed in (0, 1, 2):
        run(f"tiny_ce_s{seed}", tiny + ["--seed", str(seed)])
        run(f"tiny_kd_{tag}_s{seed}", tiny + best_kd + ["--seed", str(seed)])

    # Block B: Student ohne Vortraining, 30 Epochen
    lr_scratch = chosen["lr_scratch"] = sweep("tiny_scratch", ["--student", TINY, "--scratch"], [1e-3, 3e-4], 5)
    scratch = ["--student", TINY, "--scratch", "--lr", f"{lr_scratch:g}", "--epochs", "30"]
    run("scratch_tiny_ce_s0", scratch)
    run(f"scratch_tiny_kd_{tag}_s0", scratch + best_kd)

    # Block D: der größere Student ViT-Small
    lr_small = chosen["lr_small"] = sweep("small", ["--student", SMALL], [1e-3, 3e-4, 1e-4], 3)
    small = ["--student", SMALL, "--lr", f"{lr_small:g}"]
    run("small_ce_s0", small)
    run(f"small_kd_{tag}_s0", small + best_kd)

    # Block E: nur 10 % der Serien haben ein Label (dieselben Serien wie in Station 1)
    few = tiny + ["--label-fraction", "0.1"]
    long = ["--epochs", "100", "--eval-every", "5"]   # 100 Epochen auf einem Zehntel = etwa gleich viele Schritte
    run("frac10_tiny_ce_s0", few + long)
    run(f"frac10_tiny_kd_labelled_{tag}_s0", few + long + best_kd)
    # Der Teacher liefert das Lernsignal auch für die 90 % der Bilder ohne Label.
    run(f"frac10_tiny_kd_all_{tag}_s0", few + ["--unlabeled", "teacher"] + best_kd)

    # Die anderen Startskripte lesen die gewählten Einstellungen aus dieser Datei.
    (RUNS / "auswahl.json").write_text(json.dumps(chosen, indent=2))

    # Geschwindigkeit und Größe der Architekturen
    if not Path("benchmark.json").exists():
        start([sys.executable, "benchmark.py"], Path("benchmark.log"))

    # Wie sicher sich der Teacher auf den Trainingsbildern ist, für die Diskussion
    if not Path("teacher/confidence.json").exists():
        start([sys.executable, "teacher_confidence.py", "--teacher", TEACHER], Path("teacher/confidence.log"))

    # Übersicht aller Läufe nach runs/summary.csv schreiben
    print(f"FERTIG ({write_summary()} Läufe mit Testergebnis)", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:   # die letzte Zeile des Protokolls sagt immer, wie die Reihe geendet hat
        print(f"ABGEBROCHEN ({type(error).__name__}: {error})", flush=True)
        raise
