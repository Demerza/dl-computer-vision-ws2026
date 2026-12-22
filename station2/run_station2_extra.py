import json

from run_station2 import RUNS, TINY, kd, run, write_summary

# Lernraten, Temperatur und alpha kommen aus der ersten Reihe und bleiben unverändert.
chosen = json.loads((RUNS / "auswahl.json").read_text())
best_kd = kd(chosen["temperature"], chosen["alpha"])   # Argumente für die Distillation
tag = f"T{chosen['temperature']:g}_a{chosen['alpha']:g}"   # Namensteil der Läufe, zum Beispiel T4_a0.5
tiny = ["--student", TINY, "--lr", f"{chosen['lr_tiny']:g}"]   # feste Argumente für den vortrainierten ViT-Tiny


def main() -> None:
    # Block E: zwei weitere Startwerte. Der Startwert legt hier auch fest, welche 10 % der Serien ein Label haben.
    few = tiny + ["--label-fraction", "0.1"]
    # Wie in der ersten Reihe: 100 Epochen auf einem Zehntel der Bilder, Validierung nur jede 5. Epoche
    long = ["--epochs", "100", "--eval-every", "5"]
    for seed in (1, 2):
        s = ["--seed", str(seed)]
        run(f"frac10_tiny_ce_s{seed}", few + long + s)
        run(f"frac10_tiny_kd_labelled_{tag}_s{seed}", few + long + best_kd + s)
        run(f"frac10_tiny_kd_all_{tag}_s{seed}", few + ["--unlabeled", "teacher"] + best_kd + s)

    # Block B: zwei weitere Startwerte für den Student ohne Vortraining
    scratch = ["--student", TINY, "--scratch", "--lr", f"{chosen['lr_scratch']:g}", "--epochs", "30"]
    for seed in (1, 2):
        s = ["--seed", str(seed)]
        run(f"scratch_tiny_ce_s{seed}", scratch + s)
        run(f"scratch_tiny_kd_{tag}_s{seed}", scratch + best_kd + s)

    # Block A: Startwerte 3 und 4, damit der Hauptvergleich auf fünf Läufen je Seite steht
    for seed in (3, 4):
        s = ["--seed", str(seed)]
        run(f"tiny_ce_s{seed}", tiny + s)
        run(f"tiny_kd_{tag}_s{seed}", tiny + best_kd + s)

    # Übersicht aller Läufe nach runs/summary.csv schreiben
    print(f"FERTIG ({write_summary()} Läufe mit Testergebnis)", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:   # die letzte Zeile des Protokolls sagt immer, wie die Reihe geendet hat
        print(f"ABGEBROCHEN ({type(error).__name__}: {error})", flush=True)
        raise
