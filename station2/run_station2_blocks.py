import json
import sys
from pathlib import Path

from run_station2 import RUNS, TINY, kd, run, start, write_summary

# Lernrate, Temperatur und alpha kommen aus der ersten Reihe und bleiben unverändert.
chosen = json.loads((RUNS / "auswahl.json").read_text())
best_kd = kd(chosen["temperature"], chosen["alpha"])   # Argumente für die Distillation
tag = f"T{chosen['temperature']:g}_a{chosen['alpha']:g}"   # Namensteil der Läufe, zum Beispiel T4_a0.5
BLOCKS = (6, 4, 2, 1)   # ViT-Tiny hat 12 Blöcke, hier bleiben nur die ersten


def main() -> None:
    # Verkleinerungsreihe: jede Tiefe ohne und mit Distillation, je drei Startwerte.
    # Startwert außen, damit nach dem ersten Durchgang schon die ganze Reihe einmal vorliegt.
    for seed in (0, 1, 2):
        for blocks in BLOCKS:
            # Feste Argumente eines Laufs: ViT-Tiny, Zahl der Blöcke, Lernrate des ganzen ViT-Tiny, Startwert
            base = ["--student", TINY, "--blocks", str(blocks), "--lr", f"{chosen['lr_tiny']:g}", "--seed", str(seed)]
            run(f"tiny_b{blocks}_ce_s{seed}", base)
            run(f"tiny_b{blocks}_kd_{tag}_s{seed}", base + best_kd)

    # Größe und Geschwindigkeit der verkürzten Modelle in benchmark.json nachtragen
    start([sys.executable, "benchmark.py"], Path("benchmark.log"))

    # Übersicht aller Läufe nach runs/summary.csv schreiben
    print(f"FERTIG ({write_summary()} Läufe mit Testergebnis)", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:   # die letzte Zeile des Protokolls sagt immer, wie die Reihe geendet hat
        print(f"ABGEBROCHEN ({type(error).__name__}: {error})", flush=True)
        raise
