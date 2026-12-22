# Knowledge Distillation von ViT-B/16 nach ViT-Tiny auf GTSRB

Kursprojekt im Modul „Deep Learning for Computer Vision“ (Prof. Dr.-Ing. Jan Rexilius, Hochschule Bielefeld, WS 2026/27), Station 2 „Compression“. Autor: Alexej Demerza.

Leitfrage: Wie viel der Genauigkeit des angepassten ViT-B/16 aus Station 1 bleibt in einem deutlich kleineren ViT erhalten, und welchen Anteil hat die Knowledge Distillation daran? Teacher ist das vollständig nachtrainierte ViT-B/16 aus Station 1, Students sind ViT-Tiny/16 und ViT-Small/16. Verglichen werden:

- ViT-Tiny/16 ohne und mit Distillation (fünf Startwerte),
- eine Verkleinerungsreihe: vom ViT-Tiny/16 bleiben nur die ersten 6, 4, 2 oder 1 der 12 Blöcke (je drei Startwerte),
- sieben Kombinationen aus Temperatur und Gewichtung,
- ViT-Small/16 als größerer Student,
- ViT-Tiny/16 ohne Vortraining,
- ViT-Tiny/16 mit nur 10 % der Labels; der Teacher beschriftet die übrigen Bilder.

Das Paper liegt als `Meilenstein2_Demerza.pdf` im Hauptordner des Repositories.

## Ergebnisse

Training wie in Station 1: AdamW, Batch-Größe 128, Bilder in 224×224, zehn Epochen (wo nicht anders angegeben). Ausgewertet wird der Stand mit der besten Validierungsgenauigkeit, einmal auf dem Testset (12.630 Bilder). Distillation mit Temperatur 4 und Gewichtung α = 0,5. Bei mehreren Startwerten stehen Mittelwert und Standardabweichung.

| Modell | Vortraining | Labels | Distillation | Epochen | Startwerte | Val [%] | Test [%] | Macro-F1 [%] | Wie Teacher [%] | s/Epoche |
|---|---|---|---|---|---|---|---|---|---|---|
| ViT-B/16 (Teacher) | ja | 100 % | – | 10 | 1 | 99,63 | 99,49 | 99,26 | – | 68 |
| ViT-Ti/16 | ja | 100 % | ohne | 10 | 5 | 99,41 ± 0,06 | 99,21 ± 0,12 | 98,82 ± 0,21 | 99,14 ± 0,08 | 15 |
| ViT-Ti/16 | ja | 100 % | mit | 10 | 5 | 99,39 ± 0,05 | 99,30 ± 0,14 | 98,99 ± 0,19 | 99,25 ± 0,10 | 35 |
| ViT-Ti/16, 6 Blöcke | ja | 100 % | ohne | 10 | 3 | 99,28 ± 0,13 | 99,22 ± 0,19 | 98,78 ± 0,19 | 99,11 ± 0,26 | 11 |
| ViT-Ti/16, 6 Blöcke | ja | 100 % | mit | 10 | 3 | 99,35 ± 0,05 | 99,31 ± 0,12 | 98,93 ± 0,17 | 99,21 ± 0,11 | 29 |
| ViT-Ti/16, 4 Blöcke | ja | 100 % | ohne | 10 | 3 | 99,06 ± 0,05 | 98,92 ± 0,12 | 98,45 ± 0,28 | 98,82 ± 0,07 | 11 |
| ViT-Ti/16, 4 Blöcke | ja | 100 % | mit | 10 | 3 | 99,22 ± 0,07 | 99,08 ± 0,26 | 98,68 ± 0,36 | 99,02 ± 0,13 | 27 |
| ViT-Ti/16, 2 Blöcke | ja | 100 % | ohne | 10 | 3 | 97,42 ± 0,18 | 96,53 ± 0,19 | 94,35 ± 0,58 | 96,49 ± 0,12 | 11 |
| ViT-Ti/16, 2 Blöcke | ja | 100 % | mit | 10 | 3 | 97,66 ± 0,36 | 96,86 ± 0,10 | 94,81 ± 0,58 | 96,87 ± 0,15 | 26 |
| ViT-Ti/16, 1 Block | ja | 100 % | ohne | 10 | 3 | 82,43 ± 1,50 | 80,29 ± 1,57 | 74,45 ± 2,82 | 80,22 ± 1,58 | 11 |
| ViT-Ti/16, 1 Block | ja | 100 % | mit | 10 | 3 | 80,81 ± 3,65 | 78,39 ± 4,38 | 69,45 ± 5,44 | 78,33 ± 4,38 | 25 |
| ViT-S/16 | ja | 100 % | ohne | 10 | 1 | 99,43 | 99,15 | 98,68 | 99,06 | 27 |
| ViT-S/16 | ja | 100 % | mit | 10 | 1 | 99,23 | 99,15 | 98,61 | 99,22 | 48 |
| ViT-Ti/16 | nein | 100 % | ohne | 30 | 3 | 95,93 ± 0,67 | 93,92 ± 0,72 | 90,14 ± 0,77 | 93,90 ± 0,72 | 14 |
| ViT-Ti/16 | nein | 100 % | mit | 30 | 3 | 97,55 ± 0,29 | 95,93 ± 0,15 | 94,08 ± 0,05 | 95,92 ± 0,18 | 35 |
| ViT-Ti/16 | ja | 10 % | ohne | 100 | 3 | 79,11 ± 0,91 | 77,85 ± 1,49 | 63,49 ± 1,21 | 77,76 ± 1,45 | 2 |
| ViT-Ti/16 | ja | 10 % | mit, nur Bilder mit Label | 100 | 3 | 85,62 ± 0,72 | 84,75 ± 0,94 | 72,04 ± 1,11 | 84,70 ± 0,93 | 4 |
| ViT-Ti/16 | ja | 10 % | mit, alle Bilder | 10 | 3 | 99,18 ± 0,05 | 99,24 ± 0,08 | 98,87 ± 0,19 | 99,21 ± 0,09 | 35 |

„Wie Teacher“ ist der Anteil der Testbilder, bei denen Student und Teacher dieselbe Klasse vorhersagen. Gemessen auf einer RTX 3090 Ti mit gemischter Genauigkeit (bfloat16); mit Distillation rechnet der Teacher in jedem Schritt mit.

Größe und Geschwindigkeit der Architekturen (`benchmark.json`):

| Modell | Parameter [Mio.] | Größe [MB] | GPU [Bilder/s] | CPU [ms je Bild] |
|---|---|---|---|---|
| ViT-B/16 (Teacher) | 85,8 | 327 | 1.558 | 105,7 |
| ResNet-50 | 23,6 | 90 | 3.135 | 31,9 |
| ViT-S/16 | 21,7 | 83 | 4.500 | 31,6 |
| ViT-Ti/16 | 5,5 | 21 | 11.055 | 10,9 |
| ViT-Ti/16, 6 Blöcke | 2,9 | 11 | 19.682 | 5,6 |
| ViT-Ti/16, 4 Blöcke | 2,0 | 8 | 27.926 | 3,9 |
| ViT-Ti/16, 2 Blöcke | 1,1 | 4 | 45.093 | 2,1 |
| ViT-Ti/16, 1 Block | 0,6 | 2 | 65.310 | 1,2 |

Größe bei 32 Bit je Parameter, GPU mit Batch-Größe 256, CPU mit einem Bild und vier Threads (Ryzen 9 5900X). „6 Blöcke“ heißt: Vom vortrainierten ViT-Ti/16 bleiben nur die ersten sechs der zwölf Transformer-Blöcke (`--blocks 6`).

Ausgaben des Teachers in einer Trainingsepoche mit Augmentierung (`teacher/confidence.json`), Mittelwerte:

| Temperatur | Erste Wahl [%] | Zweite Wahl [%] | Tempolimits [%] |
|---|---|---|---|
| 1 | 99,99 | 39,4 | 50,3 |
| 2 | 99,30 | 16,3 | 32,2 |
| 4 | 72,53 | 7,0 | 22,7 |
| 8 | 21,37 | 4,2 | 19,2 |
| gleichmäßig | – | 2,4 | 16,7 |

„Erste Wahl“ ist die Wahrscheinlichkeit der wahrscheinlichsten Klasse, „Zweite Wahl“ der Anteil der zweitwahrscheinlichsten Klasse an der Wahrscheinlichkeit aller übrigen Klassen. „Tempolimits“ ist der Anteil dieser übrigen Wahrscheinlichkeit, der bei Bildern von Tempolimits auf den sieben anderen Tempolimits liegt. Die letzte Zeile gilt für eine gleichmäßige Verteilung auf die 42 übrigen Klassen.

## Dateien

| Datei | Aufgabe |
|---|---|
| `train_student.py` | ein Trainingslauf eines Students: Architektur, mit oder ohne Teacher (`--teacher`, `--temperature`, `--alpha`), ohne Vortraining (`--scratch`), nur die ersten Blöcke (`--blocks`), Anteil der Labels (`--label-fraction`, `--unlabeled`) |
| `teacher_predict.py` | wertet den Teacher auf Validierung und Test aus, prüft die Übereinstimmung mit Station 1 und speichert seine Vorhersagen |
| `teacher_confidence.py` | wertet aus, wie sich die Wahrscheinlichkeiten des Teachers auf den Trainingsbildern bei den vier Temperaturen verteilen |
| `benchmark.py` | misst Parameterzahl, Größe, Durchsatz auf der Grafikkarte und Rechenzeit auf dem Prozessor |
| `run_station2.py` | Lernraten-Suche, Raster über Temperatur und Gewichtung, alle Versuche mit dem ersten Startwert, Benchmark, Ausgaben des Teachers |
| `run_station2_extra.py` | weitere Startwerte für den Hauptvergleich und die Versuche ohne Vortraining und mit wenigen Labels |
| `run_station2_blocks.py` | Verkleinerungsreihe: ViT-Tiny/16 mit 6, 4, 2 und 1 Block, ohne und mit Distillation, danach deren Größe und Geschwindigkeit |
| `runs/` | Ergebnisse aller Läufe: Kennzahlen, Verlauf je Epoche, Konfusionsmatrix (ohne Modellgewichte) |
| `teacher/results.json` | Genauigkeit des Teachers auf Validierung und Test |
| `teacher/confidence.json` | Ausgaben des Teachers auf den Trainingsbildern je Temperatur, mit und ohne Augmentierung |
| `benchmark.json` | Messwerte zu Größe und Geschwindigkeit |

## Nachrechnen

Der Ordner liegt als `station2/` im Repository von Station 1 und benutzt dessen Daten und Teacher: die Bilder unter `../data/gtsrb_224` und die Gewichte des Teachers unter `../runs/vit_full_lr0.0003/best.pt`. Beides entsteht mit den Skripten aus Station 1 (`prepare_gtsrb.py`, `resize_224.py` und `run_station1_plus.py`, siehe README dort). Die Gewichte liegen nicht im Repository, der Teacher muss also einmal trainiert werden.

Voraussetzungen wie in Station 1: Python 3.12, eine NVIDIA-Grafikkarte mit mindestens 12 GB Speicher.

```
pip install -r requirements.txt   # im Hauptordner, dieselbe Datei wie für Station 1
cd station2

python run_station2.py          # etwa 2,5 Stunden
python run_station2_extra.py    # etwa 2 Stunden
python run_station2_blocks.py   # etwa 1,5 Stunden
```

Die Startskripte überspringen jeden Lauf, zu dem es in `runs/` schon eine `results.json` gibt. Weil die Ergebnisse im Repository liegen, wird sonst nichts neu trainiert. Zum Nachrechnen den Ordner `runs/` deshalb vorher umbenennen, für die Messung von Größe und Geschwindigkeit auch `benchmark.json`. `run_station2_extra.py` und `run_station2_blocks.py` lesen die gewählten Lernraten, die Temperatur und die Gewichtung aus `runs/auswahl.json`, die `run_station2.py` schreibt.

Ein einzelner Lauf, zum Beispiel ViT-Tiny mit Distillation:

```
python train_student.py --name tiny_kd --student vit_tiny_patch16_224 --lr 1e-3 --teacher ../runs/vit_full_lr0.0003/best.pt --temperature 4 --alpha 0.5
```

Ohne `--teacher` wird ohne Distillation trainiert. Für die Übereinstimmung mit dem Teacher braucht jeder Lauf dessen Vorhersagen, sie entstehen einmalig mit `python teacher_predict.py`.

Jeder Lauf schreibt nach `runs/<name>/`: `results.json` (alle Kennzahlen und Argumente, auch die Genauigkeit je Klasse), `history.csv` (Verlauf je Epoche), `confusion_test.csv`, `predictions_test.csv` (Vorhersage je Testbild), `best.pt` (trainierte Gewichte) und `log.txt`. Im Repository liegen davon die ersten drei. Die Läufe unter `runs/sweep/` sind die Lernraten-Suche ohne Testset.

Die Namen der Läufe: `tiny_ce_s<Startwert>` ohne Distillation, `tiny_kd_T<Temperatur>_a<Gewichtung>_s<Startwert>` mit Distillation, `scratch_…` ohne Vortraining, `small_…` für ViT-Small/16, `tiny_b<Blöcke>_…` für die Verkleinerungsreihe und `frac10_…` mit 10 % der Labels (`kd_labelled`: Teacher nur auf den Bildern mit Label, `kd_all`: Teacher auf allen Bildern).

## Modelle

Vortrainierte Gewichte kommen aus `timm`: `vit_tiny_patch16_224.augreg_in21k_ft_in1k` und `vit_small_patch16_224.augreg_in21k_ft_in1k` für die Students, `vit_base_patch16_224.augreg2_in21k_ft_in1k` für den Teacher (Station 1).
