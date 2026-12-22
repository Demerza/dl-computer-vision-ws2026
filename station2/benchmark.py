import json
import time
from pathlib import Path

import timm
import torch

# Geschwindigkeit hängt nur von der Architektur ab, deshalb reichen zufällige Gewichte und Bilder.
# (Bezeichnung, Modell in timm, Zahl der Blöcke; 0 = alle)
MODELS = [("ViT-B/16 (Teacher)", "vit_base_patch16_224", 0), ("ViT-S/16", "vit_small_patch16_224", 0),
          ("ViT-Ti/16", "vit_tiny_patch16_224", 0), ("ResNet-50", "resnet50", 0)]
# Verkleinerungsreihe: ViT-Ti/16, von dem nur die ersten Blöcke bleiben
MODELS += [(f"ViT-Ti/16, Tiefe {blocks}", "vit_tiny_patch16_224", blocks) for blocks in (6, 4, 2, 1)]
CPU_THREADS = 4   # feste Zahl von Threads, damit die Messung auf dem Prozessor vergleichbar ist


@torch.no_grad()
def gpu_images_per_second(model: torch.nn.Module, batch: int = 256, rounds: int = 20) -> tuple[float, float]:
    """Bilder je Sekunde auf der Grafikkarte und der höchste Speicherbedarf in GB."""
    model = model.cuda()
    # Ein Batch aus Zufallsbildern in der richtigen Größe
    images = torch.randn(batch, 3, 224, 224, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(5):   # Aufwärmen, die ersten Durchläufe sind langsamer
            model(images)
        torch.cuda.synchronize()
        # Ab hier wird die Zeit gemessen.
        start = time.time()
        for _ in range(rounds):
            model(images)
        # Erst warten, bis die Grafikkarte fertig ist, sonst stimmt die Zeitmessung nicht.
        torch.cuda.synchronize()
    return batch * rounds / (time.time() - start), torch.cuda.max_memory_allocated() / 2**30


@torch.no_grad()
def cpu_ms_per_image(model: torch.nn.Module, rounds: int = 30) -> float:
    """Millisekunden für ein einzelnes Bild auf dem Prozessor."""
    # Zurück auf den Prozessor, mit normalen 32-Bit-Zahlen
    model = model.cpu().float()
    image = torch.randn(1, 3, 224, 224)
    # Aufwärmen wie oben
    for _ in range(5):
        model(image)
    # Ab hier wird die Zeit gemessen.
    start = time.time()
    for _ in range(rounds):
        model(image)
    return 1000 * (time.time() - start) / rounds


def main() -> None:
    torch.set_num_threads(CPU_THREADS)
    # Schon gemessene Modelle bleiben stehen, nur neue kommen dazu.
    path = Path("benchmark.json")
    rows = json.loads(path.read_text()) if path.exists() else []
    done = {row["label"] for row in rows}
    # Jedes Modell der Liste einmal messen
    for label, name, blocks in MODELS:
        if label in done:
            continue
        # Modell mit zufälligen Gewichten und 43 Ausgängen anlegen
        model = timm.create_model(name, pretrained=False, num_classes=43)
        # Verkleinerungsreihe: nur die ersten Blöcke behalten
        if blocks:
            model.blocks = model.blocks[:blocks]
        # Eval-Modus wie beim späteren Einsatz
        model = model.eval()
        params = sum(p.numel() for p in model.parameters())
        per_second, gpu_gb = gpu_images_per_second(model)
        rows.append({"label": label, "model": name, "blocks": blocks, "params": params,
                     "size_mb": params * 4 / 2**20,   # 4 Byte je Parameter bei 32-Bit-Gleitkomma
                     "gpu_images_per_second": per_second, "gpu_peak_gb": gpu_gb,
                     "cpu_ms_per_image": cpu_ms_per_image(model), "cpu_threads": CPU_THREADS})
        print(f"{label:20s} {params / 1e6:6.2f} Mio. | {rows[-1]['size_mb']:6.1f} MB | GPU {per_second:7.0f} Bilder/s"
              f" | CPU {rows[-1]['cpu_ms_per_image']:6.1f} ms je Bild", flush=True)
    # Alle Messwerte speichern
    with open(path, "w") as handle:
        json.dump(rows, handle, indent=2)


if __name__ == "__main__":
    main()
