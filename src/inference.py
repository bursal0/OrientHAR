"""Eğitilmiş topluluğu (3 seed) ve cetveli yükleyip UCI biçimindeki pencereler için olasılık üretir."""
import json
from pathlib import Path

import numpy as np
import torch

from .models import CNN, EN_IYI_CNN

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
SEEDLER = (42, 7, 123)
SINIFLAR = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]


class Topluluk:
    def __init__(self, klasor=ARTIFACTS, seedler=SEEDLER, desen="derin_k7_s{}.pt", cetvel_dosyasi="scaler.json"):
        cetvel = json.loads((klasor / cetvel_dosyasi).read_text())
        self.siniflar = cetvel.get("classes", SINIFLAR)
        self.mu = np.asarray(cetvel["mu"], dtype=np.float32)
        self.sd = np.asarray(cetvel["sd"], dtype=np.float32) + np.float32(cetvel["eps"])
        self.modeller = []
        for s in seedler:
            ckpt = torch.load(klasor / desen.format(s), map_location="cpu", weights_only=True)
            m = CNN(**EN_IYI_CNN)
            m.load_state_dict(ckpt["state_dict"])
            self.modeller.append(m.eval())

    def olasilik(self, pencereler):
        """pencereler: (N, 128, 6) ham UCI birimlerinde (g, rad/s). Dönüş: (N, 6) ortalama olasılık."""
        X = np.asarray(pencereler, dtype=np.float32)
        if X.ndim == 2:
            X = X[None]
        assert X.shape[1:] == (128, 6), f"beklenen (N,128,6), gelen {X.shape}"
        xs = torch.from_numpy((X - self.mu) / self.sd).permute(0, 2, 1).contiguous()
        parcalar = []
        with torch.inference_mode():
            for i in range(0, len(xs), 1024):
                parca = xs[i:i + 1024]
                parcalar.append(torch.stack([torch.softmax(m(parca), dim=1) for m in self.modeller]).mean(0))
        return torch.cat(parcalar).numpy()


def ornek_pencere():
    """Colab ile karşılaştırma için belirlenimci (rastgele olmayan) bir pencere."""
    t = np.arange(128, dtype=np.float32) / 50
    x = np.zeros((128, 6), dtype=np.float32)
    x[:, 0] = 1.0 + 0.3 * np.sin(2 * np.pi * 2 * t)
    x[:, 1] = -0.15 + 0.1 * np.sin(2 * np.pi * 1 * t)
    x[:, 2] = 0.05 * np.cos(2 * np.pi * 2 * t)
    x[:, 4] = 0.8 * np.sin(2 * np.pi * 1 * t)
    return x
