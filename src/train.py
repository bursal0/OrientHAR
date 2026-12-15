"""Eğitim araçları (not defterinin 9. ve 14. hücreleriyle aynı tarif): Adam, gradyan kırpma, val macro-F1 ile erken durdurma."""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

CIHAZ = "mps" if torch.backends.mps.is_available() else "cpu"
kayip_fn = nn.CrossEntropyLoss()


class Cetvel:
    """Kanal başına standartlaştırma; yalnızca eğitim verisinden hesaplanır."""

    def __init__(self, X, eps=1e-8):
        duz = X.reshape(-1, X.shape[-1])
        self.mu, self.sd, self.eps = duz.mean(0).astype(np.float32), duz.std(0).astype(np.float32), eps

    def __call__(self, X):
        return ((X - self.mu) / (self.sd + self.eps)).astype(np.float32)

    def sozluk(self):
        return {"mu": self.mu.tolist(), "sd": self.sd.tolist(), "eps": self.eps}


def yukleyici(Xs, y, karistir, seed=42, batch=64):
    X = torch.from_numpy(Xs).permute(0, 2, 1).contiguous()
    ds = torch.utils.data.TensorDataset(X, torch.from_numpy(np.asarray(y)).long())
    g = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=karistir, generator=g)


@torch.inference_mode()
def olasilik(model, Xs, batch=512):
    model.eval()
    X = torch.from_numpy(Xs).permute(0, 2, 1).contiguous()
    parcalar = [torch.softmax(model(X[i:i + batch].to(CIHAZ)), 1).cpu() for i in range(0, len(X), batch)]
    return torch.cat(parcalar).numpy()


def egit(model_kur, Xs_tr, y_tr, val_setleri, seed=42, lr=1e-3, max_epoch=30, sabir=5, kirp=1.0,
         parametreler=None, yazdir=False):
    """val_setleri: [(Xs_val, y_val, siniflar), ...]; seçim ölçütü = macro-F1'lerin ortalaması."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model_kur().to(CIHAZ)
    opt = torch.optim.Adam(parametreler(model) if parametreler else model.parameters(), lr=lr)
    loader = yukleyici(Xs_tr, y_tr, True, seed)
    en_iyi, en_iyi_durum, en_iyi_epoch, bekleme, gecmis = -1.0, None, 0, 0, []
    t0 = time.perf_counter()
    for epoch in range(1, max_epoch + 1):
        model.train()
        toplam, n = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(CIHAZ), yb.to(CIHAZ)
            opt.zero_grad()
            kayip = kayip_fn(model(xb), yb)
            kayip.backward()
            if kirp:
                torch.nn.utils.clip_grad_norm_(model.parameters(), kirp)
            opt.step()
            toplam += kayip.item() * len(yb)
            n += len(yb)
        skorlar = [f1_score(yv, olasilik(model, Xv).argmax(1), labels=list(sn), average="macro", zero_division=0)
                   for Xv, yv, sn in val_setleri]
        ort = float(np.mean(skorlar))
        gecmis.append({"epoch": epoch, "train_kayip": toplam / n, "val_f1": skorlar, "val_ort": ort})
        if yazdir:
            print(f"  epoch {epoch:2d} kayıp {toplam / n:.3f} val {np.round(skorlar, 3)} ort {ort:.3f}")
        if ort > en_iyi:
            en_iyi, en_iyi_epoch, bekleme = ort, epoch, 0
            en_iyi_durum = copy.deepcopy(model.state_dict())
        else:
            bekleme += 1
            if bekleme >= sabir:
                break
    model.load_state_dict(en_iyi_durum)
    model.eval()
    return model, {"en_iyi_epoch": en_iyi_epoch, "val_ort": en_iyi, "sure_sn": time.perf_counter() - t0,
                   "gecmis": gecmis}
