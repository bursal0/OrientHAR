"""Veri setlerini ortak biçime getirir: pencereler (N,128,6) UCI birimlerinde (g, rad/s), etiket 0–5, kişi kimliği.

- UCI HAR: total_acc + body_gyro, resmî train/test ayrımı.
- MotionSense (Malekzadeh ve ark., iPhone 6s ön cepte, 50 Hz, CoreMotion): canlı iPhone hattıyla AYNI
  dönüşümden geçirilir (src.preprocess), yani bu veri "başka bir iPhone'dan gelen canlı veri" gibi işlenir.
"""
from pathlib import Path

import numpy as np

from . import preprocess as pp

ROOT = Path(__file__).resolve().parent.parent
UCI_DIR = ROOT / "data" / "external" / "uci" / "UCI HAR Dataset"
MS_DIR = ROOT / "data" / "external" / "motionsense" / "A_DeviceMotion_data"
CACHE = ROOT / "data" / "processed"

CHANNELS = ["total_acc_x", "total_acc_y", "total_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z"]
CLASSES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
MS_ETIKET = {"wlk": 0, "ups": 1, "dws": 2, "sit": 3, "std": 4}       # jog UCI'de yok, dışarıda


def uci(part):
    """part: 'train' ya da 'test' → X (N,128,6) float32, y (N,), s (N,)"""
    yol = CACHE / f"uci_{part}.npz"
    if yol.exists():
        d = np.load(yol)
        return d["X"], d["y"], d["s"]
    klasor = UCI_DIR / part
    X = np.stack([np.loadtxt(klasor / "Inertial Signals" / f"{ch}_{part}.txt", dtype=np.float32)
                  for ch in CHANNELS], axis=-1)
    y = np.loadtxt(klasor / f"y_{part}.txt", dtype=int) - 1
    s = np.loadtxt(klasor / f"subject_{part}.txt", dtype=int)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(yol, X=X, y=y, s=s)
    return X, y, s


def motionsense_ham(csv_yolu):
    """MotionSense CSV → canlı iPhone satır biçimi [t_ms, ax, ay, az (m/s²), alpha, beta, gamma (derece/s)].

    CoreMotion: gravity + userAcceleration = toplam ivme (g), yerçekimi Dünya'ya doğru; Safari'nin
    accelerationIncludingGravity'si de aynı işaret kuralında (Aşama 0: ekran yukarı → z = -9.8).
    rotationRate rad/s; Safari derece/s verir ve alpha=x, beta=y, gamma=z (Aşama 0 eksen testi).
    """
    with open(csv_yolu) as f:
        baslik = f.readline().strip().lstrip("﻿").split(",")
    sutun = {ad: i for i, ad in enumerate(baslik)}
    d = np.loadtxt(csv_yolu, delimiter=",", skiprows=1, ndmin=2)
    n = len(d)
    ham = np.zeros((n, 7))
    ham[:, 0] = np.arange(n) * 20.0
    for k, eksen in enumerate("xyz"):
        ham[:, 1 + k] = (d[:, sutun[f"gravity.{eksen}"]] + d[:, sutun[f"userAcceleration.{eksen}"]]) * pp.G
        ham[:, 4 + k] = np.rad2deg(d[:, sutun[f"rotationRate.{eksen}"]])
    return ham


def motionsense():
    """Tüm MotionSense → X (N,128,6), y (N,), s (N,) kişi 1–24, deneme numarası t (N,)."""
    yol = CACHE / "motionsense.npz"
    if yol.exists():
        d = np.load(yol)
        return d["X"], d["y"], d["s"], d["t"]
    Xs, ys, ss, ts = [], [], [], []
    for klasor in sorted(MS_DIR.iterdir()):
        if not klasor.is_dir():
            continue
        akt, deneme = klasor.name.split("_")
        if akt not in MS_ETIKET:
            continue
        for csv in sorted(klasor.glob("sub_*.csv")):
            W, _ = pp.kayittan_pencereler(motionsense_ham(csv))
            if len(W) == 0:
                continue
            Xs.append(W)
            ys.append(np.full(len(W), MS_ETIKET[akt]))
            ss.append(np.full(len(W), int(csv.stem.split("_")[1])))
            ts.append(np.full(len(W), int(deneme)))
    X, y, s, t = (np.concatenate(a) for a in (Xs, ys, ss, ts))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(yol, X=X.astype(np.float32), y=y, s=s, t=t)
    return X.astype(np.float32), y, s, t
