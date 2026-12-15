"""iPhone (Safari DeviceMotion) ham verisini UCI HAR biçimine çevirir.

Kanal sırası çıkışta: total_acc_x/y/z (g), body_gyro_x/y/z (rad/s), 50 Hz, 128'lik pencereler.
Eksen kuralları Aşama 0 testlerinden (data/raw/stage0_*):
  - iOS ivmesinde aşağı bakan eksen +g okur; UCI'nin (Android) kuralında yukarı bakan eksen +g okur → ivme işareti çevrilir.
  - rotationRate alpha→x, beta→y, gamma→z, işaretler aynı (sağ el kuralı).
"""
import numpy as np
from scipy.signal import butter, medfilt, sosfiltfilt

G = 9.80665
HEDEF_HZ = 50
ARA_HZ = 100
PENCERE = 128
KAYMA = 64
MAKS_BOSLUK_MS = 100
# Eğitim setindeki (16 kişi) yürüme pencerelerinin ortalama yerçekimi yönü (not defterinin 25. hücresi)
G_REF = np.array([0.984, -0.168, -0.060])
G_REF = G_REF / np.linalg.norm(G_REF)

_SOS = butter(3, 20, btype="low", fs=ARA_HZ, output="sos")


def ios_to_uci_birim(ham):
    """ham: (N, 7) = [t_ms, ax, ay, az (m/s²), alpha, beta, gamma (derece/s)] → (t_ms, (N,6) UCI birim/eksen)."""
    ham = np.asarray(ham, dtype=np.float64)
    t = ham[:, 0]
    acc = -ham[:, 1:4] / G
    gyro = np.deg2rad(ham[:, 4:7])
    return t, np.hstack([acc, gyro])


def yeniden_ornekle(t_ms, x):
    """Düzensiz zamanlı x'i 50 Hz'e çevirir. Dönüş: (t50_ms, x50, gecerli maskesi).

    Adımlar: 100 Hz düzenli ızgaraya lineer ara değer → median(3) → 20 Hz Butterworth (UCI'ye benzer gürültü
    filtresi, aynı zamanda örtüşme önleyici) → her 2. örnek = 50 Hz. Büyük boşluğa düşen örnekler geçersiz sayılır.
    """
    sira = np.argsort(t_ms, kind="stable")
    t_ms, x = t_ms[sira], x[sira]
    tekil = np.r_[True, np.diff(t_ms) > 0]
    t_ms, x = t_ms[tekil], x[tekil]
    if len(t_ms) < 2:
        return np.empty(0), np.empty((0, x.shape[1])), np.empty(0, dtype=bool)

    t_ara = np.arange(t_ms[0], t_ms[-1], 1000 / ARA_HZ)
    x_ara = np.column_stack([np.interp(t_ara, t_ms, x[:, k]) for k in range(x.shape[1])])
    x_ara = np.column_stack([medfilt(x_ara[:, k], 3) for k in range(x.shape[1])])
    if len(x_ara) > 12:
        x_ara = sosfiltfilt(_SOS, x_ara, axis=0)

    sonraki = np.searchsorted(t_ms, t_ara, side="right").clip(1, len(t_ms) - 1)
    bosluk = t_ms[sonraki] - t_ms[sonraki - 1]
    gecerli = bosluk <= MAKS_BOSLUK_MS

    adim = ARA_HZ // HEDEF_HZ
    return t_ara[::adim], x_ara[::adim], gecerli[::adim]


def pencerele(x50, gecerli, uzunluk=PENCERE, kayma=KAYMA):
    """(T,6) → (N,128,6) pencereler ve başlangıç indeksleri. Geçersiz örnek içeren pencereler atılır."""
    pencereler, baslangic = [], []
    for a in range(0, len(x50) - uzunluk + 1, kayma):
        if gecerli[a:a + uzunluk].all():
            pencereler.append(x50[a:a + uzunluk])
            baslangic.append(a)
    if not pencereler:
        return np.empty((0, uzunluk, x50.shape[1]), dtype=np.float32), np.empty(0, dtype=int)
    return np.asarray(pencereler, dtype=np.float32), np.asarray(baslangic)


def hizala(a, b):
    """a yönünü b yönüne çeviren en küçük döndürme matrisi (Rodrigues)."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    s = np.linalg.norm(v)
    if s < 1e-8:
        if c > 0:
            return np.eye(3)
        e = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        e /= np.linalg.norm(e)
        K = np.array([[0, -e[2], e[1]], [e[2], 0, -e[0]], [-e[1], e[0], 0]])
        return np.eye(3) + 2 * K @ K
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


def kalibrasyon_matrisi(yurume_pencereleri):
    """Yürüme pencerelerinin ortalama yerçekimi yönünü G_REF'e çeviren döndürme."""
    g = np.asarray(yurume_pencereleri)[:, :, :3].mean(axis=(0, 1))
    return hizala(g, G_REF)


def dondur(pencereler, R):
    X = np.array(pencereler, dtype=np.float32, copy=True)
    X[:, :, 0:3] = X[:, :, 0:3] @ R.T.astype(np.float32)
    X[:, :, 3:6] = X[:, :, 3:6] @ R.T.astype(np.float32)
    return X


def csv_oku(yol):
    return np.loadtxt(yol, delimiter=",", skiprows=1, ndmin=2)


def kayittan_pencereler(ham):
    """Kayıt (N,7) → (pencereler (M,128,6), pencere başlangıç zamanları ms)."""
    t, x = ios_to_uci_birim(ham)
    t50, x50, gecerli = yeniden_ornekle(t, x)
    W, bas = pencerele(x50, gecerli)
    return W, t50[bas] if len(bas) else np.empty(0)
