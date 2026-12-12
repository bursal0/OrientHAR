import numpy as np
import pytest

from src import preprocess as pp
from src.inference import Topluluk, ornek_pencere


def sahte_kayit(sure_s=10, hz=59, ivme=(0, 0, -9.80665), donus=(0, 0, 0), bosluk_ms=None):
    t = np.arange(0, sure_s * 1000, 1000 / hz)
    if bosluk_ms:
        a, b = bosluk_ms
        t = t[(t < a) | (t > b)]
    ham = np.zeros((len(t), 7))
    ham[:, 0] = t
    ham[:, 1:4] = ivme
    ham[:, 4:7] = donus
    return ham


def test_birim_ve_isaret():
    # iOS: ekran yukarı → z = -9.81 m/s². UCI/Android kuralında yukarı bakan eksen +1 g.
    _, x = pp.ios_to_uci_birim(sahte_kayit(ivme=(0, 0, -9.80665), donus=(0, 0, 90))[:5])
    assert np.allclose(x[0, :3], [0, 0, 1], atol=1e-6)
    assert np.isclose(x[0, 5], np.pi / 2)


def test_yeniden_ornekleme_hiz_ve_genlik():
    t = np.arange(0, 20_000, 1000 / 59)
    sinyal = np.sin(2 * np.pi * 2 * t / 1000)
    t50, x50, gecerli = pp.yeniden_ornekle(t, np.column_stack([sinyal] * 6))
    assert np.allclose(np.diff(t50), 20)
    assert gecerli.all()
    orta = x50[100:-100, 0]
    assert 0.95 < orta.max() < 1.05 and -1.05 < orta.min() < -0.95


def test_bosluklu_pencere_atilir():
    W_tam, _ = pp.kayittan_pencereler(sahte_kayit(sure_s=12))
    W_bos, _ = pp.kayittan_pencereler(sahte_kayit(sure_s=12, bosluk_ms=(5000, 5400)))
    assert W_tam.shape[1:] == (128, 6)
    assert len(W_bos) < len(W_tam)


def test_kalibrasyon_yonu_hizalar():
    g = np.array([0.0, -1.0, 0.2])
    R = pp.hizala(g, pp.G_REF)
    assert np.allclose(R @ (g / np.linalg.norm(g)), pp.G_REF, atol=1e-9)
    assert np.isclose(np.linalg.det(R), 1.0)
    R180 = pp.hizala(-pp.G_REF, pp.G_REF)
    assert np.allclose(R180 @ -pp.G_REF, pp.G_REF, atol=1e-9) and np.isclose(np.linalg.det(R180), 1.0)


def test_colab_ile_ayni_tahmin():
    beklenen = np.array([0.00153, 0.89613, 0.02494, 0.02056, 0.05428, 0.00255])
    p = Topluluk().olasilik(ornek_pencere())[0]
    assert np.abs(p - beklenen).max() < 1e-4
