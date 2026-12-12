import csv
import glob
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import server
from src import preprocess as pp
from src.canli import CanliIsleyici
from src.inference import Topluluk

KAYITLAR = sorted(glob.glob("data/raw/stage0_*.csv"))


@pytest.fixture(scope="module")
def model():
    return Topluluk()


def sahte_ham(sure_s=12, hz=59, ivme=(-9.80665, 0, 0), bosluk=None):
    t = np.arange(0, sure_s * 1000, 1000 / hz)
    if bosluk:
        t = t[(t < bosluk[0]) | (t > bosluk[1])]
    ham = np.zeros((len(t), 7))
    ham[:, 0], ham[:, 1:4] = t, ivme
    return ham


def besle(isleyici, ham, grup=12):
    sonuclar = []
    for i in range(0, len(ham), grup):
        isleyici.ekle(ham[i:i + grup].tolist())
        s = isleyici.adim()
        if s:
            sonuclar.append(s)
    return sonuclar


@pytest.mark.skipif(not KAYITLAR, reason="Aşama 0 kaydı yok")
def test_gercek_kayit_her_kaymada_tahmin(model):
    ham = pp.csv_oku(KAYITLAR[-1])
    sonuclar = besle(CanliIsleyici(model), ham)
    sure = (ham[-1, 0] - ham[0, 0]) / 1000
    beklenen = (sure - 2.56) / 1.28
    assert abs(len(sonuclar) - beklenen) <= 2
    tahminler = [s for s in sonuclar if s["durum"] == "tahmin"]
    assert tahminler and all(len(s["olasilik"]) == 6 and len(s["sinyal"]) == 64 for s in tahminler)


def test_bosluk_tahmin_uretmez(model):
    sonuclar = besle(CanliIsleyici(model), sahte_ham(sure_s=12, bosluk=(6000, 7500)))
    assert any(s["durum"] == "bosluk" for s in sonuclar)


def test_bozuk_ve_geriye_giden_satirlar_atilir(model):
    isl = CanliIsleyici(model)
    kabul = isl.ekle([[0, 0, 0, -9.8, 0, 0, 0], [10, None, 0, 0, 0, 0, 0], [20, 0, 0, -9.8, 0, 0, 0],
                      [15, 0, 0, -9.8, 0, 0, 0], [30, float("nan"), 0, 0, 0, 0, 0], [40, 0, 0, -9.8, 0, 0, 0]])
    assert [r[0] for r in kabul] == [0, 20, 40] and isl.reddedilen == 2


class SahteYurumeModeli:
    siniflar = Topluluk.__new__(Topluluk).siniflar if hasattr(Topluluk, "siniflar") else \
        ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]

    def olasilik(self, W):
        return np.tile([0.9, 0.02, 0.02, 0.02, 0.02, 0.02], (len(W), 1))


def test_yurumeden_kalibrasyon():
    isl = CanliIsleyici(SahteYurumeModeli())
    # telefon yan takılmış: yerçekimi UCI'nin y ekseninde
    besle(isl, sahte_ham(sure_s=10, ivme=(0, -9.80665, 0)))
    assert isl.kalibre and isl.kalibrasyon_acik
    assert np.allclose(isl.R @ np.array([0, 1.0, 0]), pp.G_REF, atol=0.02)
    isl.kalibrasyonu_sifirla()
    assert not isl.kalibre


def test_sunucu_uctan_uca(tmp_path, monkeypatch, model):
    monkeypatch.setattr(server, "KISISEL", tmp_path)
    app = server.olustur("gizli", isleyici=CanliIsleyici(model))
    ham = sahte_ham(sure_s=8, ivme=(-9.80665, 0, 0))
    ham[:, 0] += 1_000_000
    with TestClient(app) as c:
        assert c.get("/panel?k=yanlis").status_code == 403
        assert c.get("/telefon?k=gizli").status_code == 200
        with c.websocket_connect("/ws/telefon?k=gizli") as tel, c.websocket_connect("/ws/panel?k=gizli") as pan:
            tel.send_text(json.dumps({"tip": "kayit", "acik": True, "oturum": "T"}))
            tel.send_text(json.dumps({"tip": "etiket", "etiket": "ayakta"}))
            for i in range(0, len(ham), 12):
                tel.send_text(json.dumps({"tip": "veri", "satirlar": ham[i:i + 12].tolist(), "null": 0}))
            son = None
            for _ in range(60):
                d = json.loads(pan.receive_text())
                if d["tahmin"] and d["tahmin"]["durum"] == "tahmin":
                    son = d
                    break
            assert son is not None and son["baglanti"] and son["kayit"]["acik"]
            assert son["tahmin"]["sinif_tr"] in son["siniflar_tr"]
            tel.send_text(json.dumps({"tip": "kayit", "acik": False}))
            time.sleep(0.3)
    dosyalar = list(tmp_path.glob("T_*.csv"))
    assert len(dosyalar) == 1 and dosyalar[0].with_suffix(".json").exists()
    with open(dosyalar[0]) as f:
        satirlar = list(csv.reader(f))
    assert satirlar[0][:3] == ["session_id", "activity", "timestamp_ms"]
    assert len(satirlar) - 1 == len(ham) and {r[1] for r in satirlar[1:]} == {"STANDING"}
