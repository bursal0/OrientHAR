"""Canlı işleme çekirdeği: telefondan gelen ham satırları tamponlar, her 1,28 sn'de bir pencere tahmini üretir.

Sunucudan bağımsızdır; böylece telefon olmadan, kayıtlı CSV'lerle test edilebilir.
"""
import math
from pathlib import Path
import time
from collections import deque

import numpy as np

from . import preprocess as pp
from .inference import Topluluk

PENCERE_MS = pp.PENCERE * 1000 / pp.HEDEF_HZ          # 2560 ms
KAYMA_MS = pp.KAYMA * 1000 / pp.HEDEF_HZ              # 1280 ms
ISLEME_MS = 4000                                       # filtre kenar etkisi için pencereden biraz uzun parça
TAMPON_MS = 10_000
YURUME_ESIK = 0.7                                      # kalibrasyon için "eminim yürüyor" eşiği
YURUME_HAFIZA = 10                                     # son kaç yürüme penceresinden referans alınır
YUMUSATMA = 3                                          # yalnızca gösterim katmanı; ham tahmin ayrıca verilir

TURKCE = {"WALKING": "yürüme", "WALKING_UPSTAIRS": "merdiven çıkma", "WALKING_DOWNSTAIRS": "merdiven inme",
          "SITTING": "oturma", "STANDING": "ayakta", "LAYING": "uzanma"}


def satir_gecerli(r):
    return isinstance(r, (list, tuple)) and len(r) == 7 and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in r)


V2 = Path(__file__).resolve().parent.parent / "artifacts" / "v2"


def varsayilan_modeller(kisisel=False):
    """Ana canlı hat (E7): ham yön için UCI+MS ortak model, kalibrasyon sonrası için kanonik model.
    kisisel=True: kalibrasyon sonrası src.adapt ile kişiselleştirilmiş model kullanılır."""
    ham = Topluluk(V2, desen="ortak_s{}.pt", cetvel_dosyasi="ortak_scaler.json")
    kanonik = Topluluk(V2, desen="kisisel_s{}.pt" if kisisel else "ortak_kanonik_s{}.pt",
                       cetvel_dosyasi="ortak_kanonik_scaler.json")
    return ham, kanonik


class CanliIsleyici:
    def __init__(self, model=None, model_kanonik=None):
        """model: ham yöndeki pencereleri sınıflar ve yürüyüşü yakalar.
        model_kanonik: kalibrasyon oluşunca döndürülmüş pencereleri sınıflar (verilmezse model kullanılır)."""
        if model is None:
            model, model_kanonik = varsayilan_modeller()
        self.model = model
        self.model_kanonik = model_kanonik or model
        self.siniflar = self.model.siniflar
        self.ham = deque()
        self.son_pencere_bitis = -math.inf
        self.yurume_g = deque(maxlen=YURUME_HAFIZA)
        self.R = np.eye(3)
        self.kalibrasyon_acik = True
        self.gecmis = deque(maxlen=YUMUSATMA)
        self.son = None
        self.reddedilen = 0
        self.son_paket_sunucu = None

    # ---- veri girişi -------------------------------------------------------------------------
    def ekle(self, satirlar, sunucu_zamani=None):
        """Telefondan gelen [t_ms, ax, ay, az, alpha, beta, gamma] satırlarını tampona ekler.

        Bozuk, tekrarlanan ya da zamanı geriye giden satırlar atılır. Dönüş: kabul edilen satırlar.
        """
        kabul = []
        for r in satirlar:
            if not satir_gecerli(r):
                self.reddedilen += 1
                continue
            if self.ham and r[0] <= self.ham[-1][0]:
                continue
            satir = tuple(float(v) for v in r)
            self.ham.append(satir)
            kabul.append(satir)
        while self.ham and self.ham[-1][0] - self.ham[0][0] > TAMPON_MS:
            self.ham.popleft()
        if kabul:
            self.son_paket_sunucu = sunucu_zamani if sunucu_zamani is not None else time.monotonic()
        return kabul

    def olculen_hz(self, son_n=150):
        if len(self.ham) < 3:
            return 0.0
        t = np.array([r[0] for r in list(self.ham)[-son_n:]])
        return float(1000 / np.median(np.diff(t)))

    # ---- kalibrasyon -------------------------------------------------------------------------
    def kalibrasyonu_sifirla(self):
        self.yurume_g.clear()
        self.R = np.eye(3)

    @property
    def kalibre(self):
        return self.kalibrasyon_acik and len(self.yurume_g) > 0

    # ---- tahmin -------------------------------------------------------------------------------
    def adim(self):
        """Yeni pencere zamanı geldiyse tahmin üretir; gelmediyse None döner."""
        if len(self.ham) < 2:
            return None
        en_yeni = self.ham[-1][0]
        if en_yeni - self.ham[0][0] < PENCERE_MS or en_yeni - self.son_pencere_bitis < KAYMA_MS:
            return None
        self.son_pencere_bitis = en_yeni

        parca = np.array([r for r in self.ham if r[0] >= en_yeni - ISLEME_MS])
        t, x = pp.ios_to_uci_birim(parca)
        _, x50, gecerli = pp.yeniden_ornekle(t, x)
        if len(x50) < pp.PENCERE or not gecerli[-pp.PENCERE:].all():
            self.son = {"durum": "bosluk", "t_bitis": en_yeni}
            return self.son

        W = x50[-pp.PENCERE:][None].astype(np.float32)
        t0 = time.perf_counter()
        p_ham = self.model.olasilik(W)[0]
        if p_ham.argmax() == 0 and p_ham[0] >= YURUME_ESIK:
            self.yurume_g.append(W[0, :, :3].mean(axis=0))
            self.R = pp.hizala(np.mean(self.yurume_g, axis=0), pp.G_REF)
        if self.kalibre:
            W_kul = pp.dondur(W, self.R)
            p = self.model_kanonik.olasilik(W_kul)[0]
        else:
            W_kul, p = W, p_ham
        model_ms = (time.perf_counter() - t0) * 1000

        self.gecmis.append(p)
        p_yumusak = np.mean(self.gecmis, axis=0)
        k = int(p.argmax())
        self.son = {
            "durum": "tahmin",
            "t_bitis": en_yeni,
            "sinif": self.siniflar[k],
            "sinif_tr": TURKCE[self.siniflar[k]],
            "olasilik": [round(float(v), 4) for v in p],
            "yumusak_sinif_tr": TURKCE[self.siniflar[int(p_yumusak.argmax())]],
            "kalibre": self.kalibre,
            "kalibrasyon_pencere": len(self.yurume_g),
            "model_ms": round(model_ms, 2),
            "sinyal": np.round(W_kul[0, ::2], 3).tolist(),
            "ortalama_ivme": np.round(W_kul[0, :, :3].mean(axis=0), 3).tolist(),
        }
        return self.son

    def durum(self, simdi=None):
        simdi = simdi if simdi is not None else time.monotonic()
        yas = None if self.son_paket_sunucu is None else (simdi - self.son_paket_sunucu) * 1000
        return {
            "baglanti": yas is not None and yas < 1500,
            "son_paket_ms": None if yas is None else round(yas),
            "hz": round(self.olculen_hz(), 1),
            "tampon_sn": round((self.ham[-1][0] - self.ham[0][0]) / 1000, 1) if len(self.ham) > 1 else 0,
            "reddedilen": self.reddedilen,
            "kalibrasyon_acik": self.kalibrasyon_acik,
            "kalibre": self.kalibre,
            "kalibrasyon_pencere": len(self.yurume_g),
            "siniflar_tr": [TURKCE[s] for s in self.siniflar],
        }
