import numpy as np

from src import datasets as ds
from src import preprocess as pp


def test_motionsense_donusumu_canli_hatla_ayni_kural(tmp_path):
    # CoreMotion: telefon dik (üst kenar yukarı) → gravity = (0, -1, 0) g, Dünya'ya doğru.
    # UCI/Android kuralında yukarı bakan eksen +1 g okur → y = +1 beklenir. Dönüş 1 rad/s → 57.3 derece/s.
    csv = tmp_path / "sub_1.csv"
    baslik = ",attitude.roll,attitude.pitch,attitude.yaw,gravity.x,gravity.y,gravity.z," \
             "rotationRate.x,rotationRate.y,rotationRate.z,userAcceleration.x,userAcceleration.y,userAcceleration.z"
    satirlar = [f"{i},0,0,0,0,-1,0,1,0,0,0,0,0" for i in range(400)]
    csv.write_text(baslik + "\n" + "\n".join(satirlar) + "\n")
    ham = ds.motionsense_ham(csv)
    assert np.allclose(ham[0, 1:4], [0, -pp.G, 0]) and np.isclose(ham[0, 4], np.degrees(1))
    W, _ = pp.kayittan_pencereler(ham)
    assert W.shape[1:] == (128, 6)
    assert np.allclose(W[0, :, :3].mean(0), [0, 1, 0], atol=1e-3)
    assert np.allclose(W[0, :, 3].mean(), 1.0, atol=1e-3)
