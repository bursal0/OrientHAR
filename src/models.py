"""Colab'da eğitilen modellerin birebir aynı tanımı (notebooks/02_modeller_dlP.ipynb, 16. hücre)."""
import torch.nn as nn


class CNN(nn.Module):
    def __init__(self, n_kanal=6, n_sinif=6, filtreler=(32, 64), k=5, dropout=0.2):
        super().__init__()
        bloklar, giris = [], n_kanal
        for f in filtreler:
            bloklar += [nn.Conv1d(giris, f, kernel_size=k, padding=k // 2),
                        nn.BatchNorm1d(f), nn.ReLU(), nn.MaxPool1d(2)]
            giris = f
        self.ozellik = nn.Sequential(*bloklar)
        self.siniflandirici = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(giris, n_sinif))

    def forward(self, x):
        return self.siniflandirici(self.ozellik(x))


EN_IYI_CNN = dict(filtreler=(32, 64, 128), k=7, dropout=0.2)
