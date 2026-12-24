# Soru 3: Saatlik Bisiklet Talebi Tahmini
JustLotus

## Çalıştırma
```
pip install -r requirements.txt
python main.py                  # bütün aşamalar; biten koşular atlanır
python main.py --asama test     # tek aşama
```
`requirements.txt` CUDA 13.2 sürümüne (`cu132`) sabittir; farklı bir CUDA sürümünde veya CPU'da ortama uygun PyTorch wheel'i kurulmalıdır.

Aşama sırası: `veri, eda, egit3a, sec, egit3bc, dondur, test, aciklama, dayaniklilik, hata, maliyet, rapor`.

Veri (yaklaşık 0,3 MB) ve hazır ağırlıklar (yaklaşık 640 MB) otomatik iner. Veri konumu `YSA_VERI` ortam değişkeniyle değiştirilebilir.
Test yeniden çalıştırılırsa tahminler `tahminler_test_tekrar.csv` dosyasına yazılır, ilk tahminler korunur.
Teslimden önceki tekrar koşusu geçici bir kontroldü; bu dosya pakette yoktur.

## Veri ve ağırlıklar
- UCI Bike Sharing: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
- TabPFN v2: `Prior-Labs/TabPFN-v2-reg`, `tabpfn-v2-regressor.ckpt`
- TabICL v2: `jingang/TabICL`, `tabicl-regressor-v2-20260212.ckpt`
- Chronos-2: `amazon/chronos-2`

## Donanım, süre, tohumlar
RTX 5060 Ti 16 GB, Ryzen 7 7800X3D, 16 GB RAM. 168 sütunlu TabICL koşusu yaklaşık 16 GB GPU belleği ister. Tohumlar 42, 123, 2026.
Tam sürümler `results/ortam.json` içindedir.

## Dosyalar
| Yol | İçerik |
|---|---|
| `config.json`, `main.py`, `ortak.py` | Ayarlar, bütün aşamalar (pencere üretimi: `Pencere`, `takvim`), yardımcılar |
| `rapor.py`, `rapor_ortak.py`, `yorum.py` | Rapor üretimi |
| `results/eksik_saatler.csv`, `3A/3B/3C_windows.csv`, `ortak_hedefler.csv` | Zaman indeksi, eksik saatler, pencere listeleri |
| `results/veri_denetimi.json`, `test_plani.json` | Sızıntı denetimi, testten önce sabitlenen plan |
| `results/kosular/` | Koşu bazında ayar, süre, bağlam kaydı ve doğrulama tahminleri |
| `results/tahminler_test.csv` | Tahmin zamanı, hedef zamanı, ufuk, gerçek, tahmin |
| `results/test_metrikleri.csv`, `test_ozet.json`, `onyukleme.json` | Test ölçütleri |
| `results/blok_kapatma*.csv`, `permutasyon.csv`, `shap_*`, `integrated_gradients.csv`, `ig_ozet.json` | Açıklamalar |
| `results/dayaniklilik*.csv`, `bozulma_kaydi.json` | Eksik geçmiş ve gürültü |
| `models/` | Eğitilen modeller (`joblib`). Hazır modellerde yalnız ayar kaydı vardır, ağırlık yeniden indirilir |
| `results/degisiklik_gunlugu.md` | Testten sonra yapılan rapor ve dokümantasyon değişiklikleri |

## Teslim boyutu
Klasör ve zip `models/` nedeniyle yaklaşık 809 MB tutar. Yükleme sistemi sınırı daha düşükse ağırlıklar özel bir bağlantı üzerinden sunulabilir.
