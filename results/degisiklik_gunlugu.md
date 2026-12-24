# Test sonrası değişiklik günlüğü (Soru 3)
Yalnız rapor ve dokümantasyon güncellendi. Modeller, ağırlıklar, ayarlar, zaman listeleri, temsilci seçimi ve test sonuçları değişmedi; hiçbir deney aşaması yeniden çalıştırılmadı.

- 2026-12-24, `rapor_ortak.py`: Kaynak ve katkı beyanı yazıldı.
- 2026-12-24, `rapor.py`: Tablo 7'ye R² ve sMAPE sapmaları, negatif tahmin sayısı ve kırpılmış MAE eklendi; MAE kazancının birimi yazıldı. Tablo 12'ye 3B ve 3C eklendi. Tablo 4'e bağlam satır sayıları, Tablo 17'ye küçük boyutlar (KB) ve açıklama eklendi. Bütün değerler mevcut sonuç dosyalarından okundu.
- 2026-12-24, `rapor.py`, `yorum.py`: Mevsimsel referansın hangi saatlerde geçilemediği eklendi. Oranlar kayıtlı `tahminler_test.csv` dosyasından sonradan hesaplandı ve hiçbir seçimde kullanılmadı.
- 2026-12-24, `yorum.py`: Özette test kümeleri ve birimler ayrıldı. 3A Random Forest için yazılan medyan (33,11) ortalamayla (33,10) değiştirildi. Tekrar koşusundaki MAE farkı sınırı 0,001 yerine 0,002 yazıldı; koşunun çıktısının pakette olmadığı belirtildi.
- 2026-12-24, `rapor.py`, `yorum.py`: Şekil 1 altyazısı, kaynakça ve ek uyumları düzeltildi.
- 2026-12-24, `README.md`: CUDA sürümü, teslim boyutu ve tekrar koşusu notları eklendi.
- `Rapor.pdf` bu metinlerle yeniden üretildi.
