"""Rapor yorumları. Sayılar mümkün olduğunca sonuç nesnelerinden alınır."""
from rapor_ortak import tr
m_ = lambda V, k, m, q="MAE", n=1: tr(V["oz"][f"{k}|{m}"][q]["ortalama"], n)
T = "TabICL v2"


def OZET(V):
    b = V["bo"][f"3C|{T}"]["ga95"]
    return f"""<p>Saatlik bisiklet talebi, yalnız geçmiş talep kullanılarak 11 model ve 2 referansla tahmin edildi. En düşük hata üç senaryoda da eğitim satırlarını bağlam olarak okuyan <b>TabICL v2</b> modelindedir: tam test kümelerinde bir saat sonrası için MAE {m_(V,'3A',T)} (24 saatlik geçmiş) ve {m_(V,'3B',T)} (168 saatlik geçmiş; ikisinde n=2.168), 24 saat sonrası için {m_(V,'3C',T)} (n=2.145). Mevsimsel naïve'in MAE değeri 75–76'dır. Tablo 1 üç senaryoyu ortak 2.145 hedefte karşılaştırır; 3A ve 3B değerleri bu yüzden biraz farklıdır.</p>
<ul><li><b>Uzun geçmiş herkese yaramadı.</b> Ortak 2.145 hedefte 24 saatten 168 saate geçince Linear Regression ve TabICL v2 ({m_(V,'3A',T,'ortak_MAE')} → {m_(V,'3B',T,'ortak_MAE')}) kazandı. GRU ({m_(V,'3A','GRU','ortak_MAE')} → {m_(V,'3B','GRU','ortak_MAE')}) ve Random Forest ({m_(V,'3A','Random Forest','ortak_MAE')} → {m_(V,'3B','Random Forest','ortak_MAE')}) kazanmadı, SVR kötüleşti.</li>
<li><b>Bilginin çoğu son saatlerdedir.</b> Son 6 saat kapatılınca temsilcilerin MAE değeri 40–47 artar.</li>
<li><b>Ufuk uzayınca kazanç küçülür.</b> TabICL v2'nin 3C'de referansa göre MAE kazancı {tr(V['bo'][f'3C|{T}']['kazanc_MAE'],1)} kiralama/saattir (%95 aralık {tr(b[0],1)}–{tr(b[1],1)}).</li>
<li><b>Başarının bedeli gecikmedir.</b> TabICL v2 tek tahminde yaklaşık {tr(V['mal'].b1_medyan_ms[T]/1000,0)} saniye, GRU 2 milisaniye harcar.</li></ul>"""


def SECIM(V):
    return """<p>Temsilciler doğrulama medyanına göre Random Forest, GRU ve TabICL v2 oldu. Klasik grupta Random Forest ile SVR arasındaki fark yalnız 0,5'tir ve testte sıra tersine döndü (ortalama 33,10 ve 32,22). Temsilci buna göre <b>değiştirilmedi</b>; aksi hâlde test seçim için kullanılmış olurdu. TabICL ile TabPFN arasındaki fark da küçüktür ve tek koşuya dayanır.</p><p>LSTM, GRU ve KAN'ın bazı koşularında en iyi değer 30 epoch sınırına yakındır; bu modeller tam yakınsamamış olabilir. MLP 5–9. epoch'ta en iyi değerine ulaşır.</p><p>Chronos-2 sıfır atış kullanımda Linear Regression'ın bile gerisindedir (63,72 ve 58,19). 24 saatlik bağlam ona günlük döngünün yalnız bir tekrarını gösterir ve model bu veride hiç uyarlanmamıştır. Diğer hazır modeller ise 10.000 veya daha çok etiketli eğitim satırını bağlam olarak görür. Karşılaştırma bu yüzden bilgi miktarı açısından eşit değildir.</p>"""


def PENCERE(V):
    return f"""<p><b>Geçmiş uzunluğu (ortak 2.145 hedef).</b> 24 saatten 168 saate geçince MAE Linear Regression'da {m_(V,'3A','Linear Regression','ortak_MAE')} → {m_(V,'3B','Linear Regression','ortak_MAE')}, TabICL v2'de {m_(V,'3A',T,'ortak_MAE')} → {m_(V,'3B',T,'ortak_MAE')}, MLP'de {m_(V,'3A','MLP','ortak_MAE')} → {m_(V,'3B','MLP','ortak_MAE')} olur. GRU ({m_(V,'3A','GRU','ortak_MAE')} → {m_(V,'3B','GRU','ortak_MAE')}) ve Random Forest ({m_(V,'3A','Random Forest','ortak_MAE')} → {m_(V,'3B','Random Forest','ortak_MAE')}) kazanç göstermez. SVR kötüleşir ({m_(V,'3A','SVR','ortak_MAE')} → {m_(V,'3B','SVR','ortak_MAE')}); RBF uzaklığı 168 sütunda bilgisiz gecikmelerden de etkilenir.</p>
<p><b>Ufuk.</b> Girdi aynı kalıp ufuk 1'den 24 saate çıkınca TabICL v2'nin hatası {m_(V,'3B',T,'ortak_MAE')}'ten {m_(V,'3C',T,'ortak_MAE')}'e, GRU'nunki {m_(V,'3B','GRU','ortak_MAE')}'ten {m_(V,'3C','GRU','ortak_MAE')}'ye çıkar. y(t) artık hedefin hemen öncesi değildir; model ertesi günün havasını ve iş günü durumunu bilemez. GRU 3C'de Random Forest'ın gerisine düşer ve tohumlar arası sapması 3,5'e çıkar. Güven aralıkları bütün modellerde sıfırın üzerindedir: hepsi referansı geçer.</p>"""


def OZELLIK(V):
    return """<p>Özet ve takvim eklemek Random Forest'ta MAE'yi 33,26'dan 32,66'ya indirir. Kazancın kaynağı takvimdir: takvim çıkarılınca 33,45, hareketli özet çıkarılınca 32,49 olur. Hareketli istatistikler zaten penceredeki değerlerden türetildiği için yeni bilgi taşımaz. MLP'de eklenen özellikler ortalamada yarar sağlamadı (28,86 → 29,70). Farklar 1 kiralamanın altındadır ve doğrulamadaki yönler testle tam örtüşmez; güçlü bir özellik etkisi iddia edilemez.</p><p><b>Eşit bağlam kontrolü.</b> Random Forest son 10.000 satırla eğitildiğinde sonucu değişmez (ortalama 33,10 ve 33,06). TabPFN'in üstünlüğü daha güncel satırları görmesine bağlanamaz.</p>"""


def XAI(V):
    return f"""<p><b>Üç yöntem aynı şeyi söyler:</b> tahmin en çok y(t)'ye dayanır. TreeSHAP'te y(t)'nin payı ikinci sıradaki y(t−167)'nin beş katından fazladır. GRU'da mutlak katkının %{tr(100*V['ig']['pay']['son 6 saat'],0)}'ı son 6 saattedir. Permütasyonda son 6 saat MAE'yi 113, bir hafta öncesi 23 artırır.</p>
<p><b>Modeller geçmişi farklı kullanır.</b> Pencerenin en eski 6 saati (hedefin bir hafta öncesi) kapatılınca Random Forest'ta MAE 6,6 artar; GRU ve TabICL'de değişim sıfıra yakındır. GRU'nun 168 saatten yararlanamaması bununla tutarlıdır. TabICL'de aynı saatleri kapatmak tahmini ortalama 3,8 oynatır ama hatayı artırmaz. Model aynı bilgiyi diğer günlerden tamamlıyor olabilir.</p>
<p><b>Dikkat.</b> Önceki gün bloğunun etkisi bütün modellerde küçüktür, oysa ACF 24. gecikmede yüksektir. Bu bir çelişki değildir: y(t) ve komşuları günün saatini büyük ölçüde zaten taşır. Permütasyonda bir grubun önemi, ilişkili gruplar yerinde kaldığı için olduğundan küçük görünebilir. Kapatma ve permütasyon farklı büyüklükler verir, çünkü biri saat medyanı koyar, diğeri başka zamandan değer getirir. Bu ölçümler nedensellik göstermez.</p>"""


def KARARLILIK(V):
    return """<p><b>Bozulma.</b> %10 eksik veri, %10 gürültüden daha zararlıdır. TabICL v2 bozulmuş girdiyle bile diğer iki temsilcinin temiz sonucundan iyidir. En çok etkilenen temsilci GRU'dur (+6,35). Kararı y(t)'ye yoğunlaştığından, son saatin ileri doldurulması onu doğrudan etkiler. Gürültü tahminleri oransaldır; yoğun saatlerde mutlak bozulma daha büyüktür.</p>
<p><b>Başlangıç.</b> 3A'da en kararlı eğitilen model Random Forest, en değişken olan 1D-CNN'dir (31,21–34,26). GRU, LSTM ve MLP'nin aralıkları örtüşür; bu üçü arasında sıralama yapılamaz.</p>
<p><b>Dağılım değişimi.</b> Test dönemi doğrulama yazından düşük, eğitim ortalamasından ise genelde yüksektir: Ekim 2012'nin medyanı 232, Ekim 2011'inki 133'tür. Hata aralıkta en düşüktür. Bunun bir nedeni talebin de düşük olmasıdır; model aralıkta "daha iyi" değildir. Yoğun saatlerde MAE, diğer saatlerin iki katından fazladır.</p>
<p><b>24 saatlik ufukta nerede yanılıyor?</b> 3C'de hafta sonu bütün temsilciler ortalamada fazla tahmin yapar; TabICL v2'nin yanlılığı +24,5'tir. Takvim bilgisi girdi olmadığı için model, hedefin tatil veya hafta sonu olduğunu yalnız 168 saatlik desenden çıkarmak zorundadır. Yoğun saatlerde TabICL v2'nin hatası 82,4'e çıkar, yine de referansın 127,5'inin altındadır.</p>"""


HATALAR = ["Hafif yağış kaydı var; sabah zirvesi oluşmamış", "Hafif yağış kaydı var; akşam zirvesi yarıda kalmış", "Aynı sabah, aynı olay", "Şükran Günü'nden önceki gün; akşam zirvesi zayıf", "Hafif yağış kaydı var; sabah zirvesi zayıf"]


def HATA(V):
    a = V["ar"]["acf"]; k = V["kotu"]; tb, tc = k["3B", T], k["3C", T]; p = lambda v: "%" + tr(100 * v, 0); h = next(r for r in V["hb"].itertuples() if r.target.startswith("2012-10-02 07"))
    return f"""<p>Beş büyük hatanın hepsi iş günü zirvelerinde yapılmış <b>fazla tahmindir</b>. Önceki gün ve geçen hafta aynı saat yüksektir; model olağan zirveyi beklemiştir. Dördünde veri setindeki hava kodu hafif yağışı gösterir. Hava bilgisi modele girmediği için bu düşüş önceden görülemez. Nedenler sonradan bakılarak yazılmıştır, sınanmış açıklamalar değildir.</p>
<p>Hata haritası iş günlerinde 08.00 ve 17.00 çevresinde yoğunlaşır. Artıkların ACF değeri gecikme 1'de {tr(a['1'],2)}, 48'de {tr(a['48'],2)}, 168'de {tr(a['168'],2)}'dur ve bant dışındadır. Modelin yakalamadığı küçük ama düzenli bir günlük yapı kalmıştır.</p>
<p><b>Referans ne zaman geçilemiyor?</b> Öğrenilmiş bütün modeller genel ortalamada ve incelenen her dönem ve saat diliminde mevsimsel naïve'i geçer; tek tek saatlerde ise durum farklıdır. TabICL v2 3B'de saatlerin {p(tb['pay'])}'ünde, 3C'de {p(tc['pay'])}'sinde referanstan daha büyük hata yapar (Random Forest ve GRU 3B'de {p(k['3B','Random Forest']['pay'])} ve {p(k['3B','GRU']['pay'])}). Kayıplar talebin önceki günü neredeyse aynen tekrarladığı saatlerde toplanır: referans hatasının en düşük çeyreğinde (en çok {tr(tb['q1'],0)} kiralama) TabICL v2 3B'de saatlerin {p(tb['alt'])}'inde geride kalır, en yüksek çeyrekte bu pay {p(tb['ust'])}'dir. İkinci durum ani kırılmadır: 2 Ekim 07.00'de gerçek talep {tr(h.gercek,0)} iken model {tr(h.tahmin,0)}, referans {tr(h.onceki_gun,0)} verir. Bu oranlar kayıtlı test tahminlerinden sonradan hesaplandı ve model seçiminde kullanılmadı.</p>"""


SURE_NOTU = "Eğitim süreleri GPU ve CPU başka işlerle paylaşılırken ölçüldü ve olduğundan uzundur. Gecikmeler ayrı ölçüldü."


def MALIYET(V):
    m = V["mal"]
    return f"""<p>TabPFN v2 ve TabICL v2'nin süresi örnek sayısından neredeyse bağımsızdır, çünkü süreyi 10.000–13.000 satırlık bağlamın işlenmesi belirler: TabICL'de 1 örnek {tr(m.b1_medyan_ms[T]/1000,1)} sn, 256 örnek {tr(m.b256_medyan_ms[T]/1000,1)} sn sürer. Eğitim gerektirmezler, fakat bağlam verisi çıkarımda da saklanmalıdır. Saatte bir tahmin için 8 saniye kabul edilebilir; anlık veya çok istasyonlu kullanımda GRU ya da MLP daha uygundur.</p>"""


def TARTISMA(V):
    return f"""<p><b>En düşük hata neden TabICL v2'de?</b> Olası neden, çok sayıda yapay tablo üzerinde öğrenilmiş genel bir tahmin kuralının 13 bin satırlık küçük veride sıfırdan eğitilen ağlardan daha iyi genellemesidir. Medyan çıktı da MAE ölçütüyle uyumludur; ağlar ise MSE ile eğitildi. Bu iki etken ayrı ayrı sınanmadı. Hazır modellerin ön eğitiminde benzer veri bulunma ihtimali de dışlanamaz.</p>
<p><b>Güncel olmak yeterli değildir.</b> KAN (3A MAE {m_(V,'3A','KAN')}) MLP'yi ({m_(V,'3A','MLP')}) geçmedi, Chronos-2 ({m_(V,'3A','Chronos-2')}) Linear Regression düzeyinde kaldı. Belirleyici olan modelin yeni olması değil, eğitim verisini nasıl kullandığıdır.</p>
<p><b>MAE ve RMSE.</b> Random Forest'ın MAE değeri SVR'a yakın, RMSE değeri daha yüksektir (3A: {m_(V,'3A','Random Forest','RMSE')} ve {m_(V,'3A','SVR','RMSE')}). Az sayıdaki büyük hatası daha ağırdır. sMAPE ise gece saatlerindeki küçük taleplerde şişer; Random Forest bu ölçütte ağlardan iyi görünür. Sinir ağları gece saatlerinde negatif tahmin üretebilir, uygulamada sıfıra kırpılmalıdır.</p>
<p><b>Öneri.</b> Kısa ufukta ve saatlik kararda TabICL v2 (3B), düşük gecikme gerekiyorsa MLP veya GRU. 24 saat sonrası için bütün modellerin hatası planlamada belirsizlik payı bırakılmasını gerektirecek kadar yüksektir. Hava <i>tahmini</i> eklemek en umut verici sonraki adımdır; gerçekleşmiş havayı kullanmak ise sızıntı olurdu.</p>"""


SINIR = """<ul><li>Tek şehir, iki yıl ve tek test dönemi (ekim–aralık) vardır. Yaz talebi testte yoktur.</li><li>Üç tohum yalnız başlangıç değişkenliğini gösterir. Hazır modeller tek koşudur.</li><li>TabPFN 10.000, TabICL bütün eğitim satırlarını, Chronos-2 yalnız pencereyi gördü.</li><li>KAN kendi uygulamamızdır; özgün kütüphanedeki ızgara güncellemesi ve budama yoktur.</li><li>Yerel açıklamalar 48 hedefe, dayanıklılık tek bozulma örneğine dayanır.</li><li>Hiperparametreler yönerge ile sabittir; geniş arama yapılmadı.</li></ul>"""
TEKRAR = "<code>test</code> aşaması ikinci kez çalıştırıldı: TabICL v2 dışındaki bütün modellerin tahminleri birebir aynıydı. TabICL v2 168 saatlik pencerede tek tek tahminlerde en çok 2,0 kiralama oynadı, MAE değişimi 0,002’nin altındaydı. Bu koşu geçici bir kontroldü ve çıktısı pakete eklenmedi. Tablolar ilk çalıştırmaya aittir."
