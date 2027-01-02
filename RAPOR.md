# Aynı işlev, farklı alan: metin eşleme deneyi

*30 Aralık 2026, 31 Aralık 2026'da graf deneyleri ve proje dokümanı deneyiyle güncellendi*

## Özet

İki proje aynı işi yapsa bile alanları farklıysa eşleşmemeli. Örneğin madencilikte optimizasyon ile yazılımda optimizasyon ayrı kalmalı. Embedding tabanlı aramanın bu hatayı ne sıklıkta yaptığını ve nasıl azaltılabileceğini ölçtük.

- **Sorun ölçüldü:** `multilingual-e5-large-instruct` ile ilk 10 sonucun %14,1’i “aynı işlev, farklı alan” tuzağı.
- **En risksiz çözüm:** LLM’in çıkardığı alan ve işlevi metnin başına yazıp embedding’i yeniden almak. Tuzak %9,9’a iniyor (yaklaşık %30 azalma), gerçek eşlerde kayıp görülmüyor.
- **En güçlü çözüm:** Alanı ayrı puanlayıp uymayanı elemek. Tuzak %7,0’a iniyor (yarı yarıya), gerçek eşlerde küçük bir düşüş eğilimi var.
- **Graf:** Ham hâliyle zayıf kaldı (%12,5-12,9), çünkü aynı alan farklı adlarla yazılınca düğümler birleşmedi. Sektör adları birleştirilince tuzak %9,7’ye indi, gerçek eşlerde kayıp görülmedi.
- **Graf, ek deneyler:** Yürüyüş ayarlandığında, sektör sabit bir listeden seçtirildiğinde ve alan ipuçları metinden silindiğinde de yürüyüş, alan puanının üstüne anlamlı bir fayda sağlamadı. Sabit sektör listesi ise alan puanını iyileştirdi: tuzak %7,7, gerçek eşte kayıp yok.
- **Instruction:** Modele “farklı alanı eşleştirme” demek sorunu çözmedi (%13,9).

**Öneri:** İlk adım alanı metne yazmak. Tuzak hâlâ fazlaysa sektörü sabit bir listeden seçtirip alan puanı eklemek. Alan bilgisi için graf yürüyüşüne gerek yok.

## Veri

Papers with Code arşivindeki 576.261 makaleden, etiketleri kullanarak 815 makalelik bir test seti kuruldu. Metin, başlık ve özetten oluşuyor (özet ortalama 204 kelime).

- **11 alan:** tıp, finans, enerji, siber güvenlik, otonom sürüş, robotik, trafik, ilaç, pazarlama, uydu görüntüsü, haber ve sosyal medya.
- **15 işlev:** anomali tespiti, zaman serisi tahmini, optimizasyon, segmentasyon, federe öğrenme ve diğerleri.
- Her makalenin tek alanı ve tek işlevi var. Her alan-işlev çiftinden en fazla 10 makale alındı, 83 çift oluştu.

Her makale sırayla sorgu oldu. Diğer makaleler üç gruba ayrıldı:

| Grup | Alan | İşlev | Sorgu başına | Beklenen |
| --- | --- | --- | --- | --- |
| Gerçek eş | Aynı | Aynı | 8,8 | Üstte |
| Kısmi benzer | Aynı | Farklı | 83,6 | Ortada |
| Tuzak | Farklı | Aynı | 53,0 | Altta |

## Yöntem

- **Çıkarma:** `gpt-oss-20b` (Groq) her metinden alan, sektör, işlev, teknik ve varlık çıkardı. Modele test setindeki alan ve işlev listesi verilmedi.
- **Taban:** E5 embedding’i, “benzer projeleri getir” instruction’ı iki tarafta da.
- **Alan puanı:** Çıkarılan alan ifadesinin ayrı E5 benzerliği, metin puanına ağırlıkla eklendi.
- **Alan kapısı:** Alan benzerliği eşiğin altında kalan adaylar listenin sonuna atıldı.
- **Graf:** 5.909 değer ve 8.623 triple. Hem ağırlıklı ortaklık hem HippoRAG tarzı yürüyüş denendi.
- **Ağırlık seçimi:** 5 parçalı çapraz doğrulama. Her sorgu, ağırlığı seçilirken kullanılmayan parçada ölçüldü.
- **Belirsizlik:** Köşeli parantezler %95 güven aralığı. Alan-işlev çiftleri üzerinden yeniden örneklemeyle hesaplandı.

## Sonuçlar

| Yöntem | İlk 10’da tuzak | Tabana göre tuzak farkı | İlk 10’da gerçek eş | Tabana göre eş farkı |
| --- | --- | --- | --- | --- |
| BM25 | %18,2 | +4,1 \[+2,4, +5,7\] | %21,8 | ölçülmedi |
| **Taban: E5** | **%14,1** | - | **%29,9** | - |
| E5, “farklı alanı eşleştirme” instruction’ı | %13,9 | -0,2 \[-0,7, +0,2\] | %29,1 | ölçülmedi |
| Metin + BM25 | %14,0 | -0,1 \[-0,7, +0,4\] | %30,8 | +0,9 \[+0,3, +1,5\] |
| Metin + triple ortaklığı | %12,9 | -1,1 \[-1,7, -0,7\] | %30,3 | +0,4 \[-0,2, +1,0\] |
| Metin + graf yürüyüşü | %12,5 | -1,6 \[-2,1, -1,1\] | %30,0 | +0,1 \[-0,5, +0,8\] |
| **Alan ve işlevi metne yazıp E5** | **%9,9** | **-4,2 \[-5,2, -3,2\]** | **%29,9** | **0,0 \[-0,9, +0,9\]** |
| Metin + alan puanı | %8,5 | -5,5 \[-6,6, -4,5\] | %28,9 | -1,1 \[-1,9, -0,1\] |
| **Alan kapısı** | **%7,0** | **-7,1 \[-8,5, -5,8\]** | **%28,8** | **-1,1 \[-2,3, +0,1\]** |

Farklar yüzde puan. İlk 10’da gerçek eş oranı en fazla %88 olabilir, çünkü sorgu başına ortalama 8,8 eş var.

### Alan ağırlığı bir tercih

Alan ağırlığı arttıkça tuzak azalıyor, ama listeye “aynı alan, farklı işlev” metinleri giriyor. Aşağıdaki tablo bu dengeyi gösterir. Son sütun yalnız gerçek eşleri doğru sayar.

| Alan ağırlığı | İlk 10’da tuzak | Yalnız gerçek eşe göre sıralama (nDCG@10) |
| --- | --- | --- |
| 0 (taban) | %14,1 | 0,365 |
| 0,25 | %10,5 | 0,365 |
| 0,5 | %8,5 | 0,353 |
| 1 | %6,8 | 0,323 |
| 2 | %5,8 | 0,290 |

0,25 ağırlık tuzağı dörtte bir azaltırken gerçek eş sıralamasını bozmuyor. Bu tablo tüm sorgular üzerinde hesaplandı, çapraz doğrulama içermez.

### En zor durumlar

Baskın bir teknik, alanı gölgede bıraktığında hata artıyor.

| İşlev | Taban | Metin + alan puanı | Alan kapısı |
| --- | --- | --- | --- |
| Federe öğrenme | %40 | %30 | %22 |
| Pekiştirmeli öğrenme | %21 | %9 | %9 |
| Optimizasyon | %19 | %14 | %11 |
| Segmentasyon | %16 | %8 | %9 |
| Anomali tespiti | %14 | %12 | %9 |

## Graf neden zayıf kaldı?

Graf yalnız ortak düğüm varsa iki metni bağlar. Buradaki grafta iki sorun vardı.

- **Düğümler dağınık:** 5.909 değerin %88’i yalnız bir makalede geçiyor. Aynı alan için LLM `pharmaceutical`, `pharmaceuticals`, `drug discovery` gibi farklı adlar yazdı.
- **Teknik düğümleri tuzakları da bağlıyor:** Ortak teknik, gerçek eşlerde ve tuzaklarda aynı sıklıkta.

| Ortak düğüm türü | Gerçek eşlerde | Tuzaklarda |
| --- | --- | --- |
| Sektör | %33,6 | %1,1 |
| Alan | %9,0 | %0,0 |
| İşlev | %3,0 | %0,9 |
| Teknik | %21,0 | %21,9 |

Sektör düğümü en ayırt edici bilgi, ama gerçek eşlerin yalnız üçte birini bağlıyor. Sektör adları anlamca kümelenip 35 düğümde birleştirilince bu oran %59,6’ya çıktı. Tuzaklarda %2,7’de kaldı.

| Yöntem | İlk 10’da tuzak | İlk 10’da gerçek eş |
| --- | --- | --- |
| Taban: E5 | %14,1 | %29,9 |
| Metin + graf yürüyüşü (ham düğümler) | %12,5 | %30,0 |
| Metin + birleşik sektör düğümü | %9,7 | %30,5 |
| Metne yalnız alan yazma | %9,0 | %29,5 |
| Metne yalnız işlev yazma | %14,5 | %30,0 |

İşlevi metne yazmak tuzağı azaltmıyor, iş gören kısım alan. Bu iki tablo ilk sonuçlar görüldükten sonra eklendi. Birleşik düğümün ağırlığı 1 olarak sabitlendi, 12 ve 20 düğüm de denendi (%10,5 ve %10,0). Bağımsız bir veride doğrulanmalı.

## Graf ayarlanırsa ve alan gizlenirse

Yukarıdaki sonuç iki itiraza açıktı: yürüyüş tek ayarla denenmişti ve alan her metinde açıkça yazıyordu. `03_graf_yuruyusu_testleri.ipynb` ile üç koşul denendi:

- **Açık metin:** sektör 30 maddelik sabit bir listeden seçtirildi, yürüyüşün α, eşik ve ağırlığı çapraz doğrulamayla seçildi.
- **Zayıf maske:** alan terimleri metinlerden silindi. Dil modeli alanı hâlâ %77 oranında tahmin edebiliyor.
- **Güçlü maske:** her metindeki alan ipuçlarını dil modeli buldu, hepsi silindi. Alan tahmini %59'a düştü.

Yürüyüşü alan puanına eklemenin etkisi (yüzde puan):

| Koşul | Tuzak | Gerçek eş |
| --- | --- | --- |
| Açık metin | 0 (yürüyüş ağırlığı her parçada 0 seçildi) | 0 |
| Zayıf maske | −0,9 \[−1,4, −0,4\] | −0,3 \[−0,7, +0,2\] |
| Güçlü maske | +1,3 \[+0,8, +1,8\] | +0,4 \[+0,1, +0,8\] |

- Yürüyüş tek başına her koşulda alan puanından 3,2-4,5 puan daha fazla tuzak getirdi.
- Alan gizlendiğinde yürüyüş öne geçmiyor. Güçlü maskede tuzağı artırıp gerçek eşi biraz artırıyor; bu bir takas.
- Düğüm türü arttıkça yürüyüş kötüleşiyor: yalnız sektör düğümleriyle %9,1, işlev eklenince %10,5, teknik eklenince %12,7.
- Sabit liste asıl alan puanına yarıyor: tuzak %8,7'den %7,7'ye indi, gerçek eşteki kayıp kayboldu.

**Sonuç:** alan, metinden doğrudan ya da kısmen gizli hâlde çıkarılabildiğinde, HippoRAG tarzı yürüyüş alanı ayrı bir puan olarak kullanmaya ek bir iyileşme sağlamadı. Alanın yalnız dış bilgiden (örneğin kurum adından) anlaşılabildiği durum sınanmadı. Tüm sayılar `03_graf_yuruyusu_testleri.csv` dosyasında.

## Proje dokümanlarında teknoloji nerede kayboluyor?

Çıkış noktasındaki sistem uzun proje dokümanlarını parçalıyor, RAG ile 3 parça getiriyor, LLM ile özetliyor ve özetleri embedding'le karşılaştırıyor. Bunu 192 Türkçe sentetik proje dokümanında taklit ettik (8 sektör, 8 işlev, 4 arka uç ailesi; 64 dokümanda teknoloji adı hiç yazılmadı). Bütün LLM adımları `gpt-oss-20b` ile yapıldı.

- **Kayıp, parça getirme adımında:** Teknoloji adı ham dokümanların hepsinde, getirilen 3 parçanın %12,5'inde, özetlerin %10,2'sinde geçiyor. Genel sorgu, teknolojinin yazdığı Teknik Mimari bölümünü dokümanların yalnız %27'sinde getirdi. Özetleyici bunun üstüne çok az kayıp ekledi.
- **Embedding de ayırmıyor:** E5 dokümanın yalnız ilk 512 token'ını görüyor (doküman ~2.400 token). C# ~ .NET benzerliği 0,97, C# ~ Java 0,93.
- **Kanıtlı form koruyor:** LLM dokümanın tamamını okuyup formu doldurunca, gerçek teknoloji ailesi dokümanların %97'sinde yakalandı, adı hiç geçmeyenler dahil. Bir kısmında model doğru aileyle birlikte başka aileler de yazdı. Kanıt cümleleri teknolojide yalnız %73 oranında metinde birebir geçiyor; bu kodla denetlenmeli.
- **HippoRAG grafı seyrek:** Düğümlerin %77'si tek bir belgede geçiyor, yani projeleri bağlayan ortak düğüm az.
- **İkinci koşu:** Yeni bir doküman setiyle ve bütün adımlar Gemini Flash-Lite ile Kaggle'da tekrarlandı. Teknoloji adı getirilen parçaların ve özetlerin %15,6'sında kaldı; Teknik Mimari parçası dokümanların %31'inde getirildi. Bulgu değişmedi: kayıp parça getirme adımında. Form çıkarımında sektör doğruluğu %98,4 oldu; teknoloji ailesi, adı geçen dokümanlarda %100, adı hiç geçmeyenlerde %98,4 doğru yakalandı (mevcut sistemin özetinde bu oran %1,6).
- **Eşleştirme sonucu (nDCG@10, sektör + işlev + teknoloji):** mevcut sistem 0,60; HippoRAG tek başına 0,16; HippoRAG 2 benzeri 0,66; form + ağaç 0,85. Teknoloji + işlev ölçütünde mevcut sistem 0,39, form 0,65.
- **HippoRAG'in hatası kaçırma:** doğru eşleşmelerin yalnız dörtte biri ilk 10'a girdi, üçte biri 50. sıranın da gerisinde kaldı. Listeyi ilgisiz projeler ve yalnız ortak bir teknoloji düğümü (çoğu React, Vue, MS SQL Server gibi genel düğümler) paylaşan projeler doldurdu.
- **Beklenmeyen iki sonuç:** LLM ile yeniden sıralama (kota nedeniyle 192 sorgunun 76'sında) başarıyı düşürdü (0,85 → 0,73). Teknoloji ağacı, çıkarılan teknoloji adlarını metin olarak karşılaştırmaktan iyi olmadı; sentetik dokümanlarda adlar zaten temiz.

**Öneri:** .NET gibi teknoloji bilgisini özet + embedding'e bırakmamak. Teknoloji, dokümanın tamamından kanıtlı bir alan olarak çıkarılmalı ve ayrıca karşılaştırılmalı. Teknoloji ağacı adları standartlaştırmak için yararlı ama bu sentetik sette düz ad karşılaştırmasını geçmedi. Mevcut sistem korunacaksa en azından her alan için ayrı RAG sorgusu (ör. "kullanılan teknolojiler ve mimari") denenmeli; bu varyant sınanmadı.

## Sonuç ne kadar sağlam?

- **Kazanç rastgele değil:** Alan bilgileri makaleler arasında karıştırılınca tuzak %15,0’a çıktı, gerçek eş %25,0’a düştü.
- **Graf farkı belirgin:** Alan puanı, graf yürüyüşünden 3,9 puan \[3,1, 4,8\] daha az tuzak getirdi.
- **Alanı metinde geçenlerde sonuç aynı:** Anahtar kelime kontrolünden geçen %99’luk bölümde oranlar neredeyse değişmedi.
- **İlk sırada bedeli var:** Metin + alan puanında ilk sonucu tuzak olan sorgular %8,8’den %5,6’ya indi. Buna karşılık 18 sorguda tuzak yerine gerçek eş geldi, 52 sorguda ilk sıradaki gerçek eş yerini başka bir metne bıraktı.

## Sınırlar

- **Etiketler otomatik ve hatalı olabilir.** İncelenen 6 kalan tuzağın 3’ünde LLM iki metne de aynı sektörü ya da çok yakın bir alanı yazmıştı. Örneğin iki sağlık makalesinden biri “haber” diye etiketlenmiş. Gerçek hata oranı bu yüzden daha düşük olabilir.
- **Tek tür metin.** Makaleler İngilizce, yapay zekâ odaklı ve ortalama 204 kelime. Başka dil, konu ve uzunlukta sonuç değişebilir.
- **Dış bilgi ölçülmedi.** Alanı yalnız bir kurum adından anlaşılan metinler bu sette yok.
- **“Aynı alan, farklı işlev” için karar verilmedi.** Burada kısmi benzer sayıldı. Hiç eşleşmemesi gerekiyorsa düşük alan ağırlığı daha uygun.
- **Proje dokümanları sentetik.** Gerçek dokümanlar daha dağınık olabilir; sonuç mentor etiketli gerçek projelerle doğrulanmalı.
- **Tek model, tek koşu.** Başka embedding veya LLM ile sonuç değişebilir. Karşılaştırılan yöntem sayısı fazla olduğu için küçük farklar temkinli okunmalı.

## Olası sonraki adımlar

1. "Aynı alan, farklı işlev" için kural belirlemek ve ağırlığı buna göre seçmek.
2. LLM sıralamasını 192 sorgunun hepsinde tamamlamak; alan bazlı RAG sorgusunu sınamak; gerçek proje dokümanlarında doğrulamak.
3. Kişilerin etiketlediği küçük bir tuzak setiyle sonucu doğrulamak.
4. Kurum adından sektör bilgisi eklemenin etkisini ölçmek.

Maliyet düşük: 815 metinden çıkarma 0,094 $ tuttu, yani metin başına yaklaşık 0,0001 $. Her yeni metin için tek LLM çağrısı yeterli, eşleme sırasında LLM çalışmaz.

## Kaynaklar

- Veri: [Papers with Code arşivi](https://huggingface.co/datasets/pwc-archive/papers-with-abstracts), CC BY-SA 4.0
- Yöne göre benzerlik fikri: [Ostendorff vd. (2022)](https://arxiv.org/abs/2203.14541)
- Graf yürüyüşü: [HippoRAG, Gutiérrez vd. (2024)](https://arxiv.org/abs/2405.14831)
- Embedding modeli: [multilingual-e5-large-instruct](https://huggingface.co/intfloat/multilingual-e5-large-instruct)
