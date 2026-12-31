# Aynı işlev, farklı alan: embedding tabanlı metin eşlemede alan karışması

> Madencilikte rota optimizasyonu ile yazılımda performans optimizasyonu benzer kelimelerle anlatılır, ama aynı işin projeleri değildir. Bu çalışma, embedding tabanlı aramanın bu iki durumu ne sıklıkta karıştırdığını ve hatanın nasıl azaltılabileceğini ölçer.

## Özet

Metinden metne eşleme sistemleri çoğunlukla her metni tek bir vektörle temsil eder. Bu temsil, metnin **alanını** (hangi sektör) ve **işlevini** (ne yaptığı) tek bir benzerlik puanında birleştirir. Bu yüzden işlevi aynı, alanı farklı metinler yanlışlıkla eşleşebilir. Bu hatayı ölçmek için Papers with Code arşivinden 815 makalelik, 11 alan ve 15 işlev içeren bir test seti kuruldu. `multilingual-e5-large-instruct` modeliyle ilk 10 sonucun **%14,1**'i bu tür bir *tuzak* çıktı. Modele alanı dikkate almasını söyleyen bir instruction vermek sorunu çözmedi (%13,9). Alan bilgisini bir dil modeliyle çıkarıp metne yazmak tuzağı **%9,0**'a, alanı uymayan adayları elemek **%7,0**'a indirdi. HippoRAG tarzı graf yürüyüşü ham hâliyle zayıf kaldı (%12,5). Bunun başlıca nedeni, aynı alanın farklı adlarla yazılması yüzünden düğümlerin birleşmemesiydi. Sektör adları birleştirildiğinde graf bilgisi tuzağı **%9,7**'ye indirdi ve gerçek eşlerde kayıp görülmedi. Ek deneylerde yürüyüşün parametreleri çapraz doğrulamayla ayarlandı, sektör sabit bir listeden seçtirildi ve alan ipuçları metinden silinerek alanın yalnız dolaylı anlaşılabildiği koşullar kuruldu. Hiçbir koşulda yürüyüş, çıkarılan alanı doğrudan puanlamaya göre tuzakta anlamlı bir iyileşme sağlamadı: açık metinde çapraz doğrulama yürüyüş ağırlığını her parçada 0 seçti, alan ipuçları güçlü biçimde silindiğinde ise yürüyüş tuzağı 1,3-1,9 puan artırdı. Sektörü sabit bir listeden seçtirmek ise alan puanını iyileştirdi (%7,7, gerçek eşte kayıp yok). Son olarak 192 Türkçe sentetik proje dokümanında, parçala-getir-özetle hattının teknoloji bilgisini nerede kaybettiği ölçüldü: teknoloji adı getirilen parçaların yalnız %12,5'inde, özetlerin %10,2'sinde kaldı. Kayıp özetleyiciden değil, genel sorgunun teknoloji bölümünü getirmemesinden geliyor. Dokümanın tamamından çıkarılan kanıtlı form, gerçek teknoloji ailesini adı hiç geçmeyen projeler dahil dokümanların %97'sinde yakaladı. Aynı 192 projede yöntemlerin eşleştirme başarısını karşılaştırmak ve HippoRAG'in hata türünü teşhis etmek, önbellek kaybı ve bütçe yüzünden tamamlanamadı.

**Anahtar kelimeler:** metin benzerliği, yöne dayalı benzerlik, embedding, bilgi grafı, Personalized PageRank, LLM ile bilgi çıkarma

## İçindekiler

1. [Giriş](#1-giriş)
2. [İlgili çalışmalar](#2-ilgili-çalışmalar)
3. [Veri](#3-veri)
4. [Yöntem](#4-yöntem)
5. [Deney düzeni](#5-deney-düzeni)
6. [Sonuçlar](#6-sonuçlar)
7. [Tartışma](#7-tartışma)
8. [Sınırlar](#8-sınırlar)
9. [Sonuç](#9-sonuç)
10. [Yeniden üretme](#10-yeniden-üretme)
11. [Kaynaklar](#11-kaynaklar)
12. [Ek: ön deney](#ek-ön-deney-video-oyunu-benzerliği)

## 1. Giriş

İki metnin benzer olup olmadığı, hangi yönden bakıldığına bağlıdır. "Trafikte federe öğrenme" ile "siber güvenlikte federe öğrenme" yöntem açısından yakındır, uygulama alanı açısından uzaktır. Benzer proje, benzer ürün veya benzer vaka arayan sistemlerde çoğu zaman aranan şey ikisinin birden tutmasıdır.

Tek vektörlü embedding bu ayrımı açıkça yapmaz. Baskın bir teknik terim, alan farkını gölgede bırakabilir. Taban modelin en üst sıraya koyduğu yanlış eşlerden üçü:

| Sorgu | Modelin ilk sonucu | Ortak olan | Farklı olan |
|---|---|---|---|
| Trafik: parçacık sürüsüyle federe öğrenme | Siber güvenlik: sürü zekâsıyla federe öğrenme | Teknik | Alan |
| Siber güvenlik: Isolation Forest ile anomali tespiti | Tıp: Random Forest ile anormallik tespiti | Teknik | Alan |
| Otonom sürüş: anlamsal harita | Robotik: anlamsal harita | İşlev | Alan |

Bu çalışma üç soruyu yanıtlar:

- **S1.** Embedding tabanlı arama, aynı işlevli ama farklı alanlı metinleri ne sıklıkta öne çıkarır?
- **S2.** Alan bilgisini ayrıca kullanmak bu hatayı, gerçek eşleri kaybetmeden azaltır mı?
- **S3.** Aynı bilgiyi graf olarak kullanmak ek fayda sağlar mı?
- **S4.** Uzun proje dokümanlarında teknoloji bilgisi parçala-getir-özetle hattının hangi adımında kayboluyor?

**Katkılar:** (1) alan karışmasını doğrudan ölçen, tuzak çiftleri tanımlı bir test kurgusu, (2) LLM'siz, LLM destekli ve graf tabanlı yöntemlerin aynı düzende karşılaştırması, (3) grafın neden zayıf kaldığının teşhisi ve basit bir düzeltme.

## 2. İlgili çalışmalar

**Yöne dayalı benzerlik.** Ostendorff vd. [1], makaleleri görev, yöntem ve veri seti yönlerine göre ayrı embedding'lerle temsil eder ve genel embedding'lerin bazı yönlere örtük olarak ağırlık verdiğini gösterir. CSFCube [2], bir makaleyi belirli bir yönüne göre aramak için uzman etiketli bir test koleksiyonudur. C-STS [3], cümle benzerliğini verilen bir koşula göre tanımlar. Bu çalışma aynı fikri eğitim yapmadan, LLM'in çıkardığı alan bilgisiyle uygular.

**Embedding puanlarının dar aralığı.** Bağlamsal temsillerin uzayda eşit dağılmadığı bilinmektedir [4]. Kullanılan E5 modelinin sayfası da puanların 0,7-1 aralığında toplanmasının beklenen bir davranış olduğunu, sıralamanın önemli olduğunu belirtir [5]. Bu yüzden burada mutlak puanlar değil, sıralamalar değerlendirilir.

**Graf tabanlı arama.** GraphRAG [6] metinlerden varlık grafı çıkarıp toplulukları özetler. HippoRAG [7], sorgudaki kavramlardan başlayan Personalized PageRank ile dolaylı bağlı metinleri bulur. HippoRAG 2 [8] metinleri de grafa ekler. Bu yöntemler soru-cevap için tasarlanmıştır. Metin benzerliğini graf üzerinde yürüyüşle ölçmek ise daha eskidir: Ramage vd. [9], iki metnin yürüyüş dağılımlarını karşılaştırır. Buradaki graf yöntemi bu iki fikri birleştirir.

## 3. Veri

### 3.1 Kaynak

Papers with Code arşivi [10]: 576.261 makalenin başlığı, özeti ve görev etiketleri. Lisans CC BY-SA 4.0.

### 3.2 Alan ve işlev etiketleri

Görev etiketleri elle iki gruba eşlendi:

- **Alan:** "Intrusion Detection" → siber güvenlik, "Load Forecasting" → enerji gibi.
- **İşlev:** "Anomaly Detection" → anomali tespiti, "Bayesian Optimization" → optimizasyon gibi.

Seçim kuralları:

1. Makalede tam bir alan ve tam bir işlev bulunur.
2. Özet 150-400 kelimedir.
3. Her alan-işlev hücresinde en az 8 aday vardır, hücre başına en fazla 10 makale rastgele seçilir.
4. Her işlev en az 3 alanda, her alan en az 3 işlevde geçer.

| Özellik | Değer |
|---|---|
| Makale | 815 |
| Alan | 11 (tıp, otonom sürüş, finans, siber güvenlik, enerji, uydu görüntüsü, ilaç, pazarlama, robotik, trafik, haber ve sosyal medya) |
| İşlev | 15 (anomali tespiti, segmentasyon, nesne tespiti, zaman serisi, pekiştirmeli öğrenme, federe öğrenme, açıklanabilirlik, kümeleme, aktif öğrenme, alan uyarlama, sentetik veri, graf öğrenmesi, optimizasyon, soru-cevap, az örnekle öğrenme) |
| Dolu alan-işlev hücresi | 83 |
| Ortalama özet uzunluğu | 204 kelime |

### 3.3 Çift türleri

Her makale sırayla sorgu olur, diğer 814 makale adaydır.

| Tür | Alan | İşlev | Sorgu başına ortalama | İstenen konum |
|---|---|---|---|---|
| **Gerçek eş** | Aynı | Aynı | 8,8 | Üst |
| **Kısmi benzer** | Aynı | Farklı | 83,6 | Orta |
| **Tuzak** | Farklı | Aynı | 53,0 | Alt |
| İlgisiz | Farklı | Farklı | Kalanlar | Alt |

## 4. Yöntem

```mermaid
flowchart LR
    M[Metin] --> E[E5 embedding] --> SM[Metin puanı]
    M --> L[LLM ile çıkarma]
    L --> A[Alan ve sektör] --> SA[Alan puanı veya kapısı]
    L --> F[İşlev] --> SF[İşlev puanı]
    L --> T[Triple grafı] --> SG[Ortaklık veya yürüyüş]
    SM --> B[Birleşik sıralama]
    SA --> B
    SF --> B
    SG --> B
```

### 4.1 Metin puanı

Metinler (başlık + özet) `multilingual-e5-large-instruct` ile vektöre çevrilir, benzerlik cosine ile ölçülür. Beş kullanım denendi: BM25, instruction'sız E5, yalnız sorgu tarafında genel retrieval instruction'ı, iki tarafta "benzer projeleri getir" (**taban**) ve iki tarafta "farklı alandaki aynı işlev eşleşme değildir" instruction'ı.

### 4.2 Bilgi çıkarma

`gpt-oss-20b`, her metinden JSON biçiminde beş bilgi çıkarır: özel alan, geniş sektör, işlev, teknikler, varlıklar. Modele **test setindeki alan ve işlev listesi verilmez**. Örnek:

```json
{"domain": "traffic signal control", "industry": "transportation",
 "function": "queue length prediction",
 "technique": ["grey model", "fourier error correction"],
 "entities": ["intersection", "vehicle arrival rate"]}
```

### 4.3 Alan bilgisini kullanma

Puanlar önce her sorgu içinde z-puanına çevrilir:

$$z_q(d) = \frac{s(q,d) - \mu_q}{\sigma_q}$$

- **Metne yazma:** Çıkarılan bilgi metnin başına eklenir (`Domain: ... Function: ...`) ve embedding yeniden alınır. Yalnız alan ve yalnız işlev hâlleri ayrıca denendi.
- **Alan puanı:** "sektör: alan" ifadesinin embedding benzerliği ağırlıkla eklenir. Alanı çıkarılamayan metinlerde bu terim sıfırdır.

$$S(q,d) = z_q^{\text{metin}}(d) + w \cdot z_q^{\text{alan}}(d)$$

- **Alan kapısı:** Alan puanı $\tau$ eşiğinin altındaki adaylar listenin sonuna atılır.

### 4.4 Graf

Düğümler metinler ve çıkarılan değerlerdir. Bir değerin ağırlığı nadirliğine ve türüne bağlıdır:

$$w_v = \lambda_{\text{tür}(v)} \cdot \ln\left(1 + \frac{N}{\text{df}(v)}\right)$$

Burada $N$ metin sayısı, $\text{df}(v)$ değerin geçtiği metin sayısıdır. $\lambda$ alan, sektör ve işlev için 1, teknik ve varlık için 0,5'tir. Aynı türden, karşılıklı en yakın üç komşu arasında yer alan ve merkezlenmiş cosine benzerliği en az 0,80 olan değerler ek kenarla bağlanır.

- **Triple ortaklığı:** İki metnin değer kümeleri arasındaki ağırlıklı Jaccard benzerliği.

$$J(a,b) = \frac{\sum_{v \in a \cap b} w_v}{\sum_{v \in a \cup b} w_v}$$

- **Yürüyüş:** Metnin değerlerinden başlayan Personalized PageRank. $r$ başlangıç dağılımı, $M$ geçiş matrisi, $\alpha = 0{,}5$ başa dönme olasılığıdır. İki metnin benzerliği, $p$ dağılımlarının değer düğümleri üzerindeki cosine benzerliğidir.

$$p = \alpha\, r + (1-\alpha)\, M p$$

- **Birleşik sektör düğümü:** Farklı yazılmış sektör adları, embedding'leri üzerinden kümelenerek 12, 20 veya 35 düğümde toplanır. Aynı düğümdeki metinlerin puanına 1 eklenir. Kümeleme test etiketlerini görmez.

## 5. Deney düzeni

**Ölçütler**

- **İlk 10'da tuzak** (düşük iyi): ilk 10 sonuçtaki tuzak oranı.
- **İlk 10'da gerçek eş** (yüksek iyi): sorgu başına ortalama 8,8 eş olduğu için üst sınırı yaklaşık %88'dir.
- **Eş > tuzak** (yüksek iyi): rastgele bir gerçek eşin rastgele bir tuzaktan yüksek puan alma olasılığı.
- **nDCG@10 (2/1/0):** gerçek eş 2, kısmi benzer 1, diğerleri 0.

**Ağırlık seçimi.** $w$ ve $\tau$, 5 parçalı çapraz doğrulamayla ve nDCG@10 (2/1/0) ölçütüyle seçildi. Parçalar alan-işlev hücrelerine göre ayrıldı. Her sorgu, ağırlığı seçilirken kullanılmayan parçada ölçüldü.

**Belirsizlik.** Güven aralıkları (%95), 83 hücre üzerinden 5.000 tekrarlı bootstrap ile hesaplandı.

**Rastgele sıralamada beklenen değerler:** gerçek eş %1,1, tuzak %6,5, doğru alan %11,4.

## 6. Sonuçlar

### 6.1 S1: Sorun ne kadar yaygın?

| Yöntem | İlk 10'da tuzak | İlk sonucu tuzak olan sorgu | İlk 10'da gerçek eş | Eş > tuzak |
|---|---|---|---|---|
| BM25 | %18,2 | %13,5 | %21,8 | 0,755 |
| E5, instruction yok | %14,3 | %10,3 | %28,7 | 0,831 |
| E5, genel retrieval, tek taraf | %15,2 | %10,3 | %29,3 | 0,830 |
| **E5, "benzer proje", iki taraf (taban)** | **%14,1** | **%8,8** | **%29,9** | **0,847** |
| E5, "farklı alanı eşleştirme", iki taraf | %13,9 | %9,6 | %29,1 | 0,841 |

Taban model, her on sonuçtan ortalama 1,4'ünde alanı karıştırıyor. Bu, rastgele sıralamadaki tuzak oranının iki katından fazla. İstenmeyen durumu instruction'da açıkça tarif etmek tabana göre anlamlı fark yaratmadı (−0,2 puan [−0,7, +0,2]).

### 6.2 S2: Alan bilgisi yardımcı oluyor mu?

Farklar tabana göre yüzde puandır.

| Yöntem | İlk 10'da tuzak | Fark | İlk 10'da gerçek eş | Fark |
|---|---|---|---|---|
| Taban | %14,1 | | %29,9 | |
| Metin + BM25 | %14,0 | −0,1 [−0,7, +0,4] | %30,8 | +0,9 [+0,3, +1,5] |
| Metin + işlev puanı | %14,2 | +0,2 [0,0, +0,3] | %29,8 | |
| Metne yalnız işlev yazma † | %14,5 | +0,4 [−0,3, +1,2] | %30,0 | +0,1 [−0,8, +1,0] |
| Metne alan ve işlev yazma | %9,9 | −4,2 [−5,2, −3,2] | %29,9 | 0,0 [−0,9, +0,9] |
| **Metne yalnız alan yazma** † | **%9,0** | **−5,1 [−6,2, −4,1]** | **%29,5** | **−0,4 [−1,3, +0,5]** |
| Metin + alan puanı | %8,5 | −5,5 [−6,6, −4,5] | %28,9 | −1,1 [−1,9, −0,1] |
| **Alan kapısı** | **%7,0** | **−7,1 [−8,5, −5,8]** | **%28,8** | **−1,1 [−2,3, +0,1]** |

† İlk sonuçlar görüldükten sonra eklenen ek analiz.

- **Etkili olan bilgi alandır.** İşlevi eklemek tuzağı azaltmadı.
- **Metne alan yazmak en dengeli seçenektir.** Tuzak yaklaşık üçte bir azaldı, gerçek eşlerde anlamlı kayıp görülmedi. Arama altyapısı değişmez, yalnız embedding'in girdisi değişir.
- **Alan kapısı tuzağı yarıya indirdi.** Gerçek eşlerde küçük bir düşüş eğilimi var.

**Alan ağırlığı bir tercihtir.** Ağırlık arttıkça tuzak azalır, ama listeye "aynı alan, farklı işlev" metinleri girer. Son sütun yalnız gerçek eşleri doğru sayar. Tablo tüm sorgular üzerinde hesaplandı, çapraz doğrulama içermez.

| $w$ | İlk 10'da tuzak | nDCG@10 (yalnız gerçek eş) |
|---|---|---|
| 0 | %14,1 | 0,365 |
| 0,1 | %12,4 | 0,366 |
| 0,25 | %10,5 | 0,365 |
| 0,5 | %8,5 | 0,353 |
| 1 | %6,8 | 0,323 |
| 2 | %5,8 | 0,290 |

Kısmi benzerler de istenmiyorsa $w = 0{,}25$ civarı uygundur: tuzak dörtte bir azalırken gerçek eş sıralaması bozulmaz.

### 6.3 S3: Graf ek fayda sağlıyor mu?

| Yöntem | İlk 10'da tuzak | Fark | İlk 10'da gerçek eş | Fark |
|---|---|---|---|---|
| Yalnız triple ortaklığı | %11,3 | −2,8 [−4,8, −0,9] | %15,9 | |
| Yalnız yürüyüş | %11,1 | −3,1 [−5,3, −0,9] | %16,7 | |
| Metin + triple ortaklığı | %12,9 | −1,1 [−1,7, −0,7] | %30,3 | +0,4 [−0,2, +1,0] |
| Metin + yürüyüş | %12,5 | −1,6 [−2,1, −1,1] | %30,0 | +0,1 [−0,5, +0,8] |
| Metin + birleşik sektör düğümü (12) † | %10,5 | −3,6 [−4,5, −2,8] | %30,1 | +0,2 [−0,5, +0,9] |
| Metin + birleşik sektör düğümü (20) † | %10,0 | −4,0 [−5,0, −3,2] | %30,5 | +0,6 [−0,1, +1,3] |
| **Metin + birleşik sektör düğümü (35)** † | **%9,7** | **−4,4 [−5,3, −3,5]** | **%30,5** | **+0,6 [−0,1, +1,4]** |

Alan puanı, ham graf yürüyüşünden 3,9 puan [3,1, 4,8] daha az tuzak getirdi. Alan puanının yanına yürüyüş eklemek fayda sağlamadı: çapraz doğrulama beş parçanın hepsinde yürüyüş ağırlığını 0 seçti.

**Teşhis.** Graf yalnız ortak düğüm varsa iki metni bağlar. 5.909 değerin %87,6'sı tek bir metinde geçiyor.

| Ortak düğüm türü | Gerçek eşlerde | Tuzaklarda | Yorum |
|---|---|---|---|
| Sektör | %33,6 | %1,1 | Ayırt edici, ama kapsamı dar |
| Alan | %9,0 | %0,0 | Çok özel, nadiren çakışıyor |
| İşlev | %3,0 | %0,9 | Serbest yazıldığı için çakışmıyor |
| Teknik | %21,0 | %21,9 | Tuzakları da aynı oranda bağlıyor |
| Varlık | %4,4 | %0,8 | Çok özel |

İki sorun öne çıkıyor:

1. **Ad dağınıklığı.** Dil modeli ilaç alanı için `pharmaceutical`, `pharmaceuticals`, `drug discovery` ve `chemistry` yazdı. Sektör adları 35 düğümde birleştirilince ortak düğümü olan gerçek eşler %33,6'dan %59,6'ya çıktı, tuzaklar %2,7'de kaldı.
2. **Teknik düğümleri.** Ortak teknik, gerçek eş ile tuzağı ayırmıyor.

### 6.4 S3 ek deneyleri: yürüyüş ayarlanırsa ve alan gizlenirse

6.3'teki sonuç iki itiraza açıktı: yürüyüş tek bir ayarla denenmişti ve test setinde alan her metinde açıkça yazıyordu. Bu bölümdeki deneyler (`03_graf_yuruyusu_testleri.ipynb`) bu iki boşluğu kapatmak için tasarlandı.

**Düzen.**

- **Ayar.** Yürüyüşün başa dönme olasılığı $\alpha \in \{0{,}15, 0{,}3, 0{,}5, 0{,}7\}$, yakınlık eşiği $\in \{0{,}7, 0{,}8, 0{,}9\}$ ve ağırlığı 5 parçalı çapraz doğrulamayla seçildi. "Alan puanı + yürüyüş" birleşiminde yürüyüş ağırlığı 0 da seçilebiliyordu.
- **Sabit sektör listesi.** Dil modeline sektör, test etiketlerinden bağımsız 30 maddelik genel bir listeden (sağlık, bankacılık ve finans, siber güvenlik, enerji, ulaşım ve lojistik...) seçtirildi. Listede olmayan 31 yanıt embedding ile en yakın maddeye bağlandı. Sektörün doğru alana denk gelme oranı serbest yazımda %24, sabit listede %77 oldu. Listedeki "earth observation" ve "robotics" maddeleri test alanlarına yakındır.
- **Zayıf maske.** Dil modelinin alan başına ürettiği terimler ve PwC görev adları (486 terim) bütün metinlerde `[MASK]` ile değiştirildi. Metin başına ortalama 3,5 terim silindi.
- **Güçlü maske.** Dil modeli her metinde alanı ele veren kelimeleri buldu, bunların birleşimi (5.240 terim) bütün metinlerden silindi. Metin başına ortalama 28,4 terim silindi.
- **Alanın ne kadar gizlendiği**, dil modeline 11 alan arasından seçim yaptırılarak ölçüldü:

| Metin | Alanı doğru tahmin | "Anlaşılmıyor" |
|---|---|---|
| Açık | %86,3 | |
| Zayıf maske | %77,3 | %7,0 |
| Güçlü maske | %59,1 | %15,3 |

**Sonuçlar.** Farklar, her koşulun kendi tabanına göre yüzde puandır.

| Koşul | Yöntem | İlk 10'da tuzak | Fark | İlk 10'da gerçek eş | Fark |
|---|---|---|---|---|---|
| Açık metin | Taban | %14,1 | | %29,9 | |
| | Metin + yürüyüş (ayarlı, serbest sektör) | %12,3 | −1,8 [−2,3, −1,2] | %30,2 | +0,3 [−0,3, +0,9] |
| | Metin + alan puanı (serbest sektör) | %8,7 | −5,4 [−6,3, −4,4] | %28,7 | −1,2 [−2,0, −0,3] |
| | **Metin + alan puanı (sabit liste)** | **%7,7** | **−6,4 [−7,6, −5,3]** | **%30,1** | **+0,2 [−0,8, +1,2]** |
| | Alan kapısı (sabit liste) | %6,7 | −7,4 [−9,1, −5,9] | %29,4 | −0,5 [−2,1, +0,8] |
| | Metin + yürüyüş (ayarlı, sabit liste) | %12,1 | −2,0 [−2,6, −1,4] | %30,4 | +0,4 [−0,2, +1,0] |
| Zayıf maske | Taban | %21,3 | | %25,1 | |
| | Metin + alan puanı (sabit liste) | %12,6 | −8,7 [−10,3, −7,2] | %26,7 | +1,7 [+0,6, +2,9] |
| | Alan kapısı (sabit liste) | %10,5 | −10,7 [−12,9, −8,8] | %25,8 | +0,8 [−0,8, +2,4] |
| | Metin + yürüyüş (ayarlı, sabit liste) | %15,8 | −5,4 [−7,0, −4,0] | %26,5 | +1,4 [+0,5, +2,4] |
| | Metin + alan puanı + yürüyüş (sabit liste) | %11,6 | −9,6 [−11,4, −7,9] | %26,4 | +1,4 [+0,2, +2,7] |
| Güçlü maske | Taban | %21,7 | | %8,9 | |
| | Metin + alan puanı (sabit liste) | %14,2 | −7,6 [−9,1, −6,1] | %10,7 | +1,8 [+0,7, +2,9] |
| | Alan kapısı (sabit liste) | %14,0 | −7,8 [−9,3, −6,2] | %10,7 | +1,8 [+0,6, +3,0] |
| | Metin + yürüyüş (ayarlı, sabit liste) | %18,6 | −3,1 [−4,6, −1,6] | %10,7 | +1,8 [+0,8, +2,9] |
| | Metin + alan puanı + yürüyüş (sabit liste) | %15,4 | −6,3 [−7,7, −5,0] | %11,1 | +2,2 [+1,2, +3,3] |

**Karar kuralı.** Önceden belirlenen kural şuydu: "alan puanı + yürüyüş", yalnız alan puanına göre güven aralığı sıfırı içermeyen bir iyileşme sağlamıyorsa yürüyüş bu kurulumda ek değer sağlamıyor sayılır.

| Koşul | Tuzak farkı | Gerçek eş farkı | Seçilen yürüyüş ağırlığı |
|---|---|---|---|
| Açık metin, serbest | 0,0 | 0,0 | 5 parçanın 5'inde 0 |
| Açık metin, sabit liste | 0,0 | 0,0 | 5 parçanın 5'inde 0 |
| Zayıf maske, serbest | −0,2 [−0,6, +0,2] | +0,5 [+0,1, +0,9] | 0,1 |
| Zayıf maske, sabit liste | **−0,9 [−1,4, −0,4]** | −0,3 [−0,7, +0,2] | 0,1 |
| Güçlü maske, serbest | **+1,9 [+1,2, +2,6]** | +0,8 [+0,2, +1,4] | 0,1-0,25 |
| Güçlü maske, sabit liste | **+1,3 [+0,8, +1,8]** | +0,4 [+0,1, +0,8] | 0,1 |

- **Açık metinde yürüyüş hiçbir şey eklemiyor.** Parametreler ayarlandığında da çapraz doğrulama yürüyüşü her parçada devre dışı bıraktı.
- **Alan gizlendiğinde de yürüyüş öne geçmiyor.** Zayıf maskede 0,9 puanlık küçük bir kazanç var. Güçlü maskede ise yürüyüş tuzağı artırıp gerçek eşi biraz artırıyor, yani bir kazanç değil, bir takas. Tek başına kullanıldığında yürüyüş, her koşulda alan puanından 3,2 ile 4,5 puan daha fazla tuzak getirdi.
- **Değer standartlaştırmanın faydası yürüyüşe değil alan puanına gidiyor.** Sabit liste, alan puanında tuzağı %8,7'den %7,7'ye indirdi ve gerçek eşteki 1,2 puanlık kaybı ortadan kaldırdı.
- **Düğüm türü arttıkça yürüyüş kötüleşiyor.** Sabit listeyle yalnız sektör düğümleriyle yürüyüş tuzağı %9,1'de kaldı. İşlev eklenince %10,5'e, teknik eklenince %12,7'ye çıktı. Bu, 6.3'teki "teknik düğümleri tuzakları da bağlıyor" teşhisini doğruluyor. Yalnız sektör düğümleriyle yürüyüş, aynı sektöre +1 vermekten (%9,6) pek farklı değil.

**Yeniden üretim notu.** Bu bölümdeki koşu, ana deneyi de sıfırdan yeniden çalıştırdı. Bilgi çıkarma maliyeti (0,094 $), ortak düğüm oranları (sektör: gerçek eşte %33,6, tuzakta %1,1) ve işlev bazlı tuzak oranları 6.2, 6.3, 6.5 ve 6.6'dakilerle aynı çıktı. Birkaç oran onda bir puan düzeyinde farklı: örneğin metin + alan puanı %8,5 yerine %8,7. Bu bölümdeki farklar kendi koşusunun tabanına göre hesaplandı.

### 6.5 Hangi işlevler zor?

| İşlev | Taban | Metin + alan puanı | Alan kapısı |
|---|---|---|---|
| Federe öğrenme | %40 | %30 | %22 |
| Pekiştirmeli öğrenme | %21 | %9 | %9 |
| Optimizasyon | %19 | %14 | %11 |
| Açıklanabilirlik | %17 | %10 | %6 |
| Segmentasyon | %16 | %8 | %9 |
| Anomali tespiti | %14 | %12 | %9 |
| Zaman serisi | %8 | %5 | %4 |

Kendine özgü ve yoğun terimleri olan teknikler (özellikle federe öğrenme) alanı en çok gölgeleyenler.

### 6.6 Sağlamlık kontrolleri

- **Karıştırma testi.** Alan bilgileri makaleler arasında rastgele dağıtılınca tuzak %15,0'a çıktı, gerçek eş %25,0'a düştü. Kazanç, alan bilgisinin içeriğinden geliyor.
- **Etiket kontrolü.** Alanına ait bir anahtar kelimeyi metinde taşıyan %99'luk alt kümede sonuçlar neredeyse aynı kaldı.
- **İlk sıra.** Alan puanıyla, ilk sonucu tuzak olan sorgular %8,8'den %5,6'ya indi. Bunun bedeli var: 18 sorguda tuzağın yerine gerçek eş geldi, 52 sorguda ilk sıradaki gerçek eş yerini başka bir metne bıraktı.

### 6.7 S4: Proje dokümanlarında teknoloji terimi nerede kayboluyor?

Bu bölüm, çalışmanın çıkış noktası olan proje eşleştirme sistemine bakar. Sistem uzun proje dokümanlarını parçalar, RAG ile birkaç parça getirir, bunları LLM ile özetler ve özetleri embedding'le karşılaştırır. Pratikte ".NET", "C#" gibi teknoloji bilgisinin eşleştirmede kaybolduğu görülüyordu. Soru, bunun hangi adımda olduğu ve dokümandan kanıtlı bir form çıkarmanın bunu önleyip önlemediğidir.

**Kurulum.** 192 Türkçe sentetik proje dokümanı üretildi: 8 sektör × 8 işlev × 4 arka uç ailesi (.NET, Java, Python, Node.js), her (sektör, işlev) hücresinde 2 aile × 3 proje. Dokümanlar ortalama 1.109 kelime (yaklaşık 2.400 token). Teknoloji yalnız "Teknik Mimari" bölümünde geçiyor. Dokümanların 64'ünde dil ve çatı adı hiç yazılmadı, teknoloji yalnız ipuçlarından anlaşılıyor (dolaylı). Sızıntı kontrolü: dolaylı dokümanlarda yasak kelime 0/64, açık dokümanlarda teknoloji Teknik Mimari'de 128/128. Dokümanları Gemini üretti; incelenen sistemin bütün LLM adımları `gpt-oss-20b` ile yapıldı.

**Mevcut sistemin taklidi.** Doküman yaklaşık 170 kelimelik parçalara bölündü (proje başına 8,2 parça). Genel bir "projeyi anlat" sorgusuyla en yakın 3 parça E5 ile getirildi ve `gpt-oss-20b` 100-150 kelimelik bir özet yazdı. Teknoloji teriminin (aile adı, dil ya da çatı) her adımda metinde kalma oranı:

| | Ham doküman | Getirilen 3 parça | Özet |
|---|---|---|---|
| Teknoloji adı açık (128) | %100 | **%12,5** | **%10,2** |
| Teknoloji dolaylı (64) | %25 | %0 | %0 |

- **Kayıp getirme adımında.** Teknik Mimari parçası genel sorguyla açık dokümanların yalnız %26,6'sında getirildi. Teknoloji o bölümde yazdığı için özetleyici onu çoğunlukla hiç görmedi. Özetleme bunun üstüne küçük bir kayıp ekledi (%12,5 → %10,2). Veritabanı adı özetlerin %7'sinde kaldı.
- **Aileler arasında büyük fark yok.** Özette .NET %12,5, Python %12,5, Node.js %9,4, Java %6,2. Örneklem küçük (aile başına 32 açık doküman).
- **Dolaylı dokümanlarda** ham metindeki %25, Node.js projelerinin ipuçlarında geçen "TypeScript" kelimesinden geliyor (16/64); diğer ailelerin dil ve çatı adları bu dokümanlarda hiç yok. Parçalarda ve özette bu oran sıfıra düştü.
- **Embedding de yardımcı olmuyor.** E5 dokümanın yalnız ilk 512 token'ını görüyor; Teknik Mimari bölümü bu sınırın dışında kalıyor. Tokenizer `.NET`'i `▁ . NET`, `C#`'ı `▁C #`, `Node.js`'i `▁No de . js` olarak bölüyor. Terimlerin E5 benzerlikleri sıkışık: C# ~ .NET 0,971, C# ~ Java 0,926, C# ~ PostgreSQL 0,889. Teknolojiler embedding uzayında birbirinden zor ayrılıyor.

**Kanıtlı form.** `gpt-oss-20b` dokümanın tamamını okuyup işlev, sektör (sabit 8'lik listeden) ve teknolojileri, her biri için metinden bir kanıt cümlesiyle doldurdu. Teknolojiler bir teknoloji ağacına (aile > dil > çatı) bağlandı.

| Ölçüm | Değer |
|---|---|
| Gerçek aile, verilen aileler arasında: açık dokümanlar | %97,7 |
| Gerçek aile, verilen aileler arasında: dolaylı dokümanlar | %96,9 |
| Sektör doğru | %88,0 |
| Ağaca bağlanamayan teknoloji değeri | %6,9 |
| Kanıt cümlesi metinde birebir geçiyor: işlev / sektör / teknoloji | %89,6 / %92,2 / %72,6 |

Form, RAG özetinin %10'da kaldığı teknoloji bilgisini neredeyse her dokümanda yakaladı; adı hiç geçmeyen projelerde bile aileyi ipuçlarından (ör. ORM ya da paket yöneticisi adı) doğru çıkardı. Kanıt cümleleri ise her zaman birebir değil: model teknoloji kanıtlarının dörtte birini kendi kelimeleriyle yazdı. Kanıtın metinde geçip geçmediği kodla denetlenmelidir. Bu doğruluk ölçüsü gevşektir: gerçek aile, modelin verdiği aileler arasındaysa doğru sayıldı. Model yalnız bir aile verme oranı açık dokümanlarda %19,5, dolaylı dokümanlarda %46,9; kalan dokümanlarda gerçek aileyle birlikte başka aileler de yazdı. Eşleştirmede bu fazladan aileler yanlış eşlere yol açabilir.

**HippoRAG grafı.** OpenIE ile 2.926 düğüm, 6.745 triple kenarı ve 759 eş anlam kenarı çıktı. Düğümlerin %76,6'sı tek bir belgede geçiyor. Bu, iki projeyi graf üzerinden bağlayacak ortak düğümlerin az olduğu anlamına geliyor ve 6.3-6.4'teki zayıflığın bir nedeni olabilir. Bu bir yapı gözlemidir; HippoRAG'in bu sette eşleştirme başarısı ölçülmedi (aşağıya bakın).

**Ölçülemeyenler.** Plan, aynı 192 projede mevcut sistemi, HippoRAG'i, HippoRAG 2 benzeri bir sürümü ve form + ağaç + LLM sıralamayı nDCG@10 ile karşılaştırmak ve HippoRAG'in hatasının yanlış proje getirmek mi yoksa doğruyu kaçırmak mı olduğunu ilk 10'un içeriğine bakarak teşhis etmekti. LLM sıralama T1 ve T2'de 192/192, T3'te 34/192 sorgu için tamamlandı; ardından Colab çalışma zamanı koptu ve önbellek, sonuçlar yazdırılmadan silindi. Bütçe yeniden koşuya yetmedi. Bu karşılaştırma için kod hazır ve sahte veriyle sınandı (`04_proje_eslestirme_terim_kaybi.ipynb`); önbellek artık Google Drive'a yazılıyor.

## 7. Tartışma

**Neden instruction yetmiyor?** Instruction, vektörün neyi vurgulayacağını yönlendirir, ama sonuç yine tek bir sayıdır. Teknik terimlerin baskın olduğu metinlerde bu yönlendirme zayıf kalıyor olabilir. Alan bilgisini açıkça metne yazmak veya ayrı puanlamak daha güçlü bir sinyal veriyor.

**Neden graf beklenenden zayıf?** Graf yöntemleri, kavramların metinler arasında aynı adla geçtiğini varsayar. Serbest metin çıkarımında bu varsayım bozuluyor. Ama 6.4'teki deneyler, sorunun yalnız ad dağınıklığı olmadığını gösteriyor. Sektör sabit bir listeden seçtirildiğinde ve yürüyüş ayarlandığında da, yürüyüş alan puanının üstüne bir şey eklemedi. Bunun olası nedeni şu: alan, bir metnin doğrudan çıkarılabilen tek bir özelliği. İki metnin bu özelliğini doğrudan karşılaştırmak, aynı bilgiyi çok adımlı bir yürüyüşle dolaylı yoldan toplamaktan hem daha basit hem daha keskin. Yürüyüşün eklediği şey, diğer düğümler üzerinden gelen dolaylı bağlar, ve bunlar (özellikle teknik düğümleri) tuzakları da bağlıyor.

**HippoRAG için ne söylenebilir?** Bu çalışma HippoRAG'in genel olarak yanlış olduğunu göstermez. HippoRAG soru-cevap için ve çok adımlı ilişkileri bulmak için tasarlandı. Buradaki uygulama ise iki metnin yürüyüş dağılımını karşılaştıran bir uyarlama. Söylenebilecek olan şu: **alan, metinden doğrudan ya da kısmen gizli hâlde çıkarılabildiğinde, HippoRAG tarzı Personalized PageRank yürüyüşü, çıkarılan alanı ayrı bir puan veya kapı olarak kullanmaya ek bir iyileşme sağlamadı.** Parametreler çapraz doğrulamayla ayarlandığında ve sektör adları sabit bir listeye bağlandığında da bu sonuç değişmedi. Graf yöntemleri, alanın yalnız dış bilgiden (örneğin bir kurum adından ve o kurumun sektöründen) anlaşılabildiği durumlarda hâlâ işe yarayabilir. Bu durum burada sınanmadı.

**Proje dokümanlarında teknoloji neden kayboluyor?** 6.7'deki ölçüm, kaybın özetleyicide değil, RAG'in hangi parçaları getirdiğinde olduğunu gösteriyor. Genel bir sorgu, projenin amacını anlatan parçaları getiriyor; teknolojinin yazdığı bölüm geride kalıyor. Bu yüzden özet modelini büyütmek ya da özet istemini değiştirmek sorunu çözmez. Ya her alan için ayrı sorguyla parça getirilmeli (bu varyant sınanmadı) ya da form çıkarımında olduğu gibi dokümanın tamamı okunmalı. Teknolojiyi embedding'e bırakmak da zayıf, çünkü E5 teknoloji adlarını birbirinden az ayırıyor ve uzun dokümanın yalnız başını görüyor. Teknoloji bir alan olarak ayrıca çıkarılıp ağaç üzerinden karşılaştırılmalı.

**Pratik öneri**

| İhtiyaç | Seçim |
|---|---|
| En az değişiklikle iyileştirme | Alanı metne yazıp embedding'i yeniden almak |
| En iyi denge | Sektörü sabit listeden seçtirip alan puanı eklemek |
| Yanlış alan kabul edilemez | Alan kapısı |
| Sonucun açıklanabilmesi | Sabit listeden seçilmiş sektör: "ikisi de aynı sektörde" |
| Graf kurmak gerekiyorsa | Yalnız sektör düğümleri, sabit listeden; teknik düğümlerini dışarıda bırakmak |
| Uzun proje dokümanında teknolojiyi korumak | Dokümanın tamamından kanıtlı form çıkarıp teknolojiyi ağaca bağlamak; RAG özetine güvenmemek |

**Maliyet.** 815 metinden bilgi çıkarma 0,094 $ tuttu, yani metin başına yaklaşık 0,0001 $. Yeni bir metin tek LLM çağrısı ister, eşleme sırasında LLM çalışmaz.

## 8. Sınırlar

- **Etiketler otomatik ve gürültülü.** Alan puanından sonra kalan tuzaklardan incelenen 6 örneğin 3'ünde dil modeli iki metne aynı ya da çok yakın alanı yazmıştı. Gerçek hata oranı raporlanandan düşük olabilir.
- **Tek metin türü.** Metinler İngilizce, yapay zekâ ağırlıklı makale özetleridir. Başka dil ve türlerde doğrulanmalıdır.
- **Alan-işlev eşlemesi elle yapıldı.** Farklı bir eşleme sonuçları değiştirebilir.
- **Sonradan eklenen analizler.** † işaretli satırlar ilk sonuçlardan sonra denendi. Birleşik sektör düğümünün ağırlığı ayarlanmadı, 1 olarak sabitlendi. 6.4'teki güçlü maske koşulu, zayıf maskenin alanı yeterince gizlemediği görüldükten sonra eklendi.
- **Maske kaba bir araç.** Güçlü maske alana dair olmayan bazı kelimeleri de siliyor. Bu yüzden o koşulda tabandaki gerçek eş oranı %29,9'dan %8,9'a düşüyor. Alanı yalnız dolaylı anlaşılan metinler için yaklaşık bir test; gerçek kurum adı ve müşteri bağlamıyla yapılmış bir test değil.
- **Graf uyarlaması.** Yürüyüş, HippoRAG'in resmî uygulaması değil, iki metnin PPR dağılımını karşılaştıran bir uyarlamadır.
- **Dış bilgi yok.** Alanı yalnız bir kurum adından anlaşılan metinler bu sette sınanmadı.
- **6.7 sentetik ve yarım.** Proje dokümanları bir LLM'e yazdırıldı; gerçek dokümanlardan daha düzenli olabilirler. Doküman üretiminde iki Gemini modeli kullanıldı (12 doküman Flash, kalanı Flash-Lite). Eşleştirme karşılaştırması ve HippoRAG hata teşhisi önbellek kaybı ve bütçe yüzünden tamamlanamadı. Sentetik set depoda yok.
- **Tek model, tek koşu.** Bir embedding modeli ve bir dil modeli kullanıldı. Çok sayıda yöntem karşılaştırıldığı için küçük farklar temkinli okunmalıdır.

## 9. Sonuç

Tek vektörlü embedding, aynı işlevi gören farklı alanlardaki metinleri düzenli olarak karıştırıyor. Bu hata instruction ile giderilemedi, ama ayrıca çıkarılan alan bilgisiyle belirgin biçimde azaldı: metne yazıldığında yaklaşık üçte bir, eleme kuralı olarak kullanıldığında yarı yarıya. Graf aynı bilgiyi ancak düğüm adları standartlaştırıldığında verimli kullanabildi. Yürüyüş ayarlandığında, sektör sabit bir listeden seçtirildiğinde ve alan ipuçları metinden silindiğinde de graf yürüyüşü, alanı doğrudan puanlamanın önüne geçmedi. Bu kurulumda alan bilgisi için grafa gerek yok; asıl kazanç, alanı tutarlı biçimde çıkarıp doğrudan karşılaştırmaktan geliyor. Uzun proje dokümanlarında da aynı ilke geçerli: teknoloji bilgisi RAG'in getirdiği parçalarda büyük ölçüde kayboluyor (%100'den %12,5'e), dokümanın tamamından çıkarılan kanıtlı form ise gerçek teknoloji ailesini dokümanların %97'sinde yakalıyor (bir kısmında başka ailelerle birlikte).

**Gelecek çalışmalar:** 6.7'deki eşleştirme karşılaştırmasını ve HippoRAG hata teşhisini tamamlamak, alan bazlı RAG sorgusunu (her alan için ayrı sorgu) sınamak, sonuçları gerçek proje dokümanları ve mentor etiketleriyle doğrulamak, sabit listeyi bir sektör ağacına genişletmek, insan etiketli bir tuzak seti kurmak, alanın yalnız kurum adından anlaşıldığı bir set kurup graf yöntemlerini orada sınamak, başka dil ve embedding modelleriyle tekrarlamak.

## 10. Yeniden üretme

```
02_ayni_islev_farkli_alan.ipynb      Ana deney
02_ayni_islev_farkli_alan.csv        Ana deneyin sonuçları
03_graf_yuruyusu_testleri.ipynb      Ana deney + 6.4'teki graf deneyleri
03_graf_yuruyusu_testleri.csv        6.4'ün sonuçları
04_proje_eslestirme_terim_kaybi.ipynb  6.7: Türkçe proje dokümanlarında terim kaybı ve form
04_proje_eslestirme_terim_kaybi.csv    6.7'nin ölçülen sonuçları
01_oyun_benzerligi_sdr.ipynb         Ön deney (bkz. Ek)
01_oyun_benzerligi.csv               Ön deneyin sonuçları
RAPOR.md                             Kısa rapor
requirements.txt                     Python paketleri
```

1. Notebook'u Google Colab'de aç, çalışma zamanını **T4 GPU** yap.
2. Colab'in Gizli Anahtarlar bölümüne `OPENROUTER_API_KEY` ekle ve notebook erişimini aç. 04 notebook'u ayrıca `GEMINI_API_KEY` ister ve önbelleği Google Drive'a yazar. Anahtarı koda yazma.
3. Hücreleri sırayla çalıştır. Veri otomatik iner, LLM harcaması `LIMIT_USD` ile sınırlanır. `03_graf_yuruyusu_testleri.ipynb` T4'te yaklaşık 30 dakika sürer ve yaklaşık 1 $ tutar.

| Ayar | Değer |
|---|---|
| Embedding | `intfloat/multilingual-e5-large-instruct` (en fazla 512 token) |
| Dil modeli | `openai/gpt-oss-20b`, Groq, OpenRouter üzerinden |
| Rastgelelik tohumu | 42 |
| Denenen $w$ değerleri | 0, 0,1, 0,25, 0,5, 0,75, 1, 1,5, 2, 3 |
| Seçilen değerler | alan 0,5, alan kapısı 1,5, BM25 0,25, triple 0,1, yürüyüş 0,1 |

`02_ayni_islev_farkli_alan.csv` ve 6.1-6.3'teki sayılar notebook'un ilk sürümünden alındı. 03 notebook'u 31 Aralık 2026'da Colab'de T4 ile gerçek veriyle baştan sona çalıştırıldı; 6.4'teki sayılar bu koşudandır ve ana deneyin sonuçlarını onda bir puan düzeyinde farkla yeniden üretti. Dil modeli çıktısı değişebildiği için küçük farklar beklenir. Veri bu depoda yer almaz.

## 11. Kaynaklar

1. Ostendorff, M., Blume, T., Ruas, T., Gipp, B., Rehm, G. (2022). [Specialized Document Embeddings for Aspect-based Similarity of Research Papers](https://arxiv.org/abs/2203.14541). JCDL.
2. Mysore, S., O'Gorman, T., McCallum, A., Zamani, H. (2021). [CSFCube: A Test Collection of Computer Science Research Articles for Faceted Query by Example](https://arxiv.org/abs/2103.12906). NeurIPS Datasets and Benchmarks.
3. Deshpande, A. vd. (2023). [C-STS: Conditional Semantic Textual Similarity](https://arxiv.org/abs/2305.15093). EMNLP.
4. Ethayarajh, K. (2019). [How Contextual are Contextualized Word Representations?](https://arxiv.org/abs/1909.00512)
5. [multilingual-e5-large-instruct](https://huggingface.co/intfloat/multilingual-e5-large-instruct), model sayfası.
6. Edge, D. vd. (2024). [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130).
7. Jiménez Gutiérrez, B. vd. (2024). [HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models](https://arxiv.org/abs/2405.14831). NeurIPS.
8. Jiménez Gutiérrez, B. vd. (2025). [From RAG to Memory: Non-Parametric Continual Learning for Large Language Models](https://arxiv.org/abs/2502.14802). ICML.
9. Ramage, D., Rafferty, A. N., Manning, C. D. (2009). [Random Walks for Text Semantic Similarity](https://aclanthology.org/W09-3204.pdf). ACL-IJCNLP Workshop on Graph-based Methods for NLP.
10. [Papers with Code arşivi](https://huggingface.co/datasets/pwc-archive/papers-with-abstracts), CC BY-SA 4.0.
11. Ginzburg, D. vd. (2021). [Self-Supervised Document Similarity Ranking via Contextualized Language Models and Hierarchical Inference](https://arxiv.org/abs/2106.01186). Findings of ACL.

## Ek: ön deney, video oyunu benzerliği

Ana deneyden önce aynı yöntemler Microsoft SDR video oyunu setinde [11] denendi: 90 sorgu, uzman etiketli 800 benzer, 2.000 aday. Bütün metinler aynı alandan (oyun) olduğu için bu deney alan karışmasını **ölçmez**.

*Zor Recall@10*, adında sorguyla ortak kelime olmayan doğruların ilk 10'da bulunma oranıdır (800 etiketin 616'sı).

| Yöntem | nDCG@10 | Zor Recall@10 |
|---|---|---|
| BM25 | 0,413 | 0,232 |
| E5, instruction yok | 0,418 | 0,227 |
| E5, genel instruction, tek taraf | 0,444 | 0,247 |
| E5, genel instruction, iki taraf | 0,487 | 0,283 |
| **E5, işe özel instruction, iki taraf (taban)** | **0,534** | **0,333** |
| Taban + BM25 | 0,541 | 0,363 |
| Taban + triple ortaklığı | 0,543 | 0,362 |
| Taban + yürüyüş | 0,534 | 0,359 |
| Yalnız triple ortaklığı | 0,334 | 0,153 |
| Yalnız yürüyüş | 0,311 | 0,146 |

- **En büyük kazanç instruction kullanımından geldi.** İki tarafa eklemek +0,042 [+0,023, +0,062], işe göre yazmak +0,048 [+0,028, +0,067] nDCG getirdi. Aynı etki ana deneyde çok daha küçüktü.
- **Etiketler eksik.** Tabanın ilk 10 sonucunun %60'ı, yalnız triple ve yalnız yürüyüşünkilerin %76 ve %78'i etiketsizdi. Etiketsiz sonuçlar yanlış sayıldığı için graf yöntemlerinin puanı olduğundan düşük olabilir.
