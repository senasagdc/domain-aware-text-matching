# Aynı işlev, farklı alan: metin eşlemede alan karışması

"Madencilikte optimizasyon" ile "yazılımda optimizasyon" projeleri embedding tabanlı aramada yakın çıkabilir, ama eşleşmemelidir. Bu depo, hatanın ne sıklıkta yapıldığını ve nasıl azaltılabileceğini ölçer.

## Ana sonuç

815 makale özeti, 11 alan, 15 işlev. *Tuzak*: aynı işlev, farklı alan. *Gerçek eş*: aynı alan, aynı işlev.

| Yöntem | İlk 10'da tuzak | İlk 10'da gerçek eş |
|---|---|---|
| BM25 | %18,2 | %21,8 |
| `multilingual-e5-large-instruct` (taban) | %14,1 | %29,9 |
| + HippoRAG tarzı graf yürüyüşü | %12,5 | %30,0 |
| + birleşik sektör düğümü | %9,7 | %30,5 |
| Alanı metne yazıp yeniden embedding | %9,0 | %29,5 |
| Alanı uymayanı eleme (alan kapısı) | %7,0 | %28,8 |

- Alan bilgisini LLM ile çıkarıp eşlemeye katmak tuzağı belirgin azaltıyor.
- Modele "farklı alanı eşleştirme" diye instruction vermek yetmiyor (%13,9).
- Ham graf zayıf kalıyor: değerlerin %88'i yalnız bir metinde geçiyor. Sektör adları birleştirilince düzeliyor.

Ayrıntılar, güven aralıkları ve sınırlar: [RAPOR.md](RAPOR.md)

## Dosyalar

| Yol | İçerik |
|---|---|
| `notebooks/02_ayni_islev_farkli_alan.ipynb` | **Ana deney.** Papers with Code makaleleri |
| `notebooks/01_oyun_benzerligi_sdr.ipynb` | Ön deney. Video oyunu benzerliği (Microsoft SDR) |
| `sonuclar/` | İki deneyin sonuç tabloları (CSV) |
| `RAPOR.md` | Ana deneyin raporu |

Ön deneyde bütün metinler aynı alandan olduğu için alan karışmasını ölçmez. Orada en büyük kazanç, işe özel instruction'ı iki tarafa da eklemekten geldi (nDCG@10: 0,444 → 0,534).

## Çalıştırma

1. Notebook'u Google Colab'de aç, çalışma zamanını **T4 GPU** yap.
2. Colab'in Gizli Anahtarlar bölümüne `OPENROUTER_API_KEY` ekle. Anahtarı koda yazma.
3. Hücreleri sırayla çalıştır. Harcama sınırı `LIMIT_USD` ile ayarlanır.

LLM: `openai/gpt-oss-20b` (Groq, OpenRouter üzerinden). Ölçülen maliyet: ana deney 0,09 $, ön deney 0,37 $.

`sonuclar/` klasöründeki sayılar bu notebook'ların ilk, dağınık sürümünden alındı. Notebook'lar sonradan aynı mantıkla düzenlendi. LLM çıktısı değişebildiği için yeniden çalıştırınca küçük farklar beklenir.

## Sınırlar

Etiketler otomatik ve bir kısmı hatalı. Metinler İngilizce ve yapay zekâ ağırlıklı. Alanı yalnız bir kurum adından anlaşılan metinler test edilmedi. Birleşik sektör düğümü ve "yalnız alan" sonuçları, ilk sonuçlar görüldükten sonra eklendi.

## Veri ve kaynaklar

- [Papers with Code arşivi](https://huggingface.co/datasets/pwc-archive/papers-with-abstracts), CC BY-SA 4.0
- [Microsoft SDR](https://github.com/microsoft/SDR), video oyunları ([Zenodo](https://zenodo.org/record/4812962))
- [Ostendorff vd. (2022)](https://arxiv.org/abs/2203.14541), [HippoRAG (2024)](https://arxiv.org/abs/2405.14831), [HippoRAG 2 (2025)](https://arxiv.org/abs/2502.14802)

Veri bu depoda yer almaz, notebook'lar indirir.
