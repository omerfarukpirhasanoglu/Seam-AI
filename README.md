# Seam AI (pytorch tabanlı NLP projem)

RAG pipeline'ları için anlamsal metin bölümleme modeli.

Geliştirdiğim bu NLP modeli; RAG için hazırlanan hem İngilizce hem Türkçe dokümanların chunking problemini dokümanı anlamsal bölümlere ayırarak çözen, böylece RAG'dan maximum verim alınmasını sağlayan bir NLP modelidir. Model, cümle bazında konunun değiştiği yeri tespit edebiliyor. Ayrıca RAG işlemine doğrudan girebilecek şekilde embedding uygulanmış JSON formatında çıktı alıyorsunuz.

Mimarisi; mE5-small base encoderin üzerine kendi kurduğum özel bir Cross-Sentence Attention mekanizmalı Transformer bloğundan oluşuyor. Bu sayede klasik bir bi-LSTM yapısına göre çok daha esnek şekilde dokümanı tarayabiliyor, ayrıca max_sents=20 değeri ile Transformerin ilgilendiği kısım sınırlandırılıyor ve bu pencerede anlam kopukluğu aranıyor. Bu hem birden fazla boundary bulmak için yeterli bir pencere büyüklüğü sağlıyor, hem de Transformer mimarisinin ciddi dezavantajı olan O(N²) şeklindeki çılgın time complexity derdine de deva oluyor.

Modeli denemek için tıklayın: [pirhasanoglu.com](https://pirhasanoglu.com)

![Architecture](SeamFlowchart.png)
---

## Mimari

```
Ham Metin
    ↓ NLTK cümle bölme
Cümle Dizisi
    ↓ mE5-small Encoder  (cümle içi anlam)
    ↓ Mean Pooling        (384 boyut)
    ↓ Cross-Sentence Attention  (2 katman, 4 head)
    ↓ Komşu çift concat   (768 boyut)
    ↓ Boundary Classifier
Chunk Sınırları
```

**mE5-small** (`intfloat/multilingual-e5-small`) her cümlenin kendi içindeki anlamını encode eder.

**Cross-Sentence Attention** cümleler arası ilişkiyi modelleyen özel bir transformer bloğudur. Her cümle diğer tüm cümleleri görür, sıralı bağımlılık yoktur.

**Boundary Classifier** komşu iki cümle arasında anlamsal geçiş olup olmadığını tahmin eder.

---

## Özellikler

- **Çok dilli** : Türkçe ve İngilizce aynı modelle desteklenir
- **Uzun doküman desteği** : Sliding window inference ile sınırsız uzunlukta metin işler
- **Ayarlanabilir hassasiyet** : `threshold` parametresiyle chunk granülaritesi kontrol edilir
- **Production-ready** : PyTorch `.pt` formatında

---

## Veri

| Kaynak | Dil | Makale |
|---|---|---|
| Wikipedia | EN | ~15K |
| Wikipedia | TR | ~5K |
| **Toplam segment** | | **~78K** |

Boundary oranı: **%8.3** — Wikipedia bölüm geçişlerinden organik olarak üretildi.

**Veri pipeline'ındaki kritik kararlar:**

- Etiketleme `pair_labels` bazlı: her `(cümle_i, cümle_i+1)` çifti bağımsız olarak etiketlendi. "Son cümle = boundary" yaklaşımı terk edildi; model pozisyon değil anlam öğreniyor.
- Disambiguation, stub, liste ve kategori sayfaları agresif filtrelerle elendi.
- Sliding window stride=15 ile pencere örtüşmesi minimize edildi.
- Bölüm başına minimum 2 cümle ve 200 karakter şartı; tek cümlelik bölümler boundary kaynağı olarak kullanılmıyor.
- Her pencerede boundary oranı %50'yi geçiyorsa pencere gürültülü sayılıp atlandı.

---

## Eğitim

İki fazlı eğitim stratejisi uygulandı:

| Parametre | Faz 1 | Faz 2 |
|---|---|---|
| Encoder | Donduruldu | Açıldı |
| Head LR | 1e-4 | 2e-5 |
| Encoder LR | — | 5e-6 |
| Batch size | 1024 | 96 |
| Max epoch | 5 | 15 |
| Optimizer | AdamW | AdamW |
| Scheduler | ReduceLROnPlateau | ReduceLROnPlateau |
| Loss | Focal Loss (γ=2.0, pos_weight=7.0) | ← aynı |

**Faz 1:** Encoder donukken sadece Cross-Sentence Attention ve classifier veriye aşina oluyor. mE5'in pretrained ağırlıkları korunuyor.

**Faz 2:** Encoder açılıyor, tüm model birlikte ince ayar alıyor. ReduceLROnPlateau plateau'da LR'yi otomatik yarıya indiriyor.

**Loss tasarımı:** BCEWithLogitsLoss yerine Focal Loss tercih edildi. %8 boundary oranıyla modelin gördüğü örneklerin %92'si negatif; focal loss kolay negatiflerin ağırlığını `(1-p)^γ` ile düşürüp modeli zor boundary örneklerine odaklıyor. pos_weight ile birlikte dengesizlik çift katlı telafi ediliyor.

**Sonuçlar:**

 Akademik literatürde Wikipedia bölüm geçişleri üzerinde eğitilmiş modeller çok güçlü encoderlere rağmen genellikle **F1=0.55-0.65** bandında.
 yaklaşık **%8** lik orandaki boundaryleri tespit etme görevi için hiç fena sayılmayacak sonuçlar olduğunu önden söyleyeyim. 
 Eğer bu görevde model rastgele seçimler yaparak boundary arasaydı **F1= 0.08** olurdu.

| Metrik | Değer |
|---|---|
| Val F1 | 0.4860 |
| Precision | 0.4803 |
| Recall | 0.4919 |
| Threshold | 0.60 |

---

## Kurulum

```bash
git clone https://github.com/omerfarukpirhasanoglu/SeamAI
pip install -r requirements.txt
```

PyTorch `.pt` formatındaki model dosyasının proje kök dizininde olmasına dikkat edin:

```
smart_chunker.pt
```

---

## Teknolojiler

`PyTorch` `HuggingFace Transformers` `mE5-Small` `Cross-Sentence Attention: Custom Transformer`
