# 🚦 Akıllı Trafik Işığı Kontrol Sistemi (DQN)

![Traffic Simulation Banner](training_results.png)

Bu proje, bir 4-yollu kavşaktaki trafik ışıklarının optimizasyonunu sağlamak için **Derin Pekiştirmeli Öğrenme (Deep Reinforcement Learning)** tekniklerinden olan **Double + Dueling Deep Q-Network (DQN)** mimarisini kullanır. 

Proje, gereksiz beklemeleri minimize etmeyi, trafik akışını maksimize etmeyi ve araç kuyruklarını azaltmayı hedefler. Gerçek zamanlı eğitim istatistiklerini ve kavşak simülasyonunu sunan özel bir **PyQt5 arayüzü (GUI)** içerir.

## ✨ Özellikler

- **Dueling DQN Mimarisi:** Durum (state) değeri ile aksiyon (action) avantajını ayrı ayrı öğrenerek daha stabil bir eğitim sağlar.
- **Prioritized Experience Replay:** TD hatası yüksek olan (öğrenilecek daha fazla şey olan) deneyimlere öncelik vererek öğrenmeyi hızlandırır.
- **Gerçek Zamanlı Simülasyon:** PyQt5 tabanlı GUI ile kavşaktaki araçların, trafik ışıklarının ve kuyrukların canlı görselleştirilmesi.
- **Canlı İstatistikler:** O anki ödül (reward), geçen araç sayısı, kayıp (loss) ve toplam bekleme süresi gibi istatistiklerin takibi.
- **Eğitim Modları:** 
  - *İnsan Hızında (Human Mode):* Simülasyonu görsel olarak izleyerek yavaş eğitim.
  - *Hızlı (Fast Mode):* Görselleştirmeyi sınırlandırarak hızlı eğitim yapma imkanı.

## 🛠 Kurulum

Projenin çalışması için Python 3.8 veya üzeri bir sürüm önerilmektedir. Gerekli kütüphaneleri yüklemek için aşağıdaki adımları takip edebilirsiniz:

1. Depoyu klonlayın veya indirin:
   ```bash
   git clone <repo-url>
   cd proje-klasoru
   ```

2. Gerekli bağımlılıkları yükleyin:
   ```bash
   pip install -r requirements.txt
   ```
   *(Eğer `requirements.txt` ile yükleme başarısız olursa manuel olarak `numpy`, `matplotlib`, `torch`, `PyQt5` yükleyebilirsiniz.)*

## 🚀 Kullanım

Projeyi başlatmak için `calistir.bat` dosyasını kullanabilir veya terminalden doğrudan Python dosyasını çalıştırabilirsiniz:

### Windows İçin (Batch Dosyası)
Çift tıklayarak veya komut satırından:
```cmd
calistir.bat
```

### Terminalden (Tüm Platformlar)
```bash
python main.py
```

Uygulama açıldığında:
1. Sağ panelden **"Fast Mode"** veya **"Human Mode"** seçimi yapabilirsiniz.
2. **"Eğitimi Başlat"** butonu ile DQN ajanının eğitimini başlatabilirsiniz.
3. Model eğitildikçe sol taraftaki kavşak animasyonunda ışıkların araç yoğunluğuna göre nasıl değiştiğini gözlemleyebilirsiniz.

## 🧠 Ortam ve Ödül (Reward) Yapısı

- **State (Durum):** 9 boyutlu bir vektör. N, S, E, W yönlerindeki kuyruk uzunlukları, aktif fazın one-hot gösterimi ve mevcut faz süresinden oluşur.
- **Action (Eylem):** 4 farklı trafik fazından (Kuzey-Güney Düz, Doğu-Batı Düz, vb.) birini seçmek.
- **Reward (Ödül):** Bekleyen toplam araç sayısıyla orantılı bir ceza (negatif ödül), yeşil ışıkta geçen araç sayısına bağlı pozitif ödül ve gereksiz faz değişikliklerini cezalandıran küçük bir eksi puanın toplamıdır.

## 📝 Yazar
**Arif Zahid Yüksel** (232701109)

---
*Bu proje, üniversite pekiştirmeli öğrenme dersi kapsamında geliştirilmiştir.*
