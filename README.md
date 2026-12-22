# 🚤 Sesli ve Transformer Tabanlı Otonom Deniz Aracı Asistanı

Doğal Dil İşleme (NLP) dersi dönem projesi kapsamında geliştirilen bu sistem; otonom bir deniz aracını doğal Türkçe sesli komutlarla kontrol etmek ve simülasyon ortamında test etmek için tasarlanmıştır.

## 🚀 Özellikler ve Yöntem
* **Sesli Komut Algılama:** Mikrofondan alınan Türkçe ses verisini `SpeechRecognition` ve `sounddevice` ile metne dönüştürür.
* **NLP Karşılaştırmalı Sınıflandırma:** Gelen komutları hem klasik **TF-IDF + Kosinüs Benzerliği** (`scikit-learn`) başlangıç yöntemiyle hem de **Transformer** (`PyTorch` ve `Transformers`) tabanlı anlamsal benzerlik modeliyle analiz eder.
* **Doğal Sesli Geri Bildirim:** `edge-tts` modülü aracılığıyla kullanıcıya Türkçe sesli yanıt üretir.
* **Donanım ve Otomatik Simülasyon Modu:** Seri port (`pyserial`) üzerinden mikrodenetleyiciye (ESP32 / Arduino) komut iletir; bağlı bir cihaz bulunmadığında otomatik olarak **NLP Simülasyon Modu**nda çalışır.

## 📊 Veri Kaynağı ve Gizlilik Beyanı
* Bu projede kişisel veya telif hakkıyla korunan hiçbir özel veri kümesi kullanılmamıştır.
* Komut sınıflandırma için kullanılan Türkçe deniz aracı navigasyon ifadeleri (`ileri`, `geri`, `sağa dön`, `sola dön`, `dur` vb.) proje kapsamında sentetik olarak oluşturulmuş olup doğrudan `main.py` kaynak kodu içerisinde yer almaktadır.
* Dil modeli ağırlıkları çalışma anında Hugging Face Hub üzerinden açık kaynak erişim yoluyla otomatik olarak çekilmektedir.

## 📦 Gerekli Bağımlılıklar
Projenin çalışması için Python 3.9+ ve `requirements.txt` dosyasında listelenen kütüphaneler gereklidir:
* `edge-tts`, `numpy`, `scipy`, `pyserial`, `scikit-learn`, `sounddevice`, `soundfile`, `SpeechRecognition`, `torch`, `transformers`

## 🛠️ Kurulum ve Çalıştırma Adımları

1. **Depoyu bilgisayarınıza klonlayın:**
   ```bash
   git clone https://github.com
   cd otonom-deniz-asistani
   ```

2. **Sanal ortam oluşturun ve etkinleştirin (Önerilen):**
   ```bash
   python -m venv .venv
   # Windows için:
   .venv\Scripts\activate
   ```

3. **Gerekli bağımlılıkları yükleyin:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Uygulamayı çalıştırın:**
   ```bash
   python main.py
   ```
   *(Not: Mikrofon ve çevrimiçi ses servisleri için internet bağlantısı gereklidir. Seri portta donanım bağlı değilse program doğrudan simülasyon modunda başlar.)*
