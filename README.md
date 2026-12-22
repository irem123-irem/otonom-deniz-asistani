# 🚤 Sesli ve Transformer Tabanlı Otonom Deniz Aracı Asistanı

Doğal Dil İşleme (NLP) dersi dönem projesi kapsamında geliştirilen bu sistem; otonom bir deniz aracını doğal Türkçe sesli komutlarla kontrol etmek ve simülasyon ortamında test etmek için tasarlanmış Python tabanlı bir yapay zeka asistanıdır.

## 🚀 Özellikler ve Yöntem
* **Sesli Komut Algılama:** Mikrofondan alınan Türkçe ses verisini `SpeechRecognition` ve `sounddevice` modülleriyle yüksek doğrulukla metne dönüştürür.
* **NLP Karşılaştırmalı Sınıflandırma:** Gelen komutları hem klasik **TF-IDF + Kosinüs Benzerliği** (`scikit-learn`) başlangıç yöntemiyle hem de **Transformer (Self-Attention)** (`PyTorch` ve `Transformers`) tabanlı anlamsal benzerlik modeliyle analiz ederek en uygun kontrol eylemine eşler.
* **Doğal Sesli Geri Bildirim:** `edge-tts` modülü aracılığıyla operatöre doğal Türkçe sesli yanıt üretir.
* **Donanım ve Otomatik Simülasyon Modu:** USB seri port (`pyserial`) üzerinden mikrodenetleyiciye (ESP32 / Arduino) komut iletir; bağlı bir COM portu bulunmadığında otomatik olarak **NLP Simülasyon Modu**nda çalışır.

## 📊 Veri Kaynağı ve Gizlilik Beyanı
* Bu projede kişisel veya telif hakkıyla korunan hiçbir özel veri kümesi kullanılmamıştır.
* Komut sınıflandırma için kullanılan Türkçe deniz aracı navigasyon ifadeleri (`ileri`, `geri`, `sağa dön`, `sola dön`, `dur` vb.) proje kapsamında sentetik olarak oluşturulmuş olup doğrudan `main.py` kaynak kodu içerisinde yer almaktadır.
* Dil modeli ağırlıkları çalışma anında Hugging Face Hub üzerinden açık kaynak erişim yoluyla otomatik olarak çekilmektedir.

## 📦 Gerekli Bağımlılıklar
Projenin çalışması için **Python 3.9 - 3.11** arası bir sürüm ve `requirements.txt` dosyasında listelenen kütüphaneler gereklidir:
* `edge-tts`, `numpy`, `scipy`, `pyserial`, `scikit-learn`, `sounddevice`, `soundfile`, `SpeechRecognition`, `torch`, `transformers`

## 🛠️ Kurulum ve Çalıştırma Adımları

1. **Projeyi bilgisayarınıza klonlayın:**
   ```bash
   git clone https://github.com
   cd otonom-deniz-asistani
   ```

2. **Sanal ortam (Virtual Environment) oluşturun ve etkinleştirin (Önerilen):**
   ```bash
   python -m venv .venv
   # Windows için:
   .venv\Scripts\activate
   ```

3. **pip aracını güncelleyin ve gerekli kütüphaneleri yükleyin:**
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Uygulamayı çalıştırın:**
   ```bash
   python main.py
   ```
   *(Not: Mikrofon ve çevrimiçi ses servisleri için internet bağlantısı gereklidir. Seri portta donanım bağlı değilse program doğrudan simülasyon modunda başlar.)*

---

## ⚠️ Olası Kurulum Hataları ve Çözümleri (Troubleshooting)

Kurulum veya çalıştırma sırasında hata alırsanız aşağıdaki adımları uygulayabilirsiniz:

* **1. `PyTorch` veya `Transformers` Yükleme Hatası Alınırsa:**
  `requirements.txt` toplu kurulumda zaman aşımına uğrarsa kütüphaneleri tek tek yükleyin:
  ```bash
  pip install torch transformers scikit-learn numpy scipy
  pip install edge-tts SpeechRecognition sounddevice soundfile pyserial
  ```

* **2. Mikrofon / Ses Kütüphanesi (`PyAudio` veya `sounddevice`) Hatası Alınırsa:**
  Windows ortamında `SpeechRecognition` mikrofon erişimi için ek olarak `PyAudio` gerektiriyorsa şu komutla kurun:
  ```bash
  pip install pyaudio
  ```
  *(Ayrıca Windows **Ayarlar > Gizlilik ve Güvenlik > Mikrofon** bölümünden masaüstü uygulamalarının mikrofon erişimine izin verildiğinden emin olun.)*

* **3. `COM Port / SerialException` (Donanım Bağlı Değil) Uyarısı:**
  Bilgisayara fiziksel bir ESP32/Arduino bağlı değilse seri port hatası vermemesi için sistem otomatik olarak **NLP Simülasyon Modu**na geçer. Donanım kullanıyorsanız Aygıt Yöneticisi'nden doğru `COM` port numarasını kontrol edin.

* **4. İnternet Bağlantısı Gereksinimi:**
  Google konuşma tanıma (`SpeechRecognition`) ve Microsoft Edge seslendirme (`edge-tts`) servislerinin çalışabilmesi ve ilk çalıştırmada Hugging Face model dosyalarının indirilebilmesi için aktif internet bağlantısı gereklidir.
