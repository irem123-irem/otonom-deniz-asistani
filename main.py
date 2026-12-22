import asyncio
import io
import os
import tempfile
import time
import edge_tts
import numpy as np
import scipy.io.wavfile as wav
import serial
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import sounddevice as sd
import soundfile as sf
import speech_recognition as sr
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


# ==============================================================================
# 0. DOĞAL TÜRKÇE SESLİ KONUŞMA MODÜLÜ (EDGE-TTS + SOUNDDEVICE)
# ==============================================================================
async def _ses_uret(metin, dosya_yolu):
  # Türkçe doğal kadın sesi: tr-TR-EmelNeural (Erkek sesi için: tr-TR-AhmetNeural)
  iletisim = edge_tts.Communicate(metin, 'tr-TR-EmelNeural')
  await iletisim.save(dosya_yolu)


def asistan_konus(metin):
  print(f'[ASİSTAN SESİ]: "{metin}"')
  try:
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as gecici:
      gecici_yol = gecici.name

    asyncio.run(_ses_uret(metin, gecici_yol))

    veri, ornekleme = sf.read(gecici_yol)
    sd.play(veri, ornekleme)
    sd.wait()

    if os.path.exists(gecici_yol):
      os.remove(gecici_yol)
  except Exception as e:
    print(f'[SES ÇIKIŞ HATASI]: {e}')


# ==============================================================================
# 1. DEĞİŞKEN TANIMLAMA
# ==============================================================================
Harf1_unlu = 0
Harf2_unsuz = 0
Kelimeler = []
Tumceler = ''

yon_1 = 'sol'
yon_2 = 'sag'
yon_3 = 'geri'
yon_4 = 'ileri'

port = ['COM3', 'COM5', 'COM6']
Bluetooth_Pin = 9600

Harf1_unlu2 = ['a', 'e', 'ı', 'i', 'ü', 'u', 'ö', 'o']
Harf2_unsuz2 = [
    'b',
    'c',
    'ç',
    'd',
    'f',
    'g',
    'ğ',
    'h',
    'j',
    'k',
    'l',
    'm',
    'n',
    'p',
    'r',
    's',
    'ş',
    't',
    'v',
    'y',
    'z',
    'x',
    'w',
    'q',
]
Isaretler = [
    '.',
    ',',
    ';',
    ':',
    "'",
    '"',
    '!',
    '...',
    '/',
    '?',
    '&',
    '#',
    '*',
]

# 2. TÜRKÇE ÖZEL KARAKTER VEKTÖRLERİ
vektorler1 = ['ı', 'ü', 'ö']
vektorler2 = ['ğ', 'y', 'ş', 'ç']

# 3. TÜMCE KALIPLARI VE NİYET (INTENT) KORPUSU
tumce1 = [
    'sağa dön',
    'sağa döner misin',
    'sağa dönebilir misin',
    'sancak tarafına kır',
    'sağ yap',
]
tumce2 = [
    'sola dön',
    'sola döner misin',
    'sola dönebilir misin',
    'iskele tarafına kır',
    'sol yap',
]
tumce3 = [
    'ileri git',
    'ileri gidebilir misin',
    'ileri gider misin',
    'tam yol ileri',
    'düz devam et',
]
tumce4 = [
    'geri git',
    'geri gidebilir misin',
    'geri gider misin',
    'tornistan yap',
    'geriye çek',
]
tumce5 = ['dur', 'motorları durdur', 'bekle', 'olduğun yerde kal', 'stop et']
tumce6 = [
    'merhaba',
    'selam',
    'selamünaleyküm',
    'nasılsın',
    'kimsin',
    'kendini tanıt',
]

A = tumce1 + tumce2
B = tumce3 + tumce4

# ==============================================================================
# 2. TRANSFORMER MODELİ VE VEKTÖR UZAYI BAŞLATMA (DEEP NLP)
# ==============================================================================
print('[SİSTEM] Transformer modeli (Self-Attention Mimarisi) yükleniyor...')
MODEL_ADI = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
tokenizer = AutoTokenizer.from_pretrained(MODEL_ADI)
transformer_model = AutoModel.from_pretrained(MODEL_ADI)
transformer_model.eval()

# Niyet Haritası: (Arduino Kodu, Yön Adı, Örnek Cümleler, Sesli Cevap)
niyet_haritasi = {
    'SAG': ('R', yon_2, tumce1, 'Anlaşıldı kaptan, sancak tarafına dönülüyor.'),
    'SOL': ('L', yon_1, tumce2, 'Emredersiniz, iskele tarafına kırıyorum.'),
    'ILERI': (
        'F',
        yon_4,
        tumce3,
        'Tam yol ileri gidiliyor, engel sensörü aktif.',
    ),
    'GERI': ('B', yon_3, tumce4, 'Tornistan yapılıyor, geri manevra başladı.'),
    'DUR': ('S', 'dur', tumce5, 'Motorlar durduruldu, beklemedeyim.'),
    'SOHBET': (
        None,
        'sohbet',
        tumce6,
        'Merhaba kaptan! Ben otonom deniz aracı yapay zeka asistanıyım. Tüm'
        ' sistemler hazır, yön komutlarınızı bekliyorum.',
    ),
}

referans_cumleler = []
referans_etiketler = []
for etiket, (_, _, cumle_listesi, _) in niyet_haritasi.items():
  for c in cumle_listesi:
    referans_cumleler.append(c)
    referans_etiketler.append(etiket)


def mean_pooling(model_cikti, attention_mask):
  token_embeddings = model_cikti[0]
  input_mask_expanded = (
      attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
  )
  return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(
      input_mask_expanded.sum(1), min=1e-9
  )


def transformer_vektor_cikar(metin_listesi):
  encoded_input = tokenizer(
      metin_listesi, padding=True, truncation=True, return_tensors='pt'
  )
  with torch.no_grad():
    model_output = transformer_model(**encoded_input)
  cumle_embeddings = mean_pooling(model_output, encoded_input['attention_mask'])
  return F.normalize(cumle_embeddings, p=2, dim=1)


referans_tensorleri = transformer_vektor_cikar(referans_cumleler)

tfidf_vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4))
tfidf_matrisi = tfidf_vectorizer.fit_transform(referans_cumleler)

# ==============================================================================
# 3. BLUETOOTH / SERİ PORT BAĞLANTISI
# ==============================================================================
baglanti = None
for p in port:
  try:
    baglanti = serial.Serial(p, Bluetooth_Pin, timeout=1)
    time.sleep(2)
    print(f'[DONANIM] Bluetooth/Seri Bağlantı başarılı: {p}')
    break
  except Exception:
    continue

if baglanti is None:
  print(
      '[UYARI] COM portlarına ulaşılamadı, NLP Simülasyon modunda çalışılıyor.'
  )


# ==============================================================================
# 4. MORFOLOJİK, FONETİK VE N-GRAM ANALİZ MODÜLÜ
# ==============================================================================
def morfolojik_ve_fonetik_analiz(metin):
  global Harf1_unlu, Harf2_unsuz, Kelimeler
  Harf1_unlu = 0
  Harf2_unsuz = 0
  ozel_vektor_skoru = 0.0

  for harf in metin:
    if harf in Harf1_unlu2:
      Harf1_unlu += 1
      if harf in vektorler1:
        ozel_vektor_skoru += 1.25
    elif harf in Harf2_unsuz2:
      Harf2_unsuz += 1
      if harf in vektorler2:
        ozel_vektor_skoru += 1.50

  Kelimeler = metin.split()
  ekler = ('abilir', 'ebilir', 'misin', 'mısın', 'ecek', 'acak', 'yor', 'a', 'e')
  kokler = []
  for kelime in Kelimeler:
    kok = kelime
    for ek in ekler:
      if kok.endswith(ek) and len(kok) > len(ek) + 2:
        kok = kok[: -len(ek)]
        break
    kokler.append(kok)

  bigramlar = [
      f'{Kelimeler[i]} {Kelimeler[i+1]}' for i in range(len(Kelimeler) - 1)
  ]

  return {
      'unlu': Harf1_unlu,
      'unsuz': Harf2_unsuz,
      'vektor_skoru': round(ozel_vektor_skoru, 2),
      'kokler': kokler,
      'bigramlar': bigramlar,
  }


# ==============================================================================
# 5. SES TANIMA (8 SANİYE DİNLEME SÜRELİ SOUNDDEVICE SÜRÜMÜ)
# ==============================================================================
def sesi_metne_cevir():
  taniyici = sr.Recognizer()
  ornekleme_hizi = 16000
  kayit_suresi = 8

  try:
    print(f'\n[DİNLİYOR] {kayit_suresi} saniye boyunca tekneye komut verin...')
    ses_verisi = sd.rec(
        int(kayit_suresi * ornekleme_hizi),
        samplerate=ornekleme_hizi,
        channels=1,
        dtype='int16',
    )
    sd.wait()

    print('[İŞLENİYOR] Ses dalgası metne dönüştürülüyor...')
    wav_tampon = io.BytesIO()
    wav.write(wav_tampon, ornekleme_hizi, ses_verisi)
    wav_tampon.seek(0)

    with sr.AudioFile(wav_tampon) as kaynak:
      ses = taniyici.record(kaynak)
      metin = taniyici.recognize_google(ses, language='tr-TR')
      print(f"[ALGILANAN SES]: '{metin}'")
      return metin

  except sr.UnknownValueError:
    print('[HATA] Söylenen anlaşılamadı.')
    asistan_konus('Sizi tam duyamadım kaptan, komutu tekrar eder misiniz?')
    return None
  except Exception as e:
    print(f'[MİKROFON HATASI] ({e}) -> Klavye moduna geçiliyor.')
    return input('Komutu klavyeden yazın: ')


# ==============================================================================
# 6. HİBRİT NLP KARAR MEKANİZMASI
# ==============================================================================
def asistan_calistir(Tumceler):
  if not Tumceler:
    return

  Tumceler = Tumceler.replace('İ', 'i').replace('I', 'ı').lower()
  for isaret in Isaretler:
    Tumceler = Tumceler.replace(isaret, '')

  analiz = morfolojik_ve_fonetik_analiz(Tumceler)

  girdi_tensor = transformer_vektor_cikar([Tumceler])
  transformer_benzerlikler = torch.mm(
      girdi_tensor, referans_tensorleri.transpose(0, 1)
  )[0]

  girdi_tfidf = tfidf_vectorizer.transform([Tumceler])
  tfidf_benzerlikler = cosine_similarity(girdi_tfidf, tfidf_matrisi)[0]

  hibrit_skorlar = (0.75 * transformer_benzerlikler.numpy()) + (
      0.25 * tfidf_benzerlikler
  )

  sinif_skorlari = {}
  for idx, etiket in enumerate(referans_etiketler):
    skor = hibrit_skorlar[idx]
    if etiket not in sinif_skorlari or skor > sinif_skorlari[etiket]:
      sinif_skorlari[etiket] = skor

  etiket_listesi = list(sinif_skorlari.keys())
  skor_tensor = torch.tensor(
      [sinif_skorlari[e] * 10 for e in etiket_listesi], dtype=torch.float32
  )
  olasiliklar = F.softmax(skor_tensor, dim=0).numpy()

  en_iyi_indeks = int(np.argmax(olasiliklar))
  tahmin_edilen_niyet = etiket_listesi[en_iyi_indeks]
  guven_skoru = olasiliklar[en_iyi_indeks]
  ham_benzerlik = sinif_skorlari[tahmin_edilen_niyet]

  print('-' * 60)
  print(
      f"Fonetik Analiz   : Ünlü={analiz['unlu']}, Ünsüz={analiz['unsuz']},"
      f" Vektör Skoru={analiz['vektor_skoru']}"
  )
  print(f"Kök & Bigram     : {analiz['kokler']} | {analiz['bigramlar']}")
  print(
      f'Transformer Güven: %{guven_skoru*100:.1f} (Ham Benzerlik:'
      f' {ham_benzerlik:.2f})'
  )

  if ham_benzerlik < 0.35:
    print('[KARAR] Komut anlamsal olarak eşik değerinin altında kaldı.')
    asistan_konus('Bu komutu anlayamadım kaptan, lütfen yön belirtin.')
    return

  komut_kodu, yon_adi, _, sesli_cevap = niyet_haritasi[tahmin_edilen_niyet]

  if komut_kodu is not None:
    print(
        f'[KARAR] Algılanan Niyet: {tahmin_edilen_niyet} ({yon_adi.upper()}) ->'
        f" Arduino Kodu: '{komut_kodu}'"
    )
    if baglanti:
      baglanti.write(komut_kodu.encode('utf-8'))
  else:
    print(f'[KARAR] Sohbet/Durum Sorgusu Algılandı ({tahmin_edilen_niyet})')

  asistan_konus(sesli_cevap)


# ==============================================================================
# 7. ANA DÖNGÜ
# ==============================================================================
print('\n=== SESLİ & TRANSFORMER TABANLI DENİZ ARACI ASİSTANI HAZIR ===')
asistan_konus(
    'Otonom deniz aracı sistemleri aktif. Emirlerinizi bekliyorum kaptan.'
)

while True:
  secim = input(
      '\n[ENTER] Sesli Komut Ver | [Y] Yazılı Komut Gir | [Q] Çıkış: '
  ).lower()

  if secim == 'q':
    if baglanti:
      baglanti.write(b'S')
      baglanti.close()
    asistan_konus('Sistem kapatılıyor, iyi günler kaptan.')
    break
  elif secim == 'y':
    giris = input('Komut cümlesini yazın: ')
    asistan_calistir(giris)
  else:
    sesli_metin = sesi_metne_cevir()
    asistan_calistir(sesli_metin)
# ==============================================================================
# OTOMATİK TEST VE METRİK HESAPLAMA (TABLO 1 İÇİN)
# ==============================================================================
test_verisi = [
    ("rotayı sağa çevir", "SAG"),
    ("hafif sancağa kır", "SAG"),
    ("rotayı sola çevir", "SOL"),
    ("hafif iskeleye kır", "SOL"),
    ("dümdüz ilerle", "ILERI"),
    ("hızlan ve ileri git", "ILERI"),
    ("biraz geriye gel", "GERI"),
    ("tornistan yapıp geri çek", "GERI"),
    ("acil stop yap", "DUR"),
    ("hareketi kes bekle", "DUR"),
    ("merhaba asistan nasılsın", "SOHBET"),
    ("bana kendini tanıtır mısın", "SOHBET"),
]

tfidf_dogru, tfidf_guven = 0, []
hibrit_dogru, hibrit_guven = 0, []

for cumle, gercek_etiket in test_verisi:
    temiz = cumle.replace('İ', 'i').replace('I', 'ı').lower()

    # 1. Sadece TF-IDF (Baseline)
    g_tfidf = tfidf_vectorizer.transform([temiz])
    t_benz = cosine_similarity(g_tfidf, tfidf_matrisi)[0]
    t_skor = {e: max(t_benz[i] for i, lbl in enumerate(referans_etiketler) if lbl == e) for e in niyet_haritasi}
    t_olas = F.softmax(torch.tensor([t_skor[e] * 10 for e in niyet_haritasi]), dim=0).numpy()
    t_tahmin = list(niyet_haritasi.keys())[int(np.argmax(t_olas))]
    if t_tahmin == gercek_etiket:
        tfidf_dogru += 1
    tfidf_guven.append(np.max(t_olas) * 100)

    # 2. Hibrit Model (0.75 MiniLM + 0.25 TF-IDF)
    g_trans = transformer_vektor_cikar([temiz])
    tr_benz = torch.mm(g_trans, referans_tensorleri.transpose(0, 1))[0].numpy()
    h_benz = (0.75 * tr_benz) + (0.25 * t_benz)
    h_skor = {e: max(h_benz[i] for i, lbl in enumerate(referans_etiketler) if lbl == e) for e in niyet_haritasi}
    h_olas = F.softmax(torch.tensor([h_skor[e] * 10 for e in niyet_haritasi]), dim=0).numpy()
    h_tahmin = list(niyet_haritasi.keys())[int(np.argmax(h_olas))]
    if h_tahmin == gercek_etiket:
        hibrit_dogru += 1
    hibrit_guven.append(np.max(h_olas) * 100)

print(
    f"TF-IDF Baseline -> Doğruluk: %{(tfidf_dogru / len(test_verisi)) * 100:.1f} | Ort. Güven: %{np.mean(tfidf_guven):.1f}")
print(
    f"Hibrit Model    -> Doğruluk: %{(hibrit_dogru / len(test_verisi)) * 100:.1f} | Ort. Güven: %{np.mean(hibrit_guven):.1f}")

