# National JTPA Study · kadınlarda rastgele teklif ve doğal yanıt

13 merkezde yetişkin kadınların dört tam çeyreklik idari UI kazancını ilk izleme anketine doğal yanıt durumuna göre gizledik. Eğitim ve değerlendirmeyi ayıran üç ayrımda, erken kayıt ilk aşamasını ve yanıt oranlarını birlikte kullanan site ağırlıkları kendi tam referanslarına göre kararlı bir iyileşme sağlamadı. Aşağıdaki tutarlar dönem dolarıdır.

# Uygunluk ve tanımlama

Teklif Z, expbif.ra_stat; doğal yanıt S, expfup1/main dosyasında bulunma; kayıtlı kazanç Y, pubedtui.euiq_001–004 toplamı. Fiilî katılım sinyali, atama ≤ kayıt ≤ faaliyet başlangıcı < ilk tam kazanç çeyreği koşulunu sağlayan bir ppd_dat.enr/beg satırıdır. İçeri alınan her program kodunu kapsar. İdari kazanç kaydıyla eşleşen 5.892 yetişkin kadında, teklif grubuna atanma olasılığının kontrol grubuna atanma olasılığına oranı 5.621 kişi için 2:1, 202 kişi için 3:1 ve 69 kişi için 6:1 olarak kaydedilmiştir. Teklif ve kontrol gruplarının kazançları ortak saha paylarıyla karşılaştırılır. Bu hesaplama saha içindeki bireysel atama oranları için düzeltme içermez. İdari kazanç kaydıyla eşleşme de örnekleme girmek için gereklidir. 18 aylık çalışma Ek F’de kayıtlı olmayan 307 teklif alıcısının %53,1’inin yine de hizmet aldığını bildiriyor. Erken kayıt etkisinin IV dışlaması bu nedenle savunulamıyor.

Q5 UI bağımsız bir kaynaktan gelmiyor. İş/eyalet değişimleri anket takibini de etkileyebilir, düzenlenmiş UI komşu çeyrekleri kullanır. SSA/IRS kamu istatistikleri kişisel düzeyde bağımsız bir ölçüm sağlamıyor. Güvenilir gölge dışlaması ve seçilen aY momenti için kararlı tersleme kurulamadığından MNAR nokta tahmini yoktur. Bkz. Upjohn arşivinde Documentation/abt_njs_publicuse.doc, Data/UI and SSA/documentation.doc, 18 aylık rapor Bölüm 3, Ek D ve Ek F.

# Önceki analiz

5.892 yetişkin kadında tam UI / yanıtlayanlar / AIPW teklif karşılaştırması $265,35 / $355,18 / $209,35. 12 ek kat ayrımında kadın AIPW $139–314. Tüm 15.270 kişide aynı üç değer $122,42 / $123,10 / $116,50. Bunlar tam örneklemden önceki sonuçlardır. [Önceki doğrulama, orijinal kod ve CSV](https://chatgpt.com/library?file_id=libfile_b955e9b2a38881918227ca8eb40450c9&account_id=personal)

# Araç seçimi ve ortak hedef

Aynı üç bölmede sabit, sıralı ve MAR-duyarlı yönleri compare.py ile karşılaştırdık. estimates.csv araç başına eğim, kazanç karşıtlığı, tam UI referansı, güven aralığı ve tanıları; contrasts.csv eşleştirilmiş belirsizliği; site_weights.csv eğitim katsayıları ve değerlendirme ağırlıklarını verir. Ek ortak-hedef işlemi ../common_target/check.py ile yürütüldü. Paket kökündeki RAPOR.md sayısal değerlendirmeyi, README.md çalıştırma komutlarını içerir.
