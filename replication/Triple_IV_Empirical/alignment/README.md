# MNAR altında aracı geri kazanılabilirliğe göre seçmek
66 sayfalık ana metnin §4.3 ve §6.3 bölümleri ile 72 sayfalık ekin S7.2.1–4 bölümleri temel alındı. 160 tekrarlı sonuçsuz kayıt bütçesi deneyinden bağımsız bir deneydir.

## Arşivdeki en yakın kıyas
§6.3 ve S7.2.1'de ortak ve sıralı seçim zaten aynı W/J/H/E bloklarında karşılaştırılır. R01–12 hücreleri tek bir tedavi yönünün katsayısını (0, .08, .30), gölge katsayısını (.1, .4) ve kayıt sayısını değiştirir. R20–21 aynı yasanın 4/8 tabakasını kullanır. S7.2.2'de R27 özellikle yakındır: gölge ve tedavi katsayıları tabakalarla birlikte değişir, fakat aynı gölge spektrumunda genel tedavi gücü korunarak yalnız tedavi hizalanmasını değiştiren eşleştirilmiş ikinci bir yasa içermez. Ayrıca seçilmiş pooling karşılaştırmasında geri kazanım sözlüğü de değişir. Şekil S7.2 ve büyüme kodunda değişken örneklem tahsisidir. Eski hücrelerin parametreleri evidence/MNAR_cells.csv içindedir. Kaynak ana PDF SHA-256 69b3ad3737921999e66f0ba083d176b81087d7400fc2a0a41fa24e60baae35f6; ek fe4ee7bd1e4e9ca4dcc8556b22ef876e2441b8a589981318331533a65da51ae1.

## Mekanizma
Tam destek üzerinde aynı sistem matrisi kullanılır. C merkezleme, T geri kazanım, M araca özgü sonuç hedefi matrisi olsun. Sıralı seçim (C'C+λI)α=λd ile başlar. Ortak seçim sol tarafa M'[I−T(T'T+λI)⁻¹T']M cezasını ekler. Her iki yöntem bundan sonra aynı β(α)=(T'T+λI)⁻¹T'Mα temsilcisini kullanır. Nüfus hesabı her iki tarafı bağımsız çözerek arşivdeki çözücüyü doğruladı. Açı, ölçekten bağımsız nüfus L2 açısıdır; açı küçük olduğunda bile yönün normu farklı olabilir. İyi ve zayıf tabakaların en küçük geri kazanım tekil değerleri .22394 ve .01551. İki senaryoda da aynı matrisler elde edildi. Karma senaryoda sıralı aracın karesel normunun %90'ı, ortak aracın %31.36'sı zayıf tabakadadır.

S=1 olasılığı .1[1+(.45+.25Z)Y] olduğundan koşullu gözlem olasılığı .03–.17 aralığındadır. H ayrı ölçüm çekilişiyle oluşur; H ⟂ S | (Y,V). E[H|Y,V]=.5+γY ve γ>0 her iki tabakada da aY için tam temsilci sağlar. Y(d)=Y, h0(C)=.15C ve E[Y|A]=0. D ile sonuç arasındaki endojen kovaryans .25'tir. Bu deney yayımlanan R hücrelerindeki .4 yerine ortak bir sıfır etki kullanır. Böylece Y, S, H ve geri kazanım matrisleri tedavi yönü dönerken aynen korunur. D desteği, tabaka bazlı ilk aşama, seçilen araç eğimleri ve skor varyansları değişebilir. Deney örneklem içi yön seçimini, sabit λ=.02 altında ölçer; λ→0 hız iddiası ölçmez.

## Sonuç
Nominal %95 için uyumlu senaryoda her iki yöntemin koşulsuz kapsaması %84.9. Karma senaryoda her iki yöntem %0.3; 997 başarılı tekrarda her ikisi de sıfırı dışlıyor. Üç ortak Gram kontrolü başarısızlığı tüm gerçek doğruyu döndürdüğünden üç kapsama oradan geliyor. Boş, yarı sonsuz veya iki parçalı kümeye rastlanmadı. Üç sonsuz dönüş nedeniyle koşulsuz ortalama genişlik dört hücrede de sonsuz. Sonlu çiftlerde karma senaryonun ortalama genişliği ortak .23243, sıralı .19923.
 
Birincil yanlılık ölçüsü, eğitimden koşullu tam nüfus momentinin değerlendirme standart hatasına oranıdır. Ortalama standartlaştırılmış yanlılıkta ortak−sıralı farkı uyumlu senaryoda −.00283 (MCSE .00584), karma senaryoda −3.58568 (.02815); farkların farkı −3.58285 (.02919). RMS farklarının farkı −3.60341 (.02916). Kapsama farklarının farkı 0.00 yüzde puan (MCSE .62 puan). Karma senaryoda ortak seçim skoru gerçeğe yaklaştırırken kalan yanlılık 8 standart hatayı aşıyor. Nüfus momentleriyle, aynı düzenlileştirme altında hesaplanan karma senaryo kökleri ortak .4922 ve sıralı .6257; gerçek sıfırdır. Sonlu örneklemde görülen sapma, eğitim verisi sonsuz olsa bile bu sabit cezayla oluşabilmektedir. Bu sonuçlar nominal kapsama veya genel yöntem üstünlüğü iddiasını desteklemez.
 
## Yeniden üretim
Python 3.12.14, numpy 2.3.5, scipy 1.17.0 ve pandas 2.2.3. Her tohumda dört blok; her birinde 40.000 bağımsız kayıt, yaklaşık 4.000 gözlenen sonuç. İki yöntem ve iki senaryo aynı kayıtları kullanır. Protokol, kod ve nüfus hesabı ilk Monte Carlo çekilişinden önce freeze.sha256 ile sabitlendi. Hash yerel içerik kaydıdır. Paket kökünde:
 
    sha256sum -c freeze.sha256
    python experiment.py run
    python summarize.py
    python verify.py
 
Bağımsız nüfus yönü hesabını incelemek için python experiment.py population kullanılır; dağıtılan population.json ve population_directions.csv ilk çekimden öncedir. Başka bir sayısal ortamda metin serileştirmesi değişebileceğinden dondurulmuş dosyaları karşılaştırmak için bu hesabı ayrı bir kopyada yapın.
 
archived/code/run_experiment.py ve archived/legacy altındaki kodlar replikasyon paketinden alınmıştır. Tüm ortak/sıralı uyumlarda fit_common, fit_direction ve submitted count_normalized_inference.invert_fitted kullanılır. Başka bir tedavi desteği için yalnız sayısal D sütunu uyarlanır. verify.py orijinal fit_and_invert girişinden iki yöntemi karşılaştırır; her başarılı uyumda bağımsız per-group değerlendirme aynı L, J ve kovaryansı verir. Bu, S7.2'nin eğitime koşullu asimptotik skor inversiyonudur. S5.17'nin yaklaşım yanlılığına izin veren ayrı sonlu örneklem kümesi bu kıyasın parçası değildir.
 
replications.csv.gz bütün 4.000 sonuç satırını, blok/tabaka bazında etiket sayısını, tüm küme uçlarını, başarısızlık nedenlerini ve standartlaştırma girdilerini içerir. summary.csv tek yöntem sonuçları; paired_contrasts.csv yöntem farkları ve karma−uyumlu etkileşimleri; population_score_check.csv sonradan yapılan deterministik kontrol. Yüzdeler CSV dosyalarında oran olarak yazılmıştır. Standartlaştırılmış yanlılık ve sonlu genişlik için 997 eşleşme, koşulsuz kapsama için 1.000 eşleşme vardır.
