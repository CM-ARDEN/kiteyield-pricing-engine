# KiteYield — Dinamik Fiyatlandırma ve Gelir Optimizasyonu

**KiteYield**, sefer kalan gün sayısı, kalan boş koltuk kapasitesi, rakip referans fiyat, sezonsal çarpan ve fiyat esnekliği parametrelerine göre beklenen talebi tahmin eden ve beklenen geliri maksimize eden bilet fiyatını öneren modüler bir karar destek uygulamasıdır.

## Öne Çıkan Özellikler
* **Sentetik Veri ve Talep Simülasyonu (`data_sim.py`):** `KY-101`, `KY-204` ve `KY-310` sefer kodları ile `Ekonomi`, `Esnek` ve `Öncelikli` kabin sınıfları için fiyat esnekliğine ve kalkışa kalan süreye duyarlı geçmiş veri üretir.
* **Talep ve Esneklik Modeli (`demand_model.py`):** `scikit-learn` (`HistGradientBoostingRegressor` ve `ColumnTransformer`) altyapısıyla farklı fiyat noktalarında beklenen satış adedini tahmin eder.
* **Gelir Optimizasyon Motoru (`optimizer.py`):** Aday fiyat gridi üzerinden beklenen geliri ($\hat{R}(p) = p \cdot \hat{d}(p)$) ve erken koltuk tükenme riskini değerlendirerek optimum fiyatı seçer.
* **İnteraktif Yönetici Paneli (`app.py`):** Streamlit ve Plotly ile fiyat-gelir eğrisini, fiyat-talep eğrisini ve senaryo bazlı CSV / JSON rapor dışa aktarımını sunar.

## Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt
python data_sim.py
python demand_model.py
python optimizer.py
streamlit run app.py