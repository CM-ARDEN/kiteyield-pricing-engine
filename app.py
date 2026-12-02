import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_sim import CABIN_CONFIG, FLIGHT_PROFILES, generate_historical_dataset
from demand_model import train_demand_model
from optimizer import optimize_price


st.set_page_config(
    page_title="KiteYield | Dinamik Fiyatlandırma Motoru",
    layout="wide",
)


@st.cache_resource
def load_trained_pipeline():
    df = generate_historical_dataset(n_samples=1500, seed=42)
    pipe, metrics = train_demand_model(df)
    return pipe, metrics, df


pipe, metrics, hist_df = load_trained_pipeline()

st.title("KiteYield — Dinamik Fiyatlandırma ve Gelir Optimizasyonu")
st.caption(
    f"Talep Modeli Performansı — MAE: {metrics['mae']} bilet | R²: {metrics['r2']} | Eğitim Verisi: {len(hist_df)} kayıt"
)

with st.sidebar:
    st.header("Sefer ve Piyasa Parametreleri")
    flight_code = st.selectbox("Sefer Kodu", list(FLIGHT_PROFILES.keys()))
    cabin_class = st.selectbox("Kabin Sınıfı", list(CABIN_CONFIG.keys()))

    f_info = FLIGHT_PROFILES[flight_code]
    c_info = CABIN_CONFIG[cabin_class]
    default_cap = max(10, int(round(f_info["capacity"] * c_info["seat_share"])))
    default_comp = round(float(f_info["base_price"] * c_info["price_mult"]), 2)
    default_elas = round(float(min(-0.25, f_info["elasticity"] + c_info["elasticity_shift"])), 2)

    days_left = st.slider("Kalkışa Kalan Gün", min_value=1, max_value=90, value=14)
    cabin_cap = st.number_input("Kabin Kapasitesi", min_value=10, max_value=300, value=default_cap, step=1)
    seats_left = st.slider("Kalan Boş Koltuk", min_value=1, max_value=int(cabin_cap), value=min(28, int(cabin_cap)))

    competitor_price = st.number_input(
        "Rakip Referans Fiyat (TL)", min_value=500.0, max_value=50000.0, value=default_comp, step=50.0
    )
    current_price = st.number_input(
        "Mevcut Uygulanan Fiyat (TL)", min_value=500.0, max_value=50000.0, value=round(default_comp * 0.96, 2), step=50.0
    )
    season_factor = st.slider("Sezon / Gün Çarpanı", min_value=0.70, max_value=2.00, value=1.20, step=0.05)
    elasticity = st.slider("Fiyat Esnekliği", min_value=-2.50, max_value=-0.20, value=default_elas, step=0.05)

opt = optimize_price(
    pipeline=pipe,
    flight_code=flight_code,
    cabin_class=cabin_class,
    days_to_departure=int(days_left),
    cabin_capacity=int(cabin_cap),
    seats_left=int(seats_left),
    competitor_price=float(competitor_price),
    season_factor=float(season_factor),
    elasticity=float(elasticity),
    current_price=float(current_price),
)

price_diff_pct = ((opt["optimal_price"] - current_price) / max(current_price, 1.0)) * 100.0

col1, col2, col3, col4 = st.columns(4)
col1.metric("Önerilen En Uygun Fiyat", f"{opt['optimal_price']:,.2f} TL", f"{price_diff_pct:+.1f}%")
col2.metric("Beklenen Satış", f"{opt['expected_sales']:.2f} bilet")
col3.metric("Beklenen Toplam Gelir", f"{opt['expected_revenue']:,.2f} TL")
col4.metric("Mevcut Fiyata Göre Gelir Farkı", f"{opt['revenue_lift']:+,.2f} TL")

curve_df = opt["curve_df"]

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    fig_rev = go.Figure()
    fig_rev.add_trace(
        go.Scatter(
            x=curve_df["price"],
            y=curve_df["expected_revenue"],
            mode="lines",
            name="Beklenen Gelir (TL)",
        )
    )
    fig_rev.add_vline(
        x=opt["optimal_price"],
        line_dash="dash",
        annotation_text=f"Optimum: {opt['optimal_price']:.0f} TL",
    )
    fig_rev.add_vline(
        x=current_price,
        line_dash="dot",
        annotation_text=f"Mevcut: {current_price:.0f} TL",
    )
    fig_rev.update_layout(
        title="Fiyat — Beklenen Gelir Eğrisi",
        xaxis_title="Bilet Fiyatı (TL)",
        yaxis_title="Beklenen Gelir (TL)",
        height=400,
    )
    st.plotly_chart(fig_rev, use_container_width=True)

with chart_col2:
    fig_dem = go.Figure()
    fig_dem.add_trace(
        go.Scatter(
            x=curve_df["price"],
            y=curve_df["expected_sales"],
            mode="lines",
            name="Beklenen Satış (Bilet)",
        )
    )
    fig_dem.add_vline(
        x=opt["optimal_price"],
        line_dash="dash",
        annotation_text=f"Optimum: {opt['optimal_price']:.0f} TL",
    )
    fig_dem.update_layout(
        title="Fiyat — Beklenen Satış (Talep) Eğrisi",
        xaxis_title="Bilet Fiyatı (TL)",
        yaxis_title="Beklenen Satış Adedi",
        height=400,
    )
    st.plotly_chart(fig_dem, use_container_width=True)

st.subheader("Senaryo Raporunu Dışa Aktar")
report_payload = {
    "flight_code": flight_code,
    "cabin_class": cabin_class,
    "days_to_departure": int(days_left),
    "cabin_capacity": int(cabin_cap),
    "seats_left": int(seats_left),
    "competitor_price": float(competitor_price),
    "current_price": float(current_price),
    "season_factor": float(season_factor),
    "elasticity": float(elasticity),
    "optimal_price": opt["optimal_price"],
    "expected_sales": opt["expected_sales"],
    "expected_revenue": opt["expected_revenue"],
    "revenue_lift": opt["revenue_lift"],
}

dl_col1, dl_col2 = st.columns(2)
with dl_col1:
    st.download_button(
        label="Fiyat Eğrisi Tablosunu İndir (CSV)",
        data=curve_df.to_csv(index=False).encode("utf-8"),
        file_name=f"kiteyield_{flight_code}_{cabin_class}_egri.csv",
        mime="text/csv",
    )
with dl_col2:
    st.download_button(
        label="Senaryo Özet Raporunu İndir (JSON)",
        data=json.dumps(report_payload, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name=f"kiteyield_{flight_code}_{cabin_class}_rapor.json",
        mime="application/json",
    )

with st.expander("Fiyat Simülasyon Tablosu (İlk 15 Satır)"):
    st.dataframe(curve_df.head(15), use_container_width=True)