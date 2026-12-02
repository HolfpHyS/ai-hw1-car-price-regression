import pickle
import warnings
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from car_features import INPUT_COLUMNS

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    with (ROOT / "car_price_model.pickle").open("rb") as file:
        return pickle.load(file)


def predict_rows(df):
    missing = [col for col in INPUT_COLUMNS if col not in df]
    if missing:
        raise ValueError(f"В CSV отсутствуют столбцы {', '.join(missing)}.")
    if df.empty:
        raise ValueError("CSV должен содержать хотя бы одну строку.")
    features = df[INPUT_COLUMNS].copy()
    for col in ["year", "km_driven", "seats"]:
        features[col] = pd.to_numeric(features[col], errors="raise")
    if features["km_driven"].lt(0).any():
        raise ValueError("Пробег должен быть неотрицательным.")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories.*", category=UserWarning)
        prices = load_model()["pipeline"].predict(features)
    if not np.isfinite(prices).all() or np.any(np.abs(prices) >= 2**63):
        raise ValueError("Проверьте значения признаков. Некоторые прогнозы вне допустимого диапазона.")
    return df.assign(predicted_price=np.rint(prices).astype("int64"))


def main():
    st.set_page_config(page_title="Оценка стоимости автомобиля", layout="wide")
    st.title("Оценка стоимости автомобиля")
    st.caption("Прогноз стоимости подержанного автомобиля в индийских рупиях")
    forecast, eda, coefficients = st.tabs(["Прогноз", "Данные", "Коэффициенты"])

    with forecast:
        sample = ROOT / "example_cars.csv"
        st.download_button("Скачать пример CSV", sample.read_bytes(), sample.name, "text/csv", on_click="ignore")
        source = st.radio("Источник данных", ["Использовать пример", "Загрузить свой CSV"], horizontal=True)
        use_upload = source == "Загрузить свой CSV"
        uploaded = st.file_uploader("CSV с признаками", type="csv") if use_upload else None
        if st.button("Рассчитать стоимость", type="primary", disabled=use_upload and uploaded is None):
            try:
                result = predict_rows(pd.read_csv(uploaded if use_upload else sample))
            except (ValueError, TypeError, OverflowError) as error:
                st.error(str(error))
            else:
                if result["predicted_price"].lt(0).any():
                    st.warning("Отрицательная оценка может указывать на выход за область применимости модели.")
                st.dataframe(
                    result[["name", "year", "km_driven", "predicted_price"]],
                    hide_index=True,
                    column_config={"predicted_price": st.column_config.NumberColumn("Прогноз, INR", format="%d")},
                )
                st.download_button(
                    "Скачать прогнозы", result.to_csv(index=False), "predictions.csv", "text/csv", on_click="ignore"
                )

    with eda:
        st.image(str(ROOT / "eda.png"), width="stretch")
        st.caption("Train после удаления повторов. Гистограмма цены построена по логарифмической шкале.")

    with coefficients:
        artifact = load_model()
        st.caption(f"R² на 10 фолдах {artifact['cv_r2']:.3f}. Числовые признаки стандартизованы.")
        unit = "Коэффициент для log(1 + цена)" if artifact["log_price"] else "Коэффициент, INR"
        weights = pd.Series(artifact["coefficients"]).sort_values(key=abs, ascending=False)
        weights.index = weights.index.str.split("__", n=1).str[-1]
        table = weights.rename("Вес").rename_axis("Признак").reset_index()
        top_n = st.slider("Число признаков", min_value=5, max_value=min(35, len(table)), value=15)
        largest = table.head(top_n)
        chart = alt.Chart(largest).mark_bar().encode(
            x=alt.X("Вес:Q", title=unit),
            y=alt.Y("Признак:N", sort=largest["Признак"].tolist(), title=None),
            color=alt.condition(alt.datum["Вес"] >= 0, alt.value("#1a786f"), alt.value("#a94736")),
            tooltip=["Признак:N", alt.Tooltip("Вес:Q", format=".4g")],
        ).properties(height=top_n * 23)
        st.altair_chart(chart, width="stretch")
        with st.expander("Все коэффициенты"):
            st.dataframe(table, hide_index=True)


if __name__ == "__main__":
    main()
