from pathlib import Path
import pickle

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from preprocessing import prepare_features


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR.parent / "car_price_log_price_model.pickle"
DATA_PATH = APP_DIR / "train_eda.csv"

st.set_page_config(page_title="Стоимость автомобиля", layout="wide")


@st.cache_resource
def load_model():
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


if not MODEL_PATH.is_file():
    st.error("Не найден car_price_log_price_model.pickle в папке HW1_pro")
    st.stop()

try:
    artifact = load_model()
except (OSError, ImportError, AttributeError, ValueError, pickle.UnpicklingError):
    st.error("Не удалось загрузить модель. Проверьте файл модели и версии пакетов из requirements.txt")
    st.stop()

category_options = dict(zip(artifact["categorical_columns"], artifact["encoder"].categories_))
st.title("Прогнозирование стоимости автомобиля с помощью Ridge регрессии")
section = st.radio("Раздел", ["Прогноз", "EDA", "Коэффициенты"], horizontal=True)

if section == "Прогноз":
    st.subheader("Одна машина")
    st.caption("Числовые технические характеристики можно оставить пустыми: используются медианы train")
    with st.form("car"):
        left, right = st.columns(2)
        with left:
            name = st.text_input("name - название автомобиля", value="Maruti Swift Dzire VDI")
            year = st.number_input("year - год выпуска", min_value=1, value=2015, step=1)
            km_driven = st.number_input("km_driven - пробег, км", min_value=0, value=60000, step=1000)
            fuel = st.selectbox("fuel", category_options["fuel"], index=1)
            seller_type = st.selectbox("seller_type", category_options["seller_type"], index=1)
            transmission = st.selectbox("transmission", category_options["transmission"], index=1)
            owner = st.selectbox("owner", category_options["owner"])
        with right:
            mileage = st.number_input("mileage - пробег на единицу топлива", min_value=0.0, value=None, placeholder="Например, 18.9")
            mileage_unit = st.selectbox("Единица mileage", ["kmpl", "km/kg"], help="kmpl - км/л, km/kg - км/кг для CNG и LPG")
            engine = st.number_input("engine - объем двигателя, см^3", min_value=0, value=None, step=1, placeholder="Например, 1248")
            max_power = st.number_input("max_power - мощность, bhp", min_value=0.0, value=None, placeholder="Например, 74")
            torque = st.number_input("torque - момент, Н*м", min_value=0.0, value=None, placeholder="Например, 190")
            max_torque_rpm = st.number_input("max_torque_rpm - обороты", min_value=0.0, value=None, placeholder="Например, 2000")
            seats = st.number_input("seats - число мест", min_value=1, value=None, step=1, placeholder="Например, 5")
        submitted = st.form_submit_button("Предсказать")

    if submitted:
        car = pd.DataFrame([{
            "name": name, "year": year, "km_driven": km_driven,
            "fuel": fuel, "seller_type": seller_type, "transmission": transmission,
            "owner": owner,
            "mileage": f"{mileage} {mileage_unit}" if mileage is not None else None,
            "engine": engine, "max_power": max_power, "torque": torque,
            "max_torque_rpm": max_torque_rpm, "seats": seats,
        }])
        try:
            features, messages = prepare_features(car, artifact)
            with np.errstate(over="raise", invalid="raise"):
                price = artifact["model"].predict(features)[0]
            if not np.isfinite(price) or price <= 0:
                raise ValueError("Не удалось получить положительный конечный прогноз цены")
        except (ValueError, TypeError, OverflowError, FloatingPointError) as error:
            st.error(f"Не удалось сделать прогноз. {error}")
        else:
            for message in messages:
                st.info(message)
            st.metric("Прогноз цены", f"{price:,.0f}")
            st.caption("Цена в исходных единицах датасета")

    st.subheader("Прогноз по CSV")
    with st.expander("Формат CSV"):
        st.write("Одна строка соответствует одной машине. Нужны все перечисленные столбцы. Столбец selling_price для прогноза не требуется")
        csv_columns = pd.DataFrame([
            ("name", "Название автомобиля", "Maruti Swift Dzire VDI; используется первое слово"),
            ("year", "Год выпуска", "2015; целое число, обязательно заполнить"),
            ("km_driven", "Пробег в км", "60000; неотрицательное число, обязательно заполнить"),
            ("fuel", "Тип топлива", ", ".join(category_options["fuel"])),
            ("seller_type", "Тип продавца", ", ".join(category_options["seller_type"])),
            ("transmission", "Коробка передач", ", ".join(category_options["transmission"])),
            ("owner", "Владелец", ", ".join(category_options["owner"])),
            ("mileage", "Пробег на единицу топлива", "18.9 kmpl или 20 km/kg; число без единицы трактуется как км/л"),
            ("engine", "Объем двигателя в см^3", "1248 или 1248 CC"),
            ("max_power", "Мощность в bhp", "74 или 74 bhp"),
            ("torque", "Крутящий момент", "190 (Н*м), 190Nm@ 2000rpm или 22.4 kgm at 1750-2750rpm"),
            ("seats", "Число мест", "5; положительное целое число"),
        ], columns=["Столбец", "Значение", "Формат"])
        st.dataframe(csv_columns, hide_index=True)
        st.write("Дополнительно можно передать max_torque_rpm отдельным числовым столбцом. Иначе обороты извлекаются из torque, а при отсутствии заполняются медианой train")
        st.write("Файл должен быть в UTF-8, разделитель - запятая или точка с запятой, десятичный знак - точка. Значения с запятой внутри записываются в кавычках")
        st.write("Столбцы name, fuel, seller_type, transmission и owner должны быть заполнены. Пустые технические характеристики заполняются медианами train. Для неизвестных марок и числа мест применяется кодирование базовой категории с сообщением")
        st.caption("Для пересчета km/kg используются плотности CNG 0.180 кг/л и LPG 0.538 кг/л")

    uploaded = st.file_uploader("CSV с характеристиками автомобилей", type="csv")
    if uploaded is not None:
        try:
            uploaded.seek(0)
            batch = pd.read_csv(uploaded, sep=None, engine="python", encoding="utf-8-sig")
            features, messages = prepare_features(batch, artifact)
            with np.errstate(over="raise", invalid="raise"):
                prices = artifact["model"].predict(features)
            if not np.isfinite(prices).all() or (prices <= 0).any():
                raise ValueError("Не удалось получить положительные конечные прогнозы для всех машин")
        except (ValueError, TypeError, UnicodeError, OverflowError, FloatingPointError, pd.errors.ParserError) as error:
            st.error(f"Не удалось обработать CSV. {error}")
        else:
            for message in messages:
                st.info(message)
            result = batch.copy()
            result["predicted_price"] = prices
            st.metric("Машин в файле", len(result))
            st.dataframe(result, hide_index=True)
            st.download_button(
                "Скачать прогнозы", data=result.to_csv(index=False).encode("utf-8-sig"),
                file_name="predictions.csv", mime="text/csv", on_click="ignore",
            )

elif section == "EDA":
    st.subheader("Данные для обучения")
    if not DATA_PATH.is_file():
        st.error("Не найден train_eda.csv рядом с app.py")
    else:
        data = load_data()
        st.caption(f"Train после удаления дублей и подготовки характеристик, {len(data)} машин")

        st.subheader("Распределение цены")
        log_histogram = st.checkbox("Логарифмическая шкала цены", value=True, key="histogram_log")
        prices = data["selling_price"]
        bins = np.geomspace(prices.min(), prices.max(), 35) if log_histogram else 35
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.hist(prices, bins=bins, edgecolor="white")
        if log_histogram:
            ax.set_xscale("log")
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_title("selling_price")
        ax.set_xlabel("selling_price")
        ax.set_ylabel("count")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Связь характеристик с ценой")
        scatter_column = st.selectbox("Признак", ["year", "max_power", "km_driven"])
        scatter_log = st.checkbox("Логарифмическая шкала цены", key="scatter_log")
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.scatterplot(data=data, x=scatter_column, y="selling_price", alpha=0.35, s=14, ax=ax)
        if scatter_log:
            ax.set_yscale("log")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_title(f"{scatter_column} / selling_price")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Цена по категориям")
        box_column = st.selectbox("Категориальный признак", ["transmission", "owner", "fuel"])
        counts = data[box_column].value_counts()
        order = counts.index.tolist()
        if box_column == "owner":
            order = ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"]
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.boxplot(data=data, x=box_column, y="selling_price", order=order, color="lightblue", fliersize=3, ax=ax)
        labels = [category.replace(" Owner", "\nOwner") + f"\n(n={counts[category]})" for category in order]
        ax.set_xticks(range(len(order)), labels=labels)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_title(f"{box_column} / selling_price")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

elif section == "Коэффициенты":
    st.subheader("Коэффициенты сохраненной модели")
    st.caption("Коэффициенты относятся к стандартизованным признакам и логарифму цены")
    ridge = artifact["model"].regressor_.named_steps["model"]
    coefficients = pd.DataFrame({
        "feature": artifact["feature_columns"],
        "coefficient": ridge.coef_,
        "abs_coefficient": np.abs(ridge.coef_),
    }).sort_values("abs_coefficient", ascending=False)
    n_features = st.slider("Число признаков на графике", min_value=5, max_value=len(coefficients), value=15)
    selected = coefficients.head(n_features).sort_values("coefficient")
    fig, ax = plt.subplots(figsize=(10, max(4, n_features * 0.3)))
    ax.barh(selected["feature"], selected["coefficient"])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("coefficient")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    with st.expander("Все коэффициенты"):
        st.dataframe(coefficients[["feature", "coefficient"]], hide_index=True)
