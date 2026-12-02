import warnings

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "name", "year", "km_driven", "fuel", "seller_type", "transmission",
    "owner", "mileage", "engine", "max_power", "torque", "seats",
]


def prepare_features(data, artifact):
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError("Не хватает столбцов: " + ", ".join(missing_columns))
    if data.empty:
        raise ValueError("В таблице нет машин для прогнозирования")

    features = data[REQUIRED_COLUMNS].copy()
    messages = []
    parameters = artifact["preprocessing_parameters"]
    number = r"(\d+(?:\.\d+)?)"

    for column in ["name", "fuel", "seller_type", "transmission", "owner"]:
        values = features[column].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        if values.isna().any() or values.eq("").any():
            raise ValueError(f"В столбце {column} есть пустые значения")
        features[column] = values

    features["name"] = features["name"].str.split().str[0]
    for column, categories in zip(artifact["categorical_columns"], artifact["encoder"].categories_):
        if column == "seats":
            continue
        values = features[column]
        category_names = {str(category).casefold(): category for category in categories}
        features[column] = values.str.casefold().map(category_names).fillna(values)
        unknown = features.loc[~features[column].isin(categories), column].unique().tolist()
        if unknown and column != "name":
            raise ValueError(f"Неизвестные значения {column}: {', '.join(unknown)}")
        if unknown:
            messages.append("Неизвестные марки закодированы как базовая категория: " + ", ".join(unknown))

    for column in ["year", "km_driven", "seats"]:
        values = features[column].replace(r"^\s*$", np.nan, regex=True)
        features[column] = pd.to_numeric(values, errors="raise").astype(float)

    if features[["year", "km_driven"]].isna().any().any():
        raise ValueError("year и km_driven должны быть заполнены")
    if not np.isfinite(features[["year", "km_driven"]].to_numpy()).all():
        raise ValueError("year и km_driven должны содержать конечные числа")
    if features["year"].le(0).any() or features["year"].mod(1).ne(0).any():
        raise ValueError("year должен быть положительным целым числом")
    if features["km_driven"].lt(0).any():
        raise ValueError("km_driven должен быть неотрицательным")

    # Числа и строки с единицами измерения приводятся к одному формату
    mileage_per_kg = features["mileage"].astype("string").str.contains("km/kg", case=False, regex=False, na=False)
    for column, unit in [("mileage", "kmpl|km/kg"), ("engine", "cc"), ("max_power", "bhp")]:
        values = features[column].astype("string").str.strip().str.lower()
        valid = values.str.fullmatch(rf"{number}(?:\s*(?:{unit}))?", na=False)
        empty = values.isna() | values.eq("") | values.str.fullmatch(rf"{unit}", na=False)
        if (~valid & ~empty).any():
            raise ValueError(f"Проверьте числа и единицы измерения в столбце {column}")
        features[column] = values.str.extract(rf"^\s*{number}", expand=False).astype(float)

    density = features["fuel"].map(parameters["fuel_density"])
    if (mileage_per_kg & density.isna()).any():
        raise ValueError("Единица km/kg поддерживается для CNG и LPG")
    features.loc[mileage_per_kg, "mileage"] *= density.loc[mileage_per_kg]

    torque_text = features["torque"].astype("string").str.lower().str.replace(",", "", regex=False)
    torque = torque_text.str.extract(rf"^\s*{number}", expand=False).astype(float)
    invalid_torque = torque_text.notna() & torque_text.str.strip().ne("") & torque.isna()
    if invalid_torque.any():
        raise ValueError("Проверьте запись крутящего момента в torque")
    starts_with_nm = torque_text.str.match(rf"^\s*{number}\s*nm", na=False)
    in_kgm = torque_text.str.contains("kgm", regex=False, na=False) & ~starts_with_nm
    features["torque"] = torque.where(~in_kgm, torque * parameters["kgm_to_nm"])
    features["torque"] = features["torque"].mask(in_kgm & torque.gt(parameters["max_torque_kgm"]))

    rpm = torque_text.str.extract(r"(?:@|\bat\b|/)\s*(\d+)(?:\s*[-~]\s*(\d+))?").astype(float)
    max_rpm = rpm[1].fillna(rpm[0])
    if "max_torque_rpm" in data.columns:
        explicit_rpm = pd.to_numeric(data["max_torque_rpm"].replace(r"^\s*$", np.nan, regex=True), errors="raise")
        max_rpm = explicit_rpm.combine_first(max_rpm)
    if max_rpm.lt(0).any():
        raise ValueError("max_torque_rpm должен быть неотрицательным")
    features["max_torque_rpm"] = max_rpm.where(max_rpm.le(parameters["max_torque_rpm"]))

    missing_count = int(features.isna().sum().sum())
    features = features.fillna(artifact["medians"])
    if features.isna().any().any():
        raise ValueError("Не удалось заполнить все пропуски")
    if not np.isfinite(features[artifact["numerical_columns"] + ["seats"]].to_numpy()).all():
        raise ValueError("Характеристики должны содержать конечные числа")
    if features["seats"].le(0).any() or features["seats"].mod(1).ne(0).any():
        raise ValueError("seats должен быть положительным целым числом")
    if features["engine"].mod(1).ne(0).any():
        raise ValueError("engine должен быть целым числом в см^3")
    features[["engine", "seats"]] = features[["engine", "seats"]].astype(int)
    if missing_count:
        messages.append(f"Медианами train заполнено значений: {missing_count}")

    seats_index = artifact["categorical_columns"].index("seats")
    unknown_seats = features.loc[~features["seats"].isin(artifact["encoder"].categories_[seats_index]), "seats"].unique()
    if unknown_seats.size:
        messages.append("Неизвестные значения seats закодированы как базовая категория: " + ", ".join(map(str, unknown_seats)))

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories.*", category=UserWarning)
        encoded_categories = artifact["encoder"].transform(features[artifact["categorical_columns"]])
    encoded_features = pd.concat([features[artifact["numerical_columns"]], encoded_categories], axis=1)
    return encoded_features[artifact["feature_columns"]], messages
