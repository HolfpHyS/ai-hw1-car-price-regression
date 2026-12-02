import re
import numpy as np
import pandas as pd

INPUT_COLUMNS = ['name', 'year', 'km_driven', 'fuel', 'seller_type', 'transmission', 'owner', 'mileage', 'engine', 'max_power', 'torque', 'seats']

def parse_torque(value):
    text = str(value).lower().replace(",", "")
    moment = re.match(r"\s*(\d+(?:\.\d+)?)", text)
    if not moment:
        return np.nan, np.nan

    torque = float(moment[1])
    unit = re.search(r"nm|kgm", text)
    if unit and unit[0] == "kgm":
        torque *= 9.80665

    rpm = re.search(r"(?:@|\bat\b|/)\s*(\d+)(?:\s*-\s*(\d+))?", text)
    return torque, float(rpm[2] or rpm[1]) if rpm else np.nan


def parse_units(df):
    df = df.copy()

    for col in ["mileage", "engine", "max_power"]:
        if not pd.api.types.is_numeric_dtype(df[col]):
            numbers = df[col].str.split().str[0]
            df[col] = pd.to_numeric(numbers, errors="coerce").astype(float)

    if "max_torque_rpm" not in df.columns:
        cols = ["torque", "max_torque_rpm"]
        values = df["torque"].map(parse_torque).tolist()
        df[cols] = pd.DataFrame(values, index=df.index, columns=cols)

    return df


def name_tokens(names):
    names = names.astype("string").str.lower().str.strip()
    names = names.str.replace(r"^bibi\s+ka\b", "bibi-ka", regex=True)
    names = names.str.replace(r"^matizzz\s+sresnitsami\b", "matizzz-sresnitsami", regex=True)
    tokens = names.str.split(n=2, expand=True).reindex(columns=[0, 1])
    brand = tokens[0].fillna("неизвестно").replace("", "неизвестно")
    return brand, brand.str.cat(tokens[1].fillna("неизвестно"), sep=" ")


def add_features(df, level=0):
    df = parse_units(df)
    brand, model_name = name_tokens(df["name"])
    df["name"] = brand

    if level >= 1:
        df["year_squared"] = (df["year"] - 2000) ** 2
        df["power_per_liter"] = 1000 * df["max_power"] / df["engine"].where(df["engine"] > 0)
        df["power_squared"] = df["max_power"] ** 2
        df["log_km"] = np.log1p(df["km_driven"])

    if level >= 2:
        df["model_name"] = model_name
        df["third_owner_or_later"] = df["owner"].isin(
            ["Third Owner", "Fourth & Above Owner"]
        ).astype(int)
        early_owner = df["owner"].isin(["First Owner", "Second Owner"])
        dealer = df["seller_type"].isin(["Dealer", "Trustmark Dealer"])
        df["early_owner_dealer"] = (early_owner & dealer).astype(int)
        df["power_automatic"] = df["max_power"] * df["transmission"].eq("Automatic")

        for col in ["engine", "max_power", "torque", "max_torque_rpm"]:
            df[col + "_missing"] = df[col].isna().astype(int)

    return df
