import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "data/Housing.csv"
TARGET = "price"
YES_NO_COLUMNS = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
]


def load_data(path=DATA_PATH):
    return pd.read_csv(path)


def clean_data(df):
    df = df.drop_duplicates().dropna()
    for column in YES_NO_COLUMNS:
        df[column] = df[column].map({"yes": 1, "no": 0})
    return pd.get_dummies(df, columns=["furnishingstatus"], drop_first=True, dtype=int)


def split_data(df, test_size=0.2, random_state=42):
    features = df.drop(columns=TARGET)
    prices = df[TARGET]
    return train_test_split(features, prices, test_size=test_size, random_state=random_state)
