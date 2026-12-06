import re
from pathlib import Path
import pandas as pd


def turkish_lower(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return text.replace("İ", "i").replace("I", "ı").lower()


def clean_text_step1(text: str) -> str:
    text = turkish_lower(text)
    text = re.sub(r"[^a-zçğıöşü0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def run_step1(csv_path: Path | None = None) -> pd.DataFrame:
    if csv_path is None:
        csv_path = Path(__file__).resolve().parent / "turkce_kisisel_gelisim_alintilari.csv"
    df = pd.read_csv(csv_path)
    df["adim1_temiz"] = df["alinti"].apply(clean_text_step1)
    return df


if __name__ == "__main__":
    df_step1 = run_step1()
    print(df_step1[["id", "kitap", "adim1_temiz"]].head())