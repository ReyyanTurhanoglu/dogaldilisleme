import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

YAKIN_KELIMELER = {
    "alışkanlık": ["alışkanlık", "irade", "disiplin", "adımlar", "gelişim", "hedef"],
    "oluşturma": ["alışkanlık", "disiplin", "gelişim", "adımlar", "süreç", "hedef"],
    "çizme": ["sınır", "sınırlar", "denge", "özdeğer", "dayanıklılık"],
    "özgüven": ["özgüven", "özdeğer", "kabul", "öz", "şefkat"],
    "kazanma": ["özgüven", "özdeğer", "gelişim", "farkındalık"],
    "sınav": ["öğrenme", "kaygı", "stres", "odaklanma", "hedef"],
    "stres": ["mutluluk", "kaygı", "denge", "dayanıklılık", "sınır"],
    "kaygı": ["öğrenme", "stres", "kabul", "farkındalık", "mutluluk"],
    "odaklanma": ["hedef", "disiplin", "öğrenme", "dikkat", "gelişim"],
    "sınır": ["dayanıklılık", "iletişim", "özdeğer", "denge"],
    "şefkat": ["öz", "özdeğer", "kabul", "mutluluk", "farkındalık"],
    "farkındalık": ["iç", "dünya", "kabul", "anlam", "özdeğer"],
    "anlam": ["değerler", "amaç", "farkındalık", "iç", "dünya"],
    "aile": ["ebeveynlik", "iletişim", "kabul", "özdeğer"],
    "özgürleşme": ["sınır", "sınırlar", "dayanıklılık", "özdeğer", "denge"],
    "özgürleşmek": ["sınır", "sınırlar", "dayanıklılık", "özdeğer", "denge"],
}

KNOWN_THEMES = {
    "Öz Şefkat ve Özdeğer",
    "Farkındalık ve İç Dünya",
    "Dayanıklılık, Kabul ve Dönüşüm",
    "İletişim ve İlişkiler",
    "Aile ve Ebeveynlik",
    "Anlam, Varoluş ve Değerler",
    "Hedef, Disiplin ve Gelişim",
    "Öğrenme, Kaygı ve Eleştirel Düşünme",
    "Mutluluk, Stres ve İyileşme",
}


def load_module_from_file(module_name: str, file_name: str):
    file_path = Path(__file__).resolve().parent / file_name
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_quotes_csv(csv_path: Path) -> pd.DataFrame:
    """Satır sonu ';' ve dış çift tırnak sarmalamalarını temizleyip standart sütunları üretir."""
    with csv_path.open("r", encoding="utf-8-sig") as f:
        lines = [line.rstrip("\r\n") for line in f if line.strip()]

    rows = []
    for line in lines[1:]:
        s = line.strip()
        if s.endswith(";"):
            s = s[:-1].strip()
        if len(s) >= 2 and s.startswith('"') and s.endswith('"'):
            s = s[1:-1]
        s = s.replace('""', '"')

        id_part, rest = s.split(",", 1)
        row_id = int(id_part.strip().strip('"'))

        # Kitap alanı tırnaklıysa ("Aşk, Evlilik, Sadakatsizlik") içindeki virgülleri bölme
        if rest.startswith('"'):
            end_quote = rest.find('",')
            if end_quote != -1:
                kitap = rest[1:end_quote].strip()
                after_book = rest[end_quote + 2 :].lstrip()
            else:
                kitap, after_book = rest.split(",", 1)
                kitap = kitap.strip().strip('"')
                after_book = after_book.lstrip()
        else:
            kitap, after_book = rest.split(",", 1)
            kitap = kitap.strip().strip('"')
            after_book = after_book.lstrip()

        yazar, after_author = after_book.split(",", 1)
        yazar = yazar.strip().strip('"')
        after_author = after_author.lstrip()

        matched_tema = None
        alinti = None
        for t in sorted(KNOWN_THEMES, key=len, reverse=True):
            prefix = t + ","
            if after_author.startswith(prefix):
                matched_tema = t
                alinti = after_author[len(prefix) :].strip()
                break

        if matched_tema is None:
            t_part, a_part = after_author.split(",", 1)
            matched_tema = t_part.strip().strip('"')
            alinti = a_part.strip()

        if len(alinti) >= 2 and alinti.startswith('"') and alinti.endswith('"'):
            alinti = alinti[1:-1]

        rows.append({
            "id": row_id,
            "kitap": kitap,
            "yazar": yazar,
            "tema": matched_tema,
            "alinti": alinti,
        })

    return pd.DataFrame(rows)


def preprocess_with_steps(text: str, step1_mod, step2_mod) -> str:
    cleaned = step1_mod.clean_text_step1(text)
    _, filtered = step2_mod.tokenize_and_filter_step2(cleaned)
    return filtered


def expand_query(clean_query: str) -> str:
    tokens = clean_query.split()
    expanded = list(tokens)
    for tok in tokens:
        if tok in YAKIN_KELIMELER:
            expanded.extend(YAKIN_KELIMELER[tok])
    return " ".join(expanded)


def prepare_ngram_index(
    csv_path: Path | None = None,
    ngram_range: tuple[int, int] = (1, 2),
):
    step2_mod = load_module_from_file("step2_mod", "tokenizasyon ve stop word temizleme.py")
    step1_mod = load_module_from_file("step1_mod", "buyuk_kucuk_harf_donusumu.py")

    if csv_path is None:
        csv_path = Path(__file__).resolve().parent / "turkce_kisisel_gelisim_alintilari.csv"

    df = parse_quotes_csv(csv_path)
    arama_ham = df["alinti"].fillna("").astype(str) + " " + df["tema"].fillna("").astype(str)
    df["arama_metni"] = arama_ham.apply(lambda x: preprocess_with_steps(x, step1_mod, step2_mod))

    ngram_vec = TfidfVectorizer(ngram_range=ngram_range)
    X_ngram = ngram_vec.fit_transform(df["arama_metni"])

    return df, step1_mod, step2_mod, ngram_vec, X_ngram


def search_with_ngram(
    query: str,
    yazar_secimi: str = "Tümü",
    tema_secimi: str = "Tümü",
    min_similarity: float = 0.05,
    top_k: int = 5,
    index_data=None,
) -> pd.DataFrame:
    if index_data is None:
        index_data = prepare_ngram_index()

    df, step1_mod, step2_mod, ngram_vec, X_ngram = index_data
    df = df.reset_index(drop=True)
    sonuc_df = df[["id", "kitap", "yazar", "tema", "alinti"]].copy()

    if yazar_secimi != "Tümü":
        sonuc_df = sonuc_df[sonuc_df["yazar"] == yazar_secimi]

    if tema_secimi != "Tümü":
        sonuc_df = sonuc_df[sonuc_df["tema"] == tema_secimi]

    if not query.strip():
        sonuc_df["benzerlik_skoru"] = np.nan
        return sonuc_df.reset_index(drop=True)

    clean_query = expand_query(preprocess_with_steps(query, step1_mod, step2_mod))
    if not clean_query:
        return pd.DataFrame(columns=["id", "kitap", "yazar", "tema", "alinti", "benzerlik_skoru"])

    q_vec = ngram_vec.transform([clean_query])
    scores = cosine_similarity(q_vec, X_ngram).flatten()

    sonuc_df["benzerlik_skoru"] = np.round(scores[sonuc_df.index], 4)
    sonuc_df = sonuc_df[sonuc_df["benzerlik_skoru"] >= min_similarity]
    sonuc_df = sonuc_df.sort_values(by="benzerlik_skoru", ascending=False).head(top_k)
    return sonuc_df.reset_index(drop=True)


if __name__ == "__main__":
    sample_query = "alışkanlık oluşturma"
    sonuclar = search_with_ngram(sample_query, top_k=5)
    print(f"Sorgu: '{sample_query}'\n")
    print(sonuclar.to_string(index=False))