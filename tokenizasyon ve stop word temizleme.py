import importlib.util
from pathlib import Path
import pandas as pd

TURKISH_STOPWORDS = {
    "acaba", "ama", "ancak", "arada", "artık", "aslında", "ayrıca", "az", "bana", "bazen",
    "bazı", "bazıları", "belki", "ben", "beni", "benim", "beş", "bile", "bilhassa", "bir",
    "birçok", "biri", "birisi", "birkaç", "birşey", "birşeyi", "biz", "bize", "bizi", "bizim",
    "böyle", "böylece", "bu", "buna", "bunda", "bundan", "bunu", "bunun", "burada", "çok",
    "çoğu", "çoğunu", "çoğuna", "çoğunda", "da", "daha", "de", "değil", "diye", "dokuz",
    "dolayı", "dört", "edecek", "eden", "ederek", "edilecek", "ediliyor", "edilmesi", "ediyor",
    "eğer", "elli", "en", "etmek", "etmesi", "etti", "ettiği", "ettiğini", "gibi", "göre",
    "halen", "hangi", "hatta", "hem", "henüz", "hep", "hepsi", "hepsini", "hepsine", "her",
    "herhangi", "herkes", "herkese", "herkesi", "hiç", "hiçbir", "için", "içinde", "iki",
    "ile", "ilgili", "ise", "işte", "itibaren", "itibariyle", "kadar", "karşın", "katrilyon",
    "kendi", "kendine", "kendini", "kendisi", "kendisine", "kendisini", "kez", "ki", "kim",
    "kime", "kimi", "kimin", "kimisi", "mı", "mi", "mu", "mü", "nasıl", "ne", "neden",
    "nedenle", "nerde", "nerede", "nereden", "nereye", "nesi", "neyse", "niçin", "niye",
    "o", "olan", "olarak", "oldu", "olduğu", "olduğunu", "olduklarını", "olmak", "olması",
    "olmayan", "olmaz", "olsa", "olsun", "olup", "olur", "olursa", "oluyor", "on", "ona",
    "ondan", "onlar", "onlara", "onlardan", "onları", "onların", "onu", "onun", "orada",
    "otuz", "oysa", "pek", "rağmen", "sadece", "sanki", "sekiz", "sen", "senden", "seni",
    "senin", "şey", "şeyden", "şeyi", "şeyler", "şöyle", "şu", "şuna", "şunda", "şundan",
    "şunu", "şunun", "tamam", "tüm", "tümü", "tümünü", "üç", "üzere", "var", "vardı",
    "varlık", "ve", "veya", "veyahut", "ya", "yani", "yapacak", "yapmak", "yapması", "yaptı",
    "yaptığı", "yaptığını", "yaptıkları", "yapıyor", "yedi", "yerine", "yetmiş", "yine",
    "yirmi", "yok", "yüz", "zaten", "zaman", "ziyade"
}


def _load_step1_module():
    step1_path = Path(__file__).resolve().parent / "buyuk_kucuk_harf_donusumu.py"
    spec = importlib.util.spec_from_file_location("step1_mod", step1_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tokenize_and_filter_step2(clean_text: str) -> tuple[list[str], str]:
    tokens = clean_text.split()
    filtered = [t for t in tokens if t not in TURKISH_STOPWORDS and len(t) > 1]
    return filtered, " ".join(filtered)


def run_step2(csv_path: Path | None = None) -> pd.DataFrame:
    step1_mod = _load_step1_module()
    df = step1_mod.run_step1(csv_path)
    df["adim2_tokens"] = df["adim1_temiz"].apply(lambda x: tokenize_and_filter_step2(x)[0])
    df["adim2_temiz"] = df["adim1_temiz"].apply(lambda x: tokenize_and_filter_step2(x)[1])
    return df


if __name__ == "__main__":
    df_step2 = run_step2()
    print(df_step2[["id", "kitap", "adim2_temiz"]].head())