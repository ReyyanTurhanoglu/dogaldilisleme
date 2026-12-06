import importlib.util
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Alıntı Arama Motoru",
    page_icon="🔎",
    layout="wide",
)

st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(135deg, #c4b5fd 0%, #a78bfa 100%);
            padding: 1.6rem 2rem;
            border-radius: 16px;
            color: #1e1b4b;
            margin-bottom: 1.4rem;
            border: 1px solid #8b5cf6;
            box-shadow: 0 4px 14px rgba(109, 40, 217, 0.16);
        }
        .main-header h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.8rem;
            font-weight: 700;
            color: #2e1065;
        }
        .main-header p {
            margin: 0;
            color: #3b0764;
            font-size: 0.98rem;
        }
        .quote-card {
            background-color: #ffffff;
            border: 1px solid #e9d5ff;
            border-left: 5px solid #7c3aed;
            border-radius: 12px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 8px rgba(91, 33, 182, 0.06);
        }
        .quote-title {
            font-size: 1.12rem;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 0.3rem;
        }
        .quote-meta {
            font-size: 0.88rem;
            color: #475569;
            margin-bottom: 0.75rem;
        }
        .quote-text {
            font-size: 0.98rem;
            color: #1e293b;
            font-style: italic;
            line-height: 1.55;
            margin-bottom: 0.75rem;
        }
        .score-badge {
            display: inline-block;
            background-color: #f5f3ff;
            color: #5b21b6;
            border: 1px solid #ddd6fe;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
        }
        .quiz-box {
            background-color: #faf5ff;
            border: 1px solid #d8b4fe;
            border-radius: 14px;
            padding: 1.25rem 1.4rem;
            margin-bottom: 1.1rem;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #ede9fe 0%, #ddd6fe 100%);
            border-right: 1px solid #c4b5fd;
        }
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] .stMarkdown p,
        [data-testid="stSidebar"] .stCaption {
            color: #2e1065;
        }
        [data-testid="stAlert"] {
            background-color: #ede9fe;
            color: #3b0764;
            border: 1px solid #c4b5fd;
            border-radius: 12px;
        }
        [data-testid="stAlert"] p {
            color: #3b0764;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

VARSAYILAN_ESIK = 0.05

SORU_1_SECENEKLER = {
    "A) Sınav stresi": {
        "tema": "Öğrenme",
        "sorgu": "Öğrenme kaygı stres sınav odaklanma çalışma düzeni",
    },
    "B) Arkadaşlık ilişkileri": {
        "tema": "İletişim ve İlişkiler",
        "sorgu": "İletişim ve İlişkiler arkadaşlık güven sınır anlaşılma",
    },
    "C) Mobbinge uğramak": {
        "tema": "Dayanıklılık",
        "sorgu": "Dayanıklılık baskı sınır özgüven güçlü kalma dönüşüm",
    },
}

SORU_2_SECENEKLER = {
    "A) Zihnimi toparlayamıyor, odaklanmakta zorlanıyorum": {
        "tema": "Hedef",
        "sorgu": "Hedef odaklanma dikkat dağınıklığı plan disiplin adım adım",
    },
    "B) Kendimi yalnız, kırgın veya değersiz hissediyorum": {
        "tema": "Öz Şefkat ve Özdeğer",
        "sorgu": "Öz Şefkat ve Özdeğer yalnızlık kırgınlık özdeğer şefkat kabul",
    },
    "C) Yıpranmış hissediyor, sınır koymak ya da nefes almak istiyorum": {
        "tema": "Mutluluk",
        "sorgu": "Mutluluk yorgunluk huzur denge sınır koymak nefes almak",
    },
}

SORU_3_SECENEKLER = {
   "A) Kendi içime dönüp farkındalık kazanmak": {
        "tema": "Farkındalık ve İç Dünya",
        "sorgu": "Farkındalık ve İç Dünya iç dünya gözlem farkındalık sükunet",
    },
    "B) Hayatımın amacını ve değerlerimi netleştirmek": {
        "tema": "Anlam",
        "sorgu": "Anlam değerler amaç yön arayışı içsel denge",
    },
    "C) Sınırlarımı çizmeyi ve özgürleşmeyi öğrenmek": {
        "tema": "Dayanıklılık",
        "sorgu": "Dayanıklılık sınır sınırlar özgürleşme özdeğer denge güç",
    },
}


def _load_ngram_module():
    file_path = Path(__file__).resolve().parent / "ngram.py"
    spec = importlib.util.spec_from_file_location("ngram_mod", file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@st.cache_resource
def load_engine():
    ngram_mod = _load_ngram_module()
    index_data = ngram_mod.prepare_ngram_index(ngram_range=(1, 2))
    return ngram_mod, index_data


def _render_quote_cards(sonuclar: pd.DataFrame, baslik: str) -> None:
    if sonuclar.empty:
        st.warning("Seçili kriterlere uygun alıntı bulunamadı.")
        return

    st.subheader(baslik)
    for idx, row in sonuclar.iterrows():
        skor_html = (
            f'<span class="score-badge">Kosinüs Benzerliği: {row["benzerlik_skoru"]:.4f}</span>'
            if pd.notna(row["benzerlik_skoru"])
            else '<span class="score-badge">Filtre Listelemesi</span>'
        )
        st.markdown(
            f"""
            <div class="quote-card">
                <div class="quote-title">{idx + 1}. {row['kitap']}</div>
                <div class="quote-meta"><strong>Yazar:</strong> {row['yazar']} &nbsp;|&nbsp; <strong>Tema:</strong> {row['tema']}</div>
                <div class="quote-text">“{row['alinti']}”</div>
                {skor_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


ngram_mod, index_data = load_engine()
df_main = index_data[0]

st.markdown(
    """
    <div class="main-header">
        <h1>🔎 Kişisel Gelişim Alıntıları Arama Motoru</h1>
        <p>Ön işleme, N-Gram vektörleştirme ve kosinüs benzerliği adımlarıyla en yakın kitap alıntılarını ve sana uygun kitabı keşfedin.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ Arama Ayarları")
    yazarlar = ["Tümü"] + sorted(df_main["yazar"].dropna().unique().tolist())
    secili_yazar = st.selectbox("Yazar Filtresi", options=yazarlar, index=0)

    temalar = ["Tümü"] + sorted(df_main["tema"].dropna().unique().tolist())
    secili_tema = st.selectbox("Ana Tema Filtresi", options=temalar, index=0)

    st.caption(f"Toplam kayıt: **{len(df_main)}** alıntı")

if "sorgu_metni" not in st.session_state:
    st.session_state.sorgu_metni = ""
if "bekleyen_sorgu" in st.session_state:
    st.session_state.sorgu_metni = st.session_state.pop("bekleyen_sorgu")

sekme_arama, sekme_test = st.tabs(
    ["🔍 Alıntı Arama", "📝 Etkileşimli Kitap Öneri Formu"]
)

with sekme_arama:
    st.markdown("**Hızlı Sorgu Örnekleri:**")
    ornek_sorgular = [
        ("💬", "iletişim becerileri"),
        ("🌱", "özgüven kazanma"),
        ("🔁", "alışkanlık oluşturma"),
        ("🛡️", "sınır çizme"),
    ]
    cols = st.columns(len(ornek_sorgular))

    for col, (ikon, ornek) in zip(cols, ornek_sorgular):
        if col.button(f"{ikon} {ornek}", use_container_width=True):
            st.session_state.bekleyen_sorgu = ornek
            st.rerun()

    sorgu = st.text_input(
        "Aramak istediğiniz kavram, duygu veya cümleyi girin:",
        key="sorgu_metni",
        placeholder="Örn: kaygı, depresyon, terapi...",
    )

    filtre_aktif = (secili_yazar != "Tümü") or (secili_tema != "Tümü")

    if sorgu.strip() or filtre_aktif:
        sonuclar = ngram_mod.search_with_ngram(
            query=sorgu,
            yazar_secimi=secili_yazar,
            tema_secimi=secili_tema,
            min_similarity=VARSAYILAN_ESIK,
            top_k=5,
            index_data=index_data,
        )
        baslik = (
            f"En Yakın {len(sonuclar)} Sonuç"
            if sorgu.strip()
            else f"Filtreye Uyan Tüm Kayıtlar ({len(sonuclar)})"
        )
        _render_quote_cards(sonuclar, baslik)
    else:
        st.info(
            "Arama yapmak için yukarıdaki kutuya bir sorgu yazın, örnek butonlardan birine tıklayın veya sol menüden yazar/tema seçin."
        )

with sekme_test:
    st.markdown(
        """
        <div class="quiz-box">
            <strong>Etkileşimli Kitap Öneri Testi</strong><br>
            3 kısa soruyu yanıtlayın; seçimleriniz birleştirilip <code>(1, 2)</code> N-Gram TF-IDF ve kosinüs benzerliği modeline sorgu olarak gönderilsin ve en yüksek kosinüs benzerliğine sahip kitap önerilsin.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("kitap_oneri_formu"):
        yanit_1 = st.radio(
            "1. Son zamanlarda hayatınızda hangi konuda sorun yaşıyorsunuz?",
            options=list(SORU_1_SECENEKLER.keys()),
            index=None,
        )
        yanit_2 = st.radio(
            "2. Bu durum seni en çok nasıl etkiliyor?",
            options=list(SORU_2_SECENEKLER.keys()),
            index=None,
        )
        yanit_3 = st.radio(
            "3. Şu an sana en iyi gelecek yaklaşım hangisi?",
            options=list(SORU_3_SECENEKLER.keys()),
            index=None,
        )
        gonderildi = st.form_submit_button("✨ Bana Uygun Kitabı Bul", use_container_width=True)

    if gonderildi:
        if yanit_1 is None or yanit_2 is None or yanit_3 is None:
            st.warning("Lütfen öneri alabilmek için 3 sorunun tamamında bir şık seçin.")
        else:
            s1 = SORU_1_SECENEKLER[yanit_1]
            s2 = SORU_2_SECENEKLER[yanit_2]
            s3 = SORU_3_SECENEKLER[yanit_3]

            birlesik_sorgu = f"{s1['sorgu']} {s2['sorgu']} {s3['sorgu']}"

            test_sonuclari = ngram_mod.search_with_ngram(
                query=birlesik_sorgu,
                yazar_secimi=secili_yazar,
                tema_secimi="Tümü",
                min_similarity=0.0,
                top_k=1,
                index_data=index_data,
            )

            if test_sonuclari.empty:
                st.warning("Seçili kriterlere uygun kitap bulunamadı.")
            else:
                en_uygun = (
                    test_sonuclari.sort_values(by="benzerlik_skoru", ascending=False)
                    .iloc[[0]]
                    .reset_index(drop=True)
                )
                _render_quote_cards(en_uygun, "Sana En Uygun Kitap")