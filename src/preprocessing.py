"""Modul text preprocessing khusus komentar YouTube Bahasa Indonesia untuk deteksi judi online."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# Kata penting (domain judi online, ajakan, & negasi) yang TIDAK boleh dihapus oleh stopword removal
KEEP_WORDS = {
    "tidak",
    "bukan",
    "jangan",
    "belum",
    "tanpa",
    "gratis",
    "bonus",
    "daftar",
    "ketik",
    "main",
    "menang",
    "pasti",
    "anti",
    "dapat",
    "cari",
    "cuan",
    "hari",
    "ini",
    "no",
    "1",
    "baru",
    "lagi",
    "langsung",
    "buruan",
    "gas",
    "gass",
    "cuman",
    "cuma",
    "info",
    "link",
}

# Kamus normalisasi bahasa gaul / singkatan umum pada komentar YouTube Indonesia
SLANG_MAP: Dict[str, str] = {
    "yg": "yang",
    "ga": "tidak",
    "gak": "tidak",
    "gk": "tidak",
    "nggak": "tidak",
    "enggak": "tidak",
    "tdk": "tidak",
    "udh": "sudah",
    "udah": "sudah",
    "sdh": "sudah",
    "blm": "belum",
    "belom": "belum",
    "dgn": "dengan",
    "utk": "untuk",
    "bgt": "banget",
    "bgtu": "begitu",
    "jd": "jadi",
    "jdi": "jadi",
    "krn": "karena",
    "karna": "karena",
    "sm": "sama",
    "sama2": "sama",
    "tp": "tapi",
    "tpi": "tapi",
    "klo": "kalau",
    "kalo": "kalau",
    "kl": "kalau",
    "dr": "dari",
    "dri": "dari",
    "sy": "saya",
    "aku": "saya",
    "ak": "saya",
    "km": "kamu",
    "kmu": "kamu",
    "org": "orang",
    "orng": "orang",
    "bkn": "bukan",
    "bs": "bisa",
    "bwt": "buat",
    "bt": "buat",
    "dlm": "dalam",
    "pd": "pada",
    "dpt": "dapat",
    "dpn": "depan",
    "skrg": "sekarang",
    "skg": "sekarang",
    "nnt": "nanti",
    "nti": "nanti",
    "aja": "saja",
    "aj": "saja",
    "ae": "saja",
    "bnyk": "banyak",
    "byk": "banyak",
    "dtg": "datang",
    "lg": "lagi",
    "lgi": "lagi",
    "msh": "masih",
    "mash": "masih",
    "emg": "memang",
    "emang": "memang",
    "pke": "pakai",
    "pake": "pakai",
    "pk": "pakai",
    "tau": "tahu",
    "thn": "tahun",
    "jm": "jam",
    "min": "admin",
    "mimin": "admin",
    "boskuh": "bosku",
    "dp": "depo",
    "d3p0": "depo",
    "jp": "jackpot",
    "wd": "withdraw",
    "wede": "withdraw",
    "gacorr": "gacor",
    "gacorrr": "gacor",
    "slott": "slot",
    "slottt": "slot",
    "maxwinn": "maxwin",
    "rungkad": "rungkad",
    "rungkadd": "rungkad",
    "jekpot": "jackpot",
    "jekpottt": "jackpot",
    "togel": "togel",
    "tot0": "toto",
}

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_MENTION_RE = re.compile(r"@[A-Za-z0-9_.-]+")
_EMOJI_SHORTCODE_RE = re.compile(r":[a-zA-Z0-9_+-]{2,}:")
_CONTROL_RE = re.compile(r"[\r\n\t\x00-\x1f\x7f-\x9f]+")
_UNICODE_EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002600-\U000027BF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\u200d\ufe0f"
    "]+",
    flags=re.UNICODE,
)
# Menyatukan kata yang disamarkan dengan pemisah titik/underscore/strip, mis. s.l.o.t -> slot
_OBFUSCATED_SEP_RE = re.compile(r"\b(?:[a-z0-9][._-]){2,}[a-z0-9]\b")
# Menyatukan huruf tunggal terpisah spasi minimal 4 karakter, mis. s l o t -> slot
_SPACED_LETTERS_RE = re.compile(r"(?<![a-z0-9])(?:[a-z]\s){3,}[a-z](?![a-z0-9])")
_ELONGATION_RE = re.compile(r"([a-z])\1{2,}")

_STEMMER = None
_STOPWORDS = None
_STEM_CACHE: Dict[str, str] = {}


def _get_nlp_tools():
    """Inisialisasi lazy stemmer dan daftar stopword Sastrawi."""
    global _STEMMER, _STOPWORDS
    if _STEMMER is None:
        _STEMMER = StemmerFactory().create_stemmer()
    if _STOPWORDS is None:
        base_sw = set(StopWordRemoverFactory().get_stop_words())
        _STOPWORDS = base_sw - KEEP_WORDS
    return _STEMMER, _STOPWORDS


def stem_cached(token: str) -> str:
    """Melakukan stemming Bahasa Indonesia menggunakan cache dictionary agar cepat."""
    if token not in _STEM_CACHE:
        stemmer, _ = _get_nlp_tools()
        _STEM_CACHE[token] = stemmer.stem(token)
    return _STEM_CACHE[token]


def normalize_unicode(text: str) -> str:
    """Normalisasi Unicode NFKC untuk mengubah font aneh/stylized menjadi karakter standar."""
    return unicodedata.normalize("NFKC", text)


# Pola Konteks Protes / Anti-Judol (agar keluhan penonton tentang spam slot tetap diklasifikasikan Normal = 0)
PROTEST_PATTERNS = re.compile(
    r"\b(?:"
    r"blokir|blok|stop|haram|iklan|iklane|spam|resah|meresahkan|ganggu|menganggu|ngriseni|"
    r"asu|asuu|bajing|bajingan|laknat|lucknutt|bosok|utek|utekk|utekke|neroko|nroko|neraka|"
    r"jangan|ora|ra|tidak|bukan|moh|mohh|matamu|matamuu|ndase|ndhas|kntol|kontol|gatel|gjlss|"
    r"diem|maido|berantas|buzzer|bot|jebool|ngising|njebluk|hancur|sesal|menyesal|"
    r"bakule|bakuke|komenan|promosi\s+slot|iklan\s+slot|jogja\s+anti|anti\s+slot|anti\s+judol|"
    r"jigur|njelei|ngrusak|mripat|knp\s+slot|slot\s+mulu|slot\s+wae|hari\s+gin\s+slot|"
    r"sok\s+asik|serang\s+bandar|dongakke|dongake|mending\s+jogo|parkir"
    r")\b"
)

# Pola Nama Situs / Brand Judi Online (akhiran 4d, toto, togel, win, slot, bet, 88, 77, 99, 138, 303, 777, 888, dll.)
BRAND_PATTERNS = re.compile(
    r"\b(?:"
    r"pas4d|wisdomtoto|meteorwin|bwtogel|natunatoto|garuda4d|alexistogel|"
    r"[a-z]{3,}(?:4d|toto|togel|win|bet|88|77|99|123|138|188|288|303|365|555|777|888|999)|"
    r"(?:slot|gacor|jp|maxwin|toto|togel|depo|zeus|hoki|cuan)[0-9]{2,4}"
    r")\b"
)

# Frasa Promosi Judi Online Berkeyakinan Tinggi
STRONG_JUDOL_PHRASES = re.compile(
    r"\b(?:"
    r"slot\s+gacor|link\s+gacor|info\s+link|gacor\s+hari|gacor\s+parah|gacor\s+maxwin|main\s+gacor|"
    r"situs\s+slot|situs\s+judi|situs\s+gacor|situs\s+terpercaya|bo\s+gacor|bo\s+terpercaya|"
    r"judi\s+slot|judi\s+online|slot\s+online|main\s+slot|daftar\s+slot|link\s+slot|"
    r"maxwin|freebet|freechip|new\s*member|bonus\s+new|bonus\s+chip|bonus\s+member|bonus\s+deposit|bonus\s+100|"
    r"depo\s+\d+|deposit\s+\d+|wd\s+\d+|withdraw\s+\d+|modal\s+\d+|"
    r"dapat\s*\d+\s*rb|\d+\s*rb\s+gratis|garansi\s+kalah|garansi\s+kekalahan|garansi\s+100|"
    r"anti\s+rungkad|pasti\s+jackpot|pasti\s+jp|pasti\s+maxwin|pasti\s+gacor|pasti\s+bayar|gampang\s+menang|gampang\s+maxwin|auto\s+maxwin|"
    r"ladang\s+cuan|cari\s+cuan|tempat\s+cuan|banjir\s+scatter|banjir\s+jp|jp\s+paus|jackpot\s+paus|"
    r"pragmatic|pg\s*soft|mahjong\s+ways|kakek\s+zeus|gates\s+of\s+olympus|starlight\s+princess|sweet\s+bonanza|"
    r"scatter\s+hitam|rtp\s+live|rtp\s+slot|pola\s+gacor|pola\s+slot|jam\s+gacor|petir\s+x\d+|perkalian\s+x\d+|"
    r"ketik\s+google|ketik\s+di\s+google|cari\s+di\s+google|link\s+di\s+bio|cek\s+bio|link\s+alternatif|daftar\s+sekarang"
    r")\b"
)

# Kata Kunci Domain Judi Online (Indikator Menengah-Kuat)
JUDOL_DOMAIN_TERMS = {
    "slot",
    "gacor",
    "maxwin",
    "jackpot",
    "depo",
    "deposit",
    "withdraw",
    "freebet",
    "freechip",
    "newmember",
    "togel",
    "toto",
    "zeus",
    "mahjong",
    "scatter",
    "pragmatic",
    "rtp",
    "rungkad",
    "cuan",
    "vip",
    "garansi",
    "bonus",
    "chip",
}

MONEY_PATTERN = re.compile(
    r"\b(?:\d+\s*(?:rb|ribu|jt|juta|k)|dapat\d+[a-z]*|x\d{2,4}|\d+%)\b"
)


def compute_domain_signal(cleaned_text: str) -> Tuple[float, List[Tuple[str, float]]]:
    """Menghitung sinyal semantik domain judi online & deteksi konteks protes penonton.

    Mengatasi bias dataset live chat (di mana banyak penonton memakai kata 'slot' untuk memprotes spam)
    sekaligus memastikan komentar promosi judol baru dengan nama situs atau istilah slot/gacor/depo/maxwin
    di luar dataset latih tetap terdeteksi akurat.
    """
    if not cleaned_text or not cleaned_text.strip():
        return 0.0, []

    toks = set(cleaned_text.split())
    is_protest = bool(PROTEST_PATTERNS.search(cleaned_text))
    brands = sorted(set(BRAND_PATTERNS.findall(cleaned_text)))
    phrases = sorted(set(STRONG_JUDOL_PHRASES.findall(cleaned_text)))
    domain_hits = sorted(toks & JUDOL_DOMAIN_TERMS)
    money_hits = sorted(set(MONEY_PATTERN.findall(cleaned_text)))
    action_hits = sorted(
        toks
        & {
            "daftar",
            "ketik",
            "google",
            "link",
            "main",
            "gas",
            "gass",
            "buru",
            "menang",
            "gratis",
            "pasti",
            "situs",
            "bo",
            "login",
            "akun",
            "bio",
        }
    )

    bonus = 0.0
    reasons: List[Tuple[str, float]] = []

    if is_protest:
        bonus -= 1.35
        reasons.append(("Konteks Protes / Keluhan Anti-Judol Penonton", -1.35))
        return bonus, reasons

    if brands:
        b_score = 1.45 * len(brands)
        bonus += b_score
        reasons.append((f"Pola Nama Situs/Brand Judi Online ({', '.join(brands)})", b_score))

    if phrases:
        p_score = 1.35 * len(phrases)
        bonus += p_score
        reasons.append((f"Frasa Promosi Judi Online ({', '.join(phrases)})", p_score))

    if len(domain_hits) >= 2:
        d_score = 0.70 * len(domain_hits)
        bonus += d_score
        reasons.append((f"Kombinasi Istilah Judi Online ({', '.join(domain_hits)})", d_score))
    elif len(domain_hits) == 1:
        kw = domain_hits[0]
        if money_hits:
            m_score = 1.30
            bonus += m_score
            reasons.append((f"Istilah Judol + Nominal Promosi ({kw} + {', '.join(money_hits)})", m_score))
        elif action_hits:
            a_score = 1.25
            bonus += a_score
            reasons.append((f"Istilah Judol + Ajakan Promosi ({kw} + {', '.join(action_hits)})", a_score))
        elif kw in {"maxwin", "freebet", "freechip", "newmember", "jackpot", "pragmatic", "scatter", "zeus", "rtp", "togel"}:
            s_score = 1.35
            bonus += s_score
            reasons.append((f"Istilah Eksklusif Judi Online ({kw})", s_score))
        elif kw in {"slot", "gacor"} and "jogja" not in toks:
            sg_score = 1.20
            bonus += sg_score
            reasons.append((f"Kata Kunci Utama Judi Online ({kw})", sg_score))

    return bonus, reasons


def clean_text(
    text: object,
    *,
    keep_digits: bool = True,
    use_stemming: bool = True,
    remove_stopwords: bool = True,
) -> str:
    """Membersihkan dan menormalisasi satu teks komentar YouTube.

    Tahapan:
    1. Normalisasi Unicode NFKC (mengatasi font matematika/stylized seperti 𝐆𝐀𝐂𝐎𝐑, 𝗱𝗽 𝟭𝟬𝟬).
    2. Hapus karakter kontrol, URL, mention (@username), shortcode emoji (:fire:), & emoji Unicode.
    3. Case folding (lowercase).
    4. De-obfuscation kata yang disamarkan (s.l.o.t -> slot, s l o t -> slot) dan pembersihan tanda baca.
    5. Normalisasi kata gaul/singkatan, stopword removal, dan stemming Sastrawi dengan cache.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""

    s = str(text)
    if not s.strip():
        return ""

    # 1. Normalisasi Unicode NFKC
    s = normalize_unicode(s)

    # 2. Hapus noise struktural sebelum case folding / tanda baca
    s = _CONTROL_RE.sub(" ", s)
    s = _URL_RE.sub(" ", s)
    s = _MENTION_RE.sub(" ", s)
    s = _EMOJI_SHORTCODE_RE.sub(" ", s)
    s = _UNICODE_EMOJI_RE.sub(" ", s)

    # 3. Case folding
    s = s.lower()

    # 4. De-obfuscation & pembersihan tanda baca
    s = _OBFUSCATED_SEP_RE.sub(lambda m: re.sub(r"[._-]", "", m.group(0)), s)
    if keep_digits:
        s = re.sub(r"[^a-z0-9\s]", " ", s)
    else:
        s = re.sub(r"[^a-z\s]", " ", s)

    s = _SPACED_LETTERS_RE.sub(lambda m: m.group(0).replace(" ", ""), s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return ""

    # 5. Normalisasi slang, pemendekan huruf berlebih (3+), stopword removal, & stemming
    _, stopwords = _get_nlp_tools()
    tokens: List[str] = []
    for raw_tok in s.split():
        tok = SLANG_MAP.get(raw_tok, raw_tok)
        tok = _ELONGATION_RE.sub(r"\1", tok)
        tok = SLANG_MAP.get(tok, tok)
        if remove_stopwords and tok in stopwords:
            continue
        if use_stemming:
            tok = stem_cached(tok)
        if not tok:
            continue
        if remove_stopwords and tok in stopwords:
            continue
        tokens.append(tok)

    return " ".join(tokens)


def preprocess_series(
    texts: Iterable[object],
    *,
    keep_digits: bool = True,
    use_stemming: bool = True,
    remove_stopwords: bool = True,
) -> List[str]:
    """Memproses sekumpulan komentar menjadi list teks bersih."""
    return [
        clean_text(
            t,
            keep_digits=keep_digits,
            use_stemming=use_stemming,
            remove_stopwords=remove_stopwords,
        )
        for t in texts
    ]


@dataclass
class CleaningStats:
    raw_rows: int
    missing_message_rows: int
    non_null_rows: int
    empty_after_preprocess_rows: int
    non_empty_rows: int
    exact_duplicate_raw_messages: int
    dedup_rows: int
    dedup_normal_count: int
    dedup_judol_count: int
    raw_normal_count: int
    raw_judol_count: int


def standardize_label(series: pd.Series) -> pd.Series:
    """Menstandardisasi kolom label menjadi biner 0 (Normal) dan 1 (Judi Online)."""
    mapping = {
        "0": 0,
        "1": 1,
        "normal": 0,
        "non-judol": 0,
        "non_judol": 0,
        "ham": 0,
        "judol": 1,
        "judi": 1,
        "spam": 1,
    }
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(int)
    return series.astype(str).str.strip().str.lower().map(mapping).astype(int)


def load_and_clean_dataset(
    excel_path: str,
    sheet_name: str = "youtube_chat_jogja_clean",
    *,
    keep_digits: bool = True,
    deduplicate: bool = True,
) -> Tuple[pd.DataFrame, CleaningStats]:
    """Membaca dataset Excel asli (read-only), membersihkan teks, dan mencatat statistik pembersihan."""
    df_raw = pd.read_excel(excel_path, sheet_name=sheet_name)
    raw_rows = len(df_raw)

    df = df_raw.copy()
    df["label"] = standardize_label(df["label"])
    raw_normal_count = int((df["label"] == 0).sum())
    raw_judol_count = int((df["label"] == 1).sum())

    missing_mask = df["message"].isna() | (df["message"].astype(str).str.strip() == "")
    missing_message_rows = int(missing_mask.sum())
    df = df.loc[~missing_mask].copy()
    non_null_rows = len(df)

    exact_duplicate_raw_messages = int(df["message"].astype(str).duplicated().sum())

    df["raw_message"] = df["message"].astype(str)
    df["nfkc_message"] = df["raw_message"].apply(normalize_unicode)
    df["cleaned_text"] = preprocess_series(df["raw_message"], keep_digits=keep_digits)

    empty_mask = df["cleaned_text"].str.strip() == ""
    empty_after_preprocess_rows = int(empty_mask.sum())
    df = df.loc[~empty_mask].copy()
    non_empty_rows = len(df)

    if deduplicate:
        df = df.drop_duplicates(subset=["cleaned_text", "label"]).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    stats = CleaningStats(
        raw_rows=raw_rows,
        missing_message_rows=missing_message_rows,
        non_null_rows=non_null_rows,
        empty_after_preprocess_rows=empty_after_preprocess_rows,
        non_empty_rows=non_empty_rows,
        exact_duplicate_raw_messages=exact_duplicate_raw_messages,
        dedup_rows=len(df),
        dedup_normal_count=int((df["label"] == 0).sum()),
        dedup_judol_count=int((df["label"] == 1).sum()),
        raw_normal_count=raw_normal_count,
        raw_judol_count=raw_judol_count,
    )
    return df, stats
