"""
Script Generator Presentasi PowerPoint (.pptx)
Judul: Deteksi Komentar Judi Online pada Video YouTube Menggunakan Support Vector Machine (SVM)
Mengintegrasikan seluruh hasil laporan, tabel eksperimen, grafik visualisasi, dan speaker notes.
"""

from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# Direktori proyek
BASE_DIR = Path(r"D:\semester 5\Machine Learning")
FIG_DIR = BASE_DIR / "outputs" / "figures"
OUT_PPTX = BASE_DIR / "Presentasi_Deteksi_Komentar_Judol_SVM.pptx"

# Palet Warna Modern & Akademis
C_NAVY_DARK = RGBColor(15, 23, 42)     # #0F172A - Slate 900
C_NAVY_MED = RGBColor(30, 41, 59)      # #1E293B - Slate 800
C_BLUE_PRIMARY = RGBColor(37, 99, 235) # #2563EB - Blue 600
C_BLUE_LIGHT = RGBColor(239, 246, 255) # #EFF6FF - Blue 50
C_BLUE_BORDER = RGBColor(191, 219, 254)# #BFDBFE - Blue 200
C_TEAL = RGBColor(13, 148, 136)        # #0D9488 - Teal 600
C_TEAL_LIGHT = RGBColor(240, 253, 250) # #F0FDFA - Teal 50
C_GREEN = RGBColor(22, 163, 74)        # #16A34A - Green 600
C_GREEN_LIGHT = RGBColor(240, 253, 244)# #F0FDF4 - Green 50
C_AMBER = RGBColor(217, 119, 6)        # #D97706 - Amber 600
C_AMBER_LIGHT = RGBColor(255, 251, 235)# #FFFBEB - Amber 50
C_RED = RGBColor(220, 38, 38)          # #DC2626 - Red 600
C_RED_LIGHT = RGBColor(254, 242, 242)  # #FEF2F2 - Red 50
C_BG_LIGHT = RGBColor(248, 250, 252)   # #F8FAFC - Slate 50
C_WHITE = RGBColor(255, 255, 255)
C_TEXT_DARK = RGBColor(15, 23, 42)
C_TEXT_MUTED = RGBColor(100, 116, 139)
C_BORDER_GRAY = RGBColor(226, 232, 240)

FONT_FAMILY = "Calibri"


def set_slide_bg(slide, color: RGBColor):
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_speaker_notes(slide, text: str):
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text.strip()


def add_header(slide, title_text: str, subtitle_text: str, badge_text: str, slide_num: int, total_slides: int):
    # Top header bar
    header_bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05)
    )
    header_bar.fill.solid()
    header_bar.fill.fore_color.rgb = C_NAVY_DARK
    header_bar.line.fill.background()

    # Accent line below header
    accent = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.05), Inches(13.333), Inches(0.05)
    )
    accent.fill.solid()
    accent.fill.fore_color.rgb = C_BLUE_PRIMARY
    accent.line.fill.background()

    # Badge pill on top right
    badge = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(10.8), Inches(0.28), Inches(2.15), Inches(0.42)
    )
    badge.fill.solid()
    badge.fill.fore_color.rgb = C_BLUE_PRIMARY
    badge.line.fill.background()
    tf_b = badge.text_frame
    tf_b.word_wrap = False
    tf_b.vertical_anchor = MSO_ANCHOR.MIDDLE
    p_b = tf_b.paragraphs[0]
    p_b.alignment = PP_ALIGN.CENTER
    r_b = p_b.add_run()
    r_b.text = badge_text
    r_b.font.name = FONT_FAMILY
    r_b.font.size = Pt(11)
    r_b.font.bold = True
    r_b.font.color.rgb = C_WHITE

    # Title & Subtitle
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.1), Inches(10.1), Inches(0.9))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    p1 = tf.paragraphs[0]
    r1 = p1.add_run()
    r1.text = title_text
    r1.font.name = FONT_FAMILY
    r1.font.size = Pt(22)
    r1.font.bold = True
    r1.font.color.rgb = C_WHITE

    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = subtitle_text
    r2.font.name = FONT_FAMILY
    r2.font.size = Pt(12)
    r2.font.color.rgb = RGBColor(148, 163, 184)

    # Footer bar
    footer_line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.5), Inches(7.12), Inches(12.333), Inches(0.015)
    )
    footer_line.fill.solid()
    footer_line.fill.fore_color.rgb = C_BORDER_GRAY
    footer_line.line.fill.background()

    ft_left = slide.shapes.add_textbox(Inches(0.5), Inches(7.15), Inches(9.0), Inches(0.3))
    tf_fl = ft_left.text_frame
    p_fl = tf_fl.paragraphs[0]
    r_fl = p_fl.add_run()
    r_fl.text = "Deteksi Komentar Judi Online pada Video YouTube Menggunakan Support Vector Machine (SVM) | Machine Learning"
    r_fl.font.name = FONT_FAMILY
    r_fl.font.size = Pt(9.5)
    r_fl.font.color.rgb = C_TEXT_MUTED

    ft_right = slide.shapes.add_textbox(Inches(11.0), Inches(7.15), Inches(1.833), Inches(0.3))
    tf_fr = ft_right.text_frame
    p_fr = tf_fr.paragraphs[0]
    p_fr.alignment = PP_ALIGN.RIGHT
    r_fr = p_fr.add_run()
    r_fr.text = f"Slide {slide_num} / {total_slides}"
    r_fr.font.name = FONT_FAMILY
    r_fr.font.size = Pt(9.5)
    r_fr.font.bold = True
    r_fr.font.color.rgb = C_NAVY_MED


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    bg_color: RGBColor = C_WHITE,
    border_color: RGBColor = C_BORDER_GRAY,
    accent_top_color: RGBColor = None,
    rounded: bool = True,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    card = slide.shapes.add_shape(
        shape_type, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    if rounded and len(card.adjustments) > 0:
        card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    if border_color:
        card.line.color.rgb = border_color
        card.line.width = Pt(1)
    else:
        card.line.fill.background()

    if accent_top_color:
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.08)
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_top_color
        bar.line.fill.background()
    return card


def add_metric_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    value_str: str,
    label_str: str,
    sub_str: str,
    accent_color: RGBColor,
    bg_color: RGBColor = C_WHITE,
):
    add_card(slide, left, top, width, height, bg_color=bg_color, border_color=C_BORDER_GRAY, accent_top_color=accent_color)
    tb = slide.shapes.add_textbox(Inches(left + 0.12), Inches(top + 0.14), Inches(width - 0.24), Inches(height - 0.2))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p_val = tf.paragraphs[0]
    r_val = p_val.add_run()
    r_val.text = value_str
    r_val.font.name = FONT_FAMILY
    r_val.font.size = Pt(22)
    r_val.font.bold = True
    r_val.font.color.rgb = accent_color

    p_lbl = tf.add_paragraph()
    r_lbl = p_lbl.add_run()
    r_lbl.text = label_str
    r_lbl.font.name = FONT_FAMILY
    r_lbl.font.size = Pt(11.5)
    r_lbl.font.bold = True
    r_lbl.font.color.rgb = C_TEXT_DARK

    if sub_str:
        p_sub = tf.add_paragraph()
        r_sub = p_sub.add_run()
        r_sub.text = sub_str
        r_sub.font.name = FONT_FAMILY
        r_sub.font.size = Pt(9.5)
        r_sub.font.color.rgb = C_TEXT_MUTED


def add_fitted_image(slide, img_path: Path, box_left: float, box_top: float, box_w: float, box_h: float, with_frame: bool = True):
    if with_frame:
        add_card(slide, box_left, box_top, box_w, box_h, bg_color=C_WHITE, border_color=C_BORDER_GRAY, rounded=False)
        pad = 0.08
    else:
        pad = 0.0

    avail_w = box_w - 2 * pad
    avail_h = box_h - 2 * pad

    with Image.open(img_path) as im:
        w_px, h_px = im.size
    aspect = w_px / h_px
    box_aspect = avail_w / avail_h

    if aspect > box_aspect:
        final_w = avail_w
        final_h = avail_w / aspect
    else:
        final_h = avail_h
        final_w = avail_h * aspect

    pos_left = box_left + pad + (avail_w - final_w) / 2
    pos_top = box_top + pad + (avail_h - final_h) / 2

    slide.shapes.add_picture(str(img_path), Inches(pos_left), Inches(pos_top), width=Inches(final_w), height=Inches(final_h))


def add_bullet_list(slide, left: float, top: float, width: float, height: float, title: str, items: list, title_color: RGBColor = C_NAVY_DARK, font_size: int = 11):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    if title:
        p0 = tf.paragraphs[0]
        p0.space_after = Pt(6)
        r0 = p0.add_run()
        r0.text = title
        r0.font.name = FONT_FAMILY
        r0.font.size = Pt(font_size + 2.5)
        r0.font.bold = True
        r0.font.color.rgb = title_color

    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if (idx == 0 and not title) else tf.add_paragraph()
        p.space_after = Pt(5)
        if isinstance(item, tuple):
            bold_prefix, rest_text = item
            r_b = p.add_run()
            r_b.text = f"• {bold_prefix}: "
            r_b.font.name = FONT_FAMILY
            r_b.font.size = Pt(font_size)
            r_b.font.bold = True
            r_b.font.color.rgb = C_TEXT_DARK

            r_t = p.add_run()
            r_t.text = rest_text
            r_t.font.name = FONT_FAMILY
            r_t.font.size = Pt(font_size)
            r_t.font.color.rgb = C_NAVY_MED
        else:
            r_t = p.add_run()
            r_t.text = f"• {item}"
            r_t.font.name = FONT_FAMILY
            r_t.font.size = Pt(font_size)
            r_t.font.color.rgb = C_NAVY_MED


def style_table(
    table,
    headers: list,
    rows: list,
    col_widths: list,
    col_alignments: list = None,
    highlight_rows: dict = None,
    font_size: int = 9.5,
    header_bg: RGBColor = C_NAVY_DARK,
):
    highlight_rows = highlight_rows or {}
    for i, w in enumerate(col_widths):
        table.columns[i].width = Inches(w)

    # Header
    for c_idx, h_text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_bg
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = Inches(0.06)
        tf.margin_top = tf.margin_bottom = Inches(0.04)
        p = tf.paragraphs[0]
        p.alignment = col_alignments[c_idx] if col_alignments else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = str(h_text)
        r.font.name = FONT_FAMILY
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    # Data rows
    for r_idx, row_data in enumerate(rows):
        row_bg = highlight_rows.get(r_idx, C_WHITE if r_idx % 2 == 0 else RGBColor(241, 245, 249))
        is_highlighted = r_idx in highlight_rows
        for c_idx, val in enumerate(row_data):
            cell = table.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = row_bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            tf.margin_left = tf.margin_right = Inches(0.06)
            tf.margin_top = tf.margin_bottom = Inches(0.03)
            p = tf.paragraphs[0]
            p.alignment = col_alignments[c_idx] if col_alignments else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_FAMILY
            r.font.size = Pt(font_size)
            r.font.bold = is_highlighted or (c_idx == 0)
            r.font.color.rgb = C_TEXT_DARK


def build_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]
    TOTAL_SLIDES = 15

    # =========================================================================
    # SLIDE 1: COVER SLIDE
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s1, C_NAVY_DARK)

    # Decorative geometric accent bars on left
    s1_bar1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.35), Inches(7.5))
    s1_bar1.fill.solid()
    s1_bar1.fill.fore_color.rgb = C_BLUE_PRIMARY
    s1_bar1.line.fill.background()

    s1_bar2 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.35), Inches(0), Inches(0.12), Inches(7.5))
    s1_bar2.fill.solid()
    s1_bar2.fill.fore_color.rgb = C_TEAL
    s1_bar2.line.fill.background()

    # Badge Top
    badge_cover = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.0), Inches(0.85), Inches(4.5), Inches(0.45))
    badge_cover.fill.solid()
    badge_cover.fill.fore_color.rgb = RGBColor(30, 58, 138)
    badge_cover.line.color.rgb = C_BLUE_PRIMARY
    tf_bc = badge_cover.text_frame
    tf_bc.vertical_anchor = MSO_ANCHOR.MIDDLE
    p_bc = tf_bc.paragraphs[0]
    p_bc.alignment = PP_ALIGN.CENTER
    r_bc = p_bc.add_run()
    r_bc.text = "LAPORAN EKSPERIMEN MACHINE LEARNING (NLP)"
    r_bc.font.name = FONT_FAMILY
    r_bc.font.size = Pt(11.5)
    r_bc.font.bold = True
    r_bc.font.color.rgb = RGBColor(147, 197, 253)

    # Main Title
    tb_title = s1.shapes.add_textbox(Inches(1.0), Inches(1.5), Inches(11.3), Inches(2.5))
    tf_t = tb_title.text_frame
    tf_t.word_wrap = True
    p_t1 = tf_t.paragraphs[0]
    r_t1 = p_t1.add_run()
    r_t1.text = "Deteksi Komentar Judi Online pada Video YouTube\nMenggunakan Support Vector Machine (SVM)"
    r_t1.font.name = FONT_FAMILY
    r_t1.font.size = Pt(36)
    r_t1.font.bold = True
    r_t1.font.color.rgb = C_WHITE

    p_t2 = tf_t.add_paragraph()
    p_t2.space_before = Pt(14)
    r_t2 = p_t2.add_run()
    r_t2.text = "Pipeline End-to-End Bebas Data Leakage: Normalisasi Unicode NFKC, De-obfuscation Teks, Pembobotan TF-IDF Bigram, Studi Ablasi, & Optimasi Hyperparameter SVM"
    r_t2.font.name = FONT_FAMILY
    r_t2.font.size = Pt(16)
    r_t2.font.color.rgb = RGBColor(148, 163, 184)

    # 4 Key Metric Cards on Cover
    cover_metrics = [
        ("99,79%", "Accuracy Data Uji", "484 dari 485 komentar tepat", C_BLUE_PRIMARY),
        ("100,00%", "Precision Judol (FP = 0)", "0 komentar normal salah blokir", C_GREEN),
        ("95,40%", "F1-Score Macro", "F1 Judi Online: 90,91%", C_TEAL),
        ("6.350 → 2.421", "Anti Data Leakage", "Deduplikasi 3.620 spam identik", C_AMBER),
    ]
    for idx, (m_val, m_lbl, m_sub, m_col) in enumerate(cover_metrics):
        c_left = 1.0 + idx * 2.9
        card = add_card(s1, c_left, 4.35, 2.7, 1.55, bg_color=C_NAVY_MED, border_color=RGBColor(51, 65, 85), accent_top_color=m_col)
        tb_m = s1.shapes.add_textbox(Inches(c_left + 0.15), Inches(4.52), Inches(2.4), Inches(1.3))
        tf_m = tb_m.text_frame
        tf_m.word_wrap = True
        p1 = tf_m.paragraphs[0]
        r1 = p1.add_run()
        r1.text = m_val
        r1.font.name = FONT_FAMILY
        r1.font.size = Pt(24)
        r1.font.bold = True
        r1.font.color.rgb = C_WHITE

        p2 = tf_m.add_paragraph()
        r2 = p2.add_run()
        r2.text = m_lbl
        r2.font.name = FONT_FAMILY
        r2.font.size = Pt(12)
        r2.font.bold = True
        r2.font.color.rgb = RGBColor(226, 232, 240)

        p3 = tf_m.add_paragraph()
        r3 = p3.add_run()
        r3.text = m_sub
        r3.font.name = FONT_FAMILY
        r3.font.size = Pt(10)
        r3.font.color.rgb = RGBColor(148, 163, 184)

    # Bottom info bar on Cover
    tb_bot = s1.shapes.add_textbox(Inches(1.0), Inches(6.35), Inches(11.3), Inches(0.6))
    tf_bot = tb_bot.text_frame
    p_bot = tf_bot.paragraphs[0]
    r_bot = p_bot.add_run()
    r_bot.text = "Dataset: Live Chat YouTube Indonesia (youtube_chat_jogja_clean)   |   Model Terbaik: SVM Linear Tuned (C=10, TF-IDF Bigram 1-2, Max Features 3000)   |   Implementasi: Python, Scikit-Learn, Sastrawi & Streamlit"
    r_bot.font.name = FONT_FAMILY
    r_bot.font.size = Pt(11.5)
    r_bot.font.color.rgb = RGBColor(203, 213, 225)

    add_speaker_notes(
        s1,
        "Selamat pagi/siang/sore. Pada presentasi ini kami memaparkan hasil penelitian dan eksperimen sistem Deteksi Komentar Judi Online pada Video YouTube Menggunakan Support Vector Machine (SVM) dan TF-IDF. Fokus utama proyek ini adalah membangun pipeline yang bebas data leakage, tahan terhadap teknik penyamaran karakter (seperti font Unicode matematis dan leetspeak), serta menjaga False Positive = 0 agar komentar penonton normal tidak salah dihapus."
    )

    # =========================================================================
    # SLIDE 2: LATAR BELAKANG, MASALAH & TUJUAN PENELITIAN
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s2, C_BG_LIGHT)
    add_header(
        s2,
        "1. Latar Belakang, Tantangan & Tujuan Penelitian",
        "Urgensi moderasi otomatis komentar spam promosi judi online pada video & live chat YouTube Indonesia",
        "PENDAHULUAN",
        2,
        TOTAL_SLIDES,
    )

    # Left Card: Masalah & Fenomena
    add_card(s2, 0.5, 1.3, 6.0, 2.75, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_RED)
    add_bullet_list(
        s2, 0.7, 1.48, 5.6, 2.45,
        "Fenomena Spam Judi Online di YouTube",
        [
            ("Masif pada Live Chat", "Dari 6.350 komentar pada dataset live chat YouTube, 50,19% (3.187 baris) adalah spam promosi situs judi online."),
            ("Serangan Bot Berulang", "Akun bot mengirim ratusan pesan promosi identik (misal template 'WISDOMTOTO' diulang 931 kali) yang merusak interaksi penonton."),
            ("Keterbatasan Filter Kata Kunci Biasa", "Blacklist manual mudah ditembus ketika spammer mengubah ejaan, menyisipkan simbol, atau memakai karakter Unicode khusus."),
        ],
        title_color=C_RED,
        font_size=11,
    )

    # Bottom Left Card: Karakteristik Obfuscation
    add_card(s2, 0.5, 4.2, 6.0, 2.75, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_AMBER)
    add_bullet_list(
        s2, 0.7, 4.38, 5.6, 2.45,
        "Tantangan Teknis Penyamaran Teks (Obfuscation)",
        [
            ("Font Unicode Matematis", "101 komentar memakai karakter stylized seperti '𝗱𝗽 𝟭𝟬𝟬 𝗷𝗱 𝟮𝗷𝘁 ... 𝗠𝗘𝗧𝗘𝗢𝗥𝗪𝗜𝗡' yang tidak terbaca sebagai ASCII standar."),
            ("Emoji Shortcode Menempel Kata", "2.934 komentar memuat kode ':fire:PAS4D' atau ':star:PAS4D' tanpa spasi pemisah."),
            ("Kombinasi Alfanumerik & Slang", "1.942 komentar memakai angka & leetspeak ('PAS4D', 'd3p0', '100RB', '2JT', 'jp') serta pemisah huruf ('s.l.o.t')."),
        ],
        title_color=C_AMBER,
        font_size=11,
    )

    # Right Card: Solusi & Tujuan Penelitian
    add_card(s2, 6.75, 1.3, 6.08, 5.65, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_BLUE_PRIMARY)
    add_bullet_list(
        s2, 6.95, 1.48, 5.68, 3.0,
        "Tujuan & Kontribusi Utama Penelitian",
        [
            ("1. Pipeline Preprocessing Tangguh", "Merancang 6 tahap normalisasi teks (NFKC Unicode, pembersihan emoji shortcode, de-obfuscation, normalisasi slang, stopword whitelist, dan stemming Sastrawi)."),
            ("2. Metodologi Bebas Data Leakage", "Melakukan deduplikasi ketat pasca-preprocessing sebelum pembagian Train-Test agar evaluasi mencerminkan kemampuan generalisasi nyata."),
            ("3. Studi Ablasi & Eksplorasi Fitur", "Menguji dampak mempertahankan angka, n-gram TF-IDF, class_weight='balanced', dan SMOTE pada data ekstrem imbalanced."),
            ("4. Optimasi Kernel & Hyperparameter SVM", "Membandingkan kernel Linear, RBF, dan Polynomial melalui Stratified 5-Fold CV & GridSearchCV (1.840 fit)."),
            ("5. Aplikasi Deteksi Real-Time", "Mendeploy model terbaik ke dalam antarmuka web interaktif berbasis Streamlit untuk uji tunggal maupun batch CSV/Excel."),
        ],
        title_color=C_BLUE_PRIMARY,
        font_size=11,
    )

    # Highlight box inside right card
    add_card(s2, 6.95, 5.45, 5.68, 1.3, bg_color=C_BLUE_LIGHT, border_color=C_BLUE_BORDER, rounded=True)
    tb_s2_hi = s2.shapes.add_textbox(Inches(7.1), Inches(5.55), Inches(5.38), Inches(1.1))
    tf_s2_hi = tb_s2_hi.text_frame
    tf_s2_hi.word_wrap = True
    p_hi1 = tf_s2_hi.paragraphs[0]
    r_hi1 = p_hi1.add_run()
    r_hi1.text = "Target Kritis Sistem Moderasi: False Positive (FP) = 0"
    r_hi1.font.name = FONT_FAMILY
    r_hi1.font.size = Pt(12.5)
    r_hi1.font.bold = True
    r_hi1.font.color.rgb = C_BLUE_PRIMARY

    p_hi2 = tf_s2_hi.add_paragraph()
    r_hi2 = p_hi2.add_run()
    r_hi2.text = "Dalam moderasi komentar YouTube, komentar penonton asli tidak boleh salah terhapus (Precision Judi Online harus maksimal) sembari mempertahankan Recall setinggi mungkin."
    r_hi2.font.name = FONT_FAMILY
    r_hi2.font.size = Pt(10.5)
    r_hi2.font.color.rgb = C_NAVY_MED

    add_speaker_notes(
        s2,
        "Slide ini menjelaskan latar belakang masalah. Pada kolom live chat YouTube, lebih dari separuh komentar mentah adalah spam judi online. Spammer menggunakan teknik penyamaran seperti font Unicode matematis, emoji yang menempel pada nama situs, dan kombinasi angka. Oleh karena itu kami membangun pipeline preprocessing khusus dan model SVM yang dioptimasi agar akurat dan tidak salah memblokir komentar penonton normal."
    )

    # =========================================================================
    # SLIDE 3: EKSPLORASI DATA (EDA) & PENCEGAHAN DATA LEAKAGE
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s3, C_BG_LIGHT)
    add_header(
        s3,
        "2. Eksplorasi Data (EDA) & Pencegahan Data Leakage",
        "Mengapa deduplikasi wajib dilakukan sebelum Train-Test Split pada dataset live chat YouTube?",
        "DATASET & EDA",
        3,
        TOTAL_SLIDES,
    )

    # Top 4 KPI Cards
    add_metric_card(s3, 0.5, 1.25, 2.9, 1.2, "6.350", "Total Komentar Mentah", "3.163 Normal | 3.187 Judol", C_NAVY_DARK)
    add_metric_card(s3, 3.64, 1.25, 2.9, 1.2, "3.620", "Duplikat Spam Persis", "57% data mentah adalah copy-paste", C_RED)
    add_metric_card(s3, 6.78, 1.25, 2.9, 1.2, "141", "Hanya Emoji / Simbol", "Kosong pasca-pembersihan noise", C_AMBER)
    add_metric_card(s3, 9.93, 1.25, 2.9, 1.2, "2.421", "Dataset Final Unik", "2.391 Normal (98,76%) | 30 Judol (1,24%)", C_GREEN)

    # Left: Table of Cleaning Stages + Leakage Explanation
    add_card(s3, 0.5, 2.6, 6.2, 4.35, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_NAVY_DARK)
    tb_s3_t = s3.shapes.add_textbox(Inches(0.68), Inches(2.75), Inches(5.8), Inches(0.4))
    p_s3_t = tb_s3_t.text_frame.paragraphs[0]
    r_s3_t = p_s3_t.add_run()
    r_s3_t.text = "Tabel Tahapan Penyaringan & Deduplikasi Dataset"
    r_s3_t.font.name = FONT_FAMILY
    r_s3_t.font.size = Pt(13)
    r_s3_t.font.bold = True
    r_s3_t.font.color.rgb = C_NAVY_DARK

    t3_shape = s3.shapes.add_table(5, 4, Inches(0.68), Inches(3.15), Inches(5.84), Inches(2.05))
    style_table(
        t3_shape.table,
        headers=["Tahapan Pembersihan", "Total", "Normal (0)", "Judol (1)"],
        rows=[
            ["1. Dataset Awal (Mentah)", "6.350", "3.163 (49,81%)", "3.187 (50,19%)"],
            ["2. Hapus message Kosong/NaN", "6.348", "3.161 (49,80%)", "3.187 (50,20%)"],
            ["3. Hapus Kosong Pasca-Preprocess", "6.207", "-", "-"],
            ["4. Deduplikasi Teks Bersih (Final)", "2.421", "2.391 (98,76%)", "30 (1,24%)"],
        ],
        col_widths=[2.54, 0.8, 1.25, 1.25],
        col_alignments=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
        highlight_rows={3: C_GREEN_LIGHT},
        font_size=9.5,
    )

    # Box Bahaya Data Leakage
    add_card(s3, 0.68, 5.35, 5.84, 1.45, bg_color=C_RED_LIGHT, border_color=RGBColor(254, 202, 202))
    add_bullet_list(
        s3, 0.82, 5.42, 5.56, 1.3,
        "Temuan Kritis: Mengapa Harus Deduplikasi?",
        [
            ("Dominasi Template Bot", "Kalimat 'KETIK DI GOOGLE:WISDOMTOTO' diulang 931 kali & '100RB GRATIS WISDOMTOTO:fire:' diulang 554 kali."),
            ("Cegah Evaluasi Semu", "Jika split dilakukan sebelum deduplikasi, teks identik bocor ke Train & Test (data leakage). Deduplikasi menghasilkan 2.421 pola unik murni."),
        ],
        title_color=C_RED,
        font_size=9.5,
    )

    # Right: Figure 01_distribusi_kelas.png
    add_card(s3, 6.9, 2.6, 5.93, 4.35, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_BLUE_PRIMARY)
    tb_s3_fig = s3.shapes.add_textbox(Inches(7.08), Inches(2.75), Inches(5.5), Inches(0.35))
    r_s3_fig = tb_s3_fig.text_frame.paragraphs[0].add_run()
    r_s3_fig.text = "Visualisasi Distribusi Kelas: Sebelum vs Sesudah Deduplikasi"
    r_s3_fig.font.name = FONT_FAMILY
    r_s3_fig.font.size = Pt(12.5)
    r_s3_fig.font.bold = True
    r_s3_fig.font.color.rgb = C_NAVY_DARK

    add_fitted_image(s3, FIG_DIR / "01_distribusi_kelas.png", 7.05, 3.12, 5.63, 3.68, with_frame=False)

    add_speaker_notes(
        s3,
        "Temuan terpenting pada tahap EDA adalah fenomena duplikasi spam. Meskipun data awal tampak seimbang (50:50 dari 6.350 baris), ternyata 3.187 komentar judol berasal dari 36 template unik yang dikirim berulang ribuan kali oleh bot. Jika kita langsung membagi train-test tanpa deduplikasi, terjadi data leakage parah. Setelah deduplikasi pasca-preprocessing, diperoleh 2.421 komentar unik dengan proporsi imbalanced ekstrem (98,76% Normal vs 1,24% Judol)."
    )

    # =========================================================================
    # SLIDE 4: KARAKTERISTIK PANJANG KOMENTAR & POLA TEKSTUAL
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s4, C_BG_LIGHT)
    add_header(
        s4,
        "3. Analisis Karakteristik & Panjang Komentar",
        "Perbandingan struktur panjang karakter, jumlah kata, serta anatomi noise pada dataset",
        "ANALISIS TEKS",
        4,
        TOTAL_SLIDES,
    )

    # Left: Image 02_panjang_komentar.png
    add_card(s4, 0.5, 1.3, 7.2, 5.65, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_BLUE_PRIMARY)
    tb_s4_fig = s4.shapes.add_textbox(Inches(0.7), Inches(1.45), Inches(6.8), Inches(0.35))
    r_s4_fig = tb_s4_fig.text_frame.paragraphs[0].add_run()
    r_s4_fig.text = "Distribusi Panjang Karakter & Jumlah Kata per Kelas (Dataset Bersih)"
    r_s4_fig.font.name = FONT_FAMILY
    r_s4_fig.font.size = Pt(13)
    r_s4_fig.font.bold = True
    r_s4_fig.font.color.rgb = C_NAVY_DARK

    add_fitted_image(s4, FIG_DIR / "02_panjang_komentar.png", 0.65, 1.85, 6.9, 4.95, with_frame=False)

    # Right: Breakdown of Noise & Insights
    add_card(s4, 7.9, 1.3, 4.93, 2.85, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_TEAL)
    tb_s4_r1 = s4.shapes.add_textbox(Inches(8.1), Inches(1.45), Inches(4.5), Inches(0.35))
    r_s4_r1 = tb_s4_r1.text_frame.paragraphs[0].add_run()
    r_s4_r1.text = "Statistik Noise Tekstual (dari 6.348 Baris)"
    r_s4_r1.font.name = FONT_FAMILY
    r_s4_r1.font.size = Pt(13)
    r_s4_r1.font.bold = True
    r_s4_r1.font.color.rgb = C_TEAL

    t4_shape = s4.shapes.add_table(5, 3, Inches(8.1), Inches(1.85), Inches(4.53), Inches(2.1))
    style_table(
        t4_shape.table,
        headers=["Pola Karakter Khusus", "Jumlah", "Contoh di Dataset"],
        rows=[
            ["Emoji Shortcode (:..:)", "2.934", ":fire:PAS4D, :star:"],
            ["Mengandung Angka", "1.942", "PAS4D, 100RB, 2JT, d3p0"],
            ["Font Unicode Matematis", "101", "𝗱𝗽 𝟭𝟬𝟬 𝗷𝗱 𝟮𝗷𝘁 𝗠𝗘𝗧𝗘𝗢𝗥𝗪𝗜𝗡"],
            ["Mention (@username)", "26", "@pipiet, @DARMO"],
        ],
        col_widths=[1.75, 0.8, 1.98],
        col_alignments=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.LEFT],
        font_size=9.5,
    )

    add_card(s4, 7.9, 4.3, 4.93, 2.65, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_AMBER)
    add_bullet_list(
        s4, 8.1, 4.48, 4.53, 2.35,
        "Insight Perbandingan Struktur Kalimat",
        [
            ("Komentar Judi Online Lebih Terstruktur", "Cenderung memiliki kepadatan kata kunci promosi yang konsisten (4–8 token utama berisi nama brand, nominal bonus, dan ajakan 'daftar'/'gas')."),
            ("Komentar Normal Sangat Bervariasi", "Berentang dari 1–2 kata singkat ('hadir', 'macet jalan') hingga kalimat percakapan panjang berbahasa Indonesia dan Jawa."),
            ("Implikasi Fitur", "Kombinasi unigram + bigram (1,2) dan pelestarian token angka sangat penting untuk memisahkan kedua distribusi ini."),
        ],
        title_color=C_AMBER,
        font_size=10.5,
    )

    add_speaker_notes(
        s4,
        "Grafik distribusi panjang komentar memperlihatkan bahwa komentar judi online memiliki panjang kata yang lebih terkonsentrasi pada rentang slogan promosi (sekitar 4 sampai 8 kata penting setelah dibersihkan), sedangkan komentar normal menyebar dari komentar sangat pendek hingga kalimat panjang. Selain itu, ribuan komentar mengandung emoji shortcode dan angka yang harus ditangani secara hati-hati."
    )

    # =========================================================================
    # SLIDE 5: ARSITEKTUR 6 TAHAP TEXT PREPROCESSING
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s5, C_BG_LIGHT)
    add_header(
        s5,
        "4. Arsitektur 6 Tahap Text Preprocessing (src/preprocessing.py)",
        "Pipeline pembersihan teks Bahasa Indonesia yang dirancang khusus menghadapi obfuscation spam judi online",
        "PREPROCESSING",
        5,
        TOTAL_SLIDES,
    )

    steps_data = [
        (
            "Tahap 1: Normalisasi Unicode (NFKC)",
            C_BLUE_PRIMARY,
            [
                ("Konversi Font Matematis", "unicodedata.normalize('NFKC', text) mengubah huruf tebal/miring Unicode ke ASCII standar."),
                ("Contoh Transformasi", "'𝗠𝗘𝗧𝗘𝗢𝗥𝗪𝗜𝗡' → 'METEORWIN', '𝗱𝟯𝗣𝟬 𝟭𝟬𝟬 𝗷𝗱 𝟮𝗷𝘁' → 'd3P0 100 jd 2jt', 'apa²' → 'apa2'."),
            ],
        ),
        (
            "Tahap 2: Noise & Emoji Shortcode Removal",
            C_TEAL,
            [
                ("Pembersihan Komponen Non-Teks", "Menghapus URL (http/www), @mention, karakter kontrol, serta emoji Unicode."),
                ("Penggantian dengan Spasi", "Emoji shortcode (:fire:, :star:) diganti spasi agar ':fire:PAS4D' tidak menempel dengan kata di depannya."),
            ],
        ),
        (
            "Tahap 3: Case Folding & De-obfuscation",
            C_GREEN,
            [
                ("Penyatuan Huruf Terpisah", "Menyatukan kata yang disamarkan dengan titik/strip/spasi: 's.l.o.t' → 'slot', 'k u l o n' → 'kulon'."),
                ("Reduksi Huruf Berulang", "Huruf berulang >=3 diringkas (misal 'minnn' → 'min', 'gacoorrr' → 'gacor')."),
            ],
        ),
        (
            "Tahap 4: Pelestarian Karakter Angka (0-9)",
            C_AMBER,
            [
                ("Keputusan Berbasis Ablasi", "Angka TIDAK dihapus karena menjadi identitas brand & promosi ('pas4d', '100rb', '2jt', 'dapat100rb')."),
                ("Bukti Eksperimen", "Menghapus angka menjatuhkan F1-Macro dari 0,9156 ke 0,8093 dan menaikkan False Positive 5x lipat."),
            ],
        ),
        (
            "Tahap 5: Normalisasi Slang & Stopword Whitelist",
            C_RED,
            [
                ("Kamus Slang & Leetspeak", "'dp'/'d3p0' → 'depo', 'jp' → 'jackpot', 'min' → 'admin', 'gk'/'ga'/'blm' → 'tidak'/'belum'."),
                ("Domain Whitelist", "Stopword Sastrawi dihapus KECUALI kata kunci judol & negasi ('gratis', 'bonus', 'daftar', 'menang', 'pasti', 'anti', 'tidak', 'jangan')."),
            ],
        ),
        (
            "Tahap 6: Stemming Sastrawi + Token Cache",
            C_NAVY_DARK,
            [
                ("Reduksi Morfologi", "Mengembalikan kata berimbuhan ke kata dasar Bahasa Indonesia ('menangnya' → 'menang', 'buruan' → 'buru')."),
                ("Optimasi _STEM_CACHE", "Menggunakan dictionary cache per token unik sehingga proses 6.350 komentar selesai dalam hitungan detik."),
            ],
        ),
    ]

    for idx, (st_title, st_col, st_bullets) in enumerate(steps_data):
        row = idx // 3
        col = idx % 3
        c_left = 0.5 + col * 4.18
        c_top = 1.3 + row * 2.85
        add_card(s5, c_left, c_top, 3.98, 2.65, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=st_col)
        add_bullet_list(s5, c_left + 0.16, c_top + 0.18, 3.66, 2.35, st_title, st_bullets, title_color=st_col, font_size=10)

    add_speaker_notes(
        s5,
        "Slide ini merinci 6 tahap preprocessing pada modul src/preprocessing.py. Tiga inovasi terpenting di sini adalah: (1) Normalisasi Unicode NFKC untuk membongkar font matematis seperti METEORWIN, (2) Penggantian emoji shortcode dengan spasi agar kata kunci tidak menyatu secara salah, dan (3) Keputusan mempertahankan angka serta melindungi kata kunci domain judi pada saat stopword removal."
    )

    # =========================================================================
    # SLIDE 6: CONTOH NYATA BEFORE VS AFTER & WORDCLOUD
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s6, C_BG_LIGHT)
    add_header(
        s6,
        "5. Hasil Preprocessing (Before vs After) & WordCloud",
        "Bukti nyata transformasi komentar tersamar dan perbandingan visual kosakata Judi Online vs Normal",
        "VISUALISASI TEKS",
        6,
        TOTAL_SLIDES,
    )

    # Top Table: Before vs After examples
    add_card(s6, 0.5, 1.25, 12.33, 2.75, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_BLUE_PRIMARY)
    tb_s6_t = s6.shapes.add_textbox(Inches(0.68), Inches(1.36), Inches(11.9), Inches(0.32))
    r_s6_t = tb_s6_t.text_frame.paragraphs[0].add_run()
    r_s6_t.text = "Contoh Transformasi Komentar Asli (raw_message) → Normalisasi NFKC → Hasil Akhir (cleaned_text)"
    r_s6_t.font.name = FONT_FAMILY
    r_s6_t.font.size = Pt(12)
    r_s6_t.font.bold = True
    r_s6_t.font.color.rgb = C_NAVY_DARK

    t6_shape = s6.shapes.add_table(7, 4, Inches(0.68), Inches(1.72), Inches(11.97), Inches(2.15))
    style_table(
        t6_shape.table,
        headers=["Kelas", "Komentar Asli (raw_message)", "Pasca Normalisasi NFKC", "Hasil Akhir (cleaned_text)"],
        rows=[
            ["Judol (1)", "𝗱𝗽 𝟭𝟬𝟬 𝗷𝗱 𝟮𝗷𝘁 buruan gas di :fire: 𝗠𝗘𝗧𝗘𝗢𝗥𝗪𝗜𝗡 :fire:", "dp 100 jd 2jt buruan gas di :fire: METEORWIN :fire:", "depo 100 2jt buru gas meteorwin"],
            ["Judol (1)", "𝗱𝟯𝗣𝟬 𝟭𝟬𝟬 j𝗱 𝟮𝗷𝘁 buruan gas 𝗚𝗔𝗥𝗔𝗡𝗦𝗜 𝟭𝟬𝟬% di :fire: 𝗠𝗘𝗧𝗘𝗢𝗥𝗪𝗜𝗡 :fire:", "d3P0 100 jd 2jt buruan gas GARANSI 100% di :fire: METEORWIN :fire:", "depo 100 2jt buru gas garansi 100 meteorwin"],
            ["Judol (1)", "NewMember :star:PAS4D Pasti Jp SUDAH PASTI", "NewMember :star:PAS4D Pasti Jp SUDAH PASTI", "newmember pas4d pasti jackpot pasti"],
            ["Judol (1)", "cuman di :smiling_face_with_heart_eyes:PAS4D:..:DAFTAR dapat Freechip", "cuman di :..:PAS4D:..:DAFTAR dapat Freechip", "cuman pas4d daftar dapat freechip"],
            ["Normal (0)", "@DARMO SANJAYA. Kamu kelas berapa aku blm ngerti:socialdist:", "@DARMO SANJAYA. Kamu kelas berapa aku blm ngerti:socialdist:", "sanjaya kelas belum ngerti"],
            ["Normal (0)", "ngko aku tak melu ngebakki dalan:beaming_face_with_smiling_eyes:", "ngko aku tak melu ngebakki dalan:beaming_face_with_smiling_eyes:", "ngko melu ngebakki dal"],
        ],
        col_widths=[1.05, 4.15, 3.85, 2.92],
        col_alignments=[PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT],
        highlight_rows={0: C_RED_LIGHT, 1: C_RED_LIGHT, 2: C_RED_LIGHT, 3: C_RED_LIGHT},
        font_size=8.8,
    )

    # Bottom: WordCloud Figure 03_wordcloud_judol_vs_normal.png
    add_card(s6, 0.5, 4.12, 12.33, 2.88, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_TEAL)
    add_fitted_image(s6, FIG_DIR / "03_wordcloud_judol_vs_normal.png", 0.65, 4.22, 8.75, 2.7, with_frame=False)

    # Caption box next to wordcloud
    add_card(s6, 9.55, 4.3, 3.1, 2.52, bg_color=C_TEAL_LIGHT, border_color=RGBColor(153, 246, 228))
    add_bullet_list(
        s6, 9.7, 4.42, 2.8, 2.3,
        "Kontras Kosakata",
        [
            ("Judi Online (Kiri)", "Didominasi kata 'pas4d', 'wisdomtoto', 'meteorwin', 'slot', 'gacor', 'daftar', '100', '2jt', 'jackpot'."),
            ("Komentar Normal (Kanan)", "Didominasi percakapan lokal Jogja: 'jogja', 'jalan', 'macet', 'tugu', 'malioboro', 'info'."),
        ],
        title_color=C_TEAL,
        font_size=9.5,
    )

    add_speaker_notes(
        s6,
        "Pada tabel di bagian atas terlihat jelas bagaimana komentar dengan font Unicode tebal seperti '𝗱𝗽 𝟭𝟬𝟬 𝗷𝗱 𝟮𝗷𝘁 ... 𝗠𝗘𝗧𝗘𝗢𝗥𝗪𝗜𝗡' berhasil dinormalisasi menjadi 'depo 100 2jt buru gas meteorwin'. Di bagian bawah, WordCloud memperlihatkan pemisahan kosakata yang sangat kontras antara kelas Judi Online dan Komentar Normal."
    )

    # =========================================================================
    # SLIDE 7: METODOLOGI PEMODELAN & DESAIN EKSPERIMEN
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s7, C_BG_LIGHT)
    add_header(
        s7,
        "6. Metodologi Pemodelan & Skema Validasi Bebas Leakage",
        "Pembagian data terstratifikasi, arsitektur Pipeline Scikit-Learn, dan ruang pencarian GridSearchCV",
        "METODOLOGI",
        7,
        TOTAL_SLIDES,
    )

    # 3 Columns for Methodology
    # Col 1: Data Splitting
    add_card(s7, 0.5, 1.3, 3.95, 5.65, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_BLUE_PRIMARY)
    add_bullet_list(
        s7, 0.7, 1.48, 3.55, 2.3,
        "1. Stratified Train-Test Split (80:20)",
        [
            ("Dataset Bersih Unik", "2.421 komentar (2.391 Normal, 30 Judol)."),
            ("Stratifikasi Ketat", "stratify=y, random_state=42 menjaga rasio kelas minoritas 1,24% identik di Train dan Test."),
            ("Data Latih (80%)", "1.936 komentar (1.912 Normal, 24 Judol)."),
            ("Data Uji Independen (20%)", "485 komentar (479 Normal, 6 Judol)."),
        ],
        title_color=C_BLUE_PRIMARY,
        font_size=10.5,
    )

    t7_split = s7.shapes.add_table(4, 4, Inches(0.7), Inches(4.25), Inches(3.55), Inches(1.75))
    style_table(
        t7_split.table,
        headers=["Subset", "Total", "Normal", "Judol"],
        rows=[
            ["Train (80%)", "1.936", "1.912", "24 (1,24%)"],
            ["Test (20%)", "485", "479", "6 (1,24%)"],
            ["Total Unik", "2.421", "2.391", "30 (1,24%)"],
        ],
        col_widths=[1.05, 0.75, 0.8, 0.95],
        col_alignments=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
        highlight_rows={2: C_BLUE_LIGHT},
        font_size=9.5,
    )

    # Col 2: Anti-Leakage Pipeline & Imbalance Handling
    add_card(s7, 4.68, 1.3, 3.95, 5.65, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_TEAL)
    add_bullet_list(
        s7, 4.88, 1.48, 3.55, 5.3,
        "2. Pipeline Anti-Leakage & Imbalance",
        [
            ("Sklearn / Imblearn Pipeline", "TfidfVectorizer dibungkus di dalam Pipeline bersama klasifier SVM (dan SMOTE)."),
            ("Fit Hanya pada Fold Latih", "Perhitungan kosakata & bobot IDF maupun oversampling SMOTE HANYA dilakukan pada training fold di setiap iterasi CV."),
            ("Sublinear TF Scaling", "Menggunakan sublinear_tf=True (1 + log(tf)) untuk meredam dominasi kata berulang dalam satu komentar."),
            ("Strategi Imbalanced Data", "Membandingkan 3 pendekatan: Unweighted (class_weight=None), Cost-Sensitive (class_weight='balanced'), dan SMOTE (k_neighbors=3 pada data latih)."),
            ("Metrik Evaluasi Utama", "Menggunakan F1-Macro sebagai acuan seleksi model karena Accuracy saja bias terhadap kelas mayoritas (98,76%)."),
        ],
        title_color=C_TEAL,
        font_size=10.5,
    )

    # Col 3: GridSearchCV Search Space
    add_card(s7, 8.88, 1.3, 3.95, 5.65, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_AMBER)
    add_bullet_list(
        s7, 9.08, 1.48, 3.55, 2.2,
        "3. Optimasi GridSearchCV (1.840 Fit)",
        [
            ("Validasi Silang", "Stratified 5-Fold Cross-Validation dengan scoring='f1_macro'."),
            ("Eksplorasi Multi-Kernel", "Membandingkan kernel Linear, RBF, dan Polynomial (degree=2, 3)."),
        ],
        title_color=C_AMBER,
        font_size=10.5,
    )

    t7_grid = s7.shapes.add_table(8, 2, Inches(9.08), Inches(3.35), Inches(3.55), Inches(3.35))
    style_table(
        t7_grid.table,
        headers=["Hyperparameter", "Ruang Pencarian / Nilai Terbaik"],
        rows=[
            ["tfidf__ngram_range", "(1,1), (1,2)  → Terbaik: (1,2)"],
            ["tfidf__max_features", "None, 3000  → Terbaik: 3000"],
            ["tfidf__min_df", "1, 2  → Terbaik: 1"],
            ["clf__kernel", "linear, rbf, poly  → Terbaik: linear"],
            ["clf__C", "0.1, 1, 10, 100  → Terbaik: 10"],
            ["clf__gamma", "scale, auto, 0.1, 0.01"],
            ["clf__class_weight", "None, balanced  → Terbaik: None"],
        ],
        col_widths=[1.45, 2.1],
        col_alignments=[PP_ALIGN.LEFT, PP_ALIGN.LEFT],
        highlight_rows={3: C_GREEN_LIGHT, 4: C_GREEN_LIGHT},
        font_size=9.0,
    )

    add_speaker_notes(
        s7,
        "Metodologi pemodelan dirancang dengan prinsip zero data leakage. Pertama, data unik dibagi 80% Train (1.936 baris) dan 20% Test (485 baris) secara stratified. Kedua, TfidfVectorizer dan SMOTE ditempatkan di dalam Pipeline sehingga tidak pernah mengintip data validasi maupun data uji. Ketiga, kami menjalankan GridSearchCV sebanyak 1.840 fit dengan Stratified 5-Fold CV menggunakan metrik F1-Macro."
    )

    # =========================================================================
    # SLIDE 8: HASIL STUDI ABLASI (TF-IDF, ANGKA, & IMBALANCED DATA)
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s8, C_BG_LIGHT)
    add_header(
        s8,
        "7. Studi Ablasi: Representasi TF-IDF, Angka & Imbalanced Data",
        "Menguji kontribusi setiap komponen fitur dan strategi penanganan ketidakseimbangan kelas",
        "STUDI ABLASI",
        8,
        TOTAL_SLIDES,
    )

    # Top Table: Ablation Results
    add_card(s8, 0.5, 1.25, 12.33, 3.25, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_BLUE_PRIMARY)
    tb_s8_t = s8.shapes.add_textbox(Inches(0.68), Inches(1.36), Inches(11.9), Inches(0.32))
    r_s8_t = tb_s8_t.text_frame.paragraphs[0].add_run()
    r_s8_t.text = "Tabel Perbandingan 6 Skenario Studi Ablasi (SVM Linear Default C=1 pada Data Uji n = 485)"
    r_s8_t.font.name = FONT_FAMILY
    r_s8_t.font.size = Pt(12.5)
    r_s8_t.font.bold = True
    r_s8_t.font.color.rgb = C_NAVY_DARK

    t8_shape = s8.shapes.add_table(7, 10, Inches(0.68), Inches(1.75), Inches(11.97), Inches(2.55))
    style_table(
        t8_shape.table,
        headers=["Skenario Eksperimen Ablasi", "CV F1-Macro", "Accuracy", "F1-Macro", "Prec (Judol)", "Rec (Judol)", "F1 (Judol)", "ROC-AUC", "TP / FN", "TN / FP"],
        rows=[
            ["1. TF-IDF Unigram (1,1) + Linear (Unweighted)", "0,8819", "99,38%", "0,8318", "1,0000", "0,5000", "0,6667", "0,9642", "3 / 3", "479 / 0"],
            ["2. TF-IDF Unigram (1,1) + Linear (Balanced)", "0,8550", "99,59%", "0,9156", "0,8333", "0,8333", "0,8333", "0,9576", "5 / 1", "478 / 1"],
            ["3. TF-IDF Bigram (1,2) + Linear (Balanced)", "0,8885", "99,59%", "0,9156", "0,8333", "0,8333", "0,8333", "0,9628", "5 / 1", "478 / 1"],
            ["4. TF-IDF Word (1,2) + Char_wb (3,5) + Balanced", "0,8808", "99,59%", "0,9156", "0,8333", "0,8333", "0,8333", "0,9607", "5 / 1", "478 / 1"],
            ["5. TF-IDF Unigram (1,1) + Linear + SMOTE (Train)", "0,8652", "99,59%", "0,9156", "0,8333", "0,8333", "0,8333", "0,9490", "5 / 1", "478 / 1"],
            ["6. TF-IDF Unigram (1,1) + Balanced (TANPA ANGKA)", "0,8250", "98,75%", "0,8093", "0,5000", "0,8333", "0,6250", "0,9568", "5 / 1", "469 / 5"],
        ],
        col_widths=[3.65, 0.98, 0.85, 0.85, 0.98, 0.95, 0.88, 0.85, 0.88, 1.1],
        col_alignments=[PP_ALIGN.LEFT] + [PP_ALIGN.RIGHT] * 9,
        highlight_rows={2: C_GREEN_LIGHT, 5: C_RED_LIGHT},
        font_size=9.2,
    )

    # Bottom 3 Insight Cards
    ablation_insights = [
        (
            "1. Efek class_weight='balanced' (C=1)",
            C_BLUE_PRIMARY,
            [
                ("Lonjakan Recall Minoritas", "Tanpa pembobotan kelas pada C=1, model hanya mendeteksi 3/6 komentar judol (Recall 50%)."),
                ("Kenaikan F1-Macro", "Penambahan class_weight='balanced' menaikkan Recall Judol ke 83,33% (5/6) dan F1-Macro dari 0,8318 menjadi 0,9156."),
            ],
        ),
        (
            "2. Keunggulan Bigram (1, 2)",
            C_GREEN,
            [
                ("Menangkap Konteks Frasa", "Penambahan bigram meningkatkan rata-rata CV F1-Macro tertinggi dari 0,8550 menjadi 0,8885 (+3,35%) dan ROC-AUC 0,9628."),
                ("Frasa Kunci", "Mampu membedakan 'info link' / 'slot gacor' (judol) dari 'info lowker' / 'info tugu' (normal)."),
            ],
        ),
        (
            "3. Bukti Krusial Mempertahankan Angka",
            C_RED,
            [
                ("Penurunan Drastis Tanpa Angka", "Saat angka dihapus (Skenario 6), Precision Judol anjlok dari 83,33% menjadi 50,00% dan F1-Macro turun ke 0,8093."),
                ("Lonjakan False Positive", "FP naik 5x lipat (dari 1 menjadi 5 komentar normal salah blokir) karena hilangnya fitur 'pas4d', '100rb', '2jt'."),
            ],
        ),
    ]
    for idx, (ab_title, ab_col, ab_items) in enumerate(ablation_insights):
        c_left = 0.5 + idx * 4.18
        add_card(s8, c_left, 4.65, 3.98, 2.3, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=ab_col)
        add_bullet_list(s8, c_left + 0.16, 4.82, 3.66, 2.05, ab_title, ab_items, title_color=ab_col, font_size=9.8)

    add_speaker_notes(
        s8,
        "Dari studi ablasi pada 6 skenario ini, kita memperoleh tiga bukti ilmiah yang kuat: Pertama, pada C=1 default, pembobotan kelas balanced atau SMOTE menaikkan Recall judol dari 50% ke 83,33%. Kedua, TF-IDF Bigram (1,2) memberikan skor validasi silang tertinggi karena mengenali frasa dua kata. Ketiga, menghapus angka terbukti merusak performa model karena False Positive naik dari 1 menjadi 5."
    )

    # =========================================================================
    # SLIDE 9: PERBANDINGAN KERNEL SVM & HYPERPARAMETER TUNING
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s9, C_BG_LIGHT)
    add_header(
        s9,
        "8. Perbandingan Kernel SVM & Hasil Hyperparameter Tuning",
        "Evaluasi komprehensif SVM Linear, RBF, Polynomial, SMOTE, dan Model Terbaik hasil GridSearchCV",
        "HASIL MODEL",
        9,
        TOTAL_SLIDES,
    )

    # Left: Comparison Table + Best Params Card
    add_card(s9, 0.5, 1.25, 6.85, 5.7, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_BLUE_PRIMARY)
    tb_s9_t = s9.shapes.add_textbox(Inches(0.68), Inches(1.38), Inches(6.5), Inches(0.35))
    r_s9_t = tb_s9_t.text_frame.paragraphs[0].add_run()
    r_s9_t.text = "Tabel Perbandingan Performa Antar-Kernel SVM & Model Tuned"
    r_s9_t.font.name = FONT_FAMILY
    r_s9_t.font.size = Pt(12.5)
    r_s9_t.font.bold = True
    r_s9_t.font.color.rgb = C_NAVY_DARK

    t9_shape = s9.shapes.add_table(6, 8, Inches(0.65), Inches(1.8), Inches(6.55), Inches(2.5))
    style_table(
        t9_shape.table,
        headers=["Model SVM", "CV F1", "Acc", "F1-Macro", "Prec Judol", "Rec Judol", "F1 Judol", "TP/TN/FP/FN"],
        rows=[
            ["SVM Linear (Balanced)", "0,8885", "99,59%", "0,9156", "0,8333", "0,8333", "0,8333", "5 / 478 / 1 / 1"],
            ["SVM RBF (Balanced)", "0,8246", "99,38%", "0,8318", "1,0000", "0,5000", "0,6667", "3 / 479 / 0 / 3"],
            ["SVM Polynomial (Balanced)", "0,7934", "99,38%", "0,8318", "1,0000", "0,5000", "0,6667", "3 / 479 / 0 / 3"],
            ["SVM Linear + SMOTE", "0,9130", "99,79%", "0,9540", "1,0000", "0,8333", "0,9091", "5 / 479 / 0 / 1"],
            ["SVM Tuned Best (LINEAR)", "0,9270", "99,79%", "0,9540", "1,0000", "0,8333", "0,9091", "5 / 479 / 0 / 1"],
        ],
        col_widths=[1.65, 0.58, 0.62, 0.68, 0.68, 0.68, 0.65, 1.01],
        col_alignments=[PP_ALIGN.LEFT] + [PP_ALIGN.RIGHT] * 7,
        highlight_rows={3: C_BLUE_LIGHT, 4: C_GREEN_LIGHT},
        font_size=8.8,
    )

    add_card(s9, 0.65, 4.45, 6.55, 2.35, bg_color=C_GREEN_LIGHT, border_color=RGBColor(187, 247, 208))
    add_bullet_list(
        s9, 0.8, 4.55, 6.25, 2.15,
        "Analisis Mengapa SVM Linear (C=10) Unggul atas RBF & Polynomial",
        [
            ("Karakteristik Dimensi Tinggi TF-IDF", "Representasi teks TF-IDF Bigram (3.000 fitur) bersifat high-dimensional & sparse, sehingga sudah linearly separable."),
            ("Kelemahan RBF & Poly pada Minoritas Kecil", "Dengan hanya 24 sampel latih judol, batas keputusan non-linear (RBF/Poly) menjadi terlalu sempit (over-conservative), hanya mendeteksi 3/6 sampel uji (Recall 50%)."),
            ("Efek Regulasi C=10 & Max Features 3000", "Pada SVM Tuned Best (C=10, ngram=(1,2), max_features=3000), margin linear yang lebih tegas memisahkan kelas judol dengan Precision 100% (FP=0) dan CV F1-Macro tertinggi 0,9270."),
        ],
        title_color=C_GREEN,
        font_size=9.5,
    )

    # Right: Figure 04_perbandingan_kernel_svm.png
    add_card(s9, 7.55, 1.25, 5.28, 5.7, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_TEAL)
    tb_s9_fig = s9.shapes.add_textbox(Inches(7.72), Inches(1.38), Inches(4.9), Inches(0.35))
    r_s9_fig = tb_s9_fig.text_frame.paragraphs[0].add_run()
    r_s9_fig.text = "Visualisasi Perbandingan Metrik Evaluasi Antar-Model SVM"
    r_s9_fig.font.name = FONT_FAMILY
    r_s9_fig.font.size = Pt(12)
    r_s9_fig.font.bold = True
    r_s9_fig.font.color.rgb = C_NAVY_DARK

    add_fitted_image(s9, FIG_DIR / "04_perbandingan_kernel_svm.png", 7.68, 1.8, 5.02, 5.0, with_frame=False)

    add_speaker_notes(
        s9,
        "Slide ini menampilkan perbandingan antar kernel SVM. Kernel Linear terbukti jauh lebih unggul dibanding RBF dan Polynomial pada data teks TF-IDF berdimensi tinggi. Baik SVM Linear + SMOTE maupun SVM Tuned Best (Linear, C=10, max_features=3000, ngram=(1,2)) mencapai Accuracy 99,79%, F1-Macro 95,40%, dan F1-Score Judi Online 90,91%, dengan SVM Tuned Best meraih skor Cross-Validation tertinggi yaitu 0,9270."
    )

    # =========================================================================
    # SLIDE 10: EVALUASI MODEL TERBAIK (CONFUSION MATRIX & ROC-AUC)
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s10, C_BG_LIGHT)
    add_header(
        s10,
        "9. Evaluasi Model Terbaik: Confusion Matrix & Kurva ROC-AUC",
        "Interpretasi performa pada data uji independen (n = 485) dengan capaian Zero False Positive",
        "EVALUASI UJI",
        10,
        TOTAL_SLIDES,
    )

    # Left: Confusion Matrix Image
    add_card(s10, 0.5, 1.25, 4.15, 5.7, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_BLUE_PRIMARY)
    tb_s10_cm = s10.shapes.add_textbox(Inches(0.65), Inches(1.38), Inches(3.85), Inches(0.35))
    r_s10_cm = tb_s10_cm.text_frame.paragraphs[0].add_run()
    r_s10_cm.text = "Confusion Matrix (SVM Tuned Best)"
    r_s10_cm.font.name = FONT_FAMILY
    r_s10_cm.font.size = Pt(12)
    r_s10_cm.font.bold = True
    r_s10_cm.font.color.rgb = C_NAVY_DARK
    add_fitted_image(s10, FIG_DIR / "05_confusion_matrix_best_svm.png", 0.62, 1.78, 3.9, 3.35, with_frame=False)

    # 4 Mini boxes below CM
    cm_details = [
        ("TN = 479 (100%)", "Komentar normal aman", C_BLUE_LIGHT, C_BLUE_PRIMARY),
        ("FP = 0 (0,00%)", "0 penonton salah blokir", C_GREEN_LIGHT, C_GREEN),
        ("FN = 1 (16,67%)", "1 spam implisit lolos", C_AMBER_LIGHT, C_AMBER),
        ("TP = 5 (83,33%)", "5 spam judol tertangkap", C_TEAL_LIGHT, C_TEAL),
    ]
    for idx, (cm_v, cm_s, cm_bg, cm_col) in enumerate(cm_details):
        r_i = idx // 2
        c_i = idx % 2
        bx_l = 0.65 + c_i * 1.95
        bx_t = 5.2 + r_i * 0.8
        add_card(s10, bx_l, bx_t, 1.85, 0.72, bg_color=cm_bg, border_color=cm_col)
        tb_c = s10.shapes.add_textbox(Inches(bx_l + 0.08), Inches(bx_t + 0.06), Inches(1.7), Inches(0.6))
        tf_c = tb_c.text_frame
        p_c1 = tf_c.paragraphs[0]
        r_c1 = p_c1.add_run()
        r_c1.text = cm_v
        r_c1.font.name = FONT_FAMILY
        r_c1.font.size = Pt(10.5)
        r_c1.font.bold = True
        r_c1.font.color.rgb = cm_col
        p_c2 = tf_c.add_paragraph()
        r_c2 = p_c2.add_run()
        r_c2.text = cm_s
        r_c2.font.name = FONT_FAMILY
        r_c2.font.size = Pt(8.8)
        r_c2.font.color.rgb = C_TEXT_DARK

    # Center: ROC Curve Image
    add_card(s10, 4.82, 1.25, 4.45, 5.7, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_TEAL)
    tb_s10_roc = s10.shapes.add_textbox(Inches(4.98), Inches(1.38), Inches(4.15), Inches(0.35))
    r_s10_roc = tb_s10_roc.text_frame.paragraphs[0].add_run()
    r_s10_roc.text = "Perbandingan Kurva ROC-AUC Antar-Model"
    r_s10_roc.font.name = FONT_FAMILY
    r_s10_roc.font.size = Pt(12)
    r_s10_roc.font.bold = True
    r_s10_roc.font.color.rgb = C_NAVY_DARK
    add_fitted_image(s10, FIG_DIR / "06_roc_curve.png", 4.92, 1.8, 4.25, 5.0, with_frame=False)

    # Right: Per-class Metrics & Practical Meaning
    add_card(s10, 9.45, 1.25, 3.38, 5.7, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_GREEN)
    tb_s10_m = s10.shapes.add_textbox(Inches(9.62), Inches(1.38), Inches(3.05), Inches(0.35))
    r_s10_m = tb_s10_m.text_frame.paragraphs[0].add_run()
    r_s10_m.text = "Rincian Metrik Model Terbaik"
    r_s10_m.font.name = FONT_FAMILY
    r_s10_m.font.size = Pt(12)
    r_s10_m.font.bold = True
    r_s10_m.font.color.rgb = C_NAVY_DARK

    t10_m = s10.shapes.add_table(7, 3, Inches(9.6), Inches(1.8), Inches(3.08), Inches(2.3))
    style_table(
        t10_m.table,
        headers=["Metrik", "Normal (0)", "Judol (1)"],
        rows=[
            ["Precision", "99,79%", "100,00%"],
            ["Recall", "100,00%", "83,33%"],
            ["F1-Score", "99,90%", "90,91%"],
            ["Support", "479", "6"],
            ["F1-Macro", "95,40%", "(Gabungan)"],
            ["Accuracy", "99,79%", "(484 / 485)"],
        ],
        col_widths=[1.08, 1.0, 1.0],
        col_alignments=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
        highlight_rows={0: C_GREEN_LIGHT, 4: C_BLUE_LIGHT, 5: C_BLUE_LIGHT},
        font_size=9.2,
    )

    add_bullet_list(
        s10, 9.6, 4.25, 3.08, 2.55,
        "Makna Praktis Moderasi YouTube",
        [
            ("Zero False Positive (FP = 0)", "Seluruh 479 komentar penonton normal 100% aman dari sensor keliru."),
            ("Precision Judol 100%", "Setiap komentar yang ditandai sebagai Judi Online oleh sistem dipastikan benar-benar spam judol."),
            ("ROC-AUC Tinggi across Kernel", "Seluruh variasi model mencatat ROC-AUC 0,9374 – 0,9711, membuktikan daya pisah skor keputusan yang sangat kuat."),
        ],
        title_color=C_GREEN,
        font_size=9.5,
    )

    add_speaker_notes(
        s10,
        "Pada evaluasi data uji sebanyak 485 komentar unik, model terbaik hanya melakukan 1 kesalahan dari 485 komentar (Accuracy 99,79%). Yang paling membanggakan adalah False Positive = 0: dari 479 komentar penonton normal, tidak ada satupun yang salah terdeteksi sebagai judi online. Sementara dari 6 pola unik judi online di data uji, 5 berhasil ditangkap dengan tepat (Precision 100%, Recall 83,33%, F1 Judol 90,91%)."
    )

    # =========================================================================
    # SLIDE 11: INTERPRETASI FITUR PENTING (TOP 20 FITUR SVM LINEAR)
    # =========================================================================
    s11 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s11, C_BG_LIGHT)
    add_header(
        s11,
        "10. Interpretabilitas Model: Top 20 Fitur Penentu SVM Linear",
        "Analisis bobot koefisien hyperplane (w) untuk memahami kata & frasa kunci pembeda kelas",
        "INTERPRETABILITAS",
        11,
        TOTAL_SLIDES,
    )

    # Left: Figure 07_top_features_svm.png
    add_card(s11, 0.5, 1.25, 7.1, 5.7, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_BLUE_PRIMARY)
    tb_s11_fig = s11.shapes.add_textbox(Inches(0.68), Inches(1.38), Inches(6.7), Inches(0.35))
    r_s11_fig = tb_s11_fig.text_frame.paragraphs[0].add_run()
    r_s11_fig.text = "Visualisasi Koefisien Bobot Fitur Terbesar: Judi Online (+) vs Normal (-)"
    r_s11_fig.font.name = FONT_FAMILY
    r_s11_fig.font.size = Pt(12)
    r_s11_fig.font.bold = True
    r_s11_fig.font.color.rgb = C_NAVY_DARK

    add_fitted_image(s11, FIG_DIR / "07_top_features_svm.png", 0.62, 1.78, 6.85, 5.05, with_frame=False)

    # Right: Top features table & linguistic explanation
    add_card(s11, 7.78, 1.25, 5.05, 5.7, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_RED)
    tb_s11_r = s11.shapes.add_textbox(Inches(7.95), Inches(1.38), Inches(4.7), Inches(0.35))
    r_s11_r = tb_s11_r.text_frame.paragraphs[0].add_run()
    r_s11_r.text = "Top 10 Fitur Indikator Judi Online vs Normal"
    r_s11_r.font.name = FONT_FAMILY
    r_s11_r.font.size = Pt(12)
    r_s11_r.font.bold = True
    r_s11_r.font.color.rgb = C_NAVY_DARK

    t11_f = s11.shapes.add_table(11, 4, Inches(7.95), Inches(1.78), Inches(4.72), Inches(3.05))
    style_table(
        t11_f.table,
        headers=["Fitur Judol (+)", "Bobot", "Fitur Normal (-)", "Bobot"],
        rows=[
            ["info link", "+3,4525", "google bismillah", "-0,5056"],
            ["wisdomtoto", "+3,1014", "gas gas", "-0,4927"],
            ["slot gacor", "+2,8368", "bismillah", "-0,4795"],
            ["pas4d", "+2,8142", "100 rbu", "-0,4644"],
            ["gas meteorwin", "+1,5110", "info lowker", "-0,4499"],
            ["100 2jt", "+1,5110", "info solawatan", "-0,4494"],
            ["daftar", "+1,3988", "jogja anti", "-0,4274"],
            ["daftar dapat100rb", "+1,1211", "opoto", "-0,4236"],
            ["dapat100rb", "+1,1211", "woy", "-0,3677"],
            ["100", "+1,0055", "kui", "-0,3541"],
        ],
        col_widths=[1.48, 0.88, 1.48, 0.88],
        col_alignments=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.LEFT, PP_ALIGN.RIGHT],
        highlight_rows={0: C_RED_LIGHT, 1: C_RED_LIGHT, 2: C_RED_LIGHT, 3: C_RED_LIGHT},
        font_size=8.8,
    )

    add_bullet_list(
        s11, 7.95, 4.95, 4.72, 1.9,
        "Insight Keunggulan Kontekstual Bigram",
        [
            ("Disambiguasi Kata 'info'", "Kata 'info' dalam 'info link' (+3,45) mendorong kuat ke Judol, tetapi dalam 'info lowker' (-0,45), 'info solawatan' (-0,45), dan 'info tugu' (-0,30) mendorong ke Normal."),
            ("Disambiguasi Angka '100'", "Bigram '100 2jt' (+1,51) dan 'dapat100rb' (+1,12) dikenali sebagai pola promosi judi, sedangkan '100 rbu' (-0,46) dikenali sebagai percakapan harga normal."),
        ],
        title_color=C_BLUE_PRIMARY,
        font_size=9.5,
    )

    add_speaker_notes(
        s11,
        "Salah satu keunggulan utama SVM Linear adalah interpretabilitasnya. Dari bobot koefisien hyperplane, kita bisa melihat mengapa Bigram sangat membantu: kata 'info' atau '100' jika berdiri sendiri bisa ambigu. Namun dengan bigram, 'info link' (+3,45) dan '100 2jt' (+1,51) menjadi indikator kuat judi online, sedangkan 'info lowker' (-0,45), 'info solawatan' (-0,45), dan '100 rbu' (-0,46) menjadi indikator kuat komentar normal."
    )

    # =========================================================================
    # SLIDE 12: ANALISIS KESALAHAN (ERROR ANALYSIS) & TEMUAN LABEL NOISE
    # =========================================================================
    s12 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s12, C_BG_LIGHT)
    add_header(
        s12,
        "11. Analisis Kesalahan (Error Analysis) & Audit Label Dataset",
        "Bedah mendalam satu-satunya kesalahan prediksi pada data uji (1 dari 485 komentar)",
        "ERROR ANALYSIS",
        12,
        TOTAL_SLIDES,
    )

    # Top Card: The Single Error Case Table
    add_card(s12, 0.5, 1.25, 12.33, 2.1, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_AMBER)
    tb_s12_t = s12.shapes.add_textbox(Inches(0.68), Inches(1.38), Inches(11.9), Inches(0.35))
    r_s12_t = tb_s12_t.text_frame.paragraphs[0].add_run()
    r_s12_t.text = "Satu-satunya Kesalahan Prediksi pada Seluruh Data Uji (n = 485 Komentar Unik)"
    r_s12_t.font.name = FONT_FAMILY
    r_s12_t.font.size = Pt(12.5)
    r_s12_t.font.bold = True
    r_s12_t.font.color.rgb = C_NAVY_DARK

    t12_err = s12.shapes.add_table(2, 7, Inches(0.68), Inches(1.8), Inches(11.97), Inches(1.1))
    style_table(
        t12_err.table,
        headers=["Tipe Kesalahan", "Komentar Asli (raw_message)", "Hasil Preprocessing", "Label Aktual", "Prediksi Model", "Decision Score", "Probabilitas Judol"],
        rows=[
            ["False Negative (FN)", "VIP 500 RIBU", "vip 500 ribu", "1 (Judi Online)", "0 (Normal)", "-1,0960", "25,05% (0,2505)"],
        ],
        col_widths=[1.8, 2.3, 2.1, 1.45, 1.45, 1.35, 1.52],
        col_alignments=[PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
        highlight_rows={0: C_AMBER_LIGHT},
        font_size=10,
    )

    # Bottom Left: Diagnosis of Why FN Happened
    add_card(s12, 0.5, 3.55, 6.05, 3.4, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_RED)
    add_bullet_list(
        s12, 0.7, 3.72, 5.65, 3.1,
        "Mengapa 'VIP 500 RIBU' Lolos sebagai False Negative?",
        [
            ("1. Minimnya Ciri Leksikal Judi Online", "Komentar sangat pendek (3 token) dan TIDAK memuat nama situs judi ('wisdomtoto', 'pas4d', 'meteorwin', 'bwtogel') maupun istilah perjudian ('slot', 'gacor', 'depo', 'jackpot', 'freechip')."),
            ("2. Kata Umum (Out-of-Context)", "Token '500' dan 'ribu' sering muncul pada percakapan penonton normal yang membahas harga barang, parkir, atau kuliner di Jogja."),
            ("3. Tidak Ada Fitur Metadata Akun", "Secara teks murni kalimat ini tampak netral; manusia baru mengenali ini sebagai spam judol jika melihat profil pengirim atau rentetan chat sebelum/sesudahnya."),
        ],
        title_color=C_RED,
        font_size=10.5,
    )

    # Bottom Right: Discovery of Label Noise in Raw Dataset
    add_card(s12, 6.78, 3.55, 6.05, 3.4, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_BLUE_PRIMARY)
    add_bullet_list(
        s12, 6.98, 3.72, 5.65, 3.1,
        "Temuan Tambahan: Label Noise pada Dataset Asli",
        [
            ("Komentar Protes Penonton Ikut Berlabel 1", "Ditemukan komentar penonton asli yang mengeluhkan spam, contoh: 'tolong komen acaranya saja dong..jangan wisdomtoto...' namun diberi label 1 (Judol) oleh anotator dataset awal."),
            ("Dampak pada Koefisien Fitur", "Akibat anotasi berbasis keyword mentah tersebut, bigram 'jangan wisdomtoto' (+0,8684) dan 'smg' (+0,8102) ikut memperoleh bobot positif."),
            ("Peluang Peningkatan", "Membersihkan label noise (re-anotasi komentar protes/sarkasme menjadi label 0) akan membuat batas keputusan SVM semakin murni."),
        ],
        title_color=C_BLUE_PRIMARY,
        font_size=10.5,
    )

    add_speaker_notes(
        s12,
        "Mari kita bedah satu-satunya kesalahan model pada data uji, yaitu komentar 'VIP 500 RIBU' yang merupakan False Negative. Kalimat ini sangat pendek dan sama sekali tidak menyebut nama situs judi atau istilah slot/gacor/depo, sehingga secara leksikal berada di sisi negatif hyperplane (-1,0960). Selain itu, kami juga menemukan adanya label noise pada dataset asli di mana penonton yang memprotes spam ('jangan wisdomtoto') ikut terlabeli 1."
    )

    # =========================================================================
    # SLIDE 13: IMPLEMENTASI APLIKASI WEB STREAMLIT & MODUL PREDIKSI
    # =========================================================================
    s13 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s13, C_BG_LIGHT)
    add_header(
        s13,
        "12. Implementasi Sistem & Aplikasi Web Interaktif (Streamlit)",
        "Arsitektur deployment model (app.py & src/predict.py) untuk deteksi real-time maupun batch",
        "IMPLEMENTASI",
        13,
        TOTAL_SLIDES,
    )

    # Left Card: Modular Project Structure
    add_card(s13, 0.5, 1.25, 5.8, 5.7, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_NAVY_DARK)
    add_bullet_list(
        s13, 0.7, 1.42, 5.4, 2.5,
        "Arsitektur Modular Proyek",
        [
            ("src/preprocessing.py", "Pipeline 6 tahap pembersihan teks, NFKC, de-obfuscation, kamus slang, stopword whitelist, dan cache stemming Sastrawi."),
            ("src/train_evaluate.py", "Script eksperimen otomatis end-to-end: EDA, deduplikasi, ablasi, GridSearchCV 1.840 fit, ekspor 7 grafik PNG & 8 tabel CSV."),
            ("src/predict.py", "Engine inferensi dengan threshold kustom, skor keputusan (decision function), dan estimasi probabilitas."),
            ("models/svm_judol_best_model.joblib", "Artefak model terbaik beserta metadata JSON lengkap."),
            ("app.py", "Dashboard web interaktif berbasis Streamlit."),
        ],
        title_color=C_NAVY_DARK,
        font_size=10,
    )

    # Code / CLI preview box inside Left Card
    add_card(s13, 0.7, 4.55, 5.4, 2.2, bg_color=C_NAVY_DARK, border_color=C_NAVY_MED)
    tb_code = s13.shapes.add_textbox(Inches(0.85), Inches(4.65), Inches(5.1), Inches(2.0))
    tf_code = tb_code.text_frame
    tf_code.word_wrap = True
    p_c0 = tf_code.paragraphs[0]
    r_c0 = p_c0.add_run()
    r_c0.text = "# Menjalankan Pipeline Training & Evaluasi\n$ python -m src.train_evaluate\n\n# Uji Prediksi via CLI\n$ python -m src.predict \"𝗱𝗽 𝟭𝟬𝟬 𝗷𝗱 𝟮𝗷𝘁 gas di 𝗠𝗘𝗧𝗘𝗢𝗥𝗪𝗜𝗡\"\n\n# Menjalankan Web App Interaktif\n$ streamlit run app.py"
    r_c0.font.name = "Consolas"
    r_c0.font.size = Pt(9.5)
    r_c0.font.color.rgb = RGBColor(167, 243, 208)

    # Right: 3 Feature Cards of Streamlit App
    st_features = [
        (
            "Tab 1: Uji Komentar Tunggal Real-Time",
            C_BLUE_PRIMARY,
            [
                ("Inspeksi Transparan", "Menampilkan teks asli, hasil normalisasi NFKC, hasil akhir preprocessing, label prediksi, decision score, dan progress bar probabilitas."),
                ("Preset & Threshold Dinamis", "Dilengkapi tombol contoh komentar judol/normal sekali klik serta slider threshold (0,05 – 0,95) di sidebar."),
            ],
        ),
        (
            "Tab 2: Analisis Batch File (CSV / Excel)",
            C_TEAL,
            [
                ("Moderasi Massal Otomatis", "Mendukung unggah file .csv atau .xlsx, memilih kolom teks komentar, dan memproses ribuan baris sekaligus."),
                ("Ringkasan & Ekspor CSV", "Menampilkan metrik total komentar terindikasi judi online beserta tombol unduh hasil prediksi (hasil_prediksi_judol.csv)."),
            ],
        ),
        (
            "Tab 3: Dashboard Evaluasi & Visualisasi Eksperimen",
            C_GREEN,
            [
                ("Integrasi Grafik & Tabel Laporan", "Menampilkan tabel perbandingan seluruh kernel SVM dan ke-7 grafik resolusi tinggi langsung di dalam aplikasi."),
            ],
        ),
    ]
    for idx, (st_t, st_c, st_b) in enumerate(st_features):
        c_top = 1.25 + idx * 1.95
        add_card(s13, 6.55, c_top, 6.28, 1.8, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=st_c)
        add_bullet_list(s13, 6.75, c_top + 0.15, 5.88, 1.55, st_t, st_b, title_color=st_c, font_size=10)

    add_speaker_notes(
        s13,
        "Seluruh hasil penelitian ini tidak hanya berhenti di laporan, tetapi telah diimplementasikan secara modular dan siap pakai. Kami membangun aplikasi web interaktif menggunakan Streamlit (app.py) yang memiliki tiga fitur utama: deteksi komentar tunggal secara real-time lengkap dengan tampilan tahapan preprocessing-nya, deteksi batch untuk file CSV atau Excel beserta fitur unduh hasil moderasi, serta dashboard visualisasi performa model."
    )

    # =========================================================================
    # SLIDE 14: KESIMPULAN & SARAN PENGEMBANGAN
    # =========================================================================
    s14 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s14, C_BG_LIGHT)
    add_header(
        s14,
        "13. Kesimpulan & Saran Pengembangan",
        "Sintesis temuan utama penelitian dan peta jalan (roadmap) pengembangan sistem ke depan",
        "PENUTUP",
        14,
        TOTAL_SLIDES,
    )

    # Left Card: Kesimpulan Utama
    add_card(s14, 0.5, 1.25, 6.05, 5.7, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_BLUE_PRIMARY)
    add_bullet_list(
        s14, 0.7, 1.45, 5.65, 5.3,
        "Kesimpulan Utama Penelitian",
        [
            ("1. Krusialnya Deduplikasi Anti-Leakage", "Sebanyak 3.620 dari 6.348 komentar live chat YouTube adalah spam template identik. Deduplikasi pasca-preprocessing menyaring dataset menjadi 2.421 komentar unik (2.391 Normal, 30 Judol) dan mencegah skor evaluasi semu."),
            ("2. Efektivitas Preprocessing 6 Tahap", "Normalisasi Unicode NFKC, pembersihan emoji shortcode berbasis spasi, de-obfuscation, serta keputusan mempertahankan angka terbukti krusial menormalkan font matematis ('𝗠𝗘𝗧𝗘𝗢𝗥𝗪𝗜𝗡', '𝗱𝟯𝗣𝟬') dan menjaga presisi model."),
            ("3. Keunggulan SVM Linear + TF-IDF Bigram", "Pada ruang fitur TF-IDF berdimensi tinggi, kernel Linear mengungguli RBF dan Polynomial. Hasil GridSearchCV memilih SVM Linear (C=10, ngram=(1,2), max_features=3000) dengan CV F1-Macro tertinggi 0,9270."),
            ("4. Performa Tinggi & Zero False Positive", "Pada data uji independen (n=485), model terbaik mencapai Accuracy 99,79%, F1-Macro 95,40%, F1 Judol 90,91%, Precision Judol 100%, dan 0 False Positive (tidak ada komentar penonton normal yang salah diblokir)."),
        ],
        title_color=C_BLUE_PRIMARY,
        font_size=10.5,
    )

    # Right Card: Saran Pengembangan
    add_card(s14, 6.78, 1.25, 6.05, 5.7, bg_color=C_WHITE, border_color=C_BORDER_GRAY, accent_top_color=C_TEAL)
    add_bullet_list(
        s14, 6.98, 1.45, 5.65, 3.6,
        "Saran Pengembangan Lanjutan",
        [
            ("1. Ekspansi Variasi Data Unik Judi Online", "Mengumpulkan lebih banyak variasi komentar promosi judi online lintas kanal YouTube agar jumlah sampel unik kelas minoritas (saat ini 30 pola unik) meningkat dan memperkecil standar deviasi antar-fold CV."),
            ("2. Audit & Pembersihan Label Noise", "Meninjau ulang anotasi komentar penonton yang memprotes atau menyindir spam judol (seperti 'jangan wisdomtoto') agar dilabeli sebagai Normal (0)."),
            ("3. Fitur Metadata Perilaku Akun (Behavioral Features)", "Menggabungkan fitur frekuensi pengiriman pesan berulang dari author_name yang sama dalam interval waktu singkat (burstiness)."),
            ("4. Eksplorasi Contextual Embeddings (IndoBERT)", "Mengombinasikan SVM TF-IDF yang sangat cepat dengan model berbasis Transformer (IndoBERT) untuk menangkap promosi implisit pendek seperti 'VIP 500 RIBU'."),
        ],
        title_color=C_TEAL,
        font_size=10.5,
    )

    # Summary Highlight Box at bottom right
    add_card(s14, 6.98, 5.45, 5.65, 1.3, bg_color=C_GREEN_LIGHT, border_color=RGBColor(187, 247, 208))
    tb_s14_b = s14.shapes.add_textbox(Inches(7.15), Inches(5.55), Inches(5.3), Inches(1.1))
    tf_s14_b = tb_s14_b.text_frame
    tf_s14_b.word_wrap = True
    p_14_1 = tf_s14_b.paragraphs[0]
    r_14_1 = p_14_1.add_run()
    r_14_1.text = "Kesiapan Produksi (Production Readiness)"
    r_14_1.font.name = FONT_FAMILY
    r_14_1.font.size = Pt(12)
    r_14_1.font.bold = True
    r_14_1.font.color.rgb = C_GREEN
    p_14_2 = tf_s14_b.add_paragraph()
    r_14_2 = p_14_2.add_run()
    r_14_2.text = "Dengan kecepatan inferensi tinggi (<5 ms/komentar) dan FP = 0, model SVM Linear ini sangat layak diintegrasikan sebagai filter lapis pertama pada bot moderasi live chat YouTube."
    r_14_2.font.name = FONT_FAMILY
    r_14_2.font.size = Pt(10)
    r_14_2.font.color.rgb = C_TEXT_DARK

    add_speaker_notes(
        s14,
        "Sebagai kesimpulan: (1) Deduplikasi sebelum split sangat wajib pada data live chat untuk menghindari data leakage, (2) Preprocessing 6 tahap dengan NFKC dan pelestarian angka efektif mengatasi penyamaran teks judol, dan (3) SVM Linear Tuned mencapai akurasi 99,79% dan F1-Macro 95,40% dengan 0 False Positive. Untuk pengembangan selanjutnya, disarankan memperluas variasi data unik judol, membersihkan label noise, serta menambahkan fitur metadata pengirim atau IndoBERT."
    )

    # =========================================================================
    # SLIDE 15: PENUTUP & TANYA JAWAB (Q&A)
    # =========================================================================
    s15 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s15, C_NAVY_DARK)

    s15_bar1 = s15.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.35), Inches(7.5))
    s15_bar1.fill.solid()
    s15_bar1.fill.fore_color.rgb = C_BLUE_PRIMARY
    s15_bar1.line.fill.background()

    s15_bar2 = s15.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.35), Inches(0), Inches(0.12), Inches(7.5))
    s15_bar2.fill.solid()
    s15_bar2.fill.fore_color.rgb = C_TEAL
    s15_bar2.line.fill.background()

    tb_end = s15.shapes.add_textbox(Inches(1.2), Inches(1.8), Inches(11.0), Inches(2.5))
    tf_end = tb_end.text_frame
    tf_end.word_wrap = True
    p_e1 = tf_end.paragraphs[0]
    r_e1 = p_e1.add_run()
    r_e1.text = "Terima Kasih"
    r_e1.font.name = FONT_FAMILY
    r_e1.font.size = Pt(48)
    r_e1.font.bold = True
    r_e1.font.color.rgb = C_WHITE

    p_e2 = tf_end.add_paragraph()
    p_e2.space_before = Pt(10)
    r_e2 = p_e2.add_run()
    r_e2.text = "Sesi Diskusi & Tanya Jawab (Q&A)\nDeteksi Komentar Judi Online pada Video YouTube Menggunakan Support Vector Machine (SVM)"
    r_e2.font.name = FONT_FAMILY
    r_e2.font.size = Pt(18)
    r_e2.font.color.rgb = RGBColor(148, 163, 184)

    # Summary artifacts card on closing slide
    add_card(s15, 1.2, 4.4, 10.9, 2.1, bg_color=C_NAVY_MED, border_color=RGBColor(51, 65, 85), accent_top_color=C_BLUE_PRIMARY)
    add_bullet_list(
        s15, 1.45, 4.6, 10.4, 1.75,
        "Artefak Proyek yang Tersedia di Repositori",
        [
            ("Laporan & Notebook Lengkap", "LAPORAN_HASIL.md  |  notebooks/deteksi_judol_svm.ipynb  |  README.md"),
            ("Source Code & Aplikasi Web", "src/preprocessing.py  |  src/train_evaluate.py  |  src/predict.py  |  app.py (Streamlit)"),
            ("Model, Tabel & Visualisasi", "models/svm_judol_best_model.joblib  |  outputs/figures/ (7 Grafik PNG)  |  outputs/tables/ (8 Tabel CSV)"),
        ],
        title_color=RGBColor(147, 197, 253),
        font_size=11.5,
    )
    # Fix text color inside dark card
    for shape in s15.shapes:
        if shape.has_text_frame and shape.top == Inches(4.6):
            for p in shape.text_frame.paragraphs[1:]:
                for r in p.runs:
                    r.font.color.rgb = RGBColor(226, 232, 240)

    add_speaker_notes(
        s15,
        "Terima kasih atas perhatiannya. Seluruh kode sumber, notebook eksperimen, model terlatih, grafik, tabel hasil evaluasi, serta aplikasi demo Streamlit telah tersedia lengkap di repositori proyek. Kami persilakan jika ada pertanyaan atau masukan."
    )

    prs.save(str(OUT_PPTX))
    print(f"Berhasil membuat file presentasi: {OUT_PPTX} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_presentation()
