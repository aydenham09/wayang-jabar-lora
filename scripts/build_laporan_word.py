"""Generator Laporan Tugas Besar (.docx) bergaya akademik standar Telkom University.

Seluruh teks, judul, tabel, dan garis memakai warna hitam (#000000) dengan font Times New Roman
agar dapat langsung dibuka, disunting manual di Microsoft Word, dan diekspor ke PDF secara native.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image as PILImage

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BLACK = RGBColor(0x00, 0x00, 0x00)
FONT_MAIN = "Times New Roman"
FONT_CODE = "Consolas"
CONTENT_WIDTH_CM = 15.5  # A4 21.0 - Kiri 3.0 - Kanan 2.5


def fmt_id(val: float, decimals: int = 2, signed: bool = False) -> str:
    """Format angka ke penulisan desimal Indonesia (koma desimal, titik ribuan)."""
    spec = f"{'+' if signed else ''},.{decimals}f"
    raw = format(val, spec)
    return raw.replace(",", "_").replace(".", ",").replace("_", ".")


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top: int = 50, bottom: int = 50, left: int = 90, right: int = 90) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color: str = "000000", sz: str = "4") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def prevent_row_split(row) -> None:
    row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))


def repeat_header_row(row) -> None:
    row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))


def add_page_number_footer(section) -> None:
    section.different_first_page_header_footer = True
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)

    for tag_type, instr_txt in (("begin", None), (None, " PAGE "), ("separate", None), ("end", None)):
        run = p.add_run()
        style_run(run, size=10)
        if tag_type:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag_type)
            run._r.append(el)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = instr_txt
            run._r.append(el)


def style_run(run, size: float = 12, bold: bool = False, italic: bool = False, font_name: str = FONT_MAIN) -> None:
    run.font.name = font_name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = BLACK
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), font_name)
    rFonts.set(qn("w:hAnsi"), font_name)
    rFonts.set(qn("w:cs"), font_name)


def configure_styles(doc: Document) -> None:
    # Bersihkan metadata default python-docx agar properti dokumen sesuai penulis asli
    cp = doc.core_properties
    cp.author = "Irham Muhammad Hamzah"
    cp.last_modified_by = "Irham Muhammad Hamzah"
    cp.title = "Laporan Tugas Besar Generative AI - Kelompok 6"
    cp.subject = "Fine-Tuning Local Stable Diffusion v1.5 LoRA Wayang Golek Jawa Barat"
    cp.comments = ""
    cp.category = "Laporan Akademik"
    cp.keywords = "Stable Diffusion, LoRA, Wayang Golek, Game Assets, Generative AI"

    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.5)
    sec.bottom_margin = Cm(2.5)
    sec.left_margin = Cm(3.0)
    sec.right_margin = Cm(2.5)
    add_page_number_footer(sec)

    normal = doc.styles["Normal"]
    normal.font.name = FONT_MAIN
    normal.font.size = Pt(12)
    normal.font.color.rgb = BLACK
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(4.5)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for lvl, sz in ((1, 13.5), (2, 12), (3, 12)):
        st = doc.styles[f"Heading {lvl}"]
        st.font.name = FONT_MAIN
        st.font.size = Pt(sz)
        st.font.bold = True
        st.font.color.rgb = BLACK


def add_bab(doc: Document, bab_roman: str, title: str, page_break: bool = True) -> None:
    p = doc.add_paragraph(style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.page_break_before = page_break
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(10)
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.keep_with_next = True
    r1 = p.add_run(f"BAB {bab_roman}\n{title.upper()}")
    style_run(r1, size=13.5, bold=True)


def add_subbab(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="Heading 2")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    style_run(r, size=12, bold=True)


def add_body(doc: Document, text: str, space_after: float = 4.5) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    r = p.add_run(text)
    style_run(r, size=12)


def add_bullet(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.5)
    r = p.add_run(text)
    style_run(r, size=12)


def add_numbered(doc: Document, number: int, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Cm(0.75)
    p.paragraph_format.first_line_indent = Cm(-0.5)
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.5)
    rn = p.add_run(f"{number}. ")
    style_run(rn, size=12)
    r = p.add_run(text)
    style_run(r, size=12)


def add_code_block(doc: Document, code_text: str) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl.columns[0].width = Cm(CONTENT_WIDTH_CM)
    set_table_borders(tbl, color="666666", sz="4")
    cell = tbl.cell(0, 0)
    cell.width = Cm(CONTENT_WIDTH_CM)
    set_cell_shading(cell, "F5F5F5")
    set_cell_margins(cell, top=80, bottom=80, left=130, right=130)
    prevent_row_split(tbl.rows[0])

    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.12
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(code_text.strip("\n"))
    style_run(r, size=8.8, font_name=FONT_CODE)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(3)
    sp.paragraph_format.line_spacing = 1.0


def add_table(
    doc: Document,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    col_widths_cm: list[float],
    align_cols: list[WD_ALIGN_PARAGRAPH] | None = None,
) -> None:
    total_w = sum(col_widths_cm)
    widths = [w * CONTENT_WIDTH_CM / total_w for w in col_widths_cm]

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(6)
    cap.paragraph_format.space_after = Pt(3)
    cap.paragraph_format.line_spacing = 1.15
    cap.paragraph_format.keep_with_next = True
    rc = cap.add_run(caption)
    style_run(rc, size=10.5, bold=True)

    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl, color="000000", sz="4")

    hdr_row = tbl.rows[0]
    repeat_header_row(hdr_row)
    prevent_row_split(hdr_row)
    for idx, text in enumerate(headers):
        cell = hdr_row.cells[idx]
        cell.width = Cm(widths[idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, "EAEAEA")
        set_cell_margins(cell, top=55, bottom=55, left=80, right=80)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.12
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        style_run(r, size=9.8, bold=True)

    for r_idx, row_data in enumerate(rows):
        row = tbl.rows[r_idx + 1]
        prevent_row_split(row)
        for c_idx, val in enumerate(row_data):
            cell = row.cells[c_idx]
            cell.width = Cm(widths[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=48, bottom=48, left=80, right=80)
            p = cell.paragraphs[0]
            p.alignment = align_cols[c_idx] if align_cols else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.12
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            style_run(r, size=9.5)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(3)
    sp.paragraph_format.line_spacing = 1.0


def add_figure(
    doc: Document,
    img_path: Path,
    caption: str,
    width_cm: float = 14.0,
    max_height_cm: float = 19.5,
    page_break_before: bool = False,
) -> None:
    if not img_path.exists():
        raise FileNotFoundError(f"Gambar tidak ditemukan: {img_path}")

    with PILImage.open(img_path) as im:
        iw, ih = im.size
    aspect = ih / max(iw, 1)
    final_w = min(width_cm, CONTENT_WIDTH_CM)
    if final_w * aspect > max_height_cm:
        final_w = max_height_cm / aspect

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.page_break_before = page_break_before
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2.5)
    p_img.paragraph_format.line_spacing = 1.0
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(final_w))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(6)
    p_cap.paragraph_format.line_spacing = 1.15
    rc = p_cap.add_run(caption)
    style_run(rc, size=9.8, italic=True)


def add_lora_equation(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.15

    parts = [
        ("W", False, True, False),
        (" = ", False, False, False),
        ("W", False, True, False),
        ("0", False, False, True),
        (" + (", False, False, False),
        ("α", False, True, False),
        (" / ", False, False, False),
        ("r", False, True, False),
        (") · ", False, False, False),
        ("W", False, True, False),
        ("A", False, False, True),
        (" ", False, False, False),
        ("W", False, True, False),
        ("B", False, False, True),
    ]
    for txt, bold, italic, is_sub in parts:
        r = p.add_run(txt)
        style_run(r, size=12, bold=bold, italic=italic)
        r.font.subscript = is_sub


def build_cover_page(doc: Document, logo_path: Path) -> None:
    p_top = doc.add_paragraph()
    p_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_top.paragraph_format.space_before = Pt(18)
    p_top.paragraph_format.space_after = Pt(6)
    p_top.paragraph_format.line_spacing = 1.35
    r_type = p_top.add_run("LAPORAN TUTORIAL TUGAS BESAR (PROYEK 2)\n")
    style_run(r_type, size=14, bold=True)
    r_title = p_top.add_run(
        "FINE-TUNING LOCAL STABLE DIFFUSION v1.5\n"
        "DENGAN LoRA UNTUK GENERASI KARAKTER ASET GAME\n"
        "BERGAYA WAYANG GOLEK JAWA BARAT"
    )
    style_run(r_title, size=14, bold=True)

    p_mk = doc.add_paragraph()
    p_mk.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_mk.paragraph_format.space_before = Pt(6)
    p_mk.paragraph_format.space_after = Pt(34)
    p_mk.paragraph_format.line_spacing = 1.3
    r_mk = p_mk.add_run("Mata Kuliah Generative AI (CAK4KBB3)")
    style_run(r_mk, size=12, bold=False)

    p_logo = doc.add_paragraph()
    p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_logo.paragraph_format.space_before = Pt(14)
    p_logo.paragraph_format.space_after = Pt(40)
    p_logo.add_run().add_picture(str(logo_path), width=Cm(4.8))

    p_oleh = doc.add_paragraph()
    p_oleh.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_oleh.paragraph_format.space_before = Pt(10)
    p_oleh.paragraph_format.space_after = Pt(48)
    p_oleh.paragraph_format.line_spacing = 1.45
    r_o1 = p_oleh.add_run("Disusun Oleh Kelompok 6:\n\n")
    style_run(r_o1, size=12, bold=True)
    r_o2 = p_oleh.add_run(
        "Irham Muhammad Hamzah - 103012330077\n"
        "Ghaisani Zhafarina - 103012300379\n"
        "Muhamad Andhika Mefiandi - 103012300016"
    )
    style_run(r_o2, size=12, bold=True)

    p_inst = doc.add_paragraph()
    p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_inst.paragraph_format.space_before = Pt(28)
    p_inst.paragraph_format.space_after = Pt(0)
    p_inst.paragraph_format.line_spacing = 1.4
    r_inst = p_inst.add_run(
        "PROGRAM STUDI S-1 INFORMATIKA\n"
        "FAKULTAS INFORMATIKA\n"
        "TELKOM UNIVERSITY\n"
        "TAHUN AJARAN 2026/2027"
    )
    style_run(r_inst, size=12, bold=True)


TOC_ITEMS: list[tuple[str, str, bool]] = [
    ("BAB I", "BAB I PENDAHULUAN", True),
    ("1.1 ", "    1.1 Latar Belakang Masalah", False),
    ("1.2 ", "    1.2 Tujuan dan Ruang Lingkup Proyek", False),
    ("1.3 ", "    1.3 Pembagian 4 Peran Kelompok 6 dan Alur Git", False),
    ("BAB II", "BAB II LANDASAN TEORI DAN ARSITEKTUR SISTEM", True),
    ("2.1 ", "    2.1 Latent Diffusion Model (Stable Diffusion v1.5)", False),
    ("2.2 ", "    2.2 Fine-Tuning Efisien dengan LoRA (Low-Rank Adaptation)", False),
    ("2.3 ", "    2.3 Stabilitas Pelatihan (Min-SNR, Noise Offset, dan FP16)", False),
    ("2.4 ", "    2.4 Arsitektur Pipeline Sistem", False),
    ("BAB III", "BAB III PERSIAPAN LINGKUNGAN DAN PERANGKAT", True),
    ("3.1 ", "    3.1 Spesifikasi Perangkat Keras Pengujian", False),
    ("3.2 ", "    3.2 Panduan Instalasi Lingkungan Python dan CUDA", False),
    ("BAB IV", "BAB IV KURASI, PREPROCESSING, DAN EDA DATASET", True),
    ("4.1 ", "    4.1 Pengumpulan Dataset Multi-Museum Berlisensi Terbuka", False),
    ("4.2 ", "    4.2 Pembersihan Data, Filter Warna Chroma p90, dan Padding 512x512", False),
    ("4.3 ", "    4.3 Visual QA dan Pembuatan Caption (metadata.jsonl)", False),
    ("BAB V", "BAB V PROSES FINE-TUNING LoRA STABLE DIFFUSION v1.5", True),
    ("5.1 ", "    5.1 Konfigurasi Hyperparameter", False),
    ("5.2 ", "    5.2 Strategi Efisiensi VRAM pada GPU 8 GB", False),
    ("5.3 ", "    5.3 Hasil Pelatihan 800 Step dan Analisis Konvergensi", False),
    ("BAB VI", "BAB VI EVALUASI KUANTITATIF CLIP DAN KELAYAKAN ASET GAME", True),
    ("6.1 ", "    6.1 Skenario Pengujian 6 Karakter RPG (Before vs After)", False),
    ("6.2 ", "    6.2 Hasil Evaluasi CLIP dan Kontrol LoRA Scale", False),
    ("6.3 ", "    6.3 Uji Kelayakan Sprite Game, Konsistensi Roster, dan Mode 2D RPG", False),
    ("BAB VII", "BAB VII DEPLOYMENT LOKAL: WEB UI STREAMLIT DAN DEMO GAME", True),
    ("7.1 ", "    7.1 Engine Inferensi 1-Pipeline pada GPU 6 GB", False),
    ("7.2 ", "    7.2 Antarmuka Web UI Streamlit (app.py)", False),
    ("7.3 ", "    7.3 Demo Game RPG Playable di Browser", False),
    ("BAB VIII", "BAB VIII TROUBLESHOOTING, LOG PROMPT, DAN KESIMPULAN", True),
    ("8.1 ", "    8.1 Penanganan Error Nyata Selama Pengerjaan", False),
    ("8.2 ", "    8.2 Ringkasan Log Interaksi LLM", False),
    ("8.3 ", "    8.3 Keterbatasan dan Saran Pengembangan", False),
    ("8.4 ", "    8.4 Kesimpulan", False),
]


def build_toc_page(doc: Document, page_map: dict[str, str] | None = None) -> None:
    page_map = page_map or {}
    p = doc.add_paragraph(style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.page_break_before = True
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(12)
    r = p.add_run("DAFTAR ISI")
    style_run(r, size=13.5, bold=True)

    for key, label, is_bold in TOC_ITEMS:
        pg = page_map.get(key, "")
        pl = doc.add_paragraph()
        pl.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pl.paragraph_format.line_spacing = 1.22
        pl.paragraph_format.space_before = Pt(3 if is_bold else 0)
        pl.paragraph_format.space_after = Pt(1.5)
        pl.paragraph_format.tab_stops.add_tab_stop(Cm(CONTENT_WIDTH_CM), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        rl = pl.add_run(f"{label}\t{pg}" if pg else label)
        style_run(rl, size=11, bold=is_bold)


def build_report(page_map: dict[str, str] | None = None) -> Path:
    tr_data = json.loads((PROJECT_ROOT / "outputs/logs/training_summary_wayang_golek_r16.json").read_text(encoding="utf-8"))
    ev_data = json.loads((PROJECT_ROOT / "outputs/logs/evaluation_results.json").read_text(encoding="utf-8"))
    gr_data = json.loads((PROJECT_ROOT / "outputs/logs/game_readiness_metrics.json").read_text(encoding="utf-8"))
    g2_data = json.loads((PROJECT_ROOT / "outputs/logs/game_2d_mode_metrics.json").read_text(encoding="utf-8"))

    ss_dir = PROJECT_ROOT / "docs/screenshots"
    logo_path = ss_dir / "logo_telkom_university.png"

    doc = Document()
    configure_styles(doc)

    # ==================== COVER & DAFTAR ISI ====================
    build_cover_page(doc, logo_path)
    build_toc_page(doc, page_map)

    # ==================== BAB I ====================
    add_bab(doc, "I", "PENDAHULUAN")

    add_subbab(doc, "1.1 Latar Belakang Masalah")
    add_body(
        doc,
        "Wayang Golek dari Jawa Barat memiliki ciri visual yang sangat khas. Tokoh seperti Arjuna, Cepot, Rahwana, "
        "Putri Sinta, dan Hanoman mudah dikenali dari ukiran wajah kayu bercat, mahkota makuta atau siger, lengan "
        "bertangkai, serta kain batik Sunda. Ciri ini menarik untuk diangkat ke dalam game RPG lokal. Masalahnya, "
        "model Text-to-Image publik seperti Stable Diffusion v1.5 lebih banyak dilatih pada gambar dari budaya Barat. "
        "Saat diminta membuat karakter Wayang Golek, model dasar sering menghasilkan kostum fantasi generik atau "
        "boneka asing yang tidak sesuai pakem Sunda.",
    )
    add_body(
        doc,
        "Mengambil gambar langsung dari pencarian internet atau output mentah model dasar juga menimbulkan beberapa "
        "kendala saat dipakai di game engine. Pertama, gaya gambar antar karakter dalam satu roster tidak seragam. "
        "Kedua, foto dari internet terbatas pada tokoh yang sudah ada dan rawan masalah hak cipta. Pengembang tidak "
        "bisa mencari foto museum untuk karakter baru seperti ksatria bertema sci-fi. Ketiga, gambar mentah belum "
        "memiliki latar transparan RGBA dan posisi pijakan kaki yang sejajar di kanvas sprite.",
    )

    add_subbab(doc, "1.2 Tujuan dan Ruang Lingkup Proyek")
    add_body(
        doc,
        "Pada proyek ini kami melatih model Stable Diffusion v1.5 memakai metode Low-Rank Adaptation (LoRA) di "
        "komputer lokal. Fokus utamanya adalah pembuatan aset karakter game bergaya Wayang Golek Jawa Barat. "
        "Seluruh tahap kami rancang agar cukup ringan dijalankan di GPU 6 sampai 8 GB VRAM. Hasilnya kami uji lewat "
        "metrik CLIP, lalu kami tampilkan di aplikasi Streamlit dan game RPG 2D berbasis browser. Seluruh kode, "
        "notebook, dan bobot LoRA tersimpan di repositori GitHub https://github.com/aydenham09/wayang-jabar-lora.",
    )

    add_subbab(doc, "1.3 Pembagian 4 Peran Kelompok 6 dan Alur Git")
    add_body(
        doc,
        "Panduan Proyek 2 membagi pengerjaan ke empat peran. Kelompok 6 beranggotakan tiga orang, jadi tiga peran "
        "teknis inti kami bagi masing-masing pada branch Git terpisah dan digabung lewat Pull Request ke branch main. "
        "Peran keempat kami kerjakan bersama untuk laporan, catatan prompt, dan pengecekan akhir.",
    )
    add_table(
        doc,
        "Tabel 1.1 Pembagian 4 Peran dan Kontribusi Kelompok 6",
        ["Peran Panduan", "Penanggung Jawab", "Branch / PR", "Lingkup Modul dan Deliverable"],
        [
            [
                "Peran 1: Data Engineer & Prep Specialist",
                "Ghaisani Zhafarina\n(103012300379)",
                "dataset-eda\n(PR #2)",
                "Kurasi 61 foto dari 3 museum terbuka, cek lisensi, filter warna p90, padding 512x512, metadata.jsonl, Visual QA, dan EDA (01_dataset_eda.ipynb).",
            ],
            [
                "Peran 2: ML / Fine-Tuning Engineer",
                "Irham Muhammad Hamzah\n(103012330077)",
                "peran2-training-lora\n(PR #3)",
                "Inisialisasi repo, konfigurasi YAML, training LoRA r=16 FP16 di RTX 2070 (800 step), validasi Step 0-800, dan evaluasi CLIP (02_training_lora_clip.ipynb).",
            ],
            [
                "Peran 3: Deployment & Integration Specialist",
                "Muhamad Andhika Mefiandi\n(103012300016)",
                "peran3-deploy-game\n(PR #4)",
                "Inferensi 1-pipeline di RTX 3060 6 GB, ekspor sprite RGBA 512px & HUD 128px (rembg), 3 paket ZIP Unity/Godot, Streamlit app.py, dan game RPG 3-mode (game/).",
            ],
            [
                "Peran 4: Technical Writer & QA Engineer",
                "Kolaborasi Bersama\n(Ghaisani, Irham, Andhika)",
                "Integrasi Akhir",
                "Penulisan laporan tutorial (.docx dan .pdf), pencatatan log interaksi LLM (prompts/), pengecekan integritas modul, serta slide presentasi.",
            ],
        ],
        [3.1, 3.4, 2.5, 6.5],
    )
    add_figure(
        doc,
        ss_dir / "ss_github_commits.png",
        "Gambar 1.1 Riwayat commit dan Pull Request pada branch main repositori aydenham09/wayang-jabar-lora dari ketiga anggota kelompok (aydenham09, gzhfrn, andhikamf).",
        width_cm=15.0,
        max_height_cm=7.2,
    )

    # ==================== BAB II ====================
    add_bab(doc, "II", "LANDASAN TEORI DAN ARSITEKTUR SISTEM")

    add_subbab(doc, "2.1 Latent Diffusion Model (Stable Diffusion v1.5)")
    add_body(
        doc,
        "Stable Diffusion v1.5 termasuk keluarga Latent Diffusion Model (LDM). Proses penambahan dan pembersihan noise "
        "tidak berjalan di ruang piksel penuh, melainkan di ruang laten yang ukurannya jauh lebih kecil. Ada tiga "
        "bagian utama di dalam model ini:",
    )
    add_numbered(
        doc,
        1,
        "Variational Autoencoder (VAE) bertugas memampatkan gambar RGB 512x512x3 menjadi tensor laten 64x64x4. Saat "
        "inferensi selesai, decoder VAE mengembalikan tensor laten itu ke bentuk gambar piksel.",
    )
    add_numbered(
        doc,
        2,
        "CLIP Text Encoder mengubah kalimat prompt menjadi vektor embedding. Vektor ini masuk ke lapisan "
        "Cross-Attention supaya gambar yang terbentuk mengikuti isi teks.",
    )
    add_numbered(
        doc,
        3,
        "Denoising U-Net memiliki 862.709.700 parameter. Jaringan ini memprediksi noise Gaussian yang ditambahkan "
        "pada tensor laten di setiap langkah waktu acak t antara 0 sampai 999.",
    )

    add_subbab(doc, "2.2 Fine-Tuning Efisien dengan LoRA (Low-Rank Adaptation)")
    add_body(
        doc,
        "Melatih ulang seluruh 862,7 juta parameter U-Net membutuhkan VRAM besar. Selain itu, full fine-tuning pada "
        "dataset kecil mudah memicu catastrophic forgetting, yaitu model melupakan konsep lain di luar dataset "
        "seperti armor futuristik atau gaya ilustrasi 2D. Dengan LoRA, bobot dasar W0 dibekukan. Pembaruan bobot "
        "hanya diterapkan lewat dua matriks kecil WA dan WB pada empat lapisan attention U-Net (to_q, to_k, to_v, to_out.0):",
    )
    add_lora_equation(doc)
    add_body(
        doc,
        "Kami memakai rank r = 16 dan skala alpha = 16. Dengan aturan ini, hanya 3.188.736 parameter yang dilatih "
        "(0,370% dari total U-Net). Ukuran file hasil akhir pytorch_lora_weights.safetensors hanya 12,20 MB. Jauh "
        "lebih ringan dibanding checkpoint penuh Stable Diffusion v1.5 yang mencapai sekitar 3,44 GB.",
    )

    add_subbab(doc, "2.3 Stabilitas Pelatihan (Min-SNR, Noise Offset, dan FP16)")
    add_body(
        doc,
        "Untuk menjaga training tetap stabil di dataset berisi 61 gambar pada GPU RTX 2070, kami memakai tiga "
        "pengaturan tambahan:",
    )
    add_bullet(
        doc,
        "Min-SNR-gamma Loss Weighting (gamma = 5,0). Metode ini menyeimbangkan bobot gradien MSE loss antar timestep "
        "berdasarkan nilai Signal-to-Noise Ratio supaya training tidak didominasi langkah noise ekstrem.",
    )
    add_bullet(
        doc,
        "Noise Offset sebesar 0,05. Penambahan offset noise kecil ini membantu model menghasilkan area kontras tinggi "
        "seperti kain beludru hitam dan ornamen emas mahkota wayang.",
    )
    add_bullet(
        doc,
        "Mixed Precision FP16 dengan bobot LoRA FP32. RTX 2070 memakai arsitektur Turing yang mendukung FP16 tetapi "
        "tidak memiliki dukungan BF16 native. Bobot beku dijalankan dalam FP16, sementara bobot LoRA tetap di FP32 "
        "bersama GradScaler agar pembaruan AdamW tidak mengalami underflow atau NaN.",
    )

    add_subbab(doc, "2.4 Arsitektur Pipeline Sistem")
    add_table(
        doc,
        "Tabel 2.1 Alur Pipeline Sistem dan Kontrak Antarmuka Antar Modul",
        ["Tahap", "Input Utama", "Proses Inti", "Output Artefak"],
        [
            [
                "1. Kurasi & EDA\n(Peran 1)",
                "API DigitalNZ, V&A IIIF, Wikimedia Commons",
                "Cek lisensi, filter chroma p90, dedup SHA-256, padding 512x512 tanpa crop, Visual QA",
                "61 PNG 512x512, metadata.jsonl, dataset_analysis.json, dataset_eda.png",
            ],
            [
                "2. Training LoRA\n(Peran 2)",
                "61 PNG + metadata.jsonl + Base SD v1.5",
                "Pre-cache VAE latent di CPU, training LoRA r=16 800 step (FP16), validasi tiap 200 step",
                "Bobot LoRA (.safetensors, 12,20 MB), training_log.csv, kurva loss, grid Step 0-800",
            ],
            [
                "3. Evaluasi CLIP\n(Peran 2)",
                "Base SD v1.5 vs LoRA (scale 0,85), 6 prompt RPG",
                "Generasi pasangan seed identik, scale sweep 0,0-1,1, skor CLIP Style & Text",
                "12 PNG perbandingan, grid Before vs After, evaluation_results.json",
            ],
            [
                "4. Ekspor & Demo\n(Peran 3)",
                "Bobot LoRA 12,20 MB + 6 perbandingan + preset 2D",
                "Inferensi 1-pipeline, rembg RGBA 512px, HUD 128px, ZIP Unity/Godot, Streamlit & HTML5 RPG",
                "36 aset RGBA game, 3 paket ZIP, app.py, game/, metrik kelayakan JSON",
            ],
        ],
        [2.7, 3.3, 4.9, 4.6],
    )

    # ==================== BAB III ====================
    add_bab(doc, "III", "PERSIAPAN LINGKUNGAN DAN PERANGKAT")

    add_subbab(doc, "3.1 Spesifikasi Perangkat Keras Pengujian")
    add_body(
        doc,
        "Setiap tahap kami jalankan di perangkat anggota masing-masing sesuai kebutuhan komputasinya. Perbandingan "
        "spesifikasi ketiga perangkat dan pemakaian VRAM terukur dirangkum pada Tabel 3.1.",
    )
    add_table(
        doc,
        "Tabel 3.1 Spesifikasi Perangkat Uji Kelompok 6",
        ["Komponen", "PC Training (Irham)", "Laptop Demo GPU (Andhika)", "Laptop Data (Ghaisani)"],
        [
            ["GPU / VRAM", "NVIDIA RTX 2070 (8 GB, Turing)", "NVIDIA RTX 3060 Laptop (6 GB)", "CPU (tanpa GPU diskret)"],
            ["Peran Pengujian", "Training LoRA 800 step & Evaluasi CLIP", "Inferensi 1-pipeline, 2D RPG, Streamlit, Game", "Unduh museum, cleaning 512px, EDA"],
            ["Peak VRAM Tercatat", "3.429 MB (3,43 GB) saat training", "2.681,5 MB (2,68 GB) saat inferensi", "Tidak memerlukan GPU"],
            ["Software Inti", "Python 3.12, PyTorch 2.14+cu126, Diffusers 0.43, PEFT 0.22", "Python 3.12, CUDA 12.6, Streamlit, rembg", "Python 3.12, Pillow, pandas, matplotlib"],
        ],
        [3.0, 4.4, 4.4, 3.7],
    )

    add_subbab(doc, "3.2 Panduan Instalasi Lingkungan Python dan CUDA")
    add_body(
        doc,
        "Langkah berikut dipakai untuk menyiapkan lingkungan proyek di Windows 10 atau 11 (64-bit) lewat PowerShell:",
    )
    add_code_block(
        doc,
        "# 1. Clone repositori proyek\n"
        "git clone https://github.com/aydenham09/wayang-jabar-lora.git\n"
        "cd wayang-jabar-lora\n\n"
        "# 2. Buat virtual environment terisolasi (Python 3.12)\n"
        "uv venv .venv --python 3.12\n"
        ".\\.venv\\Scripts\\Activate.ps1\n\n"
        "# 3. Pasang PyTorch dengan dukungan CUDA 12.6 (khusus laptop GPU NVIDIA)\n"
        "uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126\n\n"
        "# 4. Pasang seluruh pustaka proyek\n"
        "uv pip install -r requirements.txt\n\n"
        "# 5. Verifikasi GPU CUDA dan pustaka inti\n"
        "python -c \"import torch, diffusers, peft; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))\"",
    )
    add_body(
        doc,
        "Jika dijalankan di laptop tanpa GPU NVIDIA (misalnya untuk tahap dataset dan EDA), baris ke-3 cukup diganti "
        "dengan perintah uv pip install torch torchvision versi CPU. Paket ipykernel sudah dicantumkan di "
        "requirements.txt supaya ketiga file notebook dapat langsung dibuka dan dijalankan di VS Code atau Jupyter.",
    )

    # ==================== BAB IV ====================
    add_bab(doc, "IV", "KURASI, PREPROCESSING, DAN EDA DATASET")

    add_subbab(doc, "4.1 Pengumpulan Dataset Multi-Museum Berlisensi Terbuka")
    add_body(
        doc,
        "Kami tidak memakai hasil pencarian Google Images agar terhindar dari masalah lisensi dan watermark. Sebagai "
        "gantinya, data dikumpulkan melalui notebooks/01_dataset_eda.ipynb dan src/dataset_prep.py dari tiga koleksi "
        "museum terbuka. Saat kurasi berlangsung, 7 kandidat berlisensi tertutup (All rights reserved atau Copyright "
        "undetermined) langsung ditolak oleh skrip. Hasil pengumpulan awal menghasilkan 68 kandidat terbuka yang "
        "tercatat di data/metadata/dataset_sources.yaml.",
    )
    add_table(
        doc,
        "Tabel 4.1 Distribusi Sumber Museum dan Lisensi Dataset Final (n = 61)",
        ["Institusi Sumber Museum", "Jumlah Final", "Persentase", "Lisensi Resmi"],
        [
            ["Auckland War Memorial Museum (DigitalNZ Open API)", "30", "49,2%", "CC BY (22) & CC BY 4.0 (8)"],
            ["Tropenmuseum / Wereldmuseum Amsterdam (Wikimedia Commons)", "22", "36,1%", "CC BY-SA 3.0"],
            ["Victoria and Albert Museum London (IIIF Open Access)", "9", "14,8%", "V&A Open Access (Non-Commercial)"],
            ["Total Dataset Bersih Terproses", "61", "100,0%", "100% Terverifikasi Terbuka"],
        ],
        [6.5, 2.2, 2.1, 4.7],
        [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
    )

    add_subbab(doc, "4.2 Pembersihan Data, Filter Warna Chroma p90, dan Padding 512x512")
    add_body(
        doc,
        "Foto mentah dari museum punya ukuran dan latar yang berbeda-beda. Modul src/dataset_prep.py menjalankan "
        "empat tahap pembersihan sebelum data masuk ke folder training:",
    )
    add_numbered(
        doc,
        1,
        "Cek file korup dan batas resolusi minimum. Gambar dengan sisi pendek di bawah 180 px atau sisi panjang di "
        "bawah 360 px ditolak agar detail ukiran wajah tetap terbaca.",
    )
    add_numbered(
        doc,
        2,
        "Filter warna berbasis persentil ke-90 chroma (p90 >= 10,0). Foto studio Tropenmuseum punya lebih dari 75% "
        "area latar putih, membuat rata-rata chroma turun sampai 4,9. Memakai p90 memastikan foto studio berwarna "
        "tetap lolos (rentang p90 dataset final: 22,0 sampai 146,0), sementara foto arsip hitam-putih tetap tersaring.",
    )
    add_numbered(
        doc,
        3,
        "Cek duplikasi memakai hash SHA-256 dan jarak kemiripan piksel (near-duplicate MAE). Seluruh 61 file "
        "terproses terbukti unik tanpa gambar ganda.",
    )
    add_numbered(
        doc,
        4,
        "Resize proporsional dan padding latar ke 512x512 tanpa center-crop. Median rasio aspek foto asli adalah "
        "0,67 (potret tinggi). Sebanyak 41 gambar non-persegi di-resize dengan filter Lanczos lalu ditambah padding "
        "mengikuti warna pinggir latar agar mahkota makuta dan kain batik tidak terpotong.",
    )

    add_subbab(doc, "4.3 Visual QA dan Pembuatan Caption (metadata.jsonl)")
    add_body(
        doc,
        "Setelah preview grid pertama jadi, kami melakukan inspeksi manual dan menyisihkan 7 foto melalui "
        "data/metadata/caption_overrides.yaml. Item yang dibuang adalah auckland_015 (memakai kemeja dan peci modern), "
        "auckland_018 dan auckland_019 (agak buram dengan Laplacian rendah), auckland_022 dan auckland_034 (close-up "
        "tanpa kain batik utuh), auckland_032 (kebaya motif modern), serta va_004 (kain kotak polos). Dataset final "
        "berisi 61 gambar (total 8,35 MB) yang mencakup 7 arketipe tokoh: 26 Ksatria, 13 Raksasa, 10 Putri/Dewi, "
        "5 Punakawan, 4 Wanara, 2 Dewa/Resi, dan 1 tokoh umum.",
    )
    add_body(
        doc,
        "Semua pasangan gambar dan teks disimpan ke data/processed/metadata.jsonl. Setiap baris diawali trigger token "
        "wynggolek_sunda (cakupan 100%) dengan panjang rata-rata 34,69 kata dan 49 variasi tokoh. Berikut salah satu "
        "contoh entri di metadata.jsonl:",
    )
    add_code_block(
        doc,
        '{"file_name": "auckland_001.png", "text": "wynggolek_sunda, traditional West Javanese Sundanese wooden rod '
        'puppet of Salya, refined carved painted wooden face, ornate gold Sundanese makuta crown, beaded velvet kace '
        'chestpiece and traditional batik kain sarong, studio photography on clean neutral light background"}',
    )
    add_figure(
        doc,
        PROJECT_ROOT / "outputs/plots/dataset_eda.png",
        "Gambar 4.1 Grafik EDA 61 spesimen Wayang Golek: sumber museum, lisensi, arketipe tokoh, resolusi mentah, rasio aspek, dan scatter filter Chroma Mean vs p90.",
        width_cm=13.8,
        max_height_cm=8.8,
    )
    add_figure(
        doc,
        PROJECT_ROOT / "outputs/plots/dataset_preview_grid.png",
        "Gambar 4.2 Preview grid 24 dari 61 foto studio Wayang Golek terproses berukuran 512x512 piksel hasil padding latar tanpa crop.",
        width_cm=14.6,
        max_height_cm=11.5,
    )
    add_body(
        doc,
        "Dari Gambar 4.1 dan Gambar 4.2 terlihat bahwa semua foto di dataset final sudah seragam pada ukuran 512x512 "
        "dengan siluet mahkota, lengan, dan kain batik yang utuh. Panel ke-6 pada Gambar 4.1 juga memperlihatkan "
        "titik hijau Tropenmuseum berada di bawah garis Chroma Mean 10, tetapi masih jauh di atas batas Chroma p90 = 10.",
    )

    # ==================== BAB V ====================
    add_bab(doc, "V", "PROSES FINE-TUNING LoRA STABLE DIFFUSION v1.5")

    add_subbab(doc, "5.1 Konfigurasi Hyperparameter")
    add_body(
        doc,
        "Pengaturan training disimpan di configs/train_lora_sd15.yaml dan dijalankan lewat src/lora_trainer.py "
        "bersama notebook notebooks/02_training_lora_clip.ipynb. Rincian parameternya ada pada Tabel 5.1.",
    )
    add_table(
        doc,
        "Tabel 5.1 Konfigurasi Hyperparameter Fine-Tuning LoRA SD v1.5",
        ["Parameter", "Nilai", "Pertimbangan Teknis"],
        [
            ["Base Model", "stable-diffusion-v1-5/stable-diffusion-v1-5", "Ringan dan cocok untuk GPU 6-8 GB"],
            ["Trigger Token", "wynggolek_sunda", "Penanda khusus gaya Wayang Golek Sunda"],
            ["LoRA Rank / Alpha / Dropout", "r = 16, alpha = 16, dropout = 0,05", "Cukup menangkap detail ukiran tanpa overfit di 61 gambar"],
            ["Target Modules U-Net", "to_q, to_k, to_v, to_out.0", "Lapisan attention pengatur bentuk dan hubungan teks"],
            ["Trainable Parameters", "3.188.736 / 862.709.700 (0,370%)", "Hemat VRAM dan menjaga kemampuan generalisasi model"],
            ["Precision & Checkpointing", "FP16 + FP32 LoRA + Grad Checkpointing", "Aman di RTX 2070 (Turing) tanpa NaN"],
            ["Batch Size & Grad Accum", "batch_size = 1, grad_accum = 4", "Effective batch size = 4 dengan beban VRAM rendah"],
            ["Optimization Steps & LR", "800 steps, LR 1e-4, Cosine + 80 warmup", "53 epoch di atas 61 gambar + random horizontal flip"],
            ["Loss Stabilizer", "Min-SNR gamma = 5,0; noise_offset = 0,05", "Menjaga stabilitas gradien dan kontras warna batik/emas"],
        ],
        [4.3, 4.7, 6.5],
    )

    add_subbab(doc, "5.2 Strategi Efisiensi VRAM pada GPU 8 GB")
    add_body(
        doc,
        "Sebelum loop optimasi berjalan, seluruh 61 gambar beserta versi flip horizontalnya kami encode lebih dulu "
        "lewat VAE menjadi tensor laten 64x64x4 dan disimpan di RAM CPU. Setelah itu VAE dipindah ke CPU sehingga "
        "GPU hanya menampung U-Net dan text encoder saat backward pass. Hasilnya, Peak VRAM bertahan di 3.429 MB "
        "(3,43 GB) dari total 8 GB RTX 2070. Saat menyimpan bobot akhir, tensor diambil melalui "
        "peft.utils.get_peft_model_state_dict(unet) agar tidak ada sufiks '.default.' yang bisa membuat "
        "load_lora_weights() gagal memuat bobot.",
    )

    add_subbab(doc, "5.3 Hasil Pelatihan 800 Step dan Analisis Konvergensi")
    add_body(
        doc,
        f"Training sebanyak {tr_data['max_train_steps']} step ({tr_data['epochs_completed']} epoch) berjalan selama "
        f"{fmt_id(tr_data['training_time_sec'], 1)} detik (sekitar 56,5 menit) di RTX 2070. Rata-rata loss per epoch "
        f"turun {fmt_id(tr_data['epoch_loss_reduction_pct'], 2)}% dari {fmt_id(tr_data['initial_epoch_avg_loss'], 5)} "
        f"(5 epoch awal) ke {fmt_id(tr_data['final_epoch_avg_loss'], 5)} (5 epoch akhir). Nilai EMA loss ikut turun "
        f"{fmt_id(tr_data['loss_reduction_pct'], 2)}% dari {fmt_id(tr_data['initial_ema_loss'], 5)} menjadi "
        f"{fmt_id(tr_data['final_ema_loss'], 5)}. File akhir berukuran {fmt_id(tr_data['lora_weight_size_mb'], 2)} MB "
        "dan lolos pengecekan 256 tensor tanpa nilai NaN.",
    )
    add_figure(
        doc,
        PROJECT_ROOT / "outputs/plots/training_loss_wayang_golek_r16.png",
        "Gambar 5.1 Kurva training loss (Raw Step Loss, EMA Loss, dan 80-Step Rolling Mean) bersama jadwal Cosine Learning Rate selama 800 step.",
        width_cm=13.2,
        max_height_cm=7.8,
    )
    add_figure(
        doc,
        PROJECT_ROOT / "outputs/validation/training_progression_wayang_golek_r16.png",
        "Gambar 5.2 Progres visual 4 prompt validasi (seed sama) dari Step 0 (Base SD v1.5) sampai Step 800.",
        width_cm=13.0,
        max_height_cm=9.2,
    )
    add_body(
        doc,
        "Perubahan gaya terlihat jelas pada Gambar 5.2. Di Step 0, model dasar masih mengeluarkan gambar kartun dan "
        "topeng umum. Mulai Step 200 sampai 400, siluet tubuh wayang kayu dan kain batik mulai muncul. Pada Step 600 "
        "sampai 800, bentuk wajah ukiran, mahkota makuta/siger, dan proporsi lengan wayang tampil tajam tanpa tanda "
        "mode collapse.",
    )

    # ==================== BAB VI ====================
    add_bab(doc, "VI", "EVALUASI KUANTITATIF CLIP DAN KELAYAKAN ASET GAME")

    add_subbab(doc, "6.1 Skenario Pengujian 6 Karakter RPG (Before vs After)")
    add_body(
        doc,
        "Kami menguji 6 kelas karakter RPG memakai seed, prompt, 30 langkah DPM++ Karras, dan guidance scale 7,5 yang "
        "sama persis antara Base SD v1.5 (Before) dan Wayang Golek LoRA (After, scale 0,85). Lima karakter mewakili "
        "tokoh wayang (Pangeran Archer, Cepot Rogue, Rahwana Boss, Putri Sinta Mage, Hanoman Guardian), ditambah satu "
        "karakter baru di luar dataset (Cyber Sunda OOD Hero). Modul src/evaluator.py memakai model "
        "openai/clip-vit-base-patch32 untuk mengukur kemiripan gaya visual terhadap 61 foto museum dan kecocokan "
        "gambar dengan teks prompt.",
    )

    add_subbab(doc, "6.2 Hasil Evaluasi CLIP dan Kontrol LoRA Scale")
    ev_rows = []
    for rec in ev_data["per_prompt"]:
        bs = rec["base_metrics"]["wayang_style_similarity"]
        ls = rec["lora_metrics"]["wayang_style_similarity"]
        bt = rec["base_metrics"]["clip_text_score"]
        lt = rec["lora_metrics"]["clip_text_score"]
        ev_rows.append(
            [
                rec["short_name"].replace("\n", " "),
                fmt_id(bs, 2),
                fmt_id(ls, 2),
                fmt_id(ls - bs, 2, signed=True),
                fmt_id(bt, 2),
                fmt_id(lt, 2),
            ]
        )
    ev_rows.append(
        [
            "Rata-rata 6 Karakter",
            fmt_id(ev_data["avg_base_style_similarity"], 2),
            fmt_id(ev_data["avg_lora_style_similarity"], 2),
            fmt_id(ev_data["avg_style_gain"], 2, signed=True),
            fmt_id(ev_data["avg_base_clip_text_score"], 2),
            fmt_id(ev_data["avg_lora_clip_text_score"], 2),
        ]
    )
    add_table(
        doc,
        "Tabel 6.1 Hasil Evaluasi CLIP Before (Base SD v1.5) vs After (LoRA Scale 0,85)",
        ["Karakter Uji RPG", "Before Style", "After Style", "Selisih Style", "Before Text", "After Text"],
        ev_rows,
        [5.0, 2.1, 2.1, 2.1, 2.1, 2.1],
        [
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
    )
    add_body(
        doc,
        f"Rata-rata Wayang Style Similarity naik {fmt_id(ev_data['avg_style_gain'], 2, signed=True)} poin dari "
        f"{fmt_id(ev_data['avg_base_style_similarity'], 2)} menjadi {fmt_id(ev_data['avg_lora_style_similarity'], 2)}. "
        f"Skor CLIP Text-Image juga naik {fmt_id(ev_data['avg_text_gain'], 2, signed=True)} poin dari "
        f"{fmt_id(ev_data['avg_base_clip_text_score'], 2)} menjadi {fmt_id(ev_data['avg_lora_clip_text_score'], 2)}. "
        "Pada karakter baru Cyber Sunda, skor gaya meningkat +14,87 poin (68,10 menjadi 82,97) tetapi armor biru "
        "futuristiknya tetap terjaga. Ini menunjukkan LoRA belajar pola gaya Wayang Golek, bukan menyalin ulang foto "
        "dari dataset.",
    )
    add_figure(
        doc,
        PROJECT_ROOT / "outputs/plots/evaluation_metrics.png",
        "Gambar 6.1 Perbandingan skor CLIP Style Similarity dan CLIP Text-Image Alignment antara Base SD v1.5 dan Wayang Golek LoRA.",
        width_cm=14.6,
        max_height_cm=6.2,
    )
    add_figure(
        doc,
        PROJECT_ROOT / "outputs/comparisons/before_vs_after_grid.png",
        "Gambar 6.2 Perbandingan visual Before (Base SD v1.5) dan After (Wayang Golek LoRA, scale=0,85) dengan seed identik pada 6 karakter RPG.",
        width_cm=13.5,
        max_height_cm=21.2,
        page_break_before=True,
    )
    add_figure(
        doc,
        PROJECT_ROOT / "outputs/comparisons/lora_scale_sweep.png",
        "Gambar 6.3 Pengaturan intensitas gaya Wayang Golek pada Pangeran Archer lewat nilai LoRA Scale dari 0,0 hingga 1,10.",
        width_cm=15.0,
        max_height_cm=4.6,
        page_break_before=True,
    )

    add_subbab(doc, "6.3 Uji Kelayakan Sprite Game, Konsistensi Roster, dan Mode 2D RPG")
    add_body(
        doc,
        "Supaya tidak berhenti di gambar statis, modul src/game_asset.py dan notebooks/03_sprite_dan_demo.ipynb "
        "mengubah semua karakter menjadi sprite RGBA transparan 512x512 dengan pijakan kaki sejajar (pivot "
        "[0,5; 0,03125]), ikon HUD 128x128, siluet hitam, dan 3 paket ZIP untuk Unity/Godot. Selain mode Puppet "
        "Wayang (scale = 0,85), kami juga menguji preset 2D Stylized RPG (scale = 0,60) memakai bobot LoRA yang sama.",
    )
    m_before = gr_data["modes"]["before"]["clip_roster_metrics"]
    m_after = gr_data["modes"]["after"]["clip_roster_metrics"]
    m_2d = gr_data["modes"]["after_2d"]["clip_roster_metrics"]
    s_before = gr_data["modes"]["before"]["asset_summary"]
    s_after = gr_data["modes"]["after"]["asset_summary"]
    s_2d = gr_data["modes"]["after_2d"]["asset_summary"]

    add_table(
        doc,
        "Tabel 6.2 Perbandingan Kelayakan Aset Sprite Game pada 3 Mode Visual",
        ["Metrik Kelayakan Game", "Before (Base SD 1.5)", "After Puppet (Scale 0,85)", "After 2D RPG (Scale 0,60)"],
        [
            [
                "CLIP Roster Style Consistency (15 pasangan)",
                f"{fmt_id(m_before['roster_style_consistency_mean'])} (std {fmt_id(m_before['roster_style_consistency_std'])})",
                f"{fmt_id(m_after['roster_style_consistency_mean'])} (+4,49)",
                fmt_id(m_2d["roster_style_consistency_mean"]),
            ],
            [
                "CLIP Centroid Cohesion",
                fmt_id(m_before["roster_centroid_cohesion_mean"]),
                f"{fmt_id(m_after['roster_centroid_cohesion_mean'])} (+2,06)",
                fmt_id(m_2d["roster_centroid_cohesion_mean"]),
            ],
            [
                "Wayang Style Similarity (RGBA Sprite)",
                fmt_id(m_before["avg_wayang_style_similarity"]),
                f"{fmt_id(m_after['avg_wayang_style_similarity'])} (+9,06)",
                fmt_id(m_2d["avg_wayang_style_similarity"]),
            ],
            [
                "CLIP Text Alignment (RGBA Sprite)",
                fmt_id(m_before["avg_clip_text_score"]),
                f"{fmt_id(m_after['avg_clip_text_score'])} (+1,96)",
                fmt_id(m_2d["avg_clip_text_score"]),
            ],
            [
                "Uji Siluet & Deviasi Garis Kaki Maks.",
                f"{s_before['silhouette_pass_count']}/6 (dev <= {s_before['max_foot_deviation_px']} px)",
                f"{s_after['silhouette_pass_count']}/6 (dev <= {s_after['max_foot_deviation_px']} px)",
                f"{s_2d['silhouette_pass_count']}/6 (dev <= {s_2d['max_foot_deviation_px']} px)",
            ],
            [
                "Paket ZIP Unity/Godot (20 file)",
                "1.724,4 KB (valid)",
                "1.164,8 KB (valid)",
                "1.362,5 KB (valid)",
            ],
        ],
        [5.3, 3.4, 3.4, 3.4],
        [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER],
    )
    add_figure(
        doc,
        PROJECT_ROOT / "outputs/plots/game_readiness_chart.png",
        "Gambar 6.4 Matriks heatmap CLIP Pairwise Style Consistency (6x6) dan diagram batang perbandingan kelayakan aset game.",
        width_cm=14.6,
        max_height_cm=9.4,
        page_break_before=True,
    )
    add_figure(
        doc,
        PROJECT_ROOT / "outputs/plots/mockup_character_select_before_vs_after.png",
        "Gambar 6.5 Mockup layar Character Select RPG yang membandingkan 6 sprite RGBA 512x512 dan potret HUD 128x128 pada mode Before, Puppet (0,85), dan 2D RPG (0,60).",
        width_cm=14.6,
        max_height_cm=11.4,
    )
    add_figure(
        doc,
        PROJECT_ROOT / "outputs/comparisons/after_2d_raw_grid.png",
        "Gambar 6.6 Hasil generasi lokal 6 karakter preset 2D Stylized RPG (scale=0,60) pada RTX 3060 Laptop 6 GB (rata-rata 5,71 detik/gambar, Peak VRAM 2.682 MB).",
        width_cm=13.8,
        max_height_cm=10.6,
        page_break_before=True,
    )
    add_figure(
        doc,
        PROJECT_ROOT / "outputs/plots/mockup_battle_scene_2d_rpg.png",
        "Gambar 6.7 Mockup adegan battle RPG 2D memakai sprite RGBA hasil fine-tuning (Arjuna, Cepot, Putri Sinta melawan Boss Rahwana) dengan tapak kaki sejajar.",
        width_cm=14.6,
        max_height_cm=9.5,
    )

    # ==================== BAB VII ====================
    add_bab(doc, "VII", "DEPLOYMENT LOKAL: WEB UI STREAMLIT DAN DEMO GAME")

    add_subbab(doc, "7.1 Engine Inferensi 1-Pipeline pada GPU 6 GB")
    tel = g2_data["inference_telemetry"]
    add_body(
        doc,
        "Modul src/inference.py hanya memuat satu instance StableDiffusionPipeline ke GPU (FP16, attention slicing, "
        "dan VAE slicing). Perpindahan antara mode Before dan After memakai disable_lora() dan enable_lora() tanpa "
        f"reload model. Pengujian langsung di NVIDIA GeForce RTX 3060 Laptop GPU (6.143,5 MB VRAM) mencatat "
        f"pipeline dimuat {tel['single_pipeline_load_count']} kali, waktu rata-rata {fmt_id(tel['avg_latency_sec'], 2)} "
        f"detik per gambar (30 step), dan Peak VRAM {fmt_id(tel['max_peak_vram_mb'], 1)} MB (2,68 GB). Angka ini "
        "masih aman di bawah batas 6 GB.",
    )

    add_subbab(doc, "7.2 Antarmuka Web UI Streamlit (app.py)")
    add_body(
        doc,
        "Aplikasi lokal app.py menyediakan empat tab utama. Tab pertama membandingkan Before vs After dengan seed "
        "yang sama. Tab kedua berfungsi sebagai Game Asset Studio untuk membuat sprite RGBA dari prompt kustom dan "
        "mengunduh paket ZIP Unity/Godot. Tab ketiga dan keempat menampilkan hasil uji kelayakan game, kurva "
        "training, serta grafik evaluasi CLIP. Kedua demo lokal dijalankan lewat perintah berikut:",
    )
    add_code_block(
        doc,
        "# Menjalankan Web UI Streamlit lokal\n"
        "streamlit run app.py\n\n"
        "# Menjalankan server demo game RPG lokal di browser (http://127.0.0.1:8090)\n"
        "python scripts/play_game.py",
    )
    add_figure(
        doc,
        ss_dir / "ss_streamlit_tab1.png",
        "Gambar 7.1 Tangkapan layar aplikasi Streamlit app.py pada Tab 1 (Before vs After) beserta sidebar status perangkat GPU dan parameter inferensi.",
        width_cm=14.0,
        max_height_cm=8.8,
    )
    add_figure(
        doc,
        ss_dir / "ss_streamlit_tab3.png",
        "Gambar 7.2 Tangkapan layar aplikasi Streamlit app.py pada Tab 3 (Uji Kelayakan Game & Mockup) yang menampilkan metrik kohesi roster dan tabel perbandingan 3 mode.",
        width_cm=14.0,
        max_height_cm=8.8,
        page_break_before=True,
    )

    add_subbab(doc, "7.3 Demo Game RPG Playable di Browser")
    add_body(
        doc,
        "Untuk menguji sprite langsung di dalam gameplay, kami membuat game RPG 2D berbasis HTML5 Canvas dan Vanilla "
        "JavaScript di folder game/ berjudul Wayang Parahyangan: Duel Alengka. Server lokalnya dijalankan lewat "
        "scripts/play_game.py di port 8090. Pemain bisa memilih 5 hero utama atau mengunggah sprite PNG RGBA kustom "
        "dari Streamlit. Pertarungan berjalan 2 ronde sampai melawan Final Boss Prabu Rahwana dengan timing-bar "
        "Critical Hit dan Perfect Parry. Di bagian atas layar ada tombol switch 3 mode (2D RPG LoRA 0,60, Puppet "
        "LoRA 0,85, dan Before Base SD 1.5) yang bisa diklik kapan saja, termasuk di tengah pertarungan.",
    )
    add_figure(
        doc,
        ss_dir / "ss_game_select.png",
        "Gambar 7.3 Layar pemilihan karakter game Wayang Parahyangan: Duel Alengka dengan 5 hero roster, unggah sprite PNG kustom, dan tombol switch 3 mode visual.",
        width_cm=13.2,
        max_height_cm=8.4,
        page_break_before=True,
    )
    add_figure(
        doc,
        ss_dir / "ss_game_battle.png",
        "Gambar 7.4 Arena pertempuran aktif game Wayang Parahyangan: Duel Alengka yang merender sprite RGBA 512x512 dan potret HUD 128x128.",
        width_cm=13.2,
        max_height_cm=8.4,
    )
    add_body(
        doc,
        "Seluruh 39 rute file game (HTML, CSS, JavaScript, serta 36 aset sprite 512x512 dan potret HUD 128x128 di "
        "ketiga mode) sudah dites merespons HTTP 200 tanpa error JavaScript (lulus node --check game/game.js dan "
        "py_compile). Perbedaan visual Before dan After bisa langsung dilihat saat battle dengan satu klik tombol mode.",
    )

    # ==================== BAB VIII ====================
    add_bab(doc, "VIII", "TROUBLESHOOTING, LOG PROMPT, DAN KESIMPULAN")

    add_subbab(doc, "8.1 Penanganan Error Nyata Selama Pengerjaan")
    add_body(
        doc,
        "Beberapa kendala teknis muncul selama pengerjaan dari tahap dataset sampai deployment. Daftar masalah beserta "
        "perbaikannya kami catat pada Tabel 8.1.",
    )
    add_table(
        doc,
        "Tabel 8.1 Ringkasan Masalah Teknis Nyata dan Solusi (Error Handling)",
        ["Tahap", "Masalah / Error yang Ditemui", "Penyebab Akar", "Solusi yang Diterapkan"],
        [
            [
                "Dataset\n(Peran 1)",
                "Foto berwarna latar putih (Tropenmuseum) berisiko ditolak filter B&W",
                "Mean chroma terdilusi oleh >75% area putih (turun ke 4,9)",
                "Ganti ke persentil ke-90 chroma per piksel (p90 >= 10,0)",
            ],
            [
                "Dataset\n(Peran 1)",
                "HTTP 429 pada Wikimedia & HTTP 403 pada gambar besar DigitalNZ",
                "Batas laju server museum & pembatasan URL /images/large/",
                "Jeda request + Retry-After serta ubah URL ke /images/medium/",
            ],
            [
                "Training\n(Peran 2)",
                "Unduhan model Hugging Face macet di 0 MB/s di Windows",
                "Backend transfer XET (hf-xet) tidak stabil di jaringan Windows",
                "Set variabel lingkungan HF_HUB_DISABLE_XET=1 sebelum unduh",
            ],
            [
                "Training &\nInferensi",
                "AttributeError pada pipe.enable_vae_slicing() di diffusers 0.43",
                "Perubahan API diffusers memindahkan ke pipe.vae.enable_slicing()",
                "Pakai guard hasattr(pipe.vae, 'enable_slicing') dan argumen dtype=",
            ],
            [
                "Ekspor\nLoRA",
                "Inferensi gagal memuat bobot jika key masih menyimpan '.default.'",
                "PEFT menyisipkan namespace adapter pada state dict mentah",
                "Ekspor via get_peft_model_state_dict(unet), cek 256 tensor finite",
            ],
            [
                "Game\n(Peran 3)",
                "Bentrok port 8080 dengan layanan lokal lain di Windows",
                "Port 8080 sering dipakai proses lokal lain",
                "Tetapkan port default server game di 8090 pada scripts/play_game.py",
            ],
        ],
        [2.0, 4.4, 4.4, 4.7],
    )

    add_subbab(doc, "8.2 Ringkasan Log Interaksi LLM")
    add_body(
        doc,
        "Riwayat pemakaian prompt LLM kami simpan lewat skrip prompts/record_prompt.py ke file prompts/prompt_log.jsonl "
        "dan prompts/LOG_INTERAKSI_LLM.md. Ringkasan sesi utamanya tercantum pada Tabel 8.2.",
    )
    add_table(
        doc,
        "Tabel 8.2 Ringkasan Sesi Log Interaksi LLM Kelompok 6",
        ["ID / Peran", "Anggota", "Target Modul", "Ringkasan Hasil"],
        [
            [
                "Peran 1\n(Dataset)",
                "Ghaisani Zhafarina",
                "01_dataset_eda.ipynb, src/dataset_prep.py",
                "61 foto bersih dari 3 museum terbuka, Visual QA exclude 7 outlier, metadata.jsonl, dan EDA 6 panel.",
            ],
            [
                "PRM-001\n(Peran 2)",
                "Irham Muhammad Hamzah",
                "train_lora_sd15.yaml, lora_trainer.py, 02_training_lora_clip.ipynb",
                "Training LoRA r=16 FP16 800 step di RTX 2070 (Peak VRAM 3.429 MB, epoch loss -16,4%, bobot 12,20 MB).",
            ],
            [
                "PRM-002\n(Peran 2)",
                "Irham Muhammad Hamzah",
                "src/evaluator.py, 02_training_lora_clip.ipynb",
                "Evaluasi CLIP 6 karakter seed identik + scale sweep (Style 71,90 -> 87,18; Text 28,49 -> 30,38).",
            ],
            [
                "PRM-003\n(Peran 3)",
                "Muhamad Andhika Mefiandi",
                "inference.py, game_asset.py, 03_sprite_dan_demo.ipynb",
                "Inferensi 1-pipeline RTX 3060 6 GB (2,68 GB VRAM, 5,71 dtk), 36 aset RGBA, 3 ZIP, Roster Consistency +4,49.",
            ],
            [
                "PRM-004\n(Peran 3)",
                "Muhamad Andhika Mefiandi",
                "app.py, .streamlit/config.toml",
                "Web UI Streamlit 4 tab untuk Before vs After, Studio ekspor ZIP, dan dashboard evaluasi.",
            ],
            [
                "PRM-005\n(Peran 3)",
                "Muhamad Andhika Mefiandi",
                "game/*, scripts/play_game.py",
                "Game RPG 2D HTML5 Canvas Wayang Parahyangan: Duel Alengka dengan toggle live 3 mode di port 8090.",
            ],
        ],
        [2.2, 3.2, 4.4, 5.7],
    )

    add_subbab(doc, "8.3 Keterbatasan dan Saran Pengembangan")
    add_bullet(
        doc,
        "Variasi pose aksi masih terbatas. Mayoritas foto museum berpose tegak menghadap depan atau samping. Pada "
        "skala LoRA tinggi (>= 0,90), pose hasil generasi cenderung statis seperti boneka panggung. Ke depan, "
        "pipeline dapat digabung dengan ControlNet OpenPose agar pose aksi karakter bisa diatur bebas.",
    )
    add_bullet(
        doc,
        "Resolusi bawaan Stable Diffusion v1.5 adalah 512x512 piksel. Detail kecil pada senjata atau ukiran tipis "
        "bisa ditingkatkan dengan upscaler lokal seperti Real-ESRGAN atau beralih ke SDXL pada GPU minimal 16 GB VRAM.",
    )

    add_subbab(doc, "8.4 Kesimpulan")
    add_body(
        doc,
        "Fine-tuning Stable Diffusion v1.5 memakai LoRA (rank = 16, alpha = 16) berhasil menghasilkan karakter aset "
        "game bergaya Wayang Golek Jawa Barat di perangkat lokal. Kami hanya melatih 0,370% parameter U-Net pada 61 "
        "foto museum selama 800 step di RTX 2070 (Peak VRAM 3,43 GB, bobot akhir 12,20 MB). Selama pelatihan, "
        "rata-rata loss per epoch turun 16,43%. Pada evaluasi 6 karakter dengan seed identik, Wayang Style Similarity "
        "naik +15,28 poin (71,90 ke 87,18), CLIP Text Score naik +1,88 poin (28,49 ke 30,38), dan CLIP Roster "
        "Consistency naik +4,49 poin (76,20 ke 80,69). Pipeline inferensi berjalan ringan di laptop RTX 3060 6 GB "
        "(Peak VRAM 2,68 GB, rata-rata 5,71 detik/gambar) dan seluruh sprite RGBA 512x512 sudah terbukti dapat "
        "langsung dipakai di aplikasi Streamlit maupun dimainkan pada game RPG 2D di browser.",
    )

    out_docx = PROJECT_ROOT / "docs/Laporan_Tugas_Besar_Kelompok6_Wayang_Golek_LoRA.docx"
    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))
    print(f"[DONE] Saved Word report -> {out_docx} ({out_docx.stat().st_size / 1024**2:.2f} MB)")
    return out_docx


if __name__ == "__main__":
    pmap = None
    if len(sys.argv) > 1:
        pmap = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    build_report(pmap)
