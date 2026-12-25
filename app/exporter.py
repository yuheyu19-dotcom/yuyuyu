"""Executive-grade Markdown (.md), Word (.docx), and SubRip (.srt) exporters."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

from app.models import MeetingRecord, format_timestamp
from app.research import plain


FONT_NAME = "Microsoft YaHei"
COLOR_PRIMARY = RGBColor(0x1E, 0x3A, 0x5F)  # Deep corporate navy (classic)
COLOR_ACCENT = RGBColor(0x25, 0x63, 0xEB)  # Crisp executive blue (classic)
COLOR_TEXT = RGBColor(0x1F, 0x29, 0x37)  # Dark slate
COLOR_MUTED = RGBColor(0x64, 0x74, 0x8B)  # Slate gray
COLOR_CALLOUT = RGBColor(0x1E, 0x40, 0xAF)  # Callout deep blue

_DOCX_THEMES = {
    "classic": {
        "primary": COLOR_PRIMARY,
        "accent": COLOR_ACCENT,
        "text": COLOR_TEXT,
        "muted": COLOR_MUTED,
        "callout_text": COLOR_CALLOUT,
        "callout_bg": "EFF6FF",
        "callout_bar": "2563EB",
        "title_rule": "2563EB",
        "border": "CBD5E1",
        "soft_border": "E2E8F0",
        "meta_key_bg": "F1F5F9",
        "tbl_hdr_bg": "1E3A5F",
        "tbl_hdr_fg": RGBColor(0xFF, 0xFF, 0xFF),
        "tbl_zebra": "F8FAFC",
    },
    "minimal": {
        "primary": RGBColor(0x1D, 0x1D, 0x1F),
        "accent": RGBColor(0x4A, 0x4A, 0x50),
        "text": RGBColor(0x2A, 0x2A, 0x2D),
        "muted": RGBColor(0x6E, 0x6E, 0x76),
        "callout_text": RGBColor(0x1D, 0x1D, 0x1F),
        "callout_bg": "F5F5F7",
        "callout_bar": "1D1D1F",
        "title_rule": "1D1D1F",
        "border": "D4D4D8",
        "soft_border": "E4E4E7",
        "meta_key_bg": "F5F5F7",
        "tbl_hdr_bg": "F5F5F7",
        "tbl_hdr_fg": RGBColor(0x1D, 0x1D, 0x1F),
        "tbl_zebra": "FAFAFB",
    },
}


def _srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(float(seconds) * 1000)))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def export_to_srt(
    record: MeetingRecord,
    output_path: str | Path,
    include_speaker: bool = True,
) -> Path:
    """Export meeting transcript segments as standard UTF-8 SubRip (.srt) subtitles."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks: list[str] = []
    idx = 1
    for seg in record.segments:
        text = " ".join((seg.text or "").split())
        if not text:
            continue
        start = max(0.0, float(seg.start))
        end = max(start + 0.4, float(seg.end))
        body = f"{record.resolved_speaker(seg.speaker)}：{text}" if include_speaker else text
        blocks.append(f"{idx}\n{_srt_timestamp(start)} --> {_srt_timestamp(end)}\n{body}")
        idx += 1
    path.write_text(("\n\n".join(blocks) + "\n") if blocks else "", encoding="utf-8")
    return path


def _resolve_capture_image(meeting_dir: Path | None, rel_image: str) -> Path | None:
    if not meeting_dir or not rel_image:
        return None
    try:
        candidate = (meeting_dir / rel_image).resolve()
        if candidate.is_file() and candidate.is_relative_to(meeting_dir.resolve()):
            return candidate
    except Exception:
        return None
    return None


def export_to_markdown(
    record: MeetingRecord,
    output_path: str | Path,
    include_transcript: bool = True,
    meeting_dir: str | Path | None = None,
) -> Path:
    """Export meeting minutes (and optionally full speaker transcript & captures) to clean UTF-8 Markdown."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    base_dir = Path(meeting_dir) if meeting_dir else None

    speakers = [record.resolved_speaker(s) for s in record.unique_speakers()]
    lines: list[str] = [
        f"# {record.title}",
        "",
        "| 项目 | 内容 |",
        "| :--- | :--- |",
        f"| **会议时间** | {record.created_at} |",
        f"| **会议时长** | {format_timestamp(record.duration_seconds)} |",
        f"| **参会发言人** | {'、'.join(speakers) if speakers else '未标注'} |",
    ]
    if record.is_research:
        lines.extend([
            f"| **科研课题** | {plain(record.project) or '未填写'} |",
            f"| **指定导师** | {plain('、'.join(record.advisor_names())) or '未指定'} |",
        ])
    if record.llm_model_used:
        lines.append(f"| **整理模型** | `{record.llm_model_used}` |")
    lines.extend(["", "---", ""])

    if record.minutes_markdown.strip():
        lines.append(record.minutes_markdown.strip())
    else:
        lines.append("_暂无会议纪要内容。_")

    if record.marker_notes:
        lines.extend(["", "---", "", "## 会中重点备注与截图", ""])
        assets_dir: Path | None = None
        for idx, item in enumerate(sorted(record.marker_notes, key=lambda x: float(x.get("time", 0))), 1):
            ts = format_timestamp(float(item.get("time", 0)))
            note = str(item.get("note", "") or "").strip()
            img_rel = str(item.get("image", "") or "").strip()
            caption = f"**[{ts}]**" + (f" {note}" if note else " 画面截屏")
            lines.append(f"- {caption}")
            src_img = _resolve_capture_image(base_dir, img_rel)
            if src_img is not None:
                if assets_dir is None:
                    assets_dir = path.parent / f"{path.stem}_captures"
                    assets_dir.mkdir(parents=True, exist_ok=True)
                dest_img = assets_dir / f"{idx:02d}_{src_img.name}"
                try:
                    shutil.copy2(src_img, dest_img)
                    rel_md = f"{assets_dir.name}/{dest_img.name}"
                    lines.append(f"  ![{ts} {note or '会议截图'}]({rel_md})")
                except OSError:
                    pass

    if include_transcript and record.segments:
        lines.extend(
            [
                "",
                "---",
                "",
                "## 附录：会议发言逐字稿",
                "",
            ]
        )
        for seg in record.segments:
            sp = record.resolved_speaker(seg.speaker)
            ts = f"{format_timestamp(seg.start)} - {format_timestamp(seg.end)}"
            lines.append(f"- **`[{ts}]` {sp}**：{seg.text}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _set_run_font(
    run,
    size_pt: float,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = COLOR_TEXT,
) -> None:
    run.font.name = FONT_NAME
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), FONT_NAME)
    rFonts.set(qn("w:hAnsi"), FONT_NAME)
    rFonts.set(qn("w:eastAsia"), FONT_NAME)


def _set_cell_shading(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=85, bottom=85, left=130, right=130) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table, color: str = "CBD5E1") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def _add_bottom_border(paragraph, color: str = "CBD5E1", sz: int = 6) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color}"/>'
        "</w:pBdr>"
    )
    pPr.append(pBdr)


def _add_word_field(paragraph, field_name: str, size_pt: float = 8.5) -> None:
    """Insert a native Word dynamic field (e.g. PAGE or NUMPAGES)."""
    run = paragraph.add_run()
    _set_run_font(run, size_pt, color=COLOR_MUTED)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {field_name} "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_end)


def _setup_header_footer(doc: Document, title: str, theme: dict | None = None) -> None:
    """Configure crisp page header with meeting title and footer with page X / Y."""
    th = theme or _DOCX_THEMES["classic"]
    for sec in doc.sections:
        sec.different_first_page_header_footer = False

        # Header
        hdr_p = sec.header.paragraphs[0]
        hdr_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hdr_p.paragraph_format.space_after = Pt(2)
        hr = hdr_p.add_run(f"会议纪要  ·  {title}")
        _set_run_font(hr, 8.5, color=th["muted"])
        _add_bottom_border(hdr_p, color=th["soft_border"], sz=4)

        # Footer with dynamic page numbering
        ftr_p = sec.footer.paragraphs[0]
        ftr_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        ftr_p.paragraph_format.space_before = Pt(2)
        r1 = ftr_p.add_run("第 ")
        _set_run_font(r1, 8.5, color=th["muted"])
        _add_word_field(ftr_p, "PAGE", 8.5)
        r2 = ftr_p.add_run(" 页 / 共 ")
        _set_run_font(r2, 8.5, color=th["muted"])
        _add_word_field(ftr_p, "NUMPAGES", 8.5)
        r3 = ftr_p.add_run(" 页")
        _set_run_font(r3, 8.5, color=th["muted"])


def _add_inline_markdown(
    paragraph,
    text: str,
    base_size: float = 10.5,
    base_color: RGBColor = COLOR_TEXT,
    accent_color: RGBColor = COLOR_ACCENT,
) -> None:
    """Parse inline **bold**, *italic*, `code`, and task checkboxes into styled docx runs."""
    text = text.replace("[ ]", "☐").replace("[x]", "☑").replace("[X]", "☑")
    pattern = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*\s][^*]*\*)")
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            r = paragraph.add_run(text[pos : m.start()])
            _set_run_font(r, base_size, bold=False, color=base_color)
        token = m.group(0)
        if token.startswith("**") and token.endswith("**"):
            r = paragraph.add_run(token[2:-2])
            _set_run_font(r, base_size, bold=True, color=base_color)
        elif token.startswith("`") and token.endswith("`"):
            r = paragraph.add_run(token[1:-1])
            _set_run_font(r, base_size - 0.5, bold=False, color=accent_color)
        elif token.startswith("*") and token.endswith("*"):
            r = paragraph.add_run(token[1:-1])
            _set_run_font(r, base_size, italic=True, color=base_color)
        pos = m.end()
    if pos < len(text):
        r = paragraph.add_run(text[pos:])
        _set_run_font(r, base_size, bold=False, color=base_color)


def _render_callout_box(doc: Document, lines: list[str], theme: dict | None = None) -> None:
    """Render Markdown blockquote lines as a shaded left-accent callout box."""
    th = theme or _DOCX_THEMES["classic"]
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.rows[0].cells[0]
    cell.width = Cm(16.6)
    _set_cell_shading(cell, th["callout_bg"])
    _set_cell_margins(cell, top=110, bottom=110, left=180, right=150)

    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        '<w:top w:val="none"/>'
        '<w:bottom w:val="none"/>'
        '<w:right w:val="none"/>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{th["callout_bar"]}"/>'
        "</w:tcBorders>"
    )
    tcPr.append(borders)

    for idx, line in enumerate(lines):
        p = cell.paragraphs[0] if idx == 0 else cell.add_paragraph()
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.25
        _add_inline_markdown(p, line, base_size=10.0, base_color=th["callout_text"], accent_color=th["accent"])

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def _parse_md_table(lines: list[str], start_idx: int) -> tuple[list[list[str]], int]:
    """Parse contiguous Markdown pipe-table rows starting at start_idx."""
    rows: list[list[str]] = []
    idx = start_idx
    while idx < len(lines) and lines[idx].strip().startswith("|"):
        raw_row = lines[idx].strip().strip("|")
        cells = [c.strip() for c in raw_row.split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells if c):
            idx += 1
            continue
        rows.append(cells)
        idx += 1
    return rows, idx


def _estimate_column_widths_cm(rows: list[list[str]], num_cols: int, total_cm: float = 16.6) -> list[float]:
    """Compute proportional Word table column widths so narrow columns stay crisp and wide text breathes."""
    weights: list[float] = []
    for c in range(num_cols):
        header = rows[0][c] if c < len(rows[0]) else ""
        max_len = len(header)
        for r in rows[1:]:
            if c < len(r):
                max_len = max(max_len, len(r[c]))
        # Explicit compact weighting for typical index/priority/date headers
        if header in ("序号", "#", "ID"):
            w = 1.3
        elif header in ("优先级", "状态", "重要程度"):
            w = 2.1
        elif header in ("负责人", "提出方", "截止时间", "时间节点", "预计完成时间", "计划时间"):
            w = 2.8
        else:
            w = max(2.2, min(11.0, max_len * 0.28 + 1.8))
        weights.append(w)

    total_w = sum(weights) or 1.0
    return [total_cm * (w / total_w) for w in weights]


def _render_table(doc: Document, rows: list[list[str]], theme: dict | None = None) -> None:
    if not rows:
        return
    th = theme or _DOCX_THEMES["classic"]
    num_cols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=num_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _set_table_borders(table, color=th["border"])
    col_widths = _estimate_column_widths_cm(rows, num_cols)

    for r_idx, row_vals in enumerate(rows):
        row = table.rows[r_idx]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0:
            trPr.append(OxmlElement("w:tblHeader"))  # Repeat table header on page break

        for c_idx in range(num_cols):
            cell = row.cells[c_idx]
            cell.width = Cm(col_widths[c_idx])
            val = row_vals[c_idx] if c_idx < len(row_vals) else ""
            _set_cell_margins(cell, top=75, bottom=75, left=105, right=105)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.15
            if r_idx == 0:
                _set_cell_shading(cell, th["tbl_hdr_bg"])
                run = p.add_run(val)
                _set_run_font(run, 9.5, bold=True, color=th["tbl_hdr_fg"])
            else:
                if r_idx % 2 == 0:
                    _set_cell_shading(cell, th["tbl_zebra"])
                _add_inline_markdown(p, val, base_size=9.5, base_color=th["text"], accent_color=th["accent"])

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def export_to_docx(
    record: MeetingRecord,
    output_path: str | Path,
    include_transcript: bool = True,
    style: str = "minimal",
    meeting_dir: str | Path | None = None,
) -> Path:
    """Export meeting minutes to a clean Word (.docx) document ('minimal' monochrome or 'classic' navy)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    th = _DOCX_THEMES.get(style, _DOCX_THEMES["minimal"])
    base_dir = Path(meeting_dir) if meeting_dir else None

    doc = Document()

    for sec in doc.sections:
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(2.2)
        sec.right_margin = Cm(2.2)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = FONT_NAME
    normal_style.font.size = Pt(10.5)
    normal_style._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), FONT_NAME)

    _setup_header_footer(doc, record.title, th)

    # Subtitle tag + Main Title
    tag_p = doc.add_paragraph()
    tag_p.paragraph_format.space_after = Pt(2)
    tag_r = tag_p.add_run("RESEARCH MEETING · 科研组会" if record.is_research else "MEETING MINUTES · 会议纪要")
    _set_run_font(tag_r, 8.5, bold=True, color=th["accent"])

    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    title_p.paragraph_format.space_after = Pt(8)
    title_run = title_p.add_run(record.title)
    _set_run_font(title_run, 20, bold=True, color=th["primary"])
    _add_bottom_border(title_p, color=th["title_rule"], sz=12)

    # Compact 2x2 Metadata Card (4 columns: Label | Value | Label | Value)
    speakers = [record.resolved_speaker(s) for s in record.unique_speakers()]
    meta_grid = [
        ("会议时间", record.created_at, "会议时长", format_timestamp(record.duration_seconds)),
        (
            "参会发言人",
            "、".join(speakers) if speakers else "未标注",
            "整理引擎",
            record.llm_model_used or "离线基础整理",
        ),
    ]
    if record.is_research:
        meta_grid.append(("科研课题", record.project or "未填写", "指定导师", "、".join(record.advisor_names()) or "未指定"))
    meta_table = doc.add_table(rows=len(meta_grid), cols=4)
    meta_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    meta_table.autofit = False
    _set_table_borders(meta_table, color=th["soft_border"])
    meta_widths = [Cm(2.6), Cm(6.2), Cm(2.6), Cm(5.2)]

    for r_i, (k1, v1, k2, v2) in enumerate(meta_grid):
        cells = meta_table.rows[r_i].cells
        vals = [(k1, True), (v1, False), (k2, True), (v2, False)]
        for c_i, (txt, is_key) in enumerate(vals):
            cell = cells[c_i]
            cell.width = meta_widths[c_i]
            _set_cell_shading(cell, th["meta_key_bg"] if is_key else "FFFFFF")
            _set_cell_margins(cell, top=60, bottom=60, left=95, right=95)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(txt)
            _set_run_font(r, 9.0, bold=is_key, color=th["primary"] if is_key else th["text"])

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(6)

    # Render Markdown minutes body
    md_text = record.minutes_markdown.strip() or "暂无会议纪要内容。"
    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()

        if not stripped or stripped in ("---", "***", "___"):
            i += 1
            continue

        # Markdown Table
        if stripped.startswith("|") and i + 1 < len(lines) and "|" in lines[i + 1]:
            rows, next_i = _parse_md_table(lines, i)
            _render_table(doc, rows, th)
            i = next_i
            continue

        # Contiguous Blockquote -> Callout Box
        if stripped.startswith(">"):
            quote_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q = lines[i].strip().lstrip(">").strip()
                if q:
                    quote_lines.append(q)
                i += 1
            if quote_lines:
                _render_callout_box(doc, quote_lines, th)
            continue

        # Headings
        h_match = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if h_match:
            level = len(h_match.group(1))
            text = h_match.group(2).strip()
            p = doc.add_paragraph()
            p.paragraph_format.keep_with_next = True
            if level <= 2:
                p.paragraph_format.space_before = Pt(13)
                p.paragraph_format.space_after = Pt(5)
                r = p.add_run(text)
                _set_run_font(r, 13.5 if level == 2 else 15.0, bold=True, color=th["primary"])
                _add_bottom_border(p, color=th["soft_border"], sz=6)
            else:
                p.paragraph_format.space_before = Pt(9)
                p.paragraph_format.space_after = Pt(3)
                r = p.add_run(text)
                _set_run_font(r, 11.2, bold=True, color=th["accent"])
            i += 1
            continue

        # Bullet list
        b_match = re.match(r"^(\s*)[-*+]\s+(.+)$", raw)
        if b_match:
            indent_level = len(b_match.group(1)) // 2
            content = b_match.group(2).strip()
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.55 + indent_level * 0.45)
            p.paragraph_format.first_line_indent = Cm(-0.35)
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(3.0)
            p.paragraph_format.line_spacing = 1.22
            bullet_run = p.add_run("•  " if indent_level == 0 else "◦  ")
            _set_run_font(bullet_run, 10.5, bold=True, color=th["accent"])
            _add_inline_markdown(p, content, base_size=10.2, base_color=th["text"], accent_color=th["accent"])
            i += 1
            continue

        # Numbered list
        n_match = re.match(r"^(\s*)(\d+[\.\)、])\s+(.+)$", raw)
        if n_match:
            num_label = n_match.group(2)
            content = n_match.group(3).strip()
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.6)
            p.paragraph_format.first_line_indent = Cm(-0.4)
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(3.0)
            p.paragraph_format.line_spacing = 1.22
            nr = p.add_run(f"{num_label} ")
            _set_run_font(nr, 10.2, bold=True, color=th["primary"])
            _add_inline_markdown(p, content, base_size=10.2, base_color=th["text"], accent_color=th["accent"])
            i += 1
            continue

        # Regular paragraph
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(4.5)
        p.paragraph_format.line_spacing = 1.28
        _add_inline_markdown(p, stripped, base_size=10.2, base_color=th["text"], accent_color=th["accent"])
        i += 1

    # Marker notes & captured screenshots
    if record.marker_notes:
        mp = doc.add_paragraph()
        mp.paragraph_format.keep_with_next = True
        mp.paragraph_format.space_before = Pt(14)
        mp.paragraph_format.space_after = Pt(6)
        mr = mp.add_run("会中重点备注与截图")
        _set_run_font(mr, 13.5, bold=True, color=th["primary"])
        _add_bottom_border(mp, color=th["soft_border"], sz=6)
        for item in sorted(record.marker_notes, key=lambda x: float(x.get("time", 0))):
            ts = format_timestamp(float(item.get("time", 0)))
            note = str(item.get("note", "") or "").strip()
            cp = doc.add_paragraph()
            cp.paragraph_format.space_before = Pt(4)
            cp.paragraph_format.space_after = Pt(3)
            r_ts = cp.add_run(f"[{ts}] ")
            _set_run_font(r_ts, 9.5, bold=True, color=th["accent"])
            r_note = cp.add_run(note or "会中画面截屏")
            _set_run_font(r_note, 10.0, color=th["text"])
            src_img = _resolve_capture_image(base_dir, str(item.get("image", "") or "").strip())
            if src_img is not None:
                try:
                    ip = doc.add_paragraph()
                    ip.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    ip.paragraph_format.space_before = Pt(2)
                    ip.paragraph_format.space_after = Pt(6)
                    ip.add_run().add_picture(str(src_img), width=Cm(14.5))
                except Exception:
                    pass

    # Optional full transcript appendix
    if include_transcript and record.segments:
        doc.add_page_break()
        ap = doc.add_paragraph()
        ap.paragraph_format.space_after = Pt(8)
        ar = ap.add_run("附录：会议发言逐字稿")
        _set_run_font(ar, 14, bold=True, color=th["primary"])
        _add_bottom_border(ap, color=th["border"], sz=6)

        for seg in record.segments:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.22
            ts = f"[{format_timestamp(seg.start)} - {format_timestamp(seg.end)}] "
            r_ts = p.add_run(ts)
            _set_run_font(r_ts, 8.8, color=th["muted"])
            sp_name = record.resolved_speaker(seg.speaker)
            r_sp = p.add_run(f"{sp_name}：")
            _set_run_font(r_sp, 9.5, bold=True, color=th["primary"])
            r_txt = p.add_run(seg.text)
            _set_run_font(r_txt, 9.5, color=th["text"])

    doc.save(str(path))
    return path
