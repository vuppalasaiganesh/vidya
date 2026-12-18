"""Render editable drafts in memory without writing server-side files."""
import re
from io import BytesIO
from xml.sax.saxutils import escape

OFFICE = "application/vnd.openxmlformats-officedocument."
MIME = {"docx": OFFICE+"wordprocessingml.document", "pptx": OFFICE+"presentationml.presentation",
        "xlsx": OFFICE+"spreadsheetml.sheet", "md": "text/markdown", "pdf": "application/pdf"}


def lines(text):
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if re.match(r"^#{1,6} ", line):
            yield "heading", line.lstrip("# ").strip()
        elif line.startswith(("- ", "* ")):
            yield "bullet", line[2:]
        else:
            yield "body", line


def word(out, title, text):
    from docx import Document
    from docx.shared import RGBColor
    doc = Document()
    for style in ("Title", "Heading 1"):
        doc.styles[style].font.color.rgb = RGBColor.from_string("10584F")
    doc.add_heading(title, 0)
    for kind, value in lines(text):
        doc.add_paragraph(value, style={"heading":"Heading 1", "bullet":"List Bullet",
                                         "body":"Normal"}[kind])
    doc.save(out)


def pdf(out, title, text):
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph
    styles = getSampleStyleSheet()
    story = [Paragraph(escape(title), styles["Title"])]
    for kind, value in lines(text):
        style = styles["Heading2" if kind == "heading" else "BodyText"]
        story.append(Paragraph(escape(value), style, bulletText="•" if kind == "bullet" else None))
    SimpleDocTemplate(out, title=title).build(story)


def spreadsheet(out, title, text):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    wb = Workbook()
    ws = wb.active
    ws.title = "Report"
    wb.properties.title = title
    table = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = [v.strip() for v in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", v) for v in parts):
            continue
        if len(parts) > 64 or len(table) >= 3000 or any(len(v)>32000 for v in parts):
            raise ValueError("Reduce the table size or cell length.")
        table.append(parts)
    if not table:
        raise ValueError("Enter some data to export.")
    widths = {}
    for r, row in enumerate(table, 1):
        for c, value in enumerate(row, 1):
            cell = ws.cell(r, c, value)
            # Model and web text must never become spreadsheet formulas.
            cell.data_type = "s"
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            widths[c] = max(widths.get(c, 12), min(70, len(value)+3))
            if r == 1:
                cell.fill = PatternFill("solid", fgColor="10584F")
                cell.font = Font(color="FFFFFF", bold=True)
    for c, width in widths.items():
        ws.column_dimensions[get_column_letter(c)].width = width
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    wb.save(out)


def deck(out, title, text):
    import textwrap
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.33), Inches(7.5)
    def slide(heading, body):
        if len(prs.slides) >= 100:
            raise ValueError("Shorten the draft to fit 100 slides.")
        page = prs.slides.add_slide(prs.slide_layouts[6])
        for y, height, value, size, color in [
                (.5, 1.6, heading, 28, "10584F"), (2.25, 4.6, body, 19, "203936")]:
            frame = page.shapes.add_textbox(Inches(.8), Inches(y), Inches(11.7), Inches(height)).text_frame
            frame.word_wrap = True
            frame.text = value
            for p in frame.paragraphs:
                p.font.size = Pt(size)
                p.font.color.rgb = RGBColor.from_string(color)
    heading, content = title, []
    for kind, value in lines(text):
        if kind == "heading":
            if content or heading != title:
                slide(heading, "\n".join(content))
            elif not len(prs.slides):
                slide(title, "")
            heading, content = value[:90], []
            value = value[90:]
        for row in textwrap.wrap(("• " if kind == "bullet" else "")+value, 60):
            if len(content) == 10:
                slide(heading, "\n".join(content))
                content = []
            content.append(row)
    slide(heading, "\n".join(content))
    prs.save(out)


def render(fmt, title, text):
    if not isinstance(fmt, str) or fmt not in MIME:
        raise ValueError("Unknown document format.")
    if not isinstance(title, str) or not 0 < len(title.strip()) <= 90:
        raise ValueError("Enter a title up to 90 characters.")
    if not isinstance(text, str) or not 0 < len(text.strip()) <= 60000:
        raise ValueError("Enter a draft up to 60,000 characters.")
    if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", title+text):
        raise ValueError("Remove nonprinting control characters.")
    if fmt == "md":
        return ("# "+title+"\n\n"+text+"\n").encode()
    out = BytesIO()
    {"pdf":pdf, "xlsx":spreadsheet, "docx":word, "pptx":deck}[fmt](out,title,text)
    return out.getvalue()
