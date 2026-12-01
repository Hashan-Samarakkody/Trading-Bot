"""
make_docx.py -- regenerate RL_Trading_Arena_Analysis.docx from IM07_REPORT.md

Minimal GFM-subset renderer (headings, paragraphs, bullet/numbered lists,
pipe tables, bold/italic/inline-code, code fences, blockquotes, hr). No
external converter (pandoc) assumed to be installed -- python-docx only.

Usage: python report/make_docx.py
"""
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, Inches

HERE = Path(__file__).parent
SRC = HERE / "IM07_REPORT.md"
OUT = HERE / "RL_Trading_Arena_Analysis.docx"

INLINE_CODE = re.compile(r"`([^`]+)`")
BOLD = re.compile(r"\*\*([^*]+)\*\*")
ITALIC = re.compile(r"(?<!\*)\*([^*]+)\*(?!\*)")
IMAGE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$")


def add_inline_runs(paragraph, text):
    """Split on **bold**, *italic*, `code` and add styled runs."""
    tokens = re.split(r"(\*\*[^*]+\*\*|`[^`]+`|(?<!\*)\*[^*]+\*(?!\*))", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            run = paragraph.add_run(tok[2:-2])
            run.bold = True
        elif tok.startswith("`") and tok.endswith("`"):
            run = paragraph.add_run(tok[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
        elif tok.startswith("*") and tok.endswith("*"):
            run = paragraph.add_run(tok[1:-1])
            run.italic = True
        else:
            paragraph.add_run(tok)


def add_table(doc, lines):
    rows = [l.strip().strip("|").split("|") for l in lines if not re.match(r"^\s*\|?[\s:-]+\|", l)]
    rows = [[c.strip() for c in r] for r in rows]
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Light Grid Accent 1"
    for r, row in enumerate(rows):
        for c, cell_text in enumerate(row):
            cell = table.rows[r].cells[c]
            cell.paragraphs[0].text = ""
            add_inline_runs(cell.paragraphs[0], cell_text)
            if r == 0:
                for run in cell.paragraphs[0].runs:
                    run.bold = True
    doc.add_paragraph()


def main():
    md = SRC.read_text(encoding="utf-8")
    lines = md.split("\n")
    doc = Document()

    i = 0
    n = len(lines)
    in_code = False
    code_buf = []
    while i < n:
        line = lines[i]

        if line.strip().startswith("```"):
            if not in_code:
                in_code = True
                code_buf = []
            else:
                in_code = False
                p = doc.add_paragraph()
                run = p.add_run("\n".join(code_buf))
                run.font.name = "Consolas"
                run.font.size = Pt(9)
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue

        if not line.strip():
            i += 1
            continue

        if re.match(r"^-{3,}\s*$", line):
            doc.add_paragraph("_" * 40)
            i += 1
            continue

        m = IMAGE.match(line.strip())
        if m:
            alt, src = m.group(1), m.group(2)
            img_path = (HERE / src).resolve()
            if img_path.exists():
                doc.add_picture(str(img_path), width=Inches(6.0))
                last = doc.paragraphs[-1]
                last.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                doc.add_paragraph(f"[missing image: {src}]")
            i += 1
            continue

        m = re.match(r"^(#{1,4})\s+(.*)", line)
        if m:
            level = len(m.group(1))
            p = doc.add_heading(level=min(level, 4))
            add_inline_runs(p, m.group(2))
            i += 1
            continue

        if line.strip().startswith("|"):
            table_lines = []
            while i < n and lines[i].strip().startswith("|"):
                table_lines.append(lines[i])
                i += 1
            add_table(doc, table_lines)
            continue

        if line.strip().startswith(">"):
            p = doc.add_paragraph(style="Intense Quote")
            add_inline_runs(p, line.strip().lstrip(">").strip())
            i += 1
            continue

        m = re.match(r"^\s*[-*]\s+(.*)", line)
        if m:
            p = doc.add_paragraph(style="List Bullet")
            add_inline_runs(p, m.group(1))
            i += 1
            continue

        m = re.match(r"^\s*\d+\.\s+(.*)", line)
        if m:
            p = doc.add_paragraph(style="List Number")
            add_inline_runs(p, m.group(1))
            i += 1
            continue

        # plain paragraph (collect wrapped lines until blank/structural line)
        buf = [line]
        i += 1
        while i < n and lines[i].strip() and not re.match(r"^(#{1,4}\s|\s*[-*]\s|\s*\d+\.\s|\||>|```|!\[|-{3,}\s*$)", lines[i]):
            buf.append(lines[i])
            i += 1
        p = doc.add_paragraph()
        add_inline_runs(p, " ".join(buf))

    doc.save(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
