"""Build editable Word manuscripts from the audited LaTeX sources.

Requires pandoc, pdftoppm, and python-docx. The original TeX files are not
modified; equations remain Word equations and PDF figure assets are embedded
as PNG images in the DOCX files.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = ROOT / "manuscript"


ALGORITHM = r"""
\paragraph{Algorithm 1. Joint feedback at the edited layer}
Input: Initial state $h_0$; groups $H,T$; limits $\epsilon,\tau,\delta,\rho,L$.
\begin{enumerate}
\item Read $q_0,m_0,P_0,G_0$ and set $s=2G_0-1$. If $\mathcal F_0=0$, return $h_0$.
\item Set $m_*=-s\tau$ and $d_0=0$.
\item For $t=0,\ldots,L-1$, perform the following steps:
\begin{enumerate}
\item Read $q_t,m_t,P_t$ at the written state $h_t$. If $s m_t\le-\tau$ and $|P_t-P_0|\le\epsilon$, return $h_t$.
\item Form $A_t,r_t$ using Equation (14), and set $u_t=A_t^\dagger r_t$ using the retained rank.
\item Limit $u_t$ to radius $\delta\norm{h_0}$ and $d_{t+1}=d_t+u_t$ to radius $\rho\norm{h_0}$.
\item Write $h_0+d_{t+1}$ in BF16, shrinking the request until $\norm{h_{t+1}-h_0}\le\rho\norm{h_0}$. If $h_{t+1}=h_t$, return $h_t$.
\end{enumerate}
\item Return $h_L$ after $L$ updates.
\end{enumerate}
"""


def equation_numbers(source: str) -> dict[str, int]:
    numbers: dict[str, int] = {}
    count = 0
    mode = None
    for line in source.splitlines():
        if r"\begin{equation}" in line:
            count += 1
            mode = "equation"
        elif r"\begin{align}" in line:
            mode = "align"
        for label in re.findall(r"\\label\{(eq:[^}]+)\}", line):
            if mode == "align":
                count += 1
            numbers[label] = count
        if r"\end{equation}" in line or r"\end{align}" in line:
            mode = None
    return numbers


def captions(source: str, kind: str) -> list[str]:
    entries: list[str] = []
    current = None
    for line in source.splitlines():
        start = re.search(r"\\begin\{(figure\*?|table\*?|longtable|algorithm)\}", line)
        if start:
            current = start.group(1).replace("*", "")
        found = re.search(r"\\caption\{(.+)", line)
        if found and current:
            content = found.group(1)
            # All captions start with unformatted prose; a short prefix suffices
            # to identify the corresponding Word paragraph without touching math.
            prefix = content.split(".", 1)[0][:45].replace(r"\%", "%")
            if current in (("table", "longtable") if kind == "table" else (kind,)):
                entries.append(prefix)
    return entries


def prepare_source(source: str, name: str) -> str:
    source = source.replace(".pdf}", ".png}")
    source = source.replace(r"\begin{figure*}", r"\begin{figure}")
    source = source.replace(r"\end{figure*}", r"\end{figure}")
    source = source.replace(r"\begin{table*}", r"\begin{table}")
    source = source.replace(r"\end{table*}", r"\end{table}")
    if name == "main":
        numbers = equation_numbers(source)
        source = re.sub(r"\\eqref\{(eq:[^}]+)\}",
                        lambda m: f"({numbers[m.group(1)]})", source)
        source = source.replace(r"\ref{alg:joint}", "1")
        source, count = re.subn(r"\\begin\{algorithm\}.*?\\end\{algorithm\}",
                                lambda _: ALGORITHM, source, flags=re.S)
        assert count == 1, count
    return source


def prepend(paragraph, prefix: str) -> None:
    run = paragraph.add_run(prefix)
    paragraph._p.remove(run._r)
    insert_at = 1 if paragraph._p.pPr is not None else 0
    paragraph._p.insert(insert_at, run._r)


def style_document(path: Path, source: str, name: str) -> None:
    doc = Document(path)
    sec = doc.sections[0]
    if name == "supplementary":
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width, sec.page_height = Inches(11), Inches(8.5)
        sec.left_margin = sec.right_margin = Inches(0.65)
        sec.top_margin = sec.bottom_margin = Inches(0.65)
        usable_width = 9.7
        table_size = 7.7
    else:
        sec.left_margin = sec.right_margin = Inches(0.9)
        sec.top_margin = sec.bottom_margin = Inches(0.85)
        usable_width = 6.7
        table_size = 9
    for style_name, size in (("Normal", 10.5), ("Body Text", 10.5),
                             ("Title", 16), ("Heading 1", 13),
                             ("Heading 2", 11), ("Heading 3", 10.5),
                             ("Caption", 9)):
        style = doc.styles[style_name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
    figure_starts = captions(source, "figure") if name == "main" else []
    table_starts = captions(source, "table")
    paragraphs = doc.paragraphs
    scan = 0
    for kind, starts in (("Figure", figure_starts), ("Table", table_starts)):
        scan = 0
        for index, beginning in enumerate(starts, 1):
            match = next((i for i in range(scan, len(paragraphs))
                          if paragraphs[i].text.startswith(beginning)), None)
            if match is None:
                raise ValueError(f"Missing {kind} caption {index}: {beginning}")
            label = f"S{index}" if name == "supplementary" else str(index)
            prepend(paragraphs[match], f"{kind} {label}. ")
            paragraphs[match].style = doc.styles["Caption"]
            scan = match + 1
    if name == "main":
        for p in paragraphs:
            if p.text == "Abstract":
                p.runs[0].bold = True
            if p.text.startswith("Large language model ,"):
                p.text = "Keywords: " + "; ".join(
                    item.strip() for item in p.text.split(",") if item.strip())
            if p.text.startswith("Abdollahpouri, Himan,"):
                p.insert_paragraph_before("References", style="Heading 1")
                break
        display = [p for p in paragraphs if p._p.findall('.//' + qn('m:oMathPara'))]
        numbers = ["1", "2–3"] + [str(i) for i in range(4, 20)]
        if len(display) != len(numbers):
            raise ValueError(f"Expected {len(numbers)} displayed equations, got {len(display)}")
        for p, number in zip(display, numbers):
            p.add_run(f"  ({number})")
    for table in doc.tables:
        table.autofit = False
        n = len(table.columns)
        for j, col in enumerate(table.columns):
            width = Inches(usable_width / n)
            col.width = width
            for cell in col.cells:
                cell.width = width
        for row in table.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    for run in p.runs:
                        run.font.name = "Times New Roman"
                        run.font.size = Pt(table_size)
        if table.rows:
            tr_pr = table.rows[0]._tr.get_or_add_trPr()
            tr_pr.append(OxmlElement("w:tblHeader"))
    doc.save(path)


def build(pandoc: str, pdftoppm: str, name: str) -> Path:
    source = (MANUSCRIPT / f"{name}.tex").read_text()
    with tempfile.TemporaryDirectory(prefix="ipm-word-") as temporary:
        work = Path(temporary)
        (work / "figures").mkdir()
        if name == "main":
            for figure in (MANUSCRIPT / "figures").glob("*.pdf"):
                subprocess.run([pdftoppm, "-f", "1", "-singlefile", "-png", "-r", "220",
                                str(figure), str(work / "figures" / figure.stem)], check=True)
        (work / f"{name}.tex").write_text(prepare_source(source, name))
        reference = Document()
        reference.save(work / "reference.docx")
        output = MANUSCRIPT / f"{name}.docx"
        subprocess.run([pandoc, str(work / f"{name}.tex"), "-f", "latex", "-t", "docx",
                        "--reference-doc", str(work / "reference.docx"), "--citeproc",
                        "--bibliography", str(MANUSCRIPT / "references.bib"),
                        "--resource-path", str(work), "-o", str(output)], check=True)
    style_document(output, source, name)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pandoc", default=shutil.which("pandoc"))
    parser.add_argument("--pdftoppm", default=shutil.which("pdftoppm"))
    args = parser.parse_args()
    if not args.pandoc or not args.pdftoppm:
        parser.error("pandoc and pdftoppm are required")
    for name in ("main", "supplementary"):
        print(build(args.pandoc, args.pdftoppm, name))
