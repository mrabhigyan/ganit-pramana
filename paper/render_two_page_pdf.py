"""
Compiles the 2-Page NeurIPS/IEEE LaTeX Technical Write-Up (`paper/GanitPramana_Writeup.tex`
-> `paper/GanitPramana_Writeup.pdf`) using `pdflatex` and asserts strictly `page_count == 2`.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import pypdfium2 as pdfium

from build_paper_figures import build_xray_banner

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "paper"
TEX_FILE = PAPER_DIR / "GanitPramana_Writeup.tex"
OUT_PDF = PAPER_DIR / "GanitPramana_Writeup.pdf"


def build_pdf() -> None:
    build_xray_banner()
    pdflatex = shutil.which("pdflatex")
    if pdflatex is None:
        candidate = Path.home() / "AppData" / "Local" / "Programs" / "MiKTeX" / "miktex" / "bin" / "x64" / "pdflatex.exe"
        if candidate.exists():
            pdflatex = str(candidate)
    if pdflatex is None:
        raise RuntimeError("pdflatex not found; install MiKTeX or TeX Live to recompile GanitPramana_Writeup.tex.")

    subprocess.run(
        [
            pdflatex,
            "-interaction=nonstopmode",
            "-halt-on-error",
            f"-output-directory={PAPER_DIR}",
            str(TEX_FILE),
        ],
        cwd=str(PAPER_DIR),
        check=True,
    )
    for ext in (".aux", ".log", ".out"):
        aux = PAPER_DIR / f"GanitPramana_Writeup{ext}"
        if aux.exists():
            aux.unlink()

    doc = pdfium.PdfDocument(str(OUT_PDF))
    assert len(doc) == 2, f"Expected strictly 2 pages, got {len(doc)}"
    print(f"Verified 2-page LaTeX PDF -> {OUT_PDF} (pages={len(doc)}, size={OUT_PDF.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    build_pdf()
