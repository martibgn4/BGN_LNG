"""Print trader_guide.html to Brent_Spread_Model_Trader_Guide.pdf with headless Chrome (or Edge).

Two passes: print with placeholder page numbers, find the page of each heading with pdftotext,
fill the contents table, print again. Screenshots in img/ come from the workbook (see README).

    C:\\Marti\\python_tests_2\\env_local\\Scripts\\python.exe build_guide_pdf.py
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "trader_guide.html"
OUT = HERE / "Brent_Spread_Model_Trader_Guide.pdf"
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
POPPLER = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "MiKTeX" / "miktex" / "bin" / "x64"

# heading id -> the exact heading text as printed (start of line in pdftotext output)
HEADINGS = {
    "s1": "1. What the model is for", "s2": "2. Quick start: the daily routine", "s3": "3. Market conventions used",
    "s4": "4. The model, step by step", "s41": "4.1 Prices and marks", "s42": "4.2 Rich / cheap signal",
    "s43": "4.3 Daily volatility", "s44": "4.4 Trade management", "s45": "4.5 P&L accounting", "s46": "4.6 Risk: VaR",
    "s47": "4.7 Regime check", "s5": "5. Tab-by-tab guide", "s51": "5.1 Dashboard", "s52": "5.2 Trades",
    "s53": "5.3 Spread Chart", "s54": "5.4 Risk", "s55": "5.5 Settings", "s56": "5.6 Data tabs",
    "s6": "6. Assumptions and limitations", "s7": "7. How to...", "s8": "8. What changed from the 2013",
    "sA": "Appendix A. Formula reference", "sB": "Appendix B. Glossary",
}


def browser() -> str:
    for b in BROWSERS:
        if Path(b).exists():
            return b
    raise SystemExit("Chrome or Edge not found")


def print_pdf(html: Path, pdf: Path) -> None:
    prof = tempfile.mkdtemp(prefix="guide_chrome_")
    try:
        subprocess.run([browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={prof}",
                        "--virtual-time-budget=10000", f"--print-to-pdf={pdf}", html.as_uri()],
                       check=True, capture_output=True, timeout=180)
    finally:
        shutil.rmtree(prof, ignore_errors=True)


def page_texts(pdf: Path) -> list[str]:
    exe = POPPLER / "pdftotext.exe" if (POPPLER / "pdftotext.exe").exists() else "pdftotext"
    txt = subprocess.run([str(exe), "-layout", str(pdf), "-"], capture_output=True, text=True, encoding="utf-8",
                         errors="replace", check=True).stdout
    return txt.split("\f")


def main() -> None:
    html = SRC.read_text(encoding="utf-8")
    tmp_html = HERE / "_guide_pass.html"
    tmp_html.write_text(re.sub(r"\{\{p:\w+\}\}", "00", html), encoding="utf-8")
    print_pdf(tmp_html, OUT)
    pages = page_texts(OUT)
    found = {}
    for key, head in HEADINGS.items():
        for i, t in enumerate(pages[2:], start=3):              # skip cover and contents
            if any(line.strip().startswith(head) for line in t.splitlines()):
                found[key] = i
                break
    missing = [k for k in HEADINGS if k not in found]
    if missing:
        raise SystemExit(f"headings not found in PDF: {missing}")
    tmp_html.write_text(re.sub(r"\{\{p:(\w+)\}\}", lambda m: str(found[m.group(1)]), html), encoding="utf-8")
    print_pdf(tmp_html, OUT)
    tmp_html.unlink()
    print(f"{OUT}  ({len(page_texts(OUT)) - 1} pages)  sections: {found}")


if __name__ == "__main__":
    main()
