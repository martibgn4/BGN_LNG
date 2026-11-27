"""Print report/report.html to REPORT.pdf with headless Chrome (or Edge), then fill in the contents
page numbers from the rendered PDF and print again.

Run from power_stack/:  python -m scripts.build_report_pdf
Needs: Chrome or Edge, and pdftotext (poppler; MiKTeX ships one).
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "report" / "report.html"
TMP_HTML = ROOT / "report" / "_report_paged.html"
OUT = ROOT / "REPORT.pdf"
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
PDFTOTEXT = [shutil.which("pdftotext"),
             str(Path.home() / "AppData/Local/Programs/MiKTeX/miktex/bin/x64/pdftotext.exe")]
# contents entry id -> (heading number, start of heading title), in document order
HEADINGS = {
    "s1": ("1", "Executive summary"), "s2": ("2", "Scope, ground rules"), "s3": ("3", "Data"),
    "s4": ("4", "Model construction"), "s41": ("4.1", "Overview"), "s42": ("4.2", "Thermal fleet"),
    "s44": ("4.4", "Availability"), "s46": ("4.6", "Renewables"), "s49": ("4.9", "Clearing"),
    "s5": ("5", "Calibration and backtest"), "s6": ("6", "Market structure"), "s61": ("6.1", "The merit order"),
    "s63": ("6.3", "Gas and carbon"), "s64": ("6.4", "Shape and capture"), "s7": ("7", "Fair value against EEX"),
    "s8": ("8", "FR-DE spread"), "s9": ("9", "The toy model"), "s10": ("10", "Limitations"),
    "sA": ("A", "Appendix: tickers"), "sB": ("B", "Appendix: reproducing"), "sC": ("C", "Appendix: glossary"),
}
FIRST_BODY_PAGE = 3          # cover = 1, contents = 2


def _tool(cands):
    for c in cands:
        if c and Path(c).exists():
            return c
    raise FileNotFoundError(cands)


def print_pdf(html: Path, pdf: Path):
    browser = _tool(BROWSERS)
    with tempfile.TemporaryDirectory() as prof:
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={prof}", "--no-first-run", "--allow-file-access-from-files",
                        "--virtual-time-budget=10000", f"--print-to-pdf={pdf}", html.as_uri()],
                       check=True, capture_output=True, timeout=180)


def page_texts(pdf: Path) -> list[str]:
    txt = subprocess.run([_tool(PDFTOTEXT), "-layout", "-enc", "UTF-8", str(pdf), "-"],
                         check=True, capture_output=True).stdout.decode("utf-8", "replace")
    return txt.split("\f")


def find_pages(pages: list[str]) -> dict[str, int]:
    found, start = {}, FIRST_BODY_PAGE - 1
    for key, (num, title) in HEADINGS.items():
        pat = re.compile(rf"^\s*{re.escape(num)}\s*{re.escape(title)}", re.M)
        for i in range(start, len(pages)):
            if pat.search(pages[i]):
                found[key] = i + 1
                start = i
                break
        else:
            raise RuntimeError(f"heading not found: {num} {title}")
    return found


def fill(html: str, pages: dict[str, int]) -> str:
    return re.sub(r'(<span class="pg" data-for="(\w+)">)\d+(</span>)',
                  lambda m: f"{m.group(1)}{pages[m.group(2)]}{m.group(3)}", html)


def main():
    src = SRC.read_text(encoding="utf-8")
    pages = None
    for _ in range(3):
        TMP_HTML.write_text(src if pages is None else fill(src, pages), encoding="utf-8")
        print_pdf(TMP_HTML, OUT)
        new = find_pages(page_texts(OUT))
        if new == pages:
            break
        pages = new
    TMP_HTML.unlink(missing_ok=True)
    print(f"wrote {OUT} ({len(page_texts(OUT)) - 1} pages)")
    print(pages)


if __name__ == "__main__":
    main()
