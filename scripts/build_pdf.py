"""Render docs/report.md to docs/MDIP_Report.pdf through HTML and headless
Chrome/Edge (no Word or LibreOffice needed).

    python scripts/build_pdf.py
"""

import shutil
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font: 10.5pt/1.45 "Segoe UI", Calibri, Arial, sans-serif; color: #1c2230; }
h1 { font-size: 20pt; margin: 0 0 4pt; } h1:first-of-type { text-align: center; }
h2 { font-size: 14pt; margin: 18pt 0 6pt; border-bottom: 1px solid #dde1e7; padding-bottom: 3pt; page-break-after: avoid; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; page-break-after: avoid; }
p, li { text-align: justify; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-size: 8.5pt; page-break-inside: avoid; }
th, td { border: 1px solid #cfd5de; padding: 3pt 5pt; text-align: left; }
th { background: #e8edf3; }
img { max-width: 100%; display: block; margin: 8pt auto 2pt; page-break-inside: avoid; }
p > img + em, p > em:only-child { display: block; text-align: center; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #f2f4f7; padding: 0 2px; }
pre { background: #f6f7f9; border: 1px solid #e3e6eb; padding: 6pt; font-size: 8.5pt; white-space: pre-wrap; page-break-inside: avoid; }
"""


def find_browser():
    for c in (r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"):
        if Path(c).exists():
            return c
    return shutil.which("chromium") or shutil.which("google-chrome") or shutil.which("chrome")


def main():
    md = (DOCS / "report.md").read_text(encoding="utf-8")
    # Figures: render the image alt text as a caption under each image.
    lines = []
    for line in md.splitlines():
        if line.startswith("![") and "](" in line:
            alt = line[2:line.index("](")]
            lines.append(line)
            lines.append("")
            lines.append(f"*{alt}*")
        else:
            lines.append(line)
    html = markdown.markdown("\n".join(lines), extensions=["tables", "fenced_code"])
    page = f"<!doctype html><html><head><meta charset='utf-8'><title>MDIP Report</title><style>{CSS}</style></head><body>{html}</body></html>"
    out_html = DOCS / "report.html"
    out_html.write_text(page, encoding="utf-8")
    browser = find_browser()
    if not browser:
        print("No Chrome/Edge found; open docs/report.html and print to PDF.")
        return 1
    pdf = DOCS / "MDIP_Report.pdf"
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", out_html.as_uri()], check=True, timeout=120)
    print(pdf)
    return 0


if __name__ == "__main__":
    sys.exit(main())
