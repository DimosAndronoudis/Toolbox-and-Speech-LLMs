"""Render docs/report.md to docs/report.pdf via styled HTML + headless Edge."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

CSS = """
body { font-family: Georgia, 'Times New Roman', serif; max-width: 46em;
       margin: 2em auto; line-height: 1.55; color: #1a1a1a; font-size: 11.5pt; }
h1 { font-size: 1.7em; border-bottom: 2px solid #333; padding-bottom: .2em; }
h2 { font-size: 1.25em; margin-top: 1.6em; }
h3 { font-size: 1.05em; color: #333; }
code, pre { font-family: Consolas, monospace; font-size: .86em;
            background: #f4f4f4; }
pre { padding: .8em; border: 1px solid #ddd; overflow-x: auto; }
table { border-collapse: collapse; }
td, th { border: 1px solid #999; padding: .3em .6em; }
"""


def main():
    md_path = ROOT / "docs" / "report.md"
    html_path = ROOT / "docs" / "report.html"
    pdf_path = ROOT / "docs" / "report.pdf"
    body = markdown.markdown(md_path.read_text(encoding="utf-8"),
                             extensions=["tables", "fenced_code"])
    html_path.write_text(
        f"<!doctype html><meta charset='utf-8'><style>{CSS}</style>{body}",
        encoding="utf-8",
    )
    subprocess.run(
        [EDGE, "--headless", "--disable-gpu", f"--print-to-pdf={pdf_path}",
         "--no-pdf-header-footer", str(html_path)],
        check=True, timeout=120,
    )
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
    sys.exit(0)
