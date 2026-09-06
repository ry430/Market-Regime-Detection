"""
docs/screenshot_site.py

Renders site/index.html to a PNG for embedding in README.md's Deployment
section -- so the static Vercel showcase (site/) is actually visible in
the README, not just described in prose. Real output, not a mockup: this
literally screenshots the checked-in HTML/CSS.

Requires `wkhtmltoimage` (a system binary, not a pip package -- e.g.
`apt install wkhtmltopdf` on Debian/Ubuntu, which bundles it). Not part of
requirements.txt or the "dev" extra for that reason; this script checks
for it and fails with a clear message rather than a cryptic one if it's
missing, same spirit as the rest of docs/ but with a genuinely different
kind of prerequisite worth calling out explicitly.

Run with (from the project root):
    python docs/screenshot_site.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
SITE_DIR = _PROJECT_ROOT / "site"
OUT_PATH = _PROJECT_ROOT / "docs" / "images" / "site_preview.png"
CROP_HEIGHT = 1400  # top portion only -- enough to show the hero + notice + first chart, not the whole scrollable page


def main():
    if shutil.which("wkhtmltoimage") is None:
        print(
            "wkhtmltoimage not found on PATH. Install it (e.g. `apt install "
            "wkhtmltopdf` on Debian/Ubuntu -- the package bundles both "
            "wkhtmltopdf and wkhtmltoimage) and re-run this script.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    raw_path = OUT_PATH.with_name("_site_preview_raw.png")
    subprocess.run(
        [
            "wkhtmltoimage",
            "--enable-local-file-access",
            "--width",
            "1100",
            "--quality",
            "90",
            str(SITE_DIR / "index.html"),
            str(raw_path),
        ],
        check=False,  # wkhtmltoimage exits non-zero on the (expected, harmless) blocked Google Fonts request in a sandboxed CI runner; the local file content still renders and still gets written
    )

    if not raw_path.exists():
        raise SystemExit("wkhtmltoimage did not produce an output file -- check its own error output above.")

    from PIL import Image

    img = Image.open(raw_path)
    cropped = img.crop((0, 0, img.width, min(CROP_HEIGHT, img.height)))
    cropped.save(OUT_PATH, optimize=True)
    raw_path.unlink()
    print(f"Wrote {OUT_PATH} ({cropped.width}x{cropped.height})")


if __name__ == "__main__":
    main()
