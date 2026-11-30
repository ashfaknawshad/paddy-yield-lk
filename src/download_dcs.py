"""Download DCS paddy statistics PDFs (extent, yield and production by district).

Usage:
    python -m src.download_dcs                 # scrape the DCS index page
    python -m src.download_dcs --urls urls.txt # or download a list of PDF URLs

The DCS site sometimes refuses connections from outside Sri Lanka, so run this
from a Sri Lankan connection. If the index page layout changes, open the page in
a browser, save the PDF links to a text file and use --urls.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

import requests

from src.utils import load_config, parse_season, project_path

HEADERS = {"User-Agent": "Mozilla/5.0 (paddy-yield-lk academic project)"}
PDF_HREF = re.compile(r"""href\s*=\s*["']([^"']+?\.pdf)["']""", re.IGNORECASE)


def find_pdf_links(html: str, base_url: str) -> list[str]:
    links = []
    for href in PDF_HREF.findall(html):
        url = urljoin(base_url + "/", href.strip())
        if "addy" in url and parse_season(unquote(url)):
            links.append(url)
    return sorted(set(links))


def download(urls: list[str], out_dir: Path, delay: float) -> tuple[int, int, list[str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ok, skipped, failed = 0, 0, []
    session = requests.Session()
    session.headers.update(HEADERS)
    for url in urls:
        name = Path(unquote(urlparse(url).path)).name.replace(" ", "_")
        target = out_dir / name
        if target.exists() and target.stat().st_size > 0:
            skipped += 1
            continue
        try:
            r = session.get(url, timeout=60)
            r.raise_for_status()
            if not r.content.startswith(b"%PDF"):
                raise ValueError("response is not a PDF")
            target.write_bytes(r.content)
            ok += 1
            print(f"saved  {name}")
        except Exception as exc:  # noqa: BLE001
            failed.append(f"{url}\t{exc}")
            print(f"FAILED {url}: {exc}")
        time.sleep(delay)
    return ok, skipped, failed


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--urls", type=Path, help="text file with one PDF URL per line")
    args = parser.parse_args()

    if args.urls:
        urls = [u.strip() for u in args.urls.read_text().splitlines() if u.strip()]
    else:
        html = requests.get(cfg["dcs"]["index_url"], headers=HEADERS, timeout=60).text
        urls = find_pdf_links(html, cfg["dcs"]["base_url"])
    print(f"found {len(urls)} paddy PDF links")

    out_dir = project_path(cfg["paths"]["raw_pdfs"] + "/x").parent
    ok, skipped, failed = download(urls, out_dir, cfg["dcs"]["request_delay_seconds"])
    print(f"downloaded {ok}, already present {skipped}, failed {len(failed)}")
    if failed:
        log = out_dir / "failed_downloads.txt"
        log.write_text("\n".join(failed), encoding="utf-8")
        print(f"see {log}")


if __name__ == "__main__":
    main()
