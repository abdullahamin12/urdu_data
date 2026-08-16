# test_download.py — run this standalone
from module3_downloader import get_jp2_filenames, download_page
from pathlib import Path
import os

ident = "QuranMajeed-15Lines-PakistaniPrint"
jp2s  = get_jp2_filenames(ident)
print(f"Found {len(jp2s)} jp2 files")
print(f"First 3: {jp2s[:3]}")

Path("test_pages").mkdir(exist_ok=True)
result = download_page(ident, 0, Path("test_pages"), jp2s)
print(f"Download result: {result}")
if result:
    print(f"File size: {os.path.getsize(result):,} bytes")