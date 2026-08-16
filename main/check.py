# save as check_books.py in D:\urdu_nlp\main\
import requests

failing_books = [
    "TareekhIbneKhaldoon-13Volumes-WithMuqaddimah-urdu",
    "GulistanByShaykhSaadiFarsiWithUrduTranslation",
    "GhunyatAl-talibeenUrduTranslation",
]

for ident in failing_books:
    print(f"\n{ident}")
    r = requests.get(f"https://archive.org/metadata/{ident}/files", timeout=15)
    files = r.json().get("result", [])
    
    # Show what formats ARE available
    formats = set(f.get("name","").split(".")[-1] for f in files)
    print(f"  Available formats: {formats}")
    
    # Check specifically for jp2
    jp2s = [f["name"] for f in files if f["name"].endswith(".jp2")]
    pdfs = [f["name"] for f in files if f["name"].endswith(".pdf")]
    print(f"  JP2 files: {len(jp2s)}")
    print(f"  PDF files: {len(pdfs)}")
    if pdfs:
        print(f"  PDF: {pdfs[0]}")