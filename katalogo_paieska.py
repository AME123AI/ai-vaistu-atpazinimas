"""Offline experimental text search; never establishes medicine identity."""
import csv,re,unicodedata
from pathlib import Path
ROOT=Path(__file__).parent

def norm(s):
    s=unicodedata.normalize('NFKD',str(s).casefold())
    return ' '.join(re.findall(r'[a-z0-9]+',''.join(c for c in s if not unicodedata.combining(c))))

def load_rows(path=ROOT/'441_pakuociu_sarasas.csv'):
    with open(path,encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def search(text,rows):
    normalized=' '+norm(text)+' '
    if not normalized.strip(): return []
    out=[]
    for r in rows:
        name=norm(r['db_pavadinimas']); strength=norm(r['db_stiprumas'])
        if name and ' '+name+' ' in normalized:
            out.append((bool(strength and ' '+strength+' ' in normalized),len(name),r))
    return sorted(out,key=lambda x:(x[0],x[1]),reverse=True)

def ocr(data):
    import io,pytesseract
    from PIL import Image,ImageOps
    with Image.open(io.BytesIO(data)) as im:
        if im.width*im.height>25_000_000: raise ValueError('Per didelė nuotrauka')
        img=ImageOps.autocontrast(ImageOps.exif_transpose(im).convert('L'))
        img.thumbnail((1800,1800))
        return pytesseract.image_to_string(img,lang='eng',config='--psm 11',timeout=15)
