"""Offline experimental text search; never establishes medicine identity."""
import csv,re,unicodedata
from pathlib import Path
ROOT=Path(__file__).parent

def norm(s):
    s=unicodedata.normalize('NFKD',str(s).casefold())
    s=re.sub(r'(?<=\d)(?=[a-z])', ' ', s)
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
    rows=load_rows()
    with Image.open(io.BytesIO(data)) as im:
        if im.width*im.height>25_000_000: raise ValueError('Per didelė nuotrauka')
        img=ImageOps.exif_transpose(im).convert('RGB')
        img.thumbnail((1200,1200))
    results=[]
    for angle in (0,-60,60,90,-90,180,-30,30,-120,120,-150,150):
        rotated=img.rotate(angle,resample=Image.Resampling.BICUBIC,expand=True,fillcolor=(255,255,255))
        scale=1000/max(rotated.size) if max(rotated.size)>1000 else 800/max(rotated.size) if max(rotated.size)<800 else 1
        rotated=rotated.resize(tuple(round(x*scale) for x in rotated.size),Image.Resampling.LANCZOS)
        try:
            text=pytesseract.image_to_string(rotated,lang='eng',config='--psm 11',timeout=5)
        except RuntimeError:
            continue
        matches=search(text,rows)
        # Never combine unrelated text from different orientations.
        score=max(((int(ok),length) for ok,length,_ in matches),default=(0,0))
        results.append((score,text))
    return max(results,key=lambda x:(x[0],len(x[1])),default=((0,0),''))[1]
