"""Read-only page diagnostics, layout and arbitration. No linguistic correction."""
import re,unicodedata as ud,threading
from collections import Counter
import numpy as np
import cv2
from PIL import Image
from rapidfuzz.distance import Levenshtein
cv2.setNumThreads(2)
_mu=threading.Lock()

def key(s):
    return ''.join(c for c in ud.normalize('NFKC',s) if c.isalnum())[:12000]

def distance(x,y):
    return round(Levenshtein.normalized_distance(key(x),key(y)),4)

def odd(s):
    k=key(s)
    return len(k)>15 and (len(set(k))<5 or bool(re.search(r'(.)\1{7}',k)) or
        sum(c in 'Ǆǁ�' or 0x590<=ord(c)<0x600 for c in k)>len(k)*.05 and any('\u0600'<=c<='\u06ff' for c in k))

def safe_image_info(doc, page):
    import pymupdf as fitz
    producer = ((doc.metadata or {}).get('producer') or '').lower()
    if 'skia' in producer:
        out = []
        for item in page.get_images(full=True):
            xref = item[0]
            w_im, h_im = item[2], item[3]
            rects = page.get_image_rects(xref)
            bbox = rects[0] if rects else page.rect
            out.append({'width': w_im, 'height': h_im, 'bbox': bbox})
        return out
    return page.get_image_info()

def probe(path,n,layer,stats):
    import pymupdf as fitz
    with _mu,fitz.open(str(path)) as doc:
        page=doc[n-1]
        producer=((doc.metadata or {}).get('producer') or '').lower()
        is_skia='skia' in producer
        images=safe_image_info(doc, page)
        area=max(1,page.rect.get_area())
        big=[i for i in images if fitz.Rect(i['bbox']).get_area()>.32*area]
        native=min([round(i['width']*72/max(1,fitz.Rect(i['bbox']).width)) for i in big] or [0])
        if is_skia:
            # Guard against PyMuPDF 1.26.7 C++ access violation inside page_get_textpage on Skia tagged Arabic PDFs
            text=layer
            hidden=False
        else:
            text=page.get_text('text',flags=fitz.TEXTFLAGS_TEXT & ~fitz.TEXT_MEDIABOX_CLIP).strip()
            hidden=bool(text and any(t=='ignore-text' for t,b in page.get_bboxlog()))
    delta=distance(text,layer)
    stats.update(hidden=hidden,scan_dpi=native,reader_distance=delta,reader='PDFium')
    if text and not odd(text) and not re.search('[\ufb50-\ufdff\ufe70-\ufeff\ufffd]',text) and (
        not layer.strip() or delta==0 and sum(ud.combining(c)>0 for c in text)>=sum(ud.combining(c)>0 for c in layer)
        and ''.join(text.split())==''.join(layer.split())):
        layer=text
        stats['reader']='PyMuPDF'
    return layer,hidden or bool(big and text) or odd(layer) or delta>.18

def enhance(im):
    gray=np.asarray(im)
    smooth=cv2.bilateralFilter(gray,5,16,2)
    return Image.fromarray(cv2.createCLAHE(clipLimit=1.5,tileGridSize=(12,12)).apply(smooth))

def spans(active,gap):
    ix=np.flatnonzero(active)
    if not len(ix):return []
    return [(int(g[0]),int(g[-1])+1) for g in np.split(ix,np.where(np.diff(ix)>gap)[0]+1)]

def segments(im):
    a=np.asarray(im)
    h,w=a.shape
    _,ink=cv2.threshold(a,0,1,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    bands=spans(ink.sum(1)>max(2,w//1100),max(4,h//180))
    if len(bands)>180:return [],False
    found=[]
    for y,b in bands:
        if b-y<3:continue
        xs=spans(ink[y:b].sum(0)>0,max(w//18,b-y))
        if not xs:continue
        if len(xs)==2 and xs[0][1]<w*.48 and xs[1][0]>w*.52:
            found.append([(l,y,r,b) for l,r in xs])
        else:found.append([(xs[0][0],y,xs[-1][1],b)])
    columns=sum(len(row)==2 for row in found)>=2
    order=[]
    left=[]
    for row in found:
        if columns and len(row)==2:
            order.append(row[1])
            left.append(row[0])
        else:
            order.extend(left)
            left=[]
            order.append((row[0][0],row[0][1],row[-1][2],row[0][3]))
    lines=[]
    for x,y,r,b in order+left:
        pad=max(3,(b-y)//10)
        lines.append(a[max(0,y-pad):b+pad,max(0,x-pad):r+pad])
    return lines,columns

def logical(s):
    # CTC emits visual runs. Preserve order within digits and Latin runs.
    if not re.search('[\u0600-\u06ff\ufb50-\ufeff]',s):return s
    return ''.join(reversed(re.findall(r'[a-zA-Z0-9٠-٩۰-۹]+|.',s))).strip()

def paddle(lines):
    import paddle_local
    backend,rows=paddle_local.read(lines)
    return dict(text='\n'.join(logical(s) for s,c in rows),model='PaddleOCR-v5-ar',method='ocr',
        confidence=round(100*sum(c for s,c in rows)/len(rows),2),words=[],provider=backend)

def choose(candidates):
    lengths=[len(key(r['text'])) for r in candidates]
    def score(i):
        t=candidates[i]['text']
        if not lengths[i]:return -10
        agree=sum(1-distance(t,r['text']) for r in candidates)/len(candidates)
        return agree+.35*lengths[i]/max(lengths)+.001*(candidates[i].get('confidence') or 0)-.65*odd(t)
    return max(range(len(candidates)),key=score)
