"""Verify small running heads against visible, co-located type. Never synthesize a line."""
import re
import unicodedata as ud
import cv2
import numpy as np
from rapidfuzz.distance import Levenshtein as Lev, DamerauLevenshtein as DL

def letters(word):
    return ''.join(c for c in word if not ud.combining(c))

def choose(original, printed, readings):
    """Accept only an observed line. Even one unexplained change vetoes it."""
    candidates = [s for s, confidence in readings if confidence >= .93]
    source, old = printed.split(), original.split()
    if len(old) != len(source) or len(old) < 2:
        return original
    for s in candidates:
        if s == original or candidates.count(s) < 2 or len(s.split()) != len(old):
            continue
        if re.findall(r'\s+', s) != re.findall(r'\s+', original):
            continue
        differences = [(x,y,z) for x,y,z in zip(old,s.split(),source) if x != y]
        if not 1 <= len(differences) <= 3:
            continue
        for x,y,z in differences:
            a,b,c = map(letters,(x,y,z))
            if not all(re.fullmatch('[ء-غف-ي]{3,}', k) for k in (a,b,c)):
                break
            if Lev.distance(x,y) != 1 or Lev.distance(a,b) != 1:
                break
            # Require the new spelling in the visible layer, allowing one
            # adjacent extraction-order reversal only with three readings.
            if b != c and not (candidates.count(s) >= 3 and DL.distance(b,c)==1
                               and sorted(b)==sorted(c) and DL.distance(a,c)>1):
                break
            if a == c:
                break
        else:
            return s
    return original

def visible_spans(page, dpi):
    import pymupdf as fitz
    producer = ((getattr(page.parent, 'metadata', None) or {}).get('producer') or '').lower()
    if 'skia' in producer:
        return []
    top = page.rect
    top.y1 = .15 * top.height
    data = page.get_text('dict',clip=top,flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)
    result = []
    for block in data['blocks']:
        for line in block.get('lines',[]):
            if line['dir'] != (1.,0.):
                continue
            for span in line['spans']:
                text = span['text'].strip()
                x,y,u,v = span['bbox']
                if text and span.get('alpha',255)==255 and 0 <= y < .10*page.rect.height and x>=0 and u<=page.rect.width:
                    result.append(([int(k*dpi/72) for k in (x,y,u,v)],text))
    return result if len(result) <= 64 else []

def decimal_value(s):
    if s.isdecimal():
        return ''.join(str(ud.decimal(c)) for c in s)

def verify(lines, a, spans, reader, read, boxfn, layer):
    h,w = a.shape
    trials = 0
    for line in lines:
        x,y,u,v = line['pixels']
        if y>=.10*h or v>.145*h or u-x>.82*w or len(line['text'].split())<2:
            continue
        matches = [s for (l,t,r,b),s in spans if
                   min(u,r)-max(x,l)>.83*max(u-x,r-l) and
                   min(v,b)-max(y,t)>.55*max(v-y,b-t) and len(s.split())==len(line['text'].split())]
        if len(matches)!=1 or trials>=2 or (u-x)*(v-y)>800000:
            continue
        source = matches[0]
        old = line['text']
        if not any(Lev.distance(letters(x1),letters(y1)) in (1,2) for x1,y1 in zip(old.split(),source.split())):
            continue
        trials+=1
        pad = max(2,round((v-y)*.04))
        expanded = [max(0,x-pad),max(0,y-pad),min(w,u+pad),min(h,v+pad)]
        l,t,r,b = expanded
        crop = a[y:v,x:u]
        # Keep the same vertical samples and try horizontal scaling for compressed script.
        images = [a[t:b,l:r]]+[cv2.resize(crop,None,fx=k,fy=1,interpolation=cv2.INTER_CUBIC)
                                for k in (1.10,1.15,1.25)]
        attempts = [dict(text=rec.text,confidence=round(rec.confidence,5),input=dims,scale=k)
                    for (rec,dims),k in zip(read(reader,images),('pad',1.10,1.15,1.25))]
        line.update(visible_span=source,attempts=attempts,expanded=expanded)
        pick = choose(old,source,[(r['text'],r['confidence']) for r in attempts])
        if pick != old:
            line.update(original=old,text=pick,decision='visual-consensus+visible-type')
    # Recover a detached number only when both the visible type and two
    # readings agree. Its value is never derived from a PDF page index.
    digits = [(box,t) for box,t in spans if t.isdecimal() and len(t)<=4
              and (box[2]<.25*w or box[0]>.75*w) and t in layer.split()]
    if len(digits)!=1 or not lines:
        return
    (x,y,u,v),t = digits[0]
    if u<=x or v<=y or v>.14*h or u-x>.12*w:
        return
    target = decimal_value(t)
    row = [q for q in lines if y<(q['pixels'][1]+q['pixels'][3])/2<v]
    if not row or lines[0] not in row or not any(len(q['text'].split())>=2 for q in row):
        return
    overlap = [q for q in lines if min(u,q['pixels'][2])>max(x,q['pixels'][0])
               and min(v,q['pixels'][3])>max(y,q['pixels'][1])]
    if overlap:
        if len(overlap)!=1 or overlap[0] not in row:
            return
        entry = overlap[0]
        l,_,r,_ = entry['pixels']
        if decimal_value(entry['text'])==target or l<x-.012*w or r>u+.012*w or len(entry['text'])>4:
            return
    else:
        entry = None
    pad=max(2,round((v-y)*.045))
    x,u=max(0,x-pad),min(w,u+pad)
    im=a[y:v,x:u]
    yy,xx=np.where(im<175)
    if not len(xx) or min(xx)<2 or max(xx)>=im.shape[1]-2:
        return
    tight=im[max(0,min(yy)-5):max(yy)+6,max(0,min(xx)-4):max(xx)+5]
    attempts=read(reader,[im,tight])
    values=[r.text for r,_ in attempts]
    if values[0]!=values[1] or decimal_value(values[0])!=target or max(r.confidence for r,_ in attempts)<.93 or min(r.confidence for r,_ in attempts)<.78:
        if entry is not None:
            entry.update(number_conflict=t,number_attempts=values)
        else:
            lines[0].update(unresolved_number=dict(layer=t,pixels=[x,y,u,v],attempts=values))
        return
    if entry is None:
        rec,dims=attempts[0]
        entry=dict(role='header',box=boxfn((x,y,u-x,v-y)),pixels=[x,y,u,v],input=dims,
                   confidence=round(rec.confidence*100,2),visual=rec.visual,text='')
        lines.insert(0 if x>w/2 else len(row),entry)
    entry.update(original=entry['text'],text=values[0],visible_span=t,number_attempts=values,
                 decision='isolated-number+visible-type')

def audit(lines, review):
    pos=0
    queue=[]
    for i,line in enumerate(lines):
        s=line['text']
        if s and pos:pos+=1
        line.update(start=pos,end=pos+len(s))
        pos+=len(s)
        if line.get('needs_review') or any(k in line for k in
               ('decision','number_conflict','unresolved_number','attempts')):
            review.append(i)
            variants=[q['text'] for q in line.get('attempts',[])]
            variants.extend(line.get('number_attempts',[]))
            if 'retry125' in line:variants.append(line['retry125'])
            words=s.split()
            uncertain=[word for j,word in enumerate(words) if any(len(v.split())!=len(words)
                       or v.split()[j]!=word for v in variants)]
            queue.append(dict(region=i,words=uncertain or words,reason=line.get('decision','check-image')))
    return queue

