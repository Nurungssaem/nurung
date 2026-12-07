"""Small Korean static embeddings, Apache-2.0 model data only (no remote code).
Source: https://huggingface.co/kekeappa/kor-static-embedding-256
"""
import json,struct,math,urllib.request,unicodedata,time
from functools import lru_cache
from pathlib import Path
ROOT=Path('/tmp/komantle-korean-256')
URL='https://huggingface.co/kekeappa/kor-static-embedding-256/resolve/main/'
MODEL=None
STATUS='loading'
def download(name,limit):
    ROOT.mkdir(exist_ok=True)
    path=ROOT/name
    if path.exists() and 0<path.stat().st_size<=limit:return path.read_bytes()
    req=urllib.request.Request(URL+name,headers={'User-Agent':'class-komantle/2.0'})
    with urllib.request.urlopen(req,timeout=25) as res:
        data=res.read(limit+1)
    if not data or len(data)>limit:raise ValueError('Invalid model file size')
    tmp=path.with_suffix('.tmp');tmp.write_bytes(data);tmp.replace(path)
    return data
class Encoder:
    def __init__(self):
        tok=json.loads(download('tokenizer.json',3_000_000))
        m=tok['model']; self.kind=m['type'];self.vocab=m['vocab']
        self.prefix=m.get('continuing_subword_prefix') or '##'
        self.unk=self.vocab.get(m.get('unk_token','[UNK]'),-1)
        self.merges={}
        if self.kind=='BPE':
            self.prefix=m.get('continuing_subword_prefix') or ''
            self.suffix=m.get('end_of_word_suffix') or ''
            self.merges={tuple(x.split(' ') if isinstance(x,str) else x):i for i,x in enumerate(m['merges'])}
        elif self.kind!='WordPiece':raise ValueError('Unsupported tokenizer '+self.kind)
        self.lowercase='"lowercase": true' in json.dumps(tok.get('normalizer',{}))
        self.data=download('model.safetensors',50_000_000)
        headsize=struct.unpack_from('<Q',self.data)[0]
        if not 0<headsize<1_000_000:raise ValueError('Invalid tensor header')
        header=json.loads(self.data[8:8+headsize])
        candidates=[v for k,v in header.items() if k!='__metadata__' and isinstance(v,dict) and v.get('dtype')=='F32' and len(v.get('shape',[]))==2 and v['shape'][0]>max(self.vocab.values()) and v['shape'][1]==256]
        if len(candidates)!=1:raise ValueError('Unexpected embedding tensor')
        meta=candidates[0];self.dim=meta['shape'][1];self.rows=meta['shape'][0];self.offset=8+headsize+meta['data_offsets'][0]
        if self.offset+self.rows*self.dim*4>len(self.data):raise ValueError('Truncated model')
    def tokens(self,w):
        w=unicodedata.normalize('NFC',w)
        if self.lowercase:w=w.lower()
        if self.kind=='BPE':
            if w in self.vocab:return [self.vocab[w]]
            parts=[(self.prefix if i else '')+c+(self.suffix if i==len(w)-1 else '') for i,c in enumerate(w)]
            while len(parts)>1:
                ranks=[self.merges.get((a,b),10**12) for a,b in zip(parts,parts[1:])]
                j=min(range(len(ranks)),key=ranks.__getitem__)
                if ranks[j]==10**12:break
                a,b=parts[j:j+2];parts[j:j+2]=[a+(b[len(self.prefix):] if self.prefix and b.startswith(self.prefix) else b)]
            return [self.vocab.get(p,self.unk) for p in parts]
        out=[];i=0
        while i<len(w):
            j=len(w)
            while j>i:
                token=('' if i==0 else self.prefix)+w[i:j]
                if token in self.vocab:break
                j-=1
            if j==i:return [self.unk]
            out.append(self.vocab[token]);i=j
        return out
    @lru_cache(maxsize=4096)
    def vector(self,w):
        ids=self.tokens(w)
        if not ids or any(i==self.unk or i<0 or i>=self.rows for i in ids):return None
        sums=[0.0]*self.dim
        for i in ids:
            row=struct.unpack_from('<'+str(self.dim)+'f',self.data,self.offset+i*self.dim*4)
            for j,x in enumerate(row):sums[j]+=x
        norm=math.sqrt(sum(x*x for x in sums))
        if not math.isfinite(norm) or norm==0:return None
        return tuple(x/norm for x in sums)
    def score(self,a,b):
        va,vb=self.vector(a),self.vector(b)
        if va is None or vb is None:raise ValueError('모델이 분석할 수 없는 단어예요. 다른 단어를 입력해 주세요.')
        return round(max(-100,min(99.9,100*sum(x*y for x,y in zip(va,vb)))),1)
def load():
    global MODEL,STATUS
    for attempt in range(3):
        try:
            m=Encoder()
            if not all(m.vector(w) for w in ('사과','바나나','학교','강아지')):raise ValueError('Embedding self-test failed')
            print('Korean model ready:',m.rows,'tokens; self-test',m.score('사과','바나나'),m.score('사과','학교'),flush=True)
            MODEL=m;STATUS='ready';return
        except Exception as e:
            print('Korean model load failed:',type(e).__name__,str(e),flush=True)
            for p in ROOT.glob('*'):
                try:p.unlink()
                except OSError:pass
            if attempt<2:time.sleep(15)
    STATUS='failed'
