import os,json,time,secrets,re,threading,math
import korean_model
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from collections import defaultdict
BASE=Path(__file__).resolve().parent
LOCK=threading.RLock(); ROOMS={}; MAX_AGE=12*3600
WORDS=defaultdict(set); TOPICS=defaultdict(set); GROUPS=[]
for line in (BASE/'words.txt').read_text(encoding='utf-8').splitlines():
    if not line or line.startswith('#'): continue
    top,sub,ws=line.split('|'); idx=len(GROUPS); GROUPS.append(set(ws.split()))
    for w in ws.split(): WORDS[w].add(idx); TOPICS[w].add(top)
def score(a,b,engine='classroom'):
    if a==b:return 100.0
    if engine=='semantic':return korean_model.MODEL.score(a,b)
    if b not in WORDS:return None
    ga,gb=WORDS[a],WORDS[b]; same=ga&gb
    if same:return round(min(92,73+12*len(same)/math.sqrt(len(ga)*len(gb))),1)
    bridge=max((len(GROUPS[i]&GROUPS[j])/math.sqrt(len(GROUPS[i])*len(GROUPS[j])) for i in ga for j in gb),default=0)
    return round(40+30*bridge if TOPICS[a]&TOPICS[b] else 8+55*bridge,1)
def current_engine():return 'semantic' if korean_model.MODEL is not None else 'classroom'
def word(w,engine='classroom'):
    w=str(w).strip().lower()
    if not re.fullmatch(r'[가-힣A-Za-z]{1,30}',w):raise ValueError('띄어쓰기 없는 단어를 입력해 주세요.')
    if engine=='semantic':
        if korean_model.MODEL.vector(w) is None:raise ValueError('모델이 분석할 수 없는 단어예요. 다른 단어를 입력해 주세요.')
    elif w not in WORDS:raise ValueError('현재 교실 단어장 모드입니다. 의미 모델이 준비되면 새 방을 만들어 주세요.')
    return w
def reset(r,a,h):
    r.update(answer=a,hint=h[:200],shown='',status='lobby',started=None,ended=None,round=r.get('round',0)+1,winners=[])
    for p in r['players'].values():p.update(guesses=[],solved=None)
def state(r,t):
    teacher=t==r['teacher']; p=r['players'].get(t)
    if not teacher and p is None:raise ValueError('입장 정보가 만료되었습니다. 다시 입장해 주세요.')
    s={k:r[k] for k in ('code','status','round','shown','started','ended')}
    s.update(engine=r['engine'],count=len(r['players']),solved=len(r['winners']),now=time.time(),winners=[dict(name=r['players'][x]['name'],attempts=len(r['players'][x]['guesses']),seconds=round(r['players'][x]['solved']-r['started'],1)) for x in r['winners']])
    if teacher or r['status']=='ended' or (p and p['solved']):s['answer']=r['answer']
    if teacher:
        s['hint']=r['hint']; s['players']=[dict(name=v['name'],id=x,attempts=len(v['guesses']),best=max((g['score'] for g in v['guesses']),default=None),solved=v['solved'] is not None,rank=r['winners'].index(x)+1 if x in r['winners'] else None,online=time.time()-v['last']<20) for x,v in r['players'].items()]
    else:
        p['last']=time.time();s.update(name=p['name'],guesses=p['guesses'][:],mySolved=p['solved'] is not None,myRank=r['winners'].index(t)+1 if t in r['winners'] else None)
    return s
def action(a,d):
    t=str(d.get('token',''));code=str(d.get('code',''));now=time.time()
    if a=='create':
        engine=current_engine();answer=word(d.get('answer',''),engine)
        for c,r in list(ROOMS.items()):
            if now-r['updated']>MAX_AGE:del ROOMS[c]
        if len(ROOMS)>=100:raise ValueError('방이 너무 많습니다.')
        while True:
            code=''.join(secrets.choice('0123456789') for _ in range(6))
            if code not in ROOMS:break
        t=secrets.token_urlsafe(24);r=dict(code=code,teacher=t,players={},updated=now,round=0,engine=engine);reset(r,answer,str(d.get('hint','')));ROOMS[code]=r
        return dict(token=t,code=code,state=state(r,t))
    r=ROOMS.get(code)
    if not r:raise ValueError('방을 찾을 수 없어요. 방 코드를 확인해 주세요.')
    if a=='join':
        name=str(d.get('name','')).strip()[:20]
        if not name:raise ValueError('닉네임을 입력해 주세요.')
        if t not in r['players'] or r['players'][t]['name']!=name:
            if len(r['players'])>=60:raise ValueError('방 정원이 가득 찼어요.')
            if any(p['name']==name for p in r['players'].values()):raise ValueError('이미 사용 중인 닉네임입니다.')
            t=secrets.token_urlsafe(24);r['players'][t]=dict(name=name,guesses=[],solved=None,last=now)
        r['updated']=now;return dict(token=t,code=code,state=state(r,t))
    if t!=r['teacher'] and t not in r['players']:raise ValueError('입장 정보가 만료되었습니다. 다시 입장해 주세요.')
    r['updated']=now
    if a=='state':return dict(state=state(r,t))
    if a=='guess':
        p=r['players'].get(t)
        if not p or r['status']!='playing' or p['solved']:raise ValueError('현재 단어를 입력할 수 없습니다.')
        w=word(d.get('word',''),r['engine'])
        if any(g['word']==w for g in p['guesses']):raise ValueError('이미 입력한 단어예요.')
        if len(p['guesses'])>=1000:raise ValueError('최대 기록 수에 도달했어요.')
        if now-p.get('last_guess',0)<.25:raise ValueError('조금 천천히 입력해 주세요.')
        p['last_guess']=now;g=dict(word=w,score=score(r['answer'],w,r['engine']),n=len(p['guesses'])+1);p['guesses'].append(g)
        if w==r['answer']:p['solved']=now;r['winners'].append(t)
        return dict(state=state(r,t),guess=g)
    if t!=r['teacher']:raise ValueError('교사 권한이 필요합니다.')
    if a=='start' and r['status']=='lobby':r.update(status='playing',started=now)
    elif a=='end' and r['status']=='playing':r.update(status='ended',ended=now)
    elif a=='hint' and r['status']=='playing':
        h=str(d.get('hint','')).strip()[:200]
        if not h:raise ValueError('힌트를 입력해 주세요.')
        r.update(hint=h,shown=h)
    elif a=='next' and r['status']!='playing':reset(r,word(d.get('answer',''),r['engine']),str(d.get('hint','')))
    elif a=='kick':
        x=str(d.get('id',''));r['players'].pop(x,None)
        if x in r['winners']:r['winners'].remove(x)
    else:raise ValueError('현재 상태에서 실행할 수 없습니다.')
    return dict(state=state(r,t))
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def send(self,data,status=200,ctype='application/json; charset=utf-8'):
        b=data if isinstance(data,bytes) else json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status);self.send_header('Content-Type',ctype);self.send_header('Content-Length',str(len(b)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers()
        if self.command!='HEAD':self.wfile.write(b)
    def do_GET(self):
        path=self.path.split('?')[0]
        if path in ('/','/index.html'):self.send((BASE/'index.html').read_bytes(),ctype='text/html; charset=utf-8')
        elif path=='/api/info':self.send(dict(engine=current_engine(),modelStatus=korean_model.STATUS,words=sorted(WORDS),size=len(WORDS)))
        elif path=='/health':self.send(dict(ok=True,engine=current_engine(),modelStatus=korean_model.STATUS))
        else:self.send(dict(error='찾을 수 없습니다.'),404)
    do_HEAD=do_GET
    def do_POST(self):
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 1<=n<=16000:raise ValueError('요청 크기가 올바르지 않습니다.')
            d=json.loads(self.rfile.read(n))
            with LOCK:result=action(self.path.removeprefix('/api/'),d)
            self.send(result)
        except (ValueError,TypeError,KeyError,AttributeError) as e:self.send(dict(error=str(e)),400)
        except Exception as e:print(type(e).__name__,str(e),flush=True);self.send(dict(error='서버 오류가 발생했습니다.'),500)
if __name__=='__main__':
    port=int(os.getenv('PORT','8000'));print(f'우리 반 꼬맨틀: {len(WORDS)} words, port {port}',flush=True)
    threading.Thread(target=korean_model.load,daemon=True).start()
    ThreadingHTTPServer(('0.0.0.0',port),Handler).serve_forever()
