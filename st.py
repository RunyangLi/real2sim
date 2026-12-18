import json,sys,glob,os,collections
R=sorted(glob.glob(os.path.expanduser('~/r2s_pokeflex/runs/%s/*/'%sys.argv[1])))[-1]; n=int(sys.argv[2]) if len(sys.argv)>2 else 0
ev=[json.loads(l) for l in open(R+'events.jsonl')]
print(R, json.load(open(R+'run.json')).get('model'), len(ev),'events')
for i,e in enumerate(ev[n:],n):
    t=e.get('type'); at=e['at'][11:19]
    if t=='codex_tool_call': print(i,at,'CALL',e.get('tool'),'ok' if e.get('success') else 'FAIL')
    elif t=='attempt_started': print(i,at,'PLAN',e.get('attempt_id'),str(e.get('plan'))[:230])
    elif t=='attempt_finished':
        s=e.get('summary') or {}; print(i,at,'DONE',e.get('attempt_id'),'ok' if e.get('ok') else 'FAIL', str(s.get('geometry'))[:200], str(s.get('stderr_tail') or '')[-200:].replace('\n',' '))
    elif t not in ('video_inspected',): print(i,at,t,str({k:v for k,v in e.items() if k not in('at','type')})[:260])
