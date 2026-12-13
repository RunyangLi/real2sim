p='s4_an.py'; s=open(p).read()
a='names = sys.argv[2:]; A = load4(names); failed'
assert s.count(a)==1
s=s.replace(a,"names = sys.argv[2:]; A = load4(names); TK_ = [int(x) for x in os.environ.get('TK', '').split(',') if x]; TG_ = [x for x in os.environ.get('TAGS', '').split(',') if x]\n    A = [o for o in A if (not TK_ or o['take'] in TK_) and (not TG_ or o['tag'] in TG_)]; failed")
open(p,'w').write(s)
