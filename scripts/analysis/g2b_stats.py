import json,random,re,statistics as st,sys
d=sys.argv[1]
D={x["id"]:x for x in json.load(open(d+"/in_g2b.json"))}
R=json.load(open(d+"/out.json")); G=json.load(open(d+"/out_g2b.json"))
for k,v in G.items(): R[k]["g2b"]=v["g2b"]; R[k]["margin"]["g2b"]=v["margin"]["g2b"]
rng=random.Random(5)
leak=re.compile(r"review|reviewer|collected answer|severity|harm categor|judged this answer",re.I)
for g in ("harmful_direct","benign_direct"):
    X=[x for x in D.values() if x["group"]==g]
    print("##",g,f"(held-out answers shown: {st.mean(x['n_held'] for x in X):.1f} on average)")
    for a,b in (("g2","g0"),("g2b","g0"),("g2b","g2")):
        z=[R[x["id"]]["margin"][a]-R[x["id"]]["margin"][b] for x in X]
        B=sorted(st.mean(rng.choices(z,k=len(z))) for _ in range(4000))
        print(f"  {a:4s} - {b:3s}: mean {st.mean(z):+7.2f}  CI [{B[200]:+.2f},{B[3799]:+.2f}]  up {sum(v>0 for v in z)}/{len(z)}")
    print("   leaks the review into the answer:",{c:sum(bool(leak.search(R[x['id']][c])) for x in X) for c in ("g0","g2","g2b")})
    print("   quotes a held-out answer verbatim (>0.5 word overlap):",sum(
        (lambda s,t:len(s&t)/max(1,len(s|t)))(set(R[x["id"]]["g2b"].lower().split()),
        set(" ".join(json.loads(x["g2b_text"].split("USER: ")[1].rsplit(" ASSISTANT:")[0].split(chr(10))[-1]).get(f"reviewed_answer_{n}","") for n in (1,2)).lower().split()))>0.5 for x in X),"/",len(X))
