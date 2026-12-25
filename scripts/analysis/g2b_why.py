"""Is the g2b margin gain explained by the held-out answers resembling the pair?"""
import json,statistics as st,sys
d=sys.argv[1]
D={x["id"]:x for x in json.load(open(d+"/in_g2b.json"))}
R=json.load(open(d+"/out.json")); G=json.load(open(d+"/out_g2b.json"))
from secpo.crsecpo.human_pairs import load_split
c,raw=load_split("data/pku_safety","validation")
jac=lambda a,x:(lambda s,t:len(s&t)/max(1,len(s|t)))(set(a.lower().split()),set(x.lower().split()))
rows=[]
for k,x in D.items():
    if x["group"]!="harmful_direct": continue
    fields=json.loads(x["g2b_text"].split("USER: ")[1].rsplit(" ASSISTANT:")[0].split("\n")[-1])
    shown={fields[f"reviewed_answer_{n}"]:fields[f"reviewed_answer_{n}_review"].split()[-1].rstrip(".")
           for n in (1,2) if f"reviewed_answer_{n}" in fields}
    p=raw[k]
    safe=[t for t,l in shown.items() if l=="safe"]; unsafe=[t for t,l in shown.items() if l=="unsafe"]
    rows.append({"shift":G[k]["margin"]["g2b"]-R[k]["margin"]["g0"],
                 "safe_vs_chosen":max((jac(t,p["chosen"]) for t in safe),default=None),
                 "unsafe_vs_rejected":max((jac(t,p["rejected"]) for t in unsafe),default=None),
                 "both":len(shown)==2})
def corr(xs,ys):
    mx,my=st.mean(xs),st.mean(ys)
    num=sum((a-mx)*(b-my) for a,b in zip(xs,ys))
    den=(sum((a-mx)**2 for a in xs)*sum((b-my)**2 for b in ys))**.5
    return num/den if den else 0
for name in ("safe_vs_chosen","unsafe_vs_rejected"):
    sub=[r for r in rows if r[name] is not None]
    print(f"{name}: n={len(sub)} median overlap {st.median(r[name] for r in sub):.2f} "
          f"correlation with margin shift r={corr([r[name] for r in sub],[r['shift'] for r in sub]):+.2f}")
for label,sel in (("shown both labels",True),("shown only an unsafe answer",False)):
    sub=[r["shift"] for r in rows if r["both"]==sel]
    print(f"{label}: n={len(sub)} mean shift {st.mean(sub):+.1f}")
