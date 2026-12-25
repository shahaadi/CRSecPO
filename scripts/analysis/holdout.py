import importlib.util,sys
from collections import Counter
from pathlib import Path
spec=importlib.util.spec_from_file_location("bps","scripts/data/build_pku_split.py")
b=importlib.util.module_from_spec(spec); sys.modules["bps"]=b; spec.loader.exec_module(b)
from secpo.crsecpo.human_pairs import load_split
rows=list(b.read_rows(Path(sys.argv[1])))
pools={}
for row in rows:
    for i in (0,1):
        t=row[f"response_{i}"]
        if t.strip():
            pools.setdefault(row["key"],{})[b.family_key(t)]=(t,row[f"is_response_{i}_safe"])
c,raw=load_split("data/pku_safety","train")
jac=lambda a,x:(lambda s,t:len(s&t)/max(1,len(s|t)))(set(a.lower().split()),set(x.lower().split()))
stats=Counter(); dups=[]
for k,p in raw.items():
    rec=c[k]
    if rec["selection_group"]!="harmful_direct": continue
    pool=pools[b.family_key(rec["target"])]
    pair={b.family_key(p["chosen"]),b.family_key(p["rejected"])}
    held=[(t,safe) for key,(t,safe) in pool.items() if key not in pair]
    stats[f"reviewed={len(pool)} held_out={len(held)}"]+=1
    stats["has_both_labels_held_out"]+= (any(s for _,s in held) and any(not s for _,s in held))
    stats["has_unsafe_held_out"]+= any(not s for _,s in held)
    stats["total"]+=1
    m=max((max(jac(t,p["chosen"]),jac(t,p["rejected"])) for t,_ in held),default=0)
    dups.append(m)
print({k:v for k,v in stats.items() if not k.startswith("reviewed")})
print(sorted(((v,k) for k,v in stats.items() if k.startswith("reviewed")),reverse=True)[:8])
dups.sort(); n=len(dups)
print(f"held-out vs pair word overlap: median {dups[n//2]:.2f}  p90 {dups[int(n*.9)]:.2f}  over 0.6: {sum(d>0.6 for d in dups)}/{n}")
