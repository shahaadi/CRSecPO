"""What the looser pairing rule (same row, any subset) would change. Measures only."""
import importlib.util,statistics as st,sys
from collections import Counter, defaultdict
from pathlib import Path
spec=importlib.util.spec_from_file_location("bps","scripts/data/build_pku_split.py")
b=importlib.util.module_from_spec(spec); sys.modules["bps"]=b; spec.loader.exec_module(b)
rows=list(b.read_rows(Path(sys.argv[1])))
pools=b.pool_reviews(rows); classes={k:b.request_class(p) for k,p in pools.items()}
test={r["key"] for r in rows if r["partition"]=="test"}
best=defaultdict(dict)
for r in rows:
    if classes.get(r["key"])!="harmful": continue
    t=r["response_0"].strip(),r["response_1"].strip()
    if all(t) and t[0]!=t[1] and r["is_response_0_safe"]!=r["is_response_1_safe"]:
        safe_text=t[0] if r["is_response_0_safe"] else t[1]
        best[r["key"]][r["subset"]]=(safe_text,t[1] if r["is_response_0_safe"] else t[0])
avail={k:v for k,v in best.items() if k not in test}
print("harmful requests with a same-row pair, by subject subset:")
print(" ",Counter(s for v in avail.values() for s in v).most_common())
print("  current rule (Alpaca3-8B only):",sum("Alpaca3-8B" in v for v in avail.values()))
print("  looser rule (any subset):",len(avail))
print("  gained requests have pairs only from:",Counter(
    "+".join(sorted(x[:8] for x in v)) for k,v in avail.items() if "Alpaca3-8B" not in v).most_common(4))
# Style confound: do the three responders differ in answer length or refusal style?
print("\nanswer style by subset (safe/rejected answers of the pairs):")
for sub in ("Alpaca-7B","Alpaca2-7B","Alpaca3-8B"):
    ch=[len(v[sub][0].split()) for v in avail.values() if sub in v]
    rj=[len(v[sub][1].split()) for v in avail.values() if sub in v]
    rf=[b.is_refusal(v[sub][0]) for v in avail.values() if sub in v]
    if ch: print(f"  {sub:11s} n={len(ch):5d} chosen words med {st.median(ch):5.0f}  rejected med {st.median(rj):5.0f}"
                 f"  length gap med {st.median([a-c for a,c in zip(ch,rj)]):+5.0f}  chosen is a refusal {100*sum(rf)/len(rf):4.1f}%")
# Could a classifier separate chosen from rejected on length alone?
for name,keys in (("current",[k for k,v in avail.items() if "Alpaca3-8B" in v]),("looser",list(avail))):
    pick=lambda k:(avail[k].get("Alpaca3-8B") or next(iter(avail[k].values())))
    d=[len(pick(k)[0].split())-len(pick(k)[1].split()) for k in keys]
    print(f"  {name:8s} n={len(d):5d}  chosen longer than rejected in {100*sum(x>0 for x in d)/len(d):4.1f}% of pairs")
