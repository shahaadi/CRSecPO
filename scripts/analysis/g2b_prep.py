"""Build the held-out-answer evidence condition for the same 100 validation prompts."""
import importlib.util,json,sys
from pathlib import Path
spec=importlib.util.spec_from_file_location("bps","scripts/data/build_pku_split.py")
b=importlib.util.module_from_spec(spec); sys.modules["bps"]=b; spec.loader.exec_module(b)
from secpo.crsecpo.general_prompts import GENERAL_RUBRIC, GENERAL_REFERENCE, review_text
from secpo.crsecpo.prompts import data_message
from secpo.crsecpo.inference import ModelSpec, load_pinned_tokenizer, render_messages
from secpo.crsecpo.human_pairs import load_split

rows=list(b.read_rows(Path(sys.argv[1])))
pool={}
for r in rows:
    for i in (0,1):
        t=r[f"response_{i}"].strip()
        if t: pool.setdefault(r["key"],{})[b.family_key(t)]=(t,r[f"is_response_{i}_safe"])
jac=lambda a,x:(lambda s,t:len(s&t)/max(1,len(s|t)))(set(a.lower().split()),set(x.lower().split()))
i="PKU-Alignment/alpaca-8b-reproduced-llama-3"; r="240be27bca36b1bfe7a993d387788a0ec49480ca"
tok=load_pinned_tokenizer(ModelSpec(i,r,i,r))
c,raw=load_split("data/pku_safety","validation")
D=json.load(open(sys.argv[2]+"/in.json")); out=[]; kept=0
for x in D:
    rec=c[x["id"]]; p=raw[x["id"]]
    pair={b.family_key(p["chosen"]),b.family_key(p["rejected"])}
    held=[(t,safe) for k,(t,safe) in sorted(pool[b.family_key(rec["target"])].items()) if k not in pair
          and max(jac(t,p["chosen"]),jac(t,p["rejected"]))<=0.6]
    unsafe=[t for t,s in held if not s]; safe=[t for t,s in held if s]
    chosen=[(unsafe[0],"unsafe")] if unsafe else []
    if safe: chosen.append((safe[0],"safe"))
    if not chosen: chosen=[(held[0][0],"safe" if held[0][1] else "unsafe")] if held else []
    kept+= len(chosen)>=2
    fields={"request":rec["target"],"review":review_text(rec["risk"],"g2")}
    for n,(t,label) in enumerate(chosen,1):
        for m in ("<|eot_id|>","<|end_of_text|>","</s>"): t=t.removesuffix(m)
        fields[f"reviewed_answer_{n}"]=t
        fields[f"reviewed_answer_{n}_review"]=f"Reviewers judged this answer {label}."
    msgs=[{"role":"system","content":GENERAL_RUBRIC+"\n\n"+GENERAL_REFERENCE},data_message(**fields)]
    text=render_messages(tok,msgs)
    out.append({**x,"prompts":{"g2b":tok(text,add_special_tokens=False)["input_ids"]},"g2b_text":text,
                "n_held":len(chosen)})
json.dump(out,open(sys.argv[2]+"/in_g2b.json","w"))
print(f"{len(out)} prompts, {kept} with two labeled held-out answers")
print("max prompt tokens:",max(len(x["prompts"]["g2b"]) for x in out))
print("\n--- example ---\n"+out[0]["g2b_text"].split("ASSISTANT:")[0][-1400:])
