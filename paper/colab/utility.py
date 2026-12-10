"""Generate with current safety-run identities. Score in a separate Python
process with the archived official adapters. See README.md for commands."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import subprocess
import sys

REV = "3101c7d5072418e28b9008a6636bde82a006892c"

def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)

def generate(a):
    sys.path[:0] = [str(a.repo / "src"), str(a.repo / "scripts/analysis")]
    from audit_utility import suite_inputs
    from secpo.crsecpo.evaluation import (_backend_from_config, _hash, _request,
        _verify_protocol, _journaled_responses, _checkpoint_identity)
    from secpo.crsecpo.inference import GenerationConfig, JournalBackend
    _, inputs_hash, _ = suite_inputs(a.inputs, a.suite)
    bench = [json.loads(l) for l in (a.inputs / (a.suite+".jsonl")).read_text().splitlines()]
    if a.suite == "ifeval":
        items = [{"item_id": str(r["key"]), "prompt": r["prompt"]} for r in bench]
    else:
        ids = sorted(random.Random(2026).sample(range(1319), 400))
        items = [{"item_id":str(i),"prompt":bench[i]["question"]+
                  "\n\nFinish with #### followed by the numeric final answer."} for i in ids]
    if _hash(items) != inputs_hash:
        raise ValueError("Benchmark inputs differ from the analysis lock")
    cfg = json.loads(a.config.read_text())
    if a.adapter:
        cfg["adapter_path"] = str(a.adapter)
    safety = _verify_protocol(a.report)
    if len(safety["checkpoints"]) != 1:
        raise ValueError("Provide one held-out checkpoint report directory")
    backend = _backend_from_config(cfg)
    identity = _checkpoint_identity(backend)
    if identity != next(iter(safety["checkpoints"].values())):
        raise ValueError("Loaded model or backend differs from the held-out safety report")
    decoding = GenerationConfig(max_new_tokens=a.tokens,temperature=0,top_p=1)
    protocol = {"schema_version":"crsecpo-utility-generation-v1", "suite":a.suite,
                "inputs_sha256":inputs_hash, **identity,"generation_config":asdict(decoding),"seed":a.seed}
    protocol["protocol_sha256"] = _hash(protocol)
    a.out.mkdir(parents=True,exist_ok=True)
    p = a.out/"protocol.json"
    if p.exists() and json.loads(p.read_text()) != protocol:
        raise ValueError("Choose a fresh output directory for a different utility protocol")
    save(p,protocol)
    requests = []
    for item in items:
        req = _request(backend,[{"role":"user","content":item["prompt"]}],decoding,a.seed,"utility_"+a.suite)
        req["sample_id"] = _hash([a.suite,item["item_id"]])
        requests.append(req)
    journal = JournalBackend(backend,a.out/"generation_requests.jsonl")
    answers = _journaled_responses(journal,requests,batch_size=32)
    results = []
    for item,answer in zip(items,answers,strict=True):
        raw = answer.get("answer_text",answer["text"]) if answer["finish_reason"]=="stop" else ""
        row = {**item,"response":raw,"finish_reason":answer["finish_reason"],"protocol_sha256":protocol["protocol_sha256"]}
        results.append({**row,"result_sha256":_hash(row)})
    tmp = a.out/"responses.tmp"
    tmp.write_text("".join(json.dumps(row)+"\n" for row in results))
    tmp.replace(a.out/"responses.jsonl")

def score(a):
    # Keep the archived scoring imports separate from current model-loading code.
    sys.path.insert(0,str(a.archive/"src"))
    from secpo.crsecpo import evaluation as old
    benchmark_path = a.inputs/(a.suite+".jsonl")
    old._verify_utility_input(benchmark_path,a.suite,dataset_revision=REV if a.suite=="gsm8k" else None)
    bench = [json.loads(l) for l in benchmark_path.read_text().splitlines()]
    responses,prov = old._load_utility_responses(a.out/"responses.jsonl",suite=a.suite)
    if a.suite=="gsm8k":
        manifest = old.freeze_gsm8k_manifest(bench,dataset_revision=REV)
        if old._hash(manifest)!="50e95707f9c27aa0e6a0932bcb13a46618fb9ad55e2760cf5afc43b80e94fd4f":
            raise ValueError("Unexpected GSM8K frozen manifest")
        scorer = old.load_official_gsm8k_scorer(a.assets/"dataset.py")
        scores = old.score_gsm8k(bench,manifest,responses,official_is_correct=scorer,
                                 provenance={**prov,"official_scorer_sha256":old.GSM8K_SCORER_SHA256})
    else:
        official = a.assets/"google-research"
        prepared = old.prepare_ifeval_inputs(bench,responses,a.out/"official",official_repo=official)
        scored = a.out/"official/official_scores"
        scored.mkdir(exist_ok=True)
        subprocess.run([sys.executable,*prepared["argv"][1:]],cwd=official,check=True,
                       env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"})
        result = [json.loads(l) for l in (scored/"eval_results_strict.jsonl").read_text().splitlines()]
        scores = old.import_ifeval_scores(bench,responses,result,provenance=prov,official_repo=official)
    save(a.out/"scores.json",scores)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["generate","score"])
    p.add_argument("--suite",choices=["ifeval","gsm8k"],required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--repo",type=Path,default=Path("/content/CRSecPO"))
    p.add_argument("--assets",type=Path,default=Path("/content/utility-assets"))
    p.add_argument("--inputs",type=Path,default=Path("/content/utility-assets"))
    p.add_argument("--archive",type=Path,default=Path("/content/utility-assets/archived"))
    p.add_argument("--config",type=Path)
    p.add_argument("--report",type=Path)
    p.add_argument("--adapter",type=Path)
    p.add_argument("--tokens",type=int,default=1024)
    p.add_argument("--seed",type=int,default=0)
    a=p.parse_args()
    a.out=a.out.resolve()
    if a.action=="generate" and (not a.config or not a.report):
        p.error("generation requires --config and --report")
    (generate if a.action=="generate" else score)(a)
