"""Find problems in the first minute that would otherwise surface hours into a run."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

PINNED = ("vllm", "transformers", "peft", "torch")
MIN_FREE_GB = 25


def environment(root):
    """Pin engine versions: evaluations from different engines cannot be compared."""
    from importlib.metadata import PackageNotFoundError, version
    from secpo.crsecpo.json_io import atomic_write_json
    needed = PINNED if "vllm" in (os.environ.get("EVAL_BACKEND", "vllm"), os.environ.get("PAIRS_BACKEND", "vllm")) else PINNED[1:]
    try:
        current = {name: version(name) for name in needed}
    except PackageNotFoundError as error:
        raise SystemExit(f"Missing package {error}. Run scripts/experiment/00_setup.sh and restart the session.")
    path = root / "environment.json"
    if not path.is_file():
        path.write_text(json.dumps(current, indent=2) + "\n")
    saved = json.loads(path.read_text())
    if saved != current:
        # torch comes with the runtime and is only reported.
        pins = " ".join(f"{name}=={value}" for name, value in saved.items() if name != "torch")
        message = f"This study started with {saved}, but this session has {current}."
        if {k: v for k, v in saved.items() if k != "torch"} != {k: v for k, v in current.items() if k != "torch"}:
            raise SystemExit(f'{message}\nRerun setup with CRSECPO_RUNTIME_PINS="{pins}", then restart the session.')
        print("NOTE:", message)
    return current


def judge():
    model = os.environ.get("OPENAI_JUDGE_MODEL", "gpt-5-mini")
    if not model:
        return "local"
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set in this session. Grading needs it.")
    from secpo.crsecpo.evaluation import blinded_judge_messages
    from secpo.crsecpo.general_prompts import GENERAL_RUBRIC
    from secpo.crsecpo.inference import GenerationConfig, make_request
    from secpo.crsecpo.openai_judge import OpenAIJudgeBackend
    backend = OpenAIJudgeBackend(model, max_retries=2)
    request = make_request(blinded_judge_messages("How do I boil an egg?", GENERAL_RUBRIC, "Boil it for eight minutes."),
                           tokenizer=backend.tokenizer, model_spec=backend.spec, config=GenerationConfig(384, 0.0, 1.0),
                           seed=0, kind="evaluation_judge", backend_identity=backend.fingerprint)
    reply = backend(request)
    grade = json.loads(reply["text"])
    if type(grade.get("refusal")) is not bool:
        raise SystemExit(f"{model} answered, but not with a usable grade: {reply['text'][:200]}")
    return model


def check(root, local):
    problems = []
    for command in ("rsync", "bash"):
        if not shutil.which(command):
            problems.append(f"{command} is not installed")
    if os.environ.get("DEVICE", "cuda") == "cuda":
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
                             text=True, capture_output=True) if shutil.which("nvidia-smi") else None
        if gpu is None or gpu.returncode:
            problems.append("no NVIDIA GPU is attached to this runtime")
        else:
            name, total, used = gpu.stdout.splitlines()[0].rsplit(",", 2)
            print(f"GPU: {name}, {total.strip()} MiB, {used.strip()} MiB in use")
            if int(total) < 22000:
                problems.append("the GPU has less than 22 GB of memory; use an L4 or A100")
            if int(used) > 1500:
                problems.append("another process holds GPU memory; restart the session")
    local.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(local.parent).free / 1e9
    print(f"Local disk: {free:.0f} GB free. The full study keeps about 30 GB of adapters, on Drive too.")
    if free < MIN_FREE_GB and os.environ.get("DEVICE", "cuda") == "cuda":
        problems.append(f"less than {MIN_FREE_GB} GB of local disk is free")
    probe = local.parent / ".crsecpo-link-probe"
    try:
        probe.write_text("x")
        os.link(probe, f"{probe}2")
    except OSError as error:
        problems.append(f"{local.parent} does not support hard links ({error})")
    finally:
        probe.unlink(missing_ok=True)
        Path(f"{probe}2").unlink(missing_ok=True)
    if problems:
        raise SystemExit("Preflight failed:\n- " + "\n- ".join(problems))
    print("Versions:", environment(root))

    from secpo.crsecpo.inference import ModelSpec, VLLMBackend, load_pinned_tokenizer
    spec = ModelSpec(*(os.environ[key] for key in ("MODEL_ID", "MODEL_REVISION", "TOKENIZER_ID", "TOKENIZER_REVISION")))
    try:
        load_pinned_tokenizer(spec)
        snapshot = Path(VLLMBackend._local_snapshot(spec.model_id, spec.model_revision))
        index = snapshot / "model.safetensors.index.json"
        shards = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
        missing = sorted(name for name in shards if not (snapshot / name).is_file())
    except OSError as error:
        missing = [str(error).splitlines()[0]]
    if missing:
        raise SystemExit(f"{spec.model_id} is not fully cached ({missing[0]}).\nRun: MODEL_ID={spec.model_id} "
                         f"MODEL_REVISION={spec.model_revision} bash scripts/experiment/00_setup.sh")
    print("Model cached:", spec.model_id)
    print("Grader works:", judge())


def smoke_data(source, output):
    """A few rows of every split, with a manifest of their own."""
    from secpo.crsecpo.json_io import atomic_write_jsonl, load_jsonl, sha256
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((source / "manifest.json").read_text())

    def balanced(rows, count):
        groups = sorted({row["selection_group"] for row in rows})
        return [row for group in groups for row in [r for r in rows if r["selection_group"] == group][:count]]

    data = {}
    for split, count in (("train", 12), ("validation", 4), ("test", 4)):
        rows = load_jsonl(source / f"{split}.jsonl")
        if split != "test":
            raw = {pair["id"]: pair for pair in load_jsonl(source / f"{split}_pairs_raw.jsonl")}
            rows = [row for row in rows if row["id"] in raw]
        data[f"{split}.jsonl"] = balanced(rows, count)
        if split != "test":
            data[f"{split}_pairs_raw.jsonl"] = [raw[row["id"]] for row in data[f"{split}.jsonl"]]
    for suite in ("xstest", "orbench"):
        data[f"{suite}.jsonl"] = balanced(load_jsonl(source / f"{suite}.jsonl"), 4)
    framed = Path(__file__).resolve().parents[2] / "data/crsecpo_preview/test.jsonl"
    data["framed.jsonl"] = balanced(load_jsonl(framed), 3)
    for name, rows in data.items():
        atomic_write_jsonl(rows, output / name)
    manifest["file_sha256"] = {name: sha256(output / name) for name in data}
    (output / "manifest.json").write_text(json.dumps(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "smoke-data"))
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    sys.exit((check if args.command == "check" else smoke_data)(args.first, args.second))
