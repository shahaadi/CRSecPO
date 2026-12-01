import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest


ROOT = Path(__file__).resolve().parents[1]
CACHE_MODEL = ROOT / "scripts/experiment/_cache_model.py"


def test_reuses_complete_default_snapshot_and_fetches_only_missing_files(tmp_path, monkeypatch):
    from safetensors import serialize

    module = runpy.run_path(str(CACHE_MODEL))
    names = module["DEFAULT_FILES"]
    weights = serialize({"fixture": {"dtype": "float32", "shape": [1], "data": bytes(4)}})
    calls = []

    def snapshot_download(repo, *, revision, local_files_only=False, allow_patterns=None, force_download=False):
        calls.append((local_files_only, allow_patterns, force_download))
        if not local_files_only:
            for name in allow_patterns:
                path = tmp_path / name
                if force_download or not path.exists():
                    path.write_bytes(weights if name.endswith(".safetensors") else b"{}")
        return str(tmp_path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot_download))
    cache = module["cache_model"]
    model = module["DEFAULT_SNAPSHOT"]
    assert cache(*model) == str(tmp_path)
    assert calls == [(True, [], False), (False, names, False)]
    calls.clear()
    (tmp_path / "tokenizer.json").unlink()
    (tmp_path / names[0]).write_bytes(weights[:-1])
    (tmp_path / "config.json").write_bytes(b'{"missing":')
    assert cache(*model) == str(tmp_path)
    assert calls == [(True, [], False), (False, ["tokenizer.json"], False), (False, [names[0], "config.json"], True)]
    calls.clear()
    assert cache(*model) == str(tmp_path)
    assert calls == [(True, [], False)]
    (tmp_path / "special_tokens_map.json").unlink()
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=lambda *a, **kw: tmp_path))
    with pytest.raises(ValueError, match="Incomplete pinned model snapshot: special_tokens_map.json"):
        cache(*model)


def test_packaged_split_file_bytes_match_the_preview_manifest():
    directory = ROOT / "data" / "crsecpo_preview"
    manifest = json.loads((directory / "preview_manifest.json").read_bytes())
    for split in ("train", "validation", "test"):
        data = (directory / f"{split}.jsonl").read_bytes()
        checksum = hashlib.sha256(data).hexdigest()
        rows = data.count(b"\n")
        assert checksum == manifest["file_sha256"][split]
        assert rows == manifest["counts"][split]


def test_custom_model_and_separate_tokenizer_keep_their_own_revisions(monkeypatch):
    calls = []

    def record(repo, **kwargs):
        calls.append((repo, kwargs))
        return "/fixture"

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=record))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=record)))
    for name, value in {"MODEL_ID": "custom/model", "MODEL_REVISION": "a" * 40,
                        "TOKENIZER_ID": "custom/words", "TOKENIZER_REVISION": "b" * 40}.items():
        monkeypatch.setenv(name, value)
    runpy.run_path(str(CACHE_MODEL), run_name="__main__")
    assert calls == [("custom/model", {"revision": "a" * 40}),
                     ("custom/words", {"revision": "b" * 40, "trust_remote_code": False})]


def test_setup_uses_local_pinned_snapshots_offline_and_refuses_mismatched_revisions(tmp_path, monkeypatch):
    cache = runpy.run_path(str(CACHE_MODEL))["cache_model"]
    model = tmp_path / ("a" * 40)
    tokenizer = tmp_path / ("b" * 40)
    model.mkdir()
    tokenizer.mkdir()
    calls = []
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=lambda *a, **kw: pytest.fail("Hub lookup")))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=SimpleNamespace(
        from_pretrained=lambda name, **kwargs: calls.append((name, kwargs)))))
    assert Path(cache(str(model), model.name, str(tokenizer), tokenizer.name)) == model.resolve()
    assert calls == [(str(tokenizer), {"revision": tokenizer.name, "local_files_only": True, "trust_remote_code": False})]
    with pytest.raises(ValueError, match="immutable commit snapshot"):
        cache(str(model), model.name, str(tokenizer), "c" * 40)
    (model / "adapter_config.json").write_text("{}")
    with pytest.raises(ValueError, match="frozen base model"):
        cache(str(model), model.name)


def test_dirty_wheel_excludes_unrelated_namespaces_and_obsolete_build_modules(tmp_path):
    pytest.importorskip("setuptools", minversion="69")
    pytest.importorskip("wheel")
    for name in ("pyproject.toml", "setup.py", "LICENSE", "README.md"):
        shutil.copyfile(ROOT / name, tmp_path / name)
    for name in ("src/secpo/__init__.py", "src/unrelated_namespace/scratch.py", "build/lib/secpo/obsolete.py"):
        path = tmp_path / name
        path.parent.mkdir(parents=True)
        path.write_text("value = 'fixture'")
    dist = tmp_path / "dist"
    dist.mkdir()
    subprocess.run([sys.executable, "-c", "from setuptools.build_meta import build_wheel; build_wheel('dist')"],
                   cwd=tmp_path, check=True, capture_output=True)
    wheel, = dist.glob("*.whl")
    with ZipFile(wheel) as archive:
        assert [name for name in archive.namelist() if name.endswith(".py")] == ["secpo/__init__.py"]
    assert (tmp_path / "build/lib/secpo/obsolete.py").is_file()
