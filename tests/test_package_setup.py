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
    module = runpy.run_path(str(CACHE_MODEL))
    names = module["DEFAULT_FILES"]
    calls = []

    def snapshot_download(repo, *, revision, local_files_only=False, allow_patterns=None):
        calls.append((local_files_only, allow_patterns))
        if not local_files_only:
            for name in allow_patterns:
                (tmp_path / name).write_bytes(b"fixture")
        return str(tmp_path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot_download))
    cache = module["cache_model"]
    model = module["DEFAULT_SNAPSHOT"]
    assert cache(*model) == str(tmp_path)
    assert calls == [(True, None), (False, names)]
    calls.clear()
    (tmp_path / "tokenizer.json").write_bytes(b"")
    assert cache(*model) == str(tmp_path)
    assert calls == [(True, None), (False, ["tokenizer.json"])]
    calls.clear()
    assert cache(*model) == str(tmp_path)
    assert calls == [(True, None)]
    (tmp_path / "special_tokens_map.json").unlink()
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=lambda *a, **kw: tmp_path))
    with pytest.raises(ValueError, match="missing required files: special_tokens_map.json"):
        cache(*model)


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
