"""Preparing the models that ship inside the app."""

import importlib.util
from pathlib import Path

import pytest

from speech_pipeline import catalog
from speech_pipeline.store import ModelStore

SCRIPT = Path(__file__).resolve().parent.parent / "packaging" / "bundle_models.py"
_spec = importlib.util.spec_from_file_location("bundle_models", SCRIPT)
bundle_models = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bundle_models)

PYANNOTE = catalog.get("pyannote-community-1")


def clone(folder: Path) -> Path:
    """Something like a git clone of the model's repository."""
    for name in (*PYANNOTE.required, "README.md", "diarization.gif", ".git/config", ".gitattributes"):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(b"content")
    return folder


@pytest.mark.parametrize(
    "name",
    ["pyannote-community-1", "speaker-diarization-community-1", "pyannote-speaker-diarization-community-1"],
)
def test_a_clone_is_recognised_and_reduced_to_what_is_needed(tmp_path, name):
    clone(tmp_path / "in" / name)
    assert bundle_models.stage(tmp_path / "in", tmp_path / "out") == [PYANNOTE]
    files = {p.relative_to(tmp_path / "out").as_posix() for p in (tmp_path / "out").rglob("*") if p.is_file()}
    assert files == {f"pyannote-community-1/{n}" for n in (*PYANNOTE.required, "README.md")}
    store = ModelStore(tmp_path / "none", bundled_dirs=[tmp_path / "out"], use_hf_cache=False)
    assert store.find(PYANNOTE).source == "bundled"


def test_problems_stop_the_build(tmp_path):
    folder = clone(tmp_path / "in" / "pyannote-community-1")
    (folder / "plda" / "plda.npz").write_bytes(b"version https://git-lfs.github.com/spec/v1\noid")
    with pytest.raises(bundle_models.BundleError, match="git lfs pull"):
        bundle_models.stage(tmp_path / "in", tmp_path / "out")
    (folder / "plda" / "plda.npz").unlink()
    with pytest.raises(bundle_models.BundleError, match="incomplete, missing: plda/plda.npz"):
        bundle_models.stage(tmp_path / "in", tmp_path / "out")
    clone(tmp_path / "other" / "my-model")
    with pytest.raises(bundle_models.BundleError, match="not a model the app knows"):
        bundle_models.stage(tmp_path / "other", tmp_path / "out")


def test_nothing_to_bundle(tmp_path):
    assert bundle_models.stage(tmp_path / "missing", tmp_path / "out") == []
