"""Preparing the models that ship inside the app, and the release checks."""

import base64
import hashlib
import importlib.util
import io
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from speech_pipeline import catalog
from speech_pipeline.store import ModelStore

PACKAGING = Path(__file__).resolve().parent.parent / "packaging"


def script(name):
    spec = importlib.util.spec_from_file_location(name, PACKAGING / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bundle_models = script("bundle_models")
release = script("release")
make_icon = script("make_icon")
winsparkle = script("winsparkle")
appcast = script("appcast")

PYANNOTE = catalog.get("pyannote-community-1")


class TestWinSparkleBuild:
    key = base64.b64encode(bytes(range(32))).decode("ascii")

    def test_only_the_pinned_x64_library_and_licences(self, tmp_path, monkeypatch):
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as release:
            for name in (
                "x64/Release/WinSparkle.dll",
                "Win32/Release/WinSparkle.dll",
                "COPYING",
                "COPYING.expat",
                "bin/winsparkle-tool.exe",
            ):
                release.writestr(f"{winsparkle.NAME}/{name}", name.encode())
        data = archive.getvalue()
        monkeypatch.setattr(winsparkle, "SHA256", hashlib.sha256(data).hexdigest())
        requests = []

        def fetch(url, **kwargs):
            requests.append(url)
            return io.BytesIO(data)

        monkeypatch.setattr(winsparkle.urllib.request, "urlopen", fetch)
        winsparkle.prepare(tmp_path, "")  # no key, no download
        assert not requests and not list(tmp_path.iterdir())
        winsparkle.prepare(tmp_path, self.key)
        folder = tmp_path / "WinSparkle"
        assert {p.name for p in folder.iterdir()} == {"WinSparkle.dll", "COPYING", "COPYING.expat"}
        assert (folder / "WinSparkle.dll").read_bytes() == b"x64/Release/WinSparkle.dll"
        config = tmp_path / "update.json"
        assert json.loads(config.read_text()) == {
            "feed": "https://github.com/daiyk/SaidBy/releases/latest/download/appcast-windows.xml",
            "public_key": self.key,
        }
        winsparkle.prepare(tmp_path, self.key)
        winsparkle.prepare(tmp_path, "")
        assert not config.exists()
        assert requests == [winsparkle.URL]

    @pytest.mark.parametrize("key", ["bad key", "YQ==", key + "!", " "])
    def test_bad_keys_stop_the_build(self, tmp_path, key):
        with pytest.raises(ValueError, match="SPARKLE_PUBLIC_KEY"):
            winsparkle.prepare(tmp_path, key)

    def test_even_cached_files_are_checked(self, tmp_path):
        archive = tmp_path / f"{winsparkle.NAME}.zip"
        archive.write_bytes(b"changed")
        (tmp_path / "update.json").write_text("old key")
        with pytest.raises(ValueError, match="SHA-256"):
            winsparkle.prepare(tmp_path, self.key)
        assert not archive.exists()
        assert not (tmp_path / "update.json").exists()
        assert not (tmp_path / "WinSparkle").exists()

    def test_a_damaged_download_is_never_cached(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            winsparkle.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"incomplete")
        )
        with pytest.raises(ValueError, match="SHA-256"):
            winsparkle.prepare(tmp_path, self.key)
        assert not list(tmp_path.iterdir())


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


class TestAppcasts:
    signature = base64.b64encode(bytes(range(64))).decode()
    url = "https://github.com/daiyk/SaidBy/releases/download/v1.2.3"

    def test_windows_gets_its_own_feed_and_mac_feed_is_untouched(self, tmp_path, capsys):
        dmg = tmp_path / "SaidBy-1.2.3-macos-arm64.dmg"
        dmg.write_bytes(b"image")
        mac = tmp_path / "appcast.xml"
        signed = f"""<rss xmlns:sparkle="{appcast.SPARKLE}" version="2.0"><channel><item>
          <sparkle:version>1.2.3</sparkle:version>
          <enclosure length="5" url="{self.url}/{dmg.name}" sparkle:edSignature="mac"/>
        </item></channel></rss><!-- signature -->""".encode()
        mac.write_bytes(signed)
        setup = tmp_path / "SaidBy-1.2.3-windows-setup.exe"
        setup.write_bytes(b"setup file")
        appcast.main(tmp_path, "1.2.3", self.url + "/", self.signature)
        assert mac.read_bytes() == signed
        assert capsys.readouterr().out.strip() == "mac"
        feed = tmp_path / "appcast-windows.xml"
        (item,) = ET.parse(feed).findall("channel/item")
        ns = "{http://www.andymatuschak.org/xml-namespaces/sparkle}"
        assert [node.tag for node in item] == ["title", ns + "version", "enclosure"]
        assert item.findtext(ns + "version") == "1.2.3"
        assert item.find("enclosure").attrib == {
            "url": f"{self.url}/{setup.name}",
            "length": str(setup.stat().st_size),
            "type": "application/octet-stream",
            ns + "os": "windows-x64",
            ns + "edSignature": self.signature,
        }
        with pytest.raises(ValueError, match="version"):
            appcast.check_feed(feed, setup, "1.2.4", self.url)
        with pytest.raises(ValueError, match="describe"):
            appcast.check_feed(feed, setup, "1.2.3", self.url + "/x")
        setup.write_bytes(b"changed")
        with pytest.raises(ValueError, match="describe"):
            appcast.check_feed(feed, setup, "1.2.3", self.url)

    @pytest.mark.parametrize("signature", ["", "wrong!", "YQ==", signature + "!"])
    def test_refuse_malformed_signature(self, tmp_path, signature):
        setup = tmp_path / "setup.exe"
        setup.write_bytes(b"installer")
        with pytest.raises(ValueError):
            appcast.windows_feed(setup, "1.2.3", self.url, signature)
        assert not (tmp_path / "appcast-windows.xml").exists()

    @pytest.mark.parametrize("size", [0, 2**31])
    def test_refuse_unverifiable_installer_sizes(self, tmp_path, size):
        from unittest.mock import Mock

        setup = Mock()
        setup.stat.return_value.st_size = size
        with pytest.raises(ValueError, match="2 GiB"):
            appcast.windows_feed(setup, "1.2.3", self.url, self.signature)


class TestRelease:
    """The checks that stop a tag from being released by mistake."""

    def project(self, root, version="1.2.3", project_version="1.2.3", changelog=None):
        (root / "speech_pipeline").mkdir()
        (root / "speech_pipeline" / "__init__.py").write_text(f'import x\n\n__version__ = "{version}"\n')
        (root / "pyproject.toml").write_text(f'[project]\nname = "x"\nversion = "{project_version}"\n')
        text = "# Changelog\n\n## v1.2.3 — 2026-01-02\n\n- New.\n\n## v1.2.2 — 2026-01-01\n\n- Old.\n"
        (root / "CHANGELOG.md").write_text(changelog if changelog is not None else text, encoding="utf-8")
        return root

    def test_notes_of_the_newest_version(self, tmp_path):
        assert release.release_notes("v1.2.3", self.project(tmp_path)) == "- New."

    @pytest.mark.parametrize("tag", ["1.2.3", "v1.2", "v1.2.3-rc1", "v01.2.3", "nightly"])
    def test_other_tags_are_refused(self, tmp_path, tag):
        with pytest.raises(release.ReleaseError, match="not a release tag"):
            release.release_notes(tag, self.project(tmp_path))

    @pytest.mark.parametrize(
        "options,message",
        [
            ({"version": "1.2.2"}, "__init__.py says 1.2.2"),
            ({"project_version": "1.2.2"}, "pyproject.toml says 1.2.2"),
            ({"changelog": "# Changelog\n\n## v1.2.2 — 2026-01-01\n\n- Old.\n"}, "must start with an entry"),
            ({"changelog": "# Changelog\n\n## v1.2.3 — 2026-01-02\n"}, "is empty"),
        ],
    )
    def test_everything_has_to_agree(self, tmp_path, options, message):
        with pytest.raises(release.ReleaseError, match=message):
            release.release_notes("v1.2.3", self.project(tmp_path, **options))

    def test_this_source_is_consistent(self):
        assert release.release_notes(f"v{release.code_version()}")
        lock = (release.ROOT / "uv.lock").read_text(encoding="utf-8")
        assert f'name = "speech-speaker-recognition"\nversion = "{release.code_version()}"\n' in lock


def test_a_release_needs_the_speaker_model(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bundle_models, "SOURCE", tmp_path / "none")
    monkeypatch.setattr(bundle_models, "TARGET", tmp_path / "out")
    monkeypatch.setattr("sys.argv", ["bundle_models.py"])
    assert bundle_models.main() == 0
    monkeypatch.setattr("sys.argv", ["bundle_models.py", "--require-speaker-model"])
    assert bundle_models.main() == 1
    assert "no speaker model" in capsys.readouterr().err


def test_the_app_shows_the_icon_of_the_installers():
    """Both come from one drawing: run packaging/make_icon.py after changing it."""
    assert make_icon.SVG_FILE.read_text(encoding="utf-8") == make_icon.svg()
    page = (make_icon.SVG_FILE.parent / "index.html").read_text(encoding="utf-8")
    assert page.count(make_icon.SVG_FILE.name) == 2  # the sidebar and the browser tab
    with Image.open(make_icon.ICO_FILE) as icon:  # the window on Windows
        assert icon.info["sizes"] == {(size, size) for size in make_icon.ICO_SIZES}


def test_the_icon_is_drawn_at_any_size():
    icon = make_icon.draw(32, make_icon.WINDOWS_MARGIN)
    assert icon.size == (32, 32)
    assert icon.getpixel((0, 0))[3] == 0  # the corners of the tile are see-through
    assert icon.getpixel((16, 16))[3] == 255
