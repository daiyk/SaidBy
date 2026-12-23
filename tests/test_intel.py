"""Intel graphics: the helper process, the choice of the device, and the two networks.

Nothing here needs Intel graphics or a model. OpenVINO's processor device stands in
for the graphics, so the networks are built and calculated for real.
"""

import gc
import logging
import os
import pickle
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from speech_pipeline import catalog, devices, engines, intel
from speech_pipeline.engines import whisper_encoder
from speech_pipeline.intel import HelperLost, IntelGpu, Network

STRONG = IntelGpu("GPU.0", "Iris Xe", gops=1e9)
WEAK = IntelGpu("GPU.0", "UHD 770", gops=1.0)
STAND_IN = IntelGpu("CPU", "the processor", gops=1.0)

needs_openvino = pytest.mark.skipif(
    sys.platform == "darwin", reason="OpenVINO is not used on macOS"
)


@pytest.fixture(autouse=True)
def forget():
    """What one test finds must not reach another."""
    intel._find.cache_clear()
    yield
    intel._find.cache_clear()


FAKE_HELPER = """
import ctypes, os, pickle, sys, time
from pathlib import Path

log, behaviours = Path(sys.argv[1]), sys.argv[2].split(",")
number = len(log.read_text()) if log.exists() else 0
log.write_text("x" * (number + 1))
for answer in behaviours[number].split("+"):
    pickle.load(sys.stdin.buffer)
    if answer == "exit":
        print("division by zero", file=sys.stderr, flush=True)
        os._exit(5)
    if answer == "fault":
        ctypes.string_at(0)
    if answer == "garbage":
        os.write(1, b"a message of the driver")
        os._exit(0)
    if answer == "asleep":
        time.sleep(60)
    replies = {
        "problem": (False, "no OpenCL"),
        "none": (True, None),
        "gpu": (True, ("GPU.1", "Arc", 9000.0)),
        "one": (True, 1),
        "two": (True, 2),
    }
    pickle.dump(replies[answer], sys.stdout.buffer)
    sys.stdout.buffer.flush()
"""


@pytest.fixture
def fake_helper(monkeypatch, tmp_path):
    """Replace the helper. Each start uses up one behaviour: ``fake_helper("exit", "gpu")``."""
    script, log = tmp_path / "helper.py", tmp_path / "starts"
    script.write_text(FAKE_HELPER)

    def use(*behaviours):
        monkeypatch.setattr(
            intel, "_command", lambda: [sys.executable, str(script), str(log), ",".join(behaviours)]
        )
        monkeypatch.setattr(intel.importlib.util, "find_spec", lambda name: object())
        return lambda: len(log.read_text()) if log.exists() else 0

    return use


class TestFinding:
    def test_the_answer_of_the_helper(self, fake_helper):
        starts = fake_helper("gpu")
        assert intel.find() == intel.find() == IntelGpu("GPU.1", "Arc", 9000.0)
        assert starts() == 1  # asked once

    @pytest.mark.parametrize("failure", ["exit", "fault", "garbage"])
    def test_a_crash_is_tried_again(self, fake_helper, failure):
        starts = fake_helper(failure, "gpu")
        assert intel.find() == IntelGpu("GPU.1", "Arc", 9000.0)
        assert starts() == 2

    def test_a_second_crash_means_no_graphics(self, fake_helper, caplog):
        starts = fake_helper("exit", "exit")
        assert intel.find() is None
        assert starts() == 2
        assert "code 0x5" in caplog.text and "division by zero" in caplog.text

    @pytest.mark.parametrize("answer", ["problem", "none"])
    def test_computers_without_intel_graphics(self, fake_helper, caplog, answer):
        starts = fake_helper(answer)
        assert intel.find() is None
        assert starts() == 1 and not caplog.records  # nothing to warn about

    def test_without_openvino_nothing_starts(self, monkeypatch):
        monkeypatch.setattr(intel.importlib.util, "find_spec", lambda name: None)
        monkeypatch.setattr(intel, "_command", lambda: pytest.fail("the helper was started"))
        assert intel.find() is None

    def test_two_threads_wait_for_one_answer(self, fake_helper):
        from concurrent.futures import ThreadPoolExecutor

        starts = fake_helper("gpu", "gpu")
        with ThreadPoolExecutor(2) as pool:
            found = list(pool.map(lambda _: intel.find(), range(2)))
        assert found == [IntelGpu("GPU.1", "Arc", 9000.0)] * 2 and starts() == 1

    @needs_openvino
    def test_the_fastest_graphics_from_intel_are_chosen(self):
        import openvino
        from speech_pipeline.intel_helper import Worker

        listed = {
            "GPU.0": ("GPU: vendor=0x8086 arch=v12.2.0", {openvino.Type.f16: 1600.0}, "UHD"),
            "GPU.1": ("GPU: vendor=0x10de arch=v0.0.0", {openvino.Type.f16: 90000.0}, "GeForce"),
            "GPU.2": ("GPU: vendor=0x8086 arch=v12.55.8", {openvino.Type.f16: 9000.0}, "Arc"),
        }

        def get_property(device, name):
            if name == "AVAILABLE_DEVICES":
                return ["0", "1", "2"]
            order = ("DEVICE_ARCHITECTURE", "DEVICE_GOPS", "FULL_DEVICE_NAME")
            return listed[device][order.index(name)]

        worker = Worker()
        worker._core = SimpleNamespace(get_property=get_property)
        assert worker.find() == ("GPU.2", "Arc", 9000.0)


class TestChoice:
    @pytest.fixture
    def computer(self, monkeypatch):
        def build(gpu=None, cuda=False):
            monkeypatch.setattr("torch.cuda.is_available", lambda: cuda)
            monkeypatch.setattr("torch.backends.mps.is_available", lambda: False)
            look = Mock(return_value=gpu)
            monkeypatch.setattr(intel, "find", look)
            devices.available_devices.cache_clear()
            return look

        return build

    @pytest.mark.parametrize(
        "gpu,cuda,expected",
        [
            (None, False, ["cpu"]),
            (STRONG, False, ["intel", "cpu"]),
            (WEAK, False, ["cpu", "intel"]),
            (STRONG, True, ["cuda", "intel", "cpu"]),
        ],
    )
    def test_the_best_device_comes_first(self, computer, gpu, cuda, expected):
        computer(gpu, cuda)
        assert devices.available_devices() == expected
        assert devices.resolve_device() == devices.resolve_device("AUTO") == expected[0]

    def test_graphics_are_measured_against_the_processor(self, monkeypatch):
        # The two computers the rule comes from, see specs/intel-gpu.md.
        monkeypatch.setattr(intel.os, "cpu_count", lambda: 20)
        assert IntelGpu("GPU.0", "Iris Xe", 4608.0).beats_processor
        assert not IntelGpu("GPU.0", "UHD 770", 1587.0).beats_processor

    def test_nobody_waits_for_a_check_they_do_not_need(self, computer):
        look = computer(STRONG, cuda=True)
        for wanted in (None, "cuda", "cpu"):
            devices.resolve_device(wanted)
        look.assert_not_called()

    def test_asking_for_intel(self, computer):
        computer(WEAK)
        assert devices.resolve_device("Intel") == "intel"
        computer(None)
        with pytest.raises(ValueError, match="no usable Intel graphics"):
            devices.resolve_device("intel")
        with pytest.raises(ValueError, match="cpu, cuda, mps, intel"):
            devices.resolve_device("tpu")

    def test_the_app_knows_every_device(self):
        from pathlib import Path

        import speech_app
        from speech_app.settings import Settings

        page = (Path(speech_app.__file__).parent / "web" / "app.js").read_text(encoding="utf-8")
        for device in devices.DEVICES:
            settings = Settings()
            settings.update({"device": device})
            assert settings.device == device
            assert f" {device}: '" in page.split("const DEVICE_LABELS = ")[1].split("\n")[0]

    @pytest.mark.parametrize("model", ["cohere-transcribe-2", "nemotron-3-diarization"])
    def test_other_models_stay_on_the_processor(self, tmp_path, model):
        engine = engines.create(catalog.get(model), tmp_path, "intel")
        assert engine.torch_device == "cpu" and "runs on the processor" in engine.device_note
        engine = engines.create(catalog.get(model), tmp_path, "cuda")
        assert engine.torch_device == "cuda" and engine.device_note is None


BUILDERS = """
import atexit, os, sys
from pathlib import Path
import numpy as np
import openvino
from openvino import opset13 as ops

def model(name, ended=None):
    if ended:
        atexit.register(Path(ended).touch)
    print("a message of a library", flush=True)
    os.write(1, b"a message of a driver")
    data = ops.parameter([1, 2], np.float32)
    return openvino.Model([getattr(ops, name)(data)], [data], "test")

def crash():
    os._exit(7)

def leave():
    sys.exit()

def hang():
    sum(iter(lambda: 1, 0))  # never lets another Python thread run for long
"""


@needs_openvino
class TestNetwork:
    """With the real helper process."""

    @pytest.fixture(autouse=True)
    def builders(self, monkeypatch, tmp_path):
        (tmp_path / "builders_for_tests.py").write_text(BUILDERS)
        monkeypatch.setenv("PYTHONPATH", str(tmp_path))

    @pytest.mark.parametrize(
        "device,config", [(STAND_IN.device, {"INFERENCE_PRECISION_HINT": "f32"}), (STRONG.device, {})]
    )
    def test_only_the_cpu_stand_in_requires_float32(self, device, config):
        from speech_pipeline.intel_helper import Worker

        worker = Worker()
        worker._core = Mock()
        with patch.object(whisper_encoder, "build") as build:
            worker.load(device, "speech_pipeline.engines.whisper_encoder:build", "model.bin")
        worker._core.compile_model.assert_called_once_with(build.return_value, device, config)

    def test_a_batch_of_inputs(self):
        network = Network(STAND_IN, "builders_for_tests:model", "relu")
        first = network(np.array([[1, -1], [-2, 2], [3, 3]], np.float32))
        network(np.array([[5, 5]], np.float32))
        assert first.tolist() == [[1, 0], [0, 2], [3, 3]]
        network.close()

    def test_problems_come_back_as_errors(self):
        network = Network(STAND_IN, "builders_for_tests:model", "sqrt")
        with pytest.raises(RuntimeError, match="not numbers"):
            network(np.array([[4, -1]], np.float32))
        with pytest.raises(RuntimeError, match="incompatible|shape"):
            network(np.zeros((1, 3), np.float32))
        assert network(np.array([[4, 9]], np.float32)).tolist() == [[2, 3]]  # still usable
        network.close()
        with pytest.raises(RuntimeError, match="SystemExit"):
            Network(STAND_IN, "builders_for_tests:leave")
        with pytest.raises(HelperLost, match="code 0x7"):
            Network(STAND_IN, "builders_for_tests:crash")

    def test_a_driver_that_hangs_is_ended(self, monkeypatch):
        monkeypatch.setitem(intel._LIMIT_SECONDS, "load", 1)
        started = time.monotonic()
        with pytest.raises(HelperLost, match="in hang"):  # says where it was stuck
            Network(STAND_IN, "builders_for_tests:hang")
        assert time.monotonic() - started < 30

    def test_a_helper_that_cannot_end_itself_is_ended(self, fake_helper, monkeypatch):
        starts = fake_helper("asleep", "one")
        monkeypatch.setitem(intel._LIMIT_SECONDS, "load", 3)
        monkeypatch.setattr(intel, "_EXTRA_SECONDS", 1)
        started = time.monotonic()
        Network(STAND_IN, "a:b")
        assert starts() == 2 and time.monotonic() - started < 40

    def test_closing_does_not_wait_for_an_answer(self, fake_helper):
        from concurrent.futures import ThreadPoolExecutor

        fake_helper("one+asleep")
        helper = Network(STAND_IN, "a:b")._helper
        with ThreadPoolExecutor(1) as pool:
            asking = pool.submit(helper.ask, "run", np.zeros(1))
            time.sleep(1)
            started = time.monotonic()
            helper.close()
            assert time.monotonic() - started < 20
            with pytest.raises(HelperLost):
                asking.result()

    def test_a_lost_helper_is_replaced(self, caplog):
        network = Network(STAND_IN, "builders_for_tests:model", "relu")
        network._helper._process.kill()
        assert network(np.array([[1, -1]], np.float32)).tolist() == [[1, 0]]
        assert "again" in caplog.text
        network.close()

    def test_but_only_once_per_call(self, fake_helper):
        starts = fake_helper("one+exit", "one+two+exit", "one+exit", "one")
        network = Network(STAND_IN, "a:b")
        assert network(np.zeros(1)) == 2
        with pytest.raises(HelperLost):
            network(np.zeros(1))
        assert starts() == 3

    def test_an_interrupted_question_leaves_no_answer_behind(self, monkeypatch):
        network = Network(STAND_IN, "builders_for_tests:model", "relu")
        with monkeypatch.context() as patched:
            patched.setattr(intel.pickle, "load", Mock(side_effect=KeyboardInterrupt))
            with pytest.raises(KeyboardInterrupt):
                network(np.array([[1, 1]], np.float32))
        assert network(np.array([[2, 2]], np.float32)).tolist() == [[2, 2]]
        network.close()

    @pytest.mark.parametrize("part", [1.0, 0.5])
    def test_closing_the_app_during_a_question(self, part):
        """The helper ends quietly: in the packaged app an error would open a window."""
        helper = intel.Helper()
        process = helper._process
        question = pickle.dumps((60, "load", ("CPU", "time:sleep", 1)))
        process.stdin.write(question[: int(len(question) * part)])
        process.stdin.close()
        process.stdout.close()
        assert process.wait(30) == 0

    def test_the_helper_never_outlives_its_owner(self, tmp_path):
        network = Network(STAND_IN, "builders_for_tests:model", "relu")
        process = network._helper._process
        assert process.poll() is None
        del network
        gc.collect()
        assert process.poll() is not None

        # Not even when the app is ended without any chance to clean up.
        ended = tmp_path / "ended"
        code = (
            "import os, sys\n"
            "from speech_pipeline.intel import IntelGpu, Network\n"
            "gpu = IntelGpu('CPU', '', 1.0)\n"
            "network = Network(gpu, 'builders_for_tests:model', 'relu', sys.argv[1])\n"
            "assert not os.path.exists(sys.argv[1])\n"
            "os._exit(3)"
        )
        done = subprocess.run([sys.executable, "-c", code, str(ended)], timeout=60)
        assert done.returncode == 3
        deadline = time.monotonic() + 20
        while not ended.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        assert ended.exists()

    def test_the_packaged_app_is_its_own_helper(self, monkeypatch):
        import speech_app.__main__ as app

        assert intel._command() == [sys.executable, "-P", "-m", "speech_pipeline.intel_helper"]
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        assert intel._command() == [sys.executable, "--intel-helper"]
        with patch("speech_pipeline.intel_helper.main", return_value=0) as helper:
            assert app.main(["--intel-helper"]) == 0
        helper.assert_called_once_with()

    def test_openvino_reports_nothing(self):
        code = (
            "import speech_pipeline, sys, openvino\n"
            "from openvino.tools import ovc\n"
            "print(type(ovc.telemetry).__module__, sys.modules['openvino_telemetry'])"
        )
        env = {k: v for k, v in os.environ.items() if k != "OPENVINO_TELEMETRY_OPTOUT"}
        done = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120
        )
        expected = ["openvino.tools.ovc.telemetry_stub", "None"]
        assert done.stdout.split() == expected, done.stderr


# -- Whisper ------------------------------------------------------------------------

WIDTH, HEADS, MELS = 16, 2, 80


def write_whisper(folder, quantization):
    """A Whisper model with random weights, written by CTranslate2 itself."""
    from ctranslate2.specs import WhisperSpec

    rng = np.random.default_rng(0)

    def random(*shape):
        return rng.normal(0, 0.2, shape).astype(np.float32)

    def norm(layer):
        layer.gamma, layer.beta = 1 + random(WIDTH), random(WIDTH)

    def linear(layer, outputs, inputs):
        layer.weight, layer.bias = random(outputs, inputs), random(outputs)

    def block(layer, attentions):
        for attention in attentions:
            norm(attention.layer_norm)
            sizes = {2: (3, 1), 3: (1, 2, 1)}[len(attention.linear)]
            for part, size in zip(attention.linear, sizes):
                linear(part, size * WIDTH, WIDTH)
        norm(layer.ffn.layer_norm)
        linear(layer.ffn.linear_0, 4 * WIDTH, WIDTH)
        linear(layer.ffn.linear_1, WIDTH, 4 * WIDTH)

    tokens = [
        "<|endoftext|>",
        "<|startoftranscript|>",
        "<|en|>",
        "<|nospeech|>",
        "<|notimestamps|>",
    ]
    spec = WhisperSpec(2, HEADS, 1, HEADS)
    encoder, decoder = spec.encoder, spec.decoder
    encoder.conv1.weight, encoder.conv1.bias = random(WIDTH, MELS, 3), random(WIDTH)
    encoder.conv2.weight, encoder.conv2.bias = random(WIDTH, WIDTH, 3), random(WIDTH)
    encoder.position_encodings.encodings = random(1500, WIDTH)
    decoder.embeddings.weight = decoder.projection.weight = random(len(tokens), WIDTH)
    decoder.position_encodings.encodings = random(448, WIDTH)
    for layer in encoder.layer:
        block(layer, [layer.self_attention])
    for layer in decoder.layer:
        block(layer, [layer.self_attention, layer.attention])
    norm(encoder.layer_norm)
    norm(decoder.layer_norm)
    spec.config.suppress_ids = spec.config.suppress_ids_begin = []
    spec.config.lang_ids = [2]
    spec.config.alignment_heads = [(0, 0)]
    spec.register_vocabulary(tokens)
    spec.validate()
    spec.optimize(quantization=quantization)
    spec.save(str(folder))
    return folder / "model.bin"


@needs_openvino
class TestWhisperEncoder:
    @pytest.mark.parametrize("quantization", ["float16", None])
    def test_same_result_as_ctranslate2(self, tmp_path, quantization):
        import ctranslate2

        file = write_whisper(tmp_path, quantization)
        sound = np.random.default_rng(1).normal(size=(1, MELS, 3000)).astype(np.float32)
        network = Network(STAND_IN, "speech_pipeline.engines.whisper_encoder:build", str(file))
        result = network(sound)
        network.close()

        original = ctranslate2.models.Whisper(str(tmp_path), device="cpu", compute_type="float32")
        expected = np.array(original.encode(ctranslate2.StorageView.from_array(sound)))
        assert result.shape == expected.shape == (1, 1500, WIDTH)
        # Tight enough to notice another GELU or another epsilon.
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-5)

    def test_files_it_cannot_use_are_refused(self, tmp_path):
        file = write_whisper(tmp_path, "int8")
        with pytest.raises(ValueError, match="not stored as floating point"):
            whisper_encoder.read_weights(file)
        file.write_bytes(b"\x07" + file.read_bytes()[1:])
        with pytest.raises(ValueError, match="WhisperSpec in version 7"):
            whisper_encoder.read_weights(file)


class TestWhisperOnIntel:
    """The adapter, with a stand-in for faster-whisper."""

    FEATURES = np.zeros((MELS, 3000), np.float32)

    @pytest.fixture
    def load(self, monkeypatch, tmp_path):
        def start(network=None, width=1280, gpu=STRONG, **replace):
            monkeypatch.setattr(intel, "find", lambda: gpu)
            weights = {"conv1/weight": np.zeros((width, MELS, 3))}
            monkeypatch.setattr(whisper_encoder, "read_weights", lambda file: weights)
            monkeypatch.setattr(intel, "Network", Mock(return_value=network))
            for name, value in replace.items():
                monkeypatch.setattr(intel if name == "Network" else whisper_encoder, name, value)
            engine = engines.create(catalog.get("whisper-large-v3-turbo"), tmp_path, "intel")
            with patch("faster_whisper.WhisperModel") as model_class:
                model_class.return_value.encode.return_value = "from the processor"
                engine.load()
            assert model_class.call_args.kwargs["device"] == "cpu"
            assert model_class.call_args.kwargs["compute_type"] == "int8"
            return engine

        return start

    def test_the_encoder_moves(self, load):
        network = Mock(return_value=np.full((1, 1500, 4), 7, np.float32))
        engine = load(network, width=768)  # Whisper Small, the smallest one that gains
        assert engine.device_note is None
        for features in (self.FEATURES, self.FEATURES[None]):  # faster-whisper uses both forms
            assert np.array(engine._model.encode(features)).max() == 7
        assert [call.args[0].shape for call in network.call_args_list] == [(1, MELS, 3000)] * 2
        engine.close()
        network.close.assert_called_once_with()

    def test_a_failure_while_working_moves_it_back(self, load, caplog):
        network = Mock(side_effect=RuntimeError("device lost"))
        engine = load(network)
        for _ in range(2):
            assert engine._model.encode(self.FEATURES) == "from the processor"
        assert network.call_count == 1 and "device lost" in caplog.text
        network.close.assert_called_once_with()
        assert "runs on the processor" in engine.device_note

    @pytest.mark.parametrize(
        "problem",
        [
            {"gpu": None},
            {"width": 512},  # Whisper Base
            {"read_weights": Mock(side_effect=ValueError("unknown model format"))},
            {"Network": Mock(side_effect=RuntimeError("out of memory"))},
        ],
    )
    def test_otherwise_everything_stays_on_the_processor(self, load, caplog, problem):
        engine = load(**problem)
        assert engine._model.encode(self.FEATURES) == "from the processor"
        assert "runs on the processor" in engine.device_note
        assert bool(caplog.records) == ("width" not in problem)  # small models are no problem


# -- pyannote -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def voice_model():
    """pyannote's speaker model with random weights."""
    import torch
    from pyannote.audio.models.embedding.wespeaker import WeSpeakerResNet34

    torch.manual_seed(0)
    model = WeSpeakerResNet34()
    model.train()
    with torch.no_grad():  # gives the batch normalisation realistic statistics
        model(torch.randn(4, 1, 16000))
    return model.eval()


class TestSpeakerEmbeddings:
    SAMPLES = 16000

    @pytest.fixture
    def model(self, voice_model):
        yield voice_model
        voice_model.__dict__.pop("forward", None)

    @pytest.fixture
    def request_(self):
        """Two stretches with three speakers each, and a third that has only one row."""
        import torch

        torch.manual_seed(1)
        stretches = torch.randn(3, 1, self.SAMPLES)
        stretches[1, :, :8000] = stretches[0, :, :8000]  # half the same is not the same
        return stretches[[0, 0, 0, 1, 1, 1, 2]], (torch.rand(7, 50) > 0.5).float()

    def frames_calls(self, model):
        return patch.object(model.resnet, "forward_frames", wraps=model.resnet.forward_frames)

    def test_repeated_work_is_done_once(self, model, request_):
        import torch
        from speech_pipeline.engines.speaker_embeddings import SpeakerEmbeddings

        with torch.inference_mode():
            expected = model(request_[0], weights=request_[1])
            SpeakerEmbeddings(model)
            with self.frames_calls(model) as frames:
                result = model(request_[0], weights=request_[1])
            assert [len(call.args[0]) for call in frames.call_args_list] == [3]
            torch.testing.assert_close(result, expected, atol=1e-4, rtol=1e-4)
            # pyannote also calls the model without weights, to find the shortest input
            assert model(request_[0][:1]).shape == (1, 256)

    @needs_openvino
    def test_on_the_graphics(self, model, request_):
        import torch
        from speech_pipeline.engines.speaker_embeddings import SpeakerEmbeddings

        with torch.inference_mode():
            expected = model(request_[0], weights=request_[1])
            embeddings = SpeakerEmbeddings(model)
            embeddings.use_intel(STAND_IN, self.SAMPLES)
            with self.frames_calls(model) as frames:
                result = model(request_[0], weights=request_[1])
            frames.assert_not_called()
            torch.testing.assert_close(result, expected, atol=1e-4, rtol=1e-4)
            embeddings.close()
            assert not embeddings.on_intel

    @pytest.mark.parametrize(
        "answer,problem",
        [
            ({"return_value": np.ones((1, 256, 10, 13), np.float32)}, "wrong results"),
            ({"side_effect": RuntimeError("not numbers")}, "not numbers"),
        ],
    )
    def test_wrong_results_are_noticed_before_the_first_use(self, model, answer, problem):
        from speech_pipeline.engines import speaker_embeddings

        embeddings = speaker_embeddings.SpeakerEmbeddings(model)
        network = Mock(**answer)
        with patch.object(speaker_embeddings, "Network", return_value=network):
            with pytest.raises(RuntimeError, match=problem):
                embeddings.use_intel(STAND_IN, self.SAMPLES)
        network.close.assert_called_once_with()
        assert not embeddings.on_intel

    def test_a_failure_while_working_moves_it_back(self, model, request_, caplog):
        import torch
        from speech_pipeline.engines.speaker_embeddings import SpeakerEmbeddings

        with torch.inference_mode():
            expected = model(request_[0], weights=request_[1])
            embeddings = SpeakerEmbeddings(model)
            network = embeddings._network = Mock(side_effect=RuntimeError("device lost"))
            for _ in range(2):
                torch.testing.assert_close(
                    model(request_[0], weights=request_[1]), expected, atol=1e-4, rtol=1e-4
                )
        assert network.call_count == 1 and "device lost" in caplog.text
        network.close.assert_called_once_with()

    @pytest.mark.parametrize("device,gpu", [("cpu", STRONG), ("intel", STRONG), ("intel", None)])
    def test_the_adapter(self, model, monkeypatch, tmp_path, caplog, device, gpu):
        from speech_pipeline.engines.speaker_embeddings import SpeakerEmbeddings

        pipeline = SimpleNamespace(
            embedding_batch_size=32,
            _embedding=SimpleNamespace(model_=model),
            _segmentation=SimpleNamespace(
                duration=10.0,
                model=SimpleNamespace(specifications=SimpleNamespace(classes=["a", "b", "c"])),
            ),
        )
        network, moved = Mock(), Mock()

        def use_intel(self, *args):
            moved(*args)
            self._network = network

        monkeypatch.setattr(SpeakerEmbeddings, "use_intel", use_intel)
        monkeypatch.setattr(intel, "find", lambda: gpu)
        engine = engines.create(catalog.get("pyannote-community-1"), tmp_path, device)
        with patch("pyannote.audio.Pipeline.from_pretrained", return_value=pipeline):
            engine.load()
        assert isinstance(model.forward, SpeakerEmbeddings)
        assert pipeline.embedding_batch_size == 30  # never splits the speakers of a stretch
        if device == "intel" and gpu:
            moved.assert_called_once_with(gpu, 160000)
        else:
            moved.assert_not_called()
        assert bool(engine.device_note) == (device == "intel" and not gpu)
        assert [r.levelno for r in caplog.records] == [logging.WARNING] * bool(engine.device_note)
        engine.close()
        assert network.close.called == moved.called
