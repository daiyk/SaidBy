"""Decoding tests use real decoders and tiny files written by PyAV itself."""

import numpy as np
import pytest

from speech_pipeline import audio
from speech_pipeline.audio import Audio, decode, probe, split_at_quiet_points, write_m4a

from .conftest import write_media

RATE = audio.SAMPLE_RATE


def loud(samples, start, end):
    return float(np.max(np.abs(samples[int(start * RATE) : int(end * RATE)])))


def test_wav_is_decoded_to_mono_16k(wav):
    result = decode(wav)
    assert result.sample_rate == RATE and result.samples.dtype == np.float32
    assert result.samples.ndim == 1
    assert result.duration == pytest.approx(3.0, abs=0.01)
    assert loud(result.samples, 0, 3) == pytest.approx(0.5, abs=0.05)


def test_video_keeps_delayed_audio_and_trailing_silence(video):
    info = probe(video)
    assert info.duration == pytest.approx(3, abs=0.11)
    assert info.has_video and info.audio_streams == 1

    result = decode(video)
    assert result.duration == pytest.approx(3, abs=0.11)
    assert loud(result.samples, 0, 0.9) < 0.001  # the sound starts one second in
    assert loud(result.samples, 1.1, 1.9) > 0.05
    assert loud(result.samples, 2.1, 2.9) < 0.001  # the picture outlasts the sound


@pytest.mark.parametrize(
    "name,audio_codec,video_codec",
    [
        ("a.mp4", "aac", "mpeg4"),
        ("a.mov", "aac", "mpeg4"),
        ("a.avi", "mp2", "mpeg4"),
        ("a.webm", "libopus", "libvpx"),
        ("a.mkv", "flac", "mpeg4"),
        ("a.m4v", "aac", "mpeg4"),
        ("a.flv", "libmp3lame", "flv"),
        ("a.wmv", "wmav2", "wmv2"),
    ],
)
def test_video_containers(tmp_path, name, audio_codec, video_codec):
    source = write_media(
        tmp_path / name, video_seconds=1.0, audio_codec=audio_codec, video_codec=video_codec
    )
    result = decode(source)
    assert result.duration == pytest.approx(1.0, abs=0.15)
    assert loud(result.samples, 0.2, 0.8) > 0.05


@pytest.mark.parametrize(
    "name,codec,rate",
    [
        ("a.mp3", "libmp3lame", 44100),
        ("a.flac", "flac", 44100),
        ("a.m4a", "aac", 44100),
        ("a.opus", "libopus", 48000),
        ("a.ogg", "libopus", 48000),
        ("a.wma", "wmav2", 44100),
        ("a.aac", "aac", 44100),
        ("a.aiff", "pcm_s16be", 44100),
        ("a.aif", "pcm_s16be", 44100),
    ],
)
def test_audio_formats(tmp_path, name, codec, rate):
    source = write_media(tmp_path / name, audio_codec=codec, rate=rate)
    result = decode(source)
    assert result.duration == pytest.approx(1.0, abs=0.15)
    assert loud(result.samples, 0.2, 0.8) > 0.05
    assert not probe(source).has_video


def test_first_audio_track_is_used(tmp_path):
    source = write_media(tmp_path / "tracks.mkv", video_seconds=1.0, silent_tracks_first=1)
    assert probe(source).audio_streams == 2
    assert loud(decode(source).samples, 0, 1) == 0


def test_no_audio_track(tmp_path):
    source = write_media(tmp_path / "silent.mp4", video_seconds=1.0, with_audio=False)
    with pytest.raises(ValueError, match="No audio track"):
        probe(source)
    with pytest.raises(ValueError, match="No audio track"):
        decode(source)


def test_corrupt_file(tmp_path):
    source = tmp_path / "broken.mp4"
    source.write_bytes(b"not a video")
    with pytest.raises(ValueError, match="Cannot read media"):
        probe(source)


def test_unsupported_and_missing(tmp_path):
    text = tmp_path / "notes.txt"
    text.write_text("hello")
    with pytest.raises(ValueError, match="Unsupported media extension"):
        probe(text)
    with pytest.raises(FileNotFoundError):
        decode(tmp_path / "missing.wav")


def test_clip_returns_only_the_requested_part(wav):
    result = decode(wav, start=1.0, duration=1.25)
    assert result.duration == pytest.approx(1.25)
    assert result.offset == 1.0


def test_clip_past_the_end_is_truncated(wav):
    assert decode(wav, start=2.0, duration=10.0).duration == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize(
    "start,duration,message",
    [(5.0, None, "beyond the end"), (-1.0, None, "start"), (0.0, 0.0, "duration")],
)
def test_clip_rejects_invalid_ranges(wav, start, duration, message):
    with pytest.raises(ValueError, match=message):
        decode(wav, start=start, duration=duration)


def test_decoding_can_be_cancelled(wav):
    with pytest.raises(InterruptedError):
        decode(wav, cancelled=lambda: True)


def test_split_at_quiet_points_cuts_in_the_pause():
    tone = np.ones(RATE, dtype=np.float32)
    quiet = np.zeros(RATE // 2, dtype=np.float32)
    samples = np.concatenate([tone * 0.5, tone * 0.5, quiet, tone * 0.5, tone * 0.5])
    pieces = split_at_quiet_points(samples, RATE, max_seconds=3.0, search_seconds=1.5)
    assert pieces[0][0] == 0 and pieces[-1][1] == len(samples)
    assert all(a[1] == b[0] for a, b in zip(pieces, pieces[1:]))  # nothing lost
    assert all((end - start) / RATE <= 3.0 for start, end in pieces)
    assert 2.0 <= pieces[0][1] / RATE <= 2.5  # inside the silence


def test_short_audio_is_not_split():
    samples = np.zeros(RATE, dtype=np.float32)
    assert split_at_quiet_points(samples, RATE, max_seconds=30) == [(0, RATE)]


def test_preview_audio_round_trip(tmp_path, wav):
    original = decode(wav)
    target = write_m4a(original, tmp_path / "preview.m4a")
    again = decode(target)
    assert again.duration == pytest.approx(original.duration, abs=0.15)
    assert loud(again.samples, 0.5, 2.5) > 0.2


def test_audio_slice_keeps_the_timeline():
    part = Audio(np.zeros(RATE * 4, dtype=np.float32), offset=10.0).slice(1.0, 2.5)
    assert part.duration == pytest.approx(1.5) and part.offset == 11.0
