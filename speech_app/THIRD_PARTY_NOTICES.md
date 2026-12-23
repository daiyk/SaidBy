Third-party notices
===================

This app is built from the open work listed here. The packaged app also
contains the full licence text of every library it ships: the build adds them
below this summary (see packaging/collect_licenses.py).

Models
------

Models are downloaded by the user, or shipped with the app, unmodified.

* speaker-diarization-community-1 by pyannote
  https://huggingface.co/pyannote/speaker-diarization-community-1
  Licensed under CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
  Used unmodified. If you publish results, pyannote asks you to cite:
  Plaquet and Bredin, "Powerset multi-class cross entropy loss for neural
  speaker diarization", Interspeech 2023; and Bredin, "pyannote.audio 2.1
  speaker diarization pipeline: principle, benchmark, and recipe",
  Interspeech 2023.
  Its speaker embedding model comes from WeSpeaker
  (https://github.com/wenet-e2e/wespeaker), trained on VoxCeleb, under
  CC BY 4.0. Its PLDA model was trained by the BUT Speech@FIT group,
  https://speech.fit.vut.cz/

* Nemotron 3 Diarization by NVIDIA
  https://huggingface.co/nvidia/Nemotron-3-Diarization
  OpenMDW License Agreement, version 1.1, https://openmdw.ai/license/1-1/

* Whisper by OpenAI, converted to CTranslate2 format
  https://github.com/openai/whisper (MIT License)
  https://huggingface.co/Systran (MIT License)
  https://huggingface.co/dropbox-dash/faster-whisper-large-v3-turbo (MIT License)

* Cohere Transcribe 2 and Cohere Transcribe 2 Nano by Cohere Labs
  https://huggingface.co/CohereLabs/cohere-transcribe-2.0
  Apache License 2.0, https://www.apache.org/licenses/LICENSE-2.0

Libraries
---------

* pyannote.audio (MIT License), Copyright (c) 2020 CNRS. Full text below.
* faster-whisper (MIT License)
* CTranslate2 (MIT License)
* PyTorch and torchaudio (BSD-style licences)
* Hugging Face Transformers, tokenizers, safetensors and huggingface_hub (Apache License 2.0)
* PyAV (BSD 3-Clause License), which includes FFmpeg
* FFmpeg, https://ffmpeg.org. The FFmpeg libraries inside PyAV's packages are
  built with the x264 and x265 encoders, which makes that copy of FFmpeg
  subject to the GNU General Public License. This app uses FFmpeg only to
  read audio and video. Source code: https://github.com/PyAV-Org/pyav-ffmpeg
* ONNX Runtime (MIT License)
* OpenVINO (Apache License 2.0), https://github.com/openvinotoolkit/openvino, in the
  Windows and Linux apps only. Its package includes oneDNN and oneTBB (Apache License 2.0).
* Sparkle (MIT License), https://sparkle-project.org, in the macOS app only. Its
  licence is in the app as Sparkle-LICENSE.txt.
* WinSparkle 0.9.4 (MIT License), https://winsparkle.org, in Windows builds with
  in-app updates. Copyright (c) 2009-2026 Vaclav Slavik. Its licence and the
  Expat licence are included in _internal/speech_app/WinSparkle as COPYING
  and COPYING.expat. This product includes software developed by the OpenSSL
  Project for use in the OpenSSL Toolkit (http://www.openssl.org/).
* Silero VAD v6.2 (MIT License), https://github.com/snakers4/silero-vad,
  in the form published in the faster-whisper repository
* pywebview (BSD 3-Clause License)
* NumPy (BSD 3-Clause License)
* Lightning (Apache License 2.0)
* Click and python-dotenv (BSD 3-Clause License)

pyannote.audio
--------------

MIT License

Copyright (c) 2020 CNRS

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
