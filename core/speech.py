"""Local speech recognition powered strictly by NVIDIA Parakeet TDT 0.6B v3 INT8 + Silero VAD.

Covers 25 European languages (including English, French, Spanish, German, Italian, etc.)
100% locally on CPU via ``sherpa-onnx``. Reuses existing local Eloquent/UniMate model files
before falling back to first-run download.
"""

from __future__ import annotations

import logging
import os
import threading
import urllib.request
import wave
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .audio import SAMPLE_RATE, WINDOW

log = logging.getLogger(__name__)

MODEL_SUBDIR = "parakeet-tdt-0.6b-v3-int8"
MODEL_REPO = "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
MODEL_FILES = ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")
VAD_FILENAME = "silero_vad.onnx"
VAD_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"


def _has_parakeet(folder: Path) -> bool:
    return folder.is_dir() and all((folder / f).exists() for f in MODEL_FILES)


def discover_model_paths(root_dir: Path, custom_dir: str = "") -> tuple[Optional[Path], Optional[Path]]:
    """Search known local directories for Parakeet INT8 and Silero VAD before downloading."""
    search_roots: list[Path] = []
    if custom_dir.strip():
        search_roots.append(Path(custom_dir.strip()))
    search_roots.extend([
        root_dir / "models",
        root_dir.parent / "STT NVIDIA Parakeet TDT 0.6B v3" / "models",
        root_dir.parent / "noor-poc-new" / "NoorAi-box" / "packages" / "backend" / "jetson" / "models",
    ])

    asr_dir: Optional[Path] = None
    vad_file: Optional[Path] = None
    for base in search_roots:
        if asr_dir is None:
            if _has_parakeet(base):
                asr_dir = base
            elif _has_parakeet(base / MODEL_SUBDIR):
                asr_dir = base / MODEL_SUBDIR
        if vad_file is None:
            cand = base / VAD_FILENAME
            if cand.is_file():
                vad_file = cand
            elif (base.parent / VAD_FILENAME).is_file():
                vad_file = base.parent / VAD_FILENAME
        if asr_dir is not None and vad_file is not None:
            break
    return asr_dir, vad_file


def ensure_parakeet_model(root_dir: Path, custom_dir: str = "", on_status: Optional[Callable[[str], None]] = None) -> Path:
    asr_dir, _ = discover_model_paths(root_dir, custom_dir)
    if asr_dir is not None:
        return asr_dir
    target_root = Path(custom_dir.strip()) if custom_dir.strip() else (root_dir / "models")
    target = target_root / MODEL_SUBDIR
    target.mkdir(parents=True, exist_ok=True)
    msg = "Downloading Parakeet TDT 0.6B v3 INT8 (~670 MB, first run only)..."
    log.info(msg)
    if on_status:
        on_status(msg)
    from huggingface_hub import snapshot_download  # type: ignore[import-untyped]
    return Path(snapshot_download(repo_id=MODEL_REPO, allow_patterns=["*.onnx", "tokens.txt"], local_dir=str(target)))


def ensure_vad_model(root_dir: Path, custom_dir: str = "", on_status: Optional[Callable[[str], None]] = None) -> Path:
    _, vad_file = discover_model_paths(root_dir, custom_dir)
    if vad_file is not None:
        return vad_file
    target_root = Path(custom_dir.strip()) if custom_dir.strip() else (root_dir / "models")
    target_root.mkdir(parents=True, exist_ok=True)
    path = target_root / VAD_FILENAME
    msg = "Downloading Silero VAD (~2 MB)..."
    log.info(msg)
    if on_status:
        on_status(msg)
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(VAD_URL, str(tmp))
    tmp.replace(path)
    return path


def read_wav_16k(path: Path | str) -> np.ndarray:
    """Read a PCM WAV file into mono float32 at 16 kHz."""
    with wave.open(str(path), "rb") as w:
        sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        data = w.readframes(w.getnframes())
    if width == 2:
        x = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        x = np.frombuffer(data, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        x = (np.frombuffer(data, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {width} bytes")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != SAMPLE_RATE and len(x) > 1:
        n = max(1, int(round(len(x) * SAMPLE_RATE / sr)))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


class ParakeetEngine:
    """Lazy, thread-safe local Parakeet TDT 0.6B v3 INT8 recognizer + Silero VAD factory."""

    def __init__(self, root_dir: Path, *, models_dir: str = "", threads: int = 4) -> None:
        self.root_dir = Path(root_dir)
        self.models_dir = models_dir
        self.threads = max(1, min(8, int(threads)))
        self._load_lock = threading.Lock()
        self._decode_lock = threading.Lock()
        self._recognizer = None
        self.model_path: Optional[Path] = None
        self.vad_path: Optional[Path] = None

    @property
    def is_loaded(self) -> bool:
        return self._recognizer is not None and self.vad_path is not None

    def ensure_loaded(self, on_status: Optional[Callable[[str], None]] = None) -> None:
        if self.is_loaded:
            return
        with self._load_lock:
            if self.is_loaded:
                return
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only, even on machines with a GPU
            os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
            os.environ.setdefault("KMP_BLOCKTIME", "0")
            import sherpa_onnx  # type: ignore[import-untyped]

            model_dir = ensure_parakeet_model(self.root_dir, self.models_dir, on_status=on_status)
            vad_file = ensure_vad_model(self.root_dir, self.models_dir, on_status=on_status)
            if on_status:
                on_status(f"Loading Parakeet TDT v3 INT8 ({self.threads} CPU threads)...")
            log.info("Loading Parakeet TDT 0.6B v3 INT8 from %s (threads=%d)", model_dir, self.threads)
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(model_dir / "encoder.int8.onnx"),
                decoder=str(model_dir / "decoder.int8.onnx"),
                joiner=str(model_dir / "joiner.int8.onnx"),
                tokens=str(model_dir / "tokens.txt"),
                model_type="nemo_transducer",
                num_threads=self.threads,
                decoding_method="greedy_search",
                provider="cpu",
            )
            self.model_path = model_dir
            self.vad_path = vad_file
            log.info("Parakeet TDT 0.6B v3 ready (25 EU languages, local CPU).")

    def build_vad(
        self,
        *,
        threshold: float = 0.45,
        min_silence_s: float = 0.65,
        max_utterance_s: float = 8.0,
    ):
        self.ensure_loaded()
        import sherpa_onnx  # type: ignore[import-untyped]

        assert self.vad_path is not None
        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = str(self.vad_path)
        cfg.silero_vad.threshold = float(threshold)
        cfg.silero_vad.min_silence_duration = float(min_silence_s)
        cfg.silero_vad.min_speech_duration = 0.18
        cfg.silero_vad.max_speech_duration = float(max_utterance_s)
        cfg.silero_vad.window_size = WINDOW
        cfg.sample_rate = SAMPLE_RATE
        return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60)

    def transcribe(self, samples: np.ndarray) -> str:
        pcm = np.ascontiguousarray(samples, dtype=np.float32).ravel()
        if len(pcm) < int(SAMPLE_RATE * 0.12) or float(np.max(np.abs(pcm))) < 1e-4:
            return ""
        self.ensure_loaded()
        assert self._recognizer is not None
        with self._decode_lock:
            stream = self._recognizer.create_stream()
            stream.accept_waveform(SAMPLE_RATE, pcm)
            self._recognizer.decode_stream(stream)
            return (stream.result.text or "").strip()
