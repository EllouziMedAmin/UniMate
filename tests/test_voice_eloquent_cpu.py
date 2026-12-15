"""SPEC-04 voice checks: CPU-only Parakeet, optional GTCRN denoise, selection-aware prompts.

Synthetic 16 kHz audio only. Real-model checks are skipped when the model files are missing.
Run with pytest, or directly: python tests/test_voice_eloquent_cpu.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import voice_commands as vc  # noqa: E402
from core.speech import ParakeetEngine, discover_model_paths  # noqa: E402

SR = 16000


class _Skip(Exception):
    pass


def _skip(reason: str) -> None:
    try:
        import pytest

        pytest.skip(reason)
    except ImportError:
        raise _Skip(reason)


class _FakeEngine:
    def __init__(self) -> None:
        self.seen: list[np.ndarray] = []

    def transcribe(self, samples: np.ndarray) -> str:
        self.seen.append(samples)
        return "explain this"


class _FakeDenoiser:
    def __init__(self, fail: bool = False) -> None:
        self.calls = 0
        self.fail = fail

    def run(self, samples, sample_rate):
        self.calls += 1
        if self.fail:
            raise RuntimeError("boom")
        return type("D", (), {"samples": np.asarray(samples) * 0.5, "sample_rate": sample_rate})()


def test_format_voice_prompt() -> None:
    assert vc.format_voice_prompt("  explain this ", "") == "explain this"
    out = vc.format_voice_prompt("explain this", "def f(x): return x")
    assert out == "explain this\n\n[Selected Context]\ndef f(x): return x"
    long = vc.format_voice_prompt("sum it up", "a" * 9000)
    assert len(long) < 4200 and long.endswith("[...selection cut...]")


def test_selection_capture_no_ops_off_windows(monkeypatch=None) -> None:
    real = sys.platform
    try:
        sys.platform = "linux"
        assert vc.capture_selection_windows() == ""
    finally:
        sys.platform = real


def test_pipeline_without_model_passes_audio_through() -> None:
    eng = _FakeEngine()
    pipe = vc.EloquentCpuPipeline(eng, root_dir=Path("Z:/no/such/root"))
    assert not pipe.denoiser_available
    audio = np.random.default_rng(0).normal(0, 0.1, SR).astype(np.float32)
    assert pipe.transcribe(audio) == "explain this"
    assert np.array_equal(eng.seen[0], audio)


def test_pipeline_denoise_toggle_and_failure_fallback() -> None:
    audio = np.ones(SR, dtype=np.float32)
    flag = {"on": True}
    pipe = vc.EloquentCpuPipeline(_FakeEngine(), root_dir=ROOT, enabled=lambda: flag["on"])
    pipe.model_path = Path("gtcrn_simple.onnx")  # pretend the model exists; inject a fake denoiser
    pipe._denoiser = _FakeDenoiser()
    assert np.allclose(pipe.denoise(audio), 0.5), "denoiser applied when enabled"
    flag["on"] = False
    assert np.allclose(pipe.denoise(audio), 1.0), "bypassed when turned off in Settings"
    flag["on"] = True
    pipe._denoiser = _FakeDenoiser(fail=True)
    assert np.allclose(pipe.denoise(audio), 1.0), "a denoiser error never loses the command"


def test_runtime_voice_sends_selection_with_transcript() -> None:
    """Ctrl+Alt+U: mic starts first, selection is grabbed in parallel and added to the prompt."""
    import tempfile
    from types import SimpleNamespace

    import core.runtime as rtmod
    from core.events import EventBus
    from core.memory import MemoryStore
    from core.profile import PREF_GRAB, set_flag

    class _Lecture:
        is_voice_active = True
        is_recording = False

        def start_voice_command(self, on_transcript, **_kw):
            self.cb = on_transcript
            return True

    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "t.db")
        try:
            sent: list[str] = []
            for grab_on, selection, expected in ((True, "x = 1", "explain this\n\n[Selected Context]\nx = 1"),
                                                 (True, "", "explain this"), (False, "x = 1", "explain this")):
                set_flag(mem, PREF_GRAB, grab_on)
                lec = _Lecture()
                fake = SimpleNamespace(memory=mem, lecture_mgr=lec, bus=EventBus(), speech=SimpleNamespace(is_loaded=True),
                                       _sleeping=False, submit_prompt=sent.append)
                lec.is_voice_active = False
                orig = rtmod.capture_selection_detail
                rtmod.capture_selection_detail = lambda sel=selection: (sel, "ok" if sel else "nothing_selected", "Editor")
                try:
                    rtmod.AgentRuntime.toggle_voice_ask(fake)
                    lec.is_voice_active = True
                    lec.cb("explain this")
                finally:
                    rtmod.capture_selection_detail = orig
                assert sent[-1] == expected, (grab_on, selection, sent[-1])
        finally:
            mem.close()


def test_real_parakeet_cpu_on_synthetic_audio() -> None:
    asr_dir, vad = discover_model_paths(ROOT)
    if asr_dir is None or vad is None:
        _skip("Parakeet model not found in models/")
    eng = ParakeetEngine(ROOT, threads=4)
    eng.ensure_loaded()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", None) is not None, "GPU hidden from the STT"
    t = np.arange(5 * SR) / SR
    tone = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)  # 5 s synthetic utterance
    pipe = vc.EloquentCpuPipeline(eng, root_dir=ROOT)
    t0 = time.perf_counter()
    text = pipe.transcribe(tone)
    took = time.perf_counter() - t0
    assert isinstance(text, str)
    assert pipe.transcribe(np.zeros(SR, dtype=np.float32)) == "", "silence gives no text"
    print(f"  Parakeet CPU decode of 5 s audio: {took:.2f}s (target < 1.5 s)")
    assert took < 6.0


def test_real_gtcrn_when_present() -> None:
    model = vc.find_gtcrn_model(ROOT)
    if model is None:
        _skip("gtcrn_simple.onnx not in models/ (noise reduction is optional)")
    pipe = vc.EloquentCpuPipeline(_FakeEngine(), root_dir=ROOT)
    noisy = np.random.default_rng(1).normal(0, 0.05, 2 * SR).astype(np.float32)
    out = pipe.denoise(noisy)
    assert out.dtype == np.float32 and abs(len(out) - len(noisy)) < SR // 10


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"[PASS] {name}")
            except BaseException as exc:  # pytest.skip raises Skipped (a BaseException)
                if type(exc).__name__ not in ("Skipped", "_Skip"):
                    raise
                print(f"[SKIP] {name}: {exc}")
    print("All SPEC-04 voice checks done.")
