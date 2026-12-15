"""Tests for Gemini TTS engine, speech sanitization, active-window paste, and UI card buttons."""

from __future__ import annotations

import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PySide6.QtWidgets import QPushButton

from core.events import EventBus
from core.memory import MemoryStore
from core.policy import PolicyEngine
from core.tools import RiskTier, ToolRegistry
from core.tts import GEMINI_TTS_MODELS, GeminiTTSEngine, decode_pcm_audio, sanitize_text_for_speech
from tools.capture_tools import build_capture_tools


def test_sanitize_text_for_speech_and_pcm_decode() -> None:
    raw = (
        "## Answer\n"
        "See [Syllabus](https://moodle.test) and `C:\\Users\\X1\\Desktop\\UniMate\\data\\emails\\mail_1.eml`.\n\n"
        "Formula: $E = mc^2$ and $\\frac{a}{b}$ costing $50.\n\n"
        "```python\nprint('secret')\n```\n"
    )
    spoken = sanitize_text_for_speech(raw)
    assert "Syllabus" in spoken and "https://moodle.test" not in spoken
    assert "mail_1.eml" in spoken and "C:\\Users" not in spoken
    assert "code snippet in chat" in spoken and "print" not in spoken
    assert "$50" in spoken
    assert "a over b" in spoken

    pcm16 = (np.array([0, 16384, -16384, 32767], dtype="<i2")).tobytes()
    samples, rate = decode_pcm_audio(pcm16, "audio/L16;codec=pcm;rate=24000")
    assert rate == 24000
    assert len(samples) == 4
    assert abs(float(samples[1]) - 0.5) < 0.001


def test_gemini_tts_failover_barge_in_and_sapi_fallback() -> None:
    attempted: list[str] = []
    played: list[tuple[int, int]] = []
    sapi_calls: list[str] = []

    class _FakeModels:
        def __init__(self, fail_all: bool = False) -> None:
            self.fail_all = fail_all

        def generate_content(self, *, model, contents, config):
            attempted.append(model)
            if self.fail_all or model == GEMINI_TTS_MODELS[0]:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            pcm = (np.ones(2400, dtype="<i2") * 1000).tobytes()
            part = SimpleNamespace(inline_data=SimpleNamespace(data=pcm, mime_type="audio/L16;codec=pcm;rate=24000"))
            return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])

    # 1. Failover from first model to second + playback
    assert GEMINI_TTS_MODELS[0] == "gemini-3.8-flash-lite-tts"
    done_ev = threading.Event()
    tts = GeminiTTSEngine(
        api_key="test-key",
        client_factory=lambda _k: SimpleNamespace(models=_FakeModels(fail_all=False)),
        play_fn=lambda samples, rate, _ev: played.append((len(samples), rate)),
        sapi_fn=lambda txt, _ev: (sapi_calls.append(txt) or True),
    )
    assert tts.speak_async("**Hello** $x^2$", on_done=lambda _ok: done_ev.set()) is True
    assert done_ev.wait(timeout=3.0)
    assert attempted[0] == GEMINI_TTS_MODELS[0]
    assert len(attempted) == 2
    assert played == [(2400, 24000)]
    assert sapi_calls == []

    # 2. All Gemini models fail -> automatic Windows SAPI fallback
    done_ev2 = threading.Event()
    tts_sapi = GeminiTTSEngine(
        api_key="test-key",
        client_factory=lambda _k: SimpleNamespace(models=_FakeModels(fail_all=True)),
        play_fn=lambda *_a: None,
        sapi_fn=lambda txt, _ev: (sapi_calls.append(txt) or True),
    )
    assert tts_sapi.speak_async("Fallback check", on_done=lambda _ok: done_ev2.set()) is True
    assert done_ev2.wait(timeout=3.0)
    assert sapi_calls == ["Fallback check"]
    tts_sapi.stop()
    assert tts_sapi.is_speaking is False


def test_gemini_tts_realtime_streaming_chunks_and_odd_byte_carry() -> None:
    # Split 6 int16 samples (12 bytes) across 3 odd/even chunks: 5 bytes, 4 bytes, 3 bytes
    raw_pcm = (np.array([1000, -1000, 2000, -2000, 3000, -3000], dtype="<i2")).tobytes()
    played_chunks: list[np.ndarray] = []

    class _FakeStreamModels:
        def generate_content_stream(self, *, model, contents, config):
            if model == GEMINI_TTS_MODELS[0]:
                raise RuntimeError("503 UNAVAILABLE")
            for piece in (raw_pcm[:5], raw_pcm[5:9], raw_pcm[9:]):
                part = SimpleNamespace(inline_data=SimpleNamespace(data=piece, mime_type="audio/L16;codec=pcm;rate=24000"))
                yield SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])

    done_ev = threading.Event()
    tts = GeminiTTSEngine(
        api_key="test-key",
        client_factory=lambda _k: SimpleNamespace(models=_FakeStreamModels()),
        play_fn=lambda samples, rate, _ev: played_chunks.append(samples),
    )
    assert tts.speak_async("Streaming check.", on_done=lambda _ok: done_ev.set()) is True
    assert done_ev.wait(timeout=3.0)
    assert len(played_chunks) == 3
    merged = np.concatenate(played_chunks)
    expected = np.array([1000, -1000, 2000, -2000, 3000, -3000], dtype=np.float32) / 32768.0
    assert np.allclose(merged, expected, atol=1e-5)

    # Barge-in stop aborts mid-stream cleanly
    got_first = threading.Event()
    done_barge = threading.Event()

    class _InfiniteStreamModels:
        def generate_content_stream(self, *, model, contents, config):
            for _ in range(50):
                part = SimpleNamespace(inline_data=SimpleNamespace(data=raw_pcm, mime_type="audio/L16;codec=pcm;rate=24000"))
                yield SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])

    barge_count = {"n": 0}

    def _barge_play(samples, rate, stop_ev):
        barge_count["n"] += 1
        got_first.set()
        stop_ev.wait(timeout=1.0)

    tts2 = GeminiTTSEngine(
        api_key="test-key",
        client_factory=lambda _k: SimpleNamespace(models=_InfiniteStreamModels()),
        play_fn=_barge_play,
    )
    tts2.speak_async("Long text.", on_done=lambda _ok: done_barge.set())
    assert got_first.wait(timeout=2.0)
    tts2.stop()
    assert done_barge.wait(timeout=2.0)
    assert barge_count["n"] == 1


def test_paste_to_active_window_confirm_gate(monkeypatch) -> None:
    from core.llm import LLMProvider, LLMResponse
    import tools.capture_tools as ct_mod

    monkeypatch.setattr(ct_mod, "get_foreground_window_info", lambda: (0, "", False))

    class _Stub(LLMProvider):
        provider_id = "stub"
        model_name = "stub"
        def generate(self, *a, **kw): return LLMResponse(text="ok")

    pasted: list[tuple[str, int]] = []
    mem = MemoryStore(":memory:")
    try:
        reg = ToolRegistry()
        reg.register_many(
            build_capture_tools(
                mem,
                _Stub(),
                get_target_hwnd=lambda: 98765,
                paste_fn=lambda text, hwnd: (pasted.append((text, hwnd)) or (True, "Edge - Application Form")),
            )
        )
        pol = PolicyEngine(mem, reg, EventBus())
        res = pol.execute_or_queue(
            "paste_to_active_window",
            {"text": "I built an agentic AI assistant using LangGraph and PySide6.", "target_hint": "Internship Form"},
            run_id="rp",
            step=1,
        )
        assert res.status == "pending_approval"
        assert res.risk_tier == RiskTier.CONFIRM
        assert res.approval is not None
        assert "Internship Form" in res.approval["title"]
        assert pasted == []

        out = pol.approve(res.approval["id"])
        assert out.status == "executed"
        assert pasted == [("I built an agentic AI assistant using LangGraph and PySide6.", 98765)]
    finally:
        mem.close()


def test_ui_chat_card_actions_and_tts_settings() -> None:
    from ui.companion_window import MascotWindow

    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "ui_tts.db")
        try:
            tts_updates: list[dict[str, str]] = []
            win = MascotWindow(initial_size=112, runtime=None)
            win.runtime = SimpleNamespace(
                memory=mem,
                config=SimpleNamespace(root_dir=Path(td), data_dir=Path(td)),
                registry=ToolRegistry(),
                provider=SimpleNamespace(provider_id="test", model_name="fake"),
                speech=SimpleNamespace(is_loaded=False),
                watcher=SimpleNamespace(enabled=True),
                lecture_mgr=SimpleNamespace(is_recording=False),
                tts=SimpleNamespace(is_speaking=False),
                get_moodle_status=lambda: {"configured": False},
                get_tts_settings=lambda: {"tts_mode": "voice_only", "tts_voice": "Kore", "speaking": False},
                update_tts_settings=lambda mode=None, voice=None: tts_updates.append({"mode": mode, "voice": voice}),
            )
            d = win.drawer
            d.add_chat_message("assistant", "Draft answer for your form.")
            btn_texts = {b.text() for b in d.chat_scroll.widget().findChildren(QPushButton)}
            assert {"🔊", "Copy", "Paste"} <= btn_texts

            d.refresh_hub_settings()
            d.cmb_tts_mode.setCurrentIndex(d.cmb_tts_mode.findData("always"))
            d.cmb_tts_voice.setCurrentIndex(d.cmb_tts_voice.findData("Aoede"))
            assert any(u["mode"] == "always" for u in tts_updates)
            assert any(u["voice"] == "Aoede" for u in tts_updates)
            win.close()
        finally:
            mem.close()



def test_tts_replay_cache_and_thinking_fillers() -> None:
    from core.tts import TTS_THINKING_FILLERS, tts_cache_key

    with tempfile.TemporaryDirectory() as td:
        cache_dir = Path(td) / "tts_cache"
        api_calls: list[str] = []
        played_lengths: list[int] = []

        class _CountingModels:
            def generate_content_stream(self, *, model, contents, config):
                api_calls.append(contents)
                pcm = (np.ones(2400, dtype="<i2") * 900).tobytes()
                part = SimpleNamespace(inline_data=SimpleNamespace(data=pcm, mime_type="audio/L16;codec=pcm;rate=24000"))
                yield SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])

        tts = GeminiTTSEngine(
            api_key="test-key",
            default_voice="Kore",
            cache_dir=cache_dir,
            client_factory=lambda _k: SimpleNamespace(models=_CountingModels()),
            play_fn=lambda samples, rate, _ev: played_lengths.append(len(samples)),
        )

        # 1. First play generates via API and caches WAV on disk
        ev1 = threading.Event()
        assert tts.speak_async("Here is your summary.", on_done=lambda _ok: ev1.set()) is True
        assert ev1.wait(timeout=3.0)
        assert len(api_calls) == 1
        key = tts_cache_key(sanitize_text_for_speech("Here is your summary."), "Kore")
        assert (cache_dir / "replies" / f"{key}.wav").is_file()

        # 2. Replay hits disk cache with ZERO additional Gemini API calls
        ev2 = threading.Event()
        assert tts.speak_async("Here is your summary.", on_done=lambda _ok: ev2.set()) is True
        assert ev2.wait(timeout=3.0)
        assert len(api_calls) == 1
        assert len(played_lengths) == 2

        # 3. Ensure thinking voice fillers are cached and play offline with ZERO API calls
        ready = tts.ensure_filler_cache("Kore", phrases=TTS_THINKING_FILLERS[:2])
        assert ready == 2
        calls_before_filler = len(api_calls)
        ev_f1 = threading.Event()
        ev_f2 = threading.Event()
        assert tts.play_thinking_filler_async("Kore", on_done=lambda _ok: ev_f1.set()) is True
        assert ev_f1.wait(timeout=3.0)
        assert tts.play_thinking_filler_async("Kore", on_done=lambda _ok: ev_f2.set()) is True
        assert ev_f2.wait(timeout=3.0)
        assert len(api_calls) == calls_before_filler
        assert len(played_lengths) == 4


def test_fillers_vary_and_mascot_mouth_follows_speech_level() -> None:
    from core.tts import TTS_THINKING_FILLERS, tts_cache_key

    with tempfile.TemporaryDirectory() as td:
        cache_dir = Path(td) / "tts_cache"
        played: list[str] = []
        levels: list[float] = []

        def _models():
            class _M:
                def generate_content_stream(self, *, model, contents, config):
                    pcm = (np.ones(4800, dtype="<i2") * 6000).tobytes()
                    part = SimpleNamespace(inline_data=SimpleNamespace(data=pcm, mime_type="audio/L16;codec=pcm;rate=24000"))
                    yield SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])
            return _M()

        def _play(samples, rate, _ev):
            levels.append(tts.speech_level)

        tts = GeminiTTSEngine(
            api_key="test-key",
            default_voice="Kore",
            cache_dir=cache_dir,
            client_factory=lambda _k: SimpleNamespace(models=_models()),
            play_fn=_play,
            on_playback_event=lambda speaking, kind, key: played.append(key) if speaking and kind == "filler" else None,
        )
        assert tts.ensure_filler_cache("Kore") == len(TTS_THINKING_FILLERS)

        # Fillers never repeat back-to-back and more than one distinct phrase is used
        for _ in range(8):
            ev = threading.Event()
            assert tts.play_thinking_filler_async("Kore", on_done=lambda _ok, e=ev: e.set()) is True
            assert ev.wait(timeout=3.0)
        assert all(a != b for a, b in zip(played, played[1:]))
        assert len(set(played)) > 1

        # Playback reports a real non-zero loudness for lip-sync, and silence when idle
        assert any(lv > 0.05 for lv in levels)
        assert tts.speech_level == 0.0

    # Mascot mouth opens with speech level and closes afterwards
    from PySide6.QtWidgets import QApplication
    from ui.mascot_canvas import MascotCanvas

    _app = QApplication.instance() or QApplication([])
    canvas = MascotCanvas()
    canvas.speaking = True
    canvas.speech_level = 0.6
    for _ in range(25):
        canvas.step(0.02)
    assert canvas._mouth_open > 0.25
    canvas.speaking = False
    canvas.speech_level = 0.0
    for _ in range(60):
        canvas.step(0.02)
    assert canvas._mouth_open < 0.05


def test_stop_tts_controls_slash_command_and_natural_fillers() -> None:
    from core.events import Event, EventType
    from core.graph_nodes import THINKING_FILLERS, _friendly_tool_status
    from core.tts import tts_cache_key
    from ui.companion_window import MascotWindow

    # Natural step fillers contain no internal subgraph or raw tool names
    assert all("(" not in lbl for lbl in THINKING_FILLERS)
    assert _friendly_tool_status(["web_search"]) == "Searching the web..."
    assert _friendly_tool_status(["career_workspace_op"]) == "Checking your career files..."

    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "ui_stop_tts.db")
        try:
            stop_calls: list[str] = []
            win = MascotWindow(initial_size=112, runtime=None)
            win.runtime = SimpleNamespace(
                memory=mem,
                config=SimpleNamespace(root_dir=Path(td), data_dir=Path(td)),
                registry=ToolRegistry(),
                provider=SimpleNamespace(provider_id="test", model_name="fake"),
                speech=SimpleNamespace(is_loaded=False),
                watcher=SimpleNamespace(enabled=True),
                lecture_mgr=SimpleNamespace(is_recording=False),
                tts=SimpleNamespace(is_speaking=False, default_voice="Kore"),
                get_moodle_status=lambda: {"configured": False},
                get_tts_settings=lambda: {"tts_mode": "voice_only", "tts_voice": "Kore", "speaking": False},
                stop_speaking=lambda: stop_calls.append("stopped"),
                is_speaking_text=lambda _t: False,
                speak_text_async=lambda _t: True,
                submit_prompt=lambda txt: stop_calls.append(f"prompt:{txt}"),
            )
            d = win.drawer
            reply = "Your internship matches are ready."
            d.add_chat_message("assistant", reply)
            spk_btn = d._speak_buttons[0][0]
            assert spk_btn.text() == "🔊"
            assert d.btn_stop_tts.isHidden()

            key = tts_cache_key(sanitize_text_for_speech(reply), "Kore")
            win._on_agent_event(Event(EventType.TTS_STATE, {"speaking": True, "kind": "reply", "key": key}))
            assert not d.btn_stop_tts.isHidden()
            assert spk_btn.text() == "⏹"
            assert not win.bubble.btn_stop_tts.isHidden()

            # Clicking header Stop button stops playback without firing submit_prompt
            d.btn_stop_tts.click()
            assert len(stop_calls) == 1

            # Typing /mute stops TTS directly instead of submitting to the LLM
            win.send_prompt("/mute")
            assert len(stop_calls) == 2

            win._on_agent_event(Event(EventType.TTS_STATE, {"speaking": False, "kind": "", "key": ""}))
            assert d.btn_stop_tts.isHidden()
            assert spk_btn.text() == "🔊"
            win.close()
        finally:
            mem.close()
