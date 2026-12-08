"""Launch the standalone UniMate 2D animated desktop mascot draft."""

from __future__ import annotations

import ctypes
import os
import signal
import sys

if sys.platform == "win32":
    # Preload Windows System32 ICU DLLs before PySide6 so Anaconda's ICU DLLs don't conflict.
    _sys32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
    for _dll in ("icudt.dll", "icuuc.dll", "icuin.dll"):
        _p = os.path.join(_sys32, _dll)
        if os.path.exists(_p):
            try:
                ctypes.WinDLL(_p)
            except OSError:
                pass
    os.environ.setdefault("QT_LOGGING_RULES", "qt.gui.icc.warning=false")

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from ui.companion_window import APP_NAME, MascotWindow  # noqa: E402


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setQuitOnLastWindowClosed(False)

    win = MascotWindow(initial_size=112)
    signal.signal(signal.SIGINT, lambda *_: win.quit_app())
    sig_keepalive = QTimer(win, interval=250, timeout=lambda: None)
    sig_keepalive.start()

    win.show()
    win.raise_()
    win.show_bubble(
        "HELLO",
        "Hey! I'm UniMate, your study mascot.",
        "Hover me for quick actions, click to open the Studio, or press ▶ to watch the demo flow.",
        auto_hide_ms=6500,
    )
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
