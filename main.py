"""Launch UniMate."""

from __future__ import annotations

import ctypes
import logging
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
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("UniMate.Desktop.App")
    except (AttributeError, OSError):
        pass

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from core.runtime import create_runtime  # noqa: E402
from ui.companion_window import APP_NAME, MascotWindow, make_tray_icon  # noqa: E402


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    runtime = create_runtime(enable_background_services=True)

    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setWindowIcon(make_tray_icon())
    app.setQuitOnLastWindowClosed(False)
    app.aboutToQuit.connect(runtime.shutdown)

    win = MascotWindow(initial_size=112, runtime=runtime)
    signal.signal(signal.SIGINT, lambda *_: win.quit_app())
    sig_keepalive = QTimer(win, interval=250, timeout=lambda: None)
    sig_keepalive.start()

    win.show()
    win.raise_()
    win.show_bubble(
        "",
        APP_NAME,
        "Press Ctrl+Alt+U and talk, or click me to type.",
        auto_hide_ms=4500,
    )
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
