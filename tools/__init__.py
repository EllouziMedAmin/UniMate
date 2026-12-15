"""UniMate tool suites: real Moodle WS + Docling, Parakeet lecture/Anki, Capture (email/snip), and workspace tools."""

from .assignment_tools import build_assignment_tools
from .capture_tools import build_capture_tools
from .lecture_tools import build_lecture_tools
from .moodle_messaging_tools import build_moodle_messaging_tools
from .moodle_study_tools import build_moodle_study_tools
from .moodle_tools import build_moodle_tools
from .proactive_tools import build_proactive_tools
from .web_tools import build_web_tools
from .workspace_tools import build_workspace_tools

__all__ = [
    "build_assignment_tools",
    "build_capture_tools",
    "build_lecture_tools",
    "build_moodle_messaging_tools",
    "build_moodle_study_tools",
    "build_moodle_tools",
    "build_proactive_tools",
    "build_web_tools",
    "build_workspace_tools",
]
