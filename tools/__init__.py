"""UniMate tool suites: real Moodle WS + PyMuPDF, Parakeet lecture/Anki, and local workspace tools."""

from .assignment_tools import build_assignment_tools
from .lecture_tools import build_lecture_tools
from .moodle_tools import build_moodle_tools
from .workspace_tools import build_workspace_tools

__all__ = ["build_assignment_tools", "build_lecture_tools", "build_moodle_tools", "build_workspace_tools"]
