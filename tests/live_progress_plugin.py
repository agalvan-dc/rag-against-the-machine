"""Live, colourful pytest progress reporter.

The runner (``tests/run_tests.py``) loads this module with ``-p``.  It replaces
pytest's dot output with a per-test feed, a live progress bar and a compact
summary.

pytest's terminal reporter is kept registered so every command-line option it
provides (``--tb``, ``-q``, ``--durations``, ...) keeps working.  Its writer is
muted only while the suite runs; it is restored just before pytest finishes so
third-party terminal summaries (for example pytest-cov) still print normally.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import sys
import threading
import time
from collections import Counter
from typing import Any, Callable

import pytest

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

_CODES = {
    "reset": "\033[0m",
    "bold": "\033[1m",
    "dim": "\033[2m",
    "red": "\033[31m",
    "green": "\033[32m",
    "yellow": "\033[33m",
    "blue": "\033[34m",
    "magenta": "\033[35m",
    "cyan": "\033[36m",
    "white": "\033[37m",
    "gray": "\033[90m",
    "bright_red": "\033[91m",
    "bright_green": "\033[92m",
    "bright_yellow": "\033[93m",
    "bright_blue": "\033[94m",
    "bright_magenta": "\033[95m",
    "bright_cyan": "\033[96m",
}

_UNICODE = (
    os.environ.get("RAG_TEST_ASCII") != "1"
    and "utf" in (getattr(sys.stdout, "encoding", "") or "").lower()
)

if _UNICODE:
    _ICONS = {
        "pass": "✔",
        "fail": "✘",
        "skip": "↷",
        "xfail": "◆",
        "xpass": "★",
        "error": "⚠",
        "unknown": "?",
        "warn": "⚠",
    }
    _SPINNER: tuple[str, ...] = (
        "⠋",
        "⠙",
        "⠹",
        "⠸",
        "⠼",
        "⠴",
        "⠦",
        "⠧",
        "⠇",
        "⠏",
    )
    _FULL = "█"
    _EMPTY = "░"
    _H_LINE = "═"
    _THIN = "─"
    _THICK = "━"
    _BULLET = "·"
    _SEP = "│"
else:
    _ICONS = {
        "pass": "+",
        "fail": "x",
        "skip": "-",
        "xfail": "X",
        "xpass": "*",
        "error": "!",
        "unknown": "?",
        "warn": "!",
    }
    _SPINNER = ("|", "/", "-", "\\")
    _FULL = "#"
    _EMPTY = "-"
    _H_LINE = "="
    _THIN = "-"
    _THICK = "="
    _BULLET = "*"
    _SEP = "|"

_OUTCOME_LABELS = {
    "pass": "PASS",
    "fail": "FAIL",
    "skip": "SKIP",
    "xfail": "XFAIL",
    "xpass": "XPASS",
    "error": "ERROR",
    "unknown": "????",
}

_OUTCOME_COLORS = {
    "pass": "green",
    "fail": "bright_red",
    "skip": "yellow",
    "xfail": "magenta",
    "xpass": "bright_yellow",
    "error": "bright_red",
    "unknown": "gray",
}


def _stream_is_tty() -> bool:
    """Return whether stdout is attached to a terminal."""
    try:
        return bool(sys.stdout.isatty())
    except (AttributeError, ValueError):
        return False


def _strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences from ``text``."""
    return _ANSI_RE.sub("", text)


def _visible_len(text: str) -> int:
    """Length of ``text`` ignoring ANSI colour sequences."""
    return len(_strip_ansi(text))


def _truncate(text: str, width: int) -> str:
    """Shorten ``text`` to ``width`` characters, adding an ellipsis."""
    if width <= 0:
        return ""
    if len(text) <= width:
        return text
    if width == 1:
        return "…" if _UNICODE else "."
    suffix = "…" if _UNICODE else "..."
    return text[: width - len(suffix)] + suffix


def _format_duration(seconds: float, compact: bool = False) -> str:
    """Format a duration in a human-friendly unit."""
    if seconds < 1.0:
        milliseconds = seconds * 1000.0
        if milliseconds < 10.0:
            return f"{milliseconds:.1f}ms"
        return f"{milliseconds:.0f}ms"
    if seconds < 60.0:
        if compact:
            return f"{seconds:.1f}s"
        return f"{seconds:.2f}s"
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes}m{rest:02d}s"


def _short_nodeid(nodeid: str) -> str:
    """Drop the leading ``tests/`` from a node id."""
    if nodeid.startswith("tests" + os.sep):
        return nodeid[len("tests" + os.sep) :]
    if nodeid.startswith("tests/"):
        return nodeid[len("tests/") :]
    return nodeid


def _noop() -> None:
    """Do nothing; used to silence pytest's final stats line."""
    return None


class Palette:
    """Colour helper that can be disabled by option or environment."""

    def __init__(self, mode: str) -> None:
        if mode == "always":
            self.enabled = True
        elif mode == "never":
            self.enabled = False
        else:
            self.enabled = _stream_is_tty()

    def paint(self, text: object, *styles: str) -> str:
        """Wrap ``text`` in the requested ANSI styles."""
        value = str(text)
        if not self.enabled or not styles:
            return value
        prefix = "".join(
            _CODES[style] for style in styles if style in _CODES
        )
        if not prefix:
            return value
        return f"{prefix}{value}{_CODES['reset']}"


class _NullWriter:
    """Swallow pytest's terminal output while keeping its bookkeeping alive."""

    def __init__(self) -> None:
        self.fullwidth = 80
        self.hasmarkup = False
        self.width_of_current_line = 0

    def write(self, *args: Any, **kwargs: Any) -> None:
        """Discard a write."""

    def write_raw(self, *args: Any, **kwargs: Any) -> None:
        """Discard a raw write."""

    def line(self, *args: Any, **kwargs: Any) -> None:
        """Discard a line."""

    def sep(self, *args: Any, **kwargs: Any) -> None:
        """Discard a separator."""

    def markup(self, text: str, **kwargs: Any) -> str:
        """Return plain text; no markup is applied."""
        return text

    def _highlight(
        self, source: str, lexer: str = "python"
    ) -> str:
        """Return source unchanged; assertion rewriting calls this."""
        return source

    def flush(self) -> None:
        """Discard a flush."""


class LiveDisplay:
    """Render per-test lines and a self-refreshing status line."""

    def __init__(self, palette: Palette) -> None:
        self.palette = palette
        self._lock = threading.RLock()
        self._fd: int | None = None
        self.live = False
        self._status: Callable[[], str] | None = None
        self._status_visible = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame = 0

        try:
            if _stream_is_tty():
                self._fd = os.dup(sys.stdout.fileno())
                self.live = True
        except (AttributeError, OSError, ValueError):
            self._fd = None
            self.live = False

        if self.live:
            self._thread = threading.Thread(
                target=self._spin,
                name="pytest-live-display",
                daemon=True,
            )
            self._thread.start()

    def width(self) -> int:
        """Return a usable terminal width."""
        try:
            size = shutil.get_terminal_size((100, 24))
            return max(40, size.columns)
        except OSError:
            return 100

    def next_frame(self) -> str:
        """Return the next spinner frame."""
        with self._lock:
            frame = _SPINNER[self._frame % len(_SPINNER)]
            self._frame += 1
            return frame

    def set_status(self, status: Callable[[], str] | None) -> None:
        """Install (or remove) the status-line provider."""
        with self._lock:
            self._status = status
            if not self.live:
                return
            if status is None:
                self._clear_status_locked()
            else:
                self._render_status_locked()

    def line(self, text: str = "") -> None:
        """Print a permanent line, redrawing the status line afterwards."""
        with self._lock:
            if self.live and self._status_visible:
                self._write("\r\x1b[2K")
                self._status_visible = False
            self._write(text + "\n")
            if self.live and self._status is not None:
                self._render_status_locked()

    def finish(self) -> None:
        """Stop the refresh thread and restore the terminal."""
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=0.5)
        with self._lock:
            self._clear_status_locked()
            self._status = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        self.live = False

    def _spin(self) -> None:
        while not self._stop.wait(0.08):
            if self._status is not None:
                with self._lock:
                    self._render_status_locked()

    def _write(self, text: str) -> None:
        if not text:
            return
        if self._fd is not None:
            try:
                os.write(self._fd, text.encode("utf-8", "replace"))
                return
            except OSError:
                pass
        sys.stdout.write(text)
        sys.stdout.flush()

    def _render_status_locked(self) -> None:
        if not self.live or self._status is None:
            return
        text = self._status()
        width = self.width()
        if _visible_len(text) > width - 1:
            text = _truncate(_strip_ansi(text), width - 1)
        self._write("\r\x1b[2K" + text)
        self._status_visible = True

    def _clear_status_locked(self) -> None:
        if self._status_visible:
            self._write("\r\x1b[2K")
            self._status_visible = False


class ProgressPlugin:
    """pytest plugin implementing the live runner UI."""

    def __init__(self) -> None:
        self.palette = Palette(os.environ.get("RAG_TEST_COLOR", "auto"))
        self.display = LiveDisplay(self.palette)
        self.total = 0
        self.completed = 0
        self.counts: Counter[str] = Counter()
        self.failures: list[tuple[str, str, Any]] = []
        self.collection_errors: list[Any] = []
        self.started = time.monotonic()
        self.current_nodeid: str | None = None
        self.current_started: float | None = None
        self._phases: dict[str, dict[str, Any]] = {}
        self._finalized: set[str] = set()
        self._state = "starting"
        self._collecting_node = ""
        self._collection_started = time.monotonic()
        self._engine = os.environ.get("RAG_TEST_ENGINE", "pytest")
        self._show_durations = (
            os.environ.get("RAG_TEST_NO_DURATIONS") != "1"
        )
        self._reporter: Any = None
        self._original_tw: Any = None

    @pytest.hookimpl(tryfirst=True)
    def pytest_sessionstart(self, session: Any) -> None:
        """Mute pytest's own output and print the banner."""
        config = session.config
        if getattr(config.option, "tbstyle", None) == "auto":
            config.option.tbstyle = "short"
        reporter = config.pluginmanager.getplugin("terminalreporter")
        if reporter is not None:
            self._reporter = reporter
            self._original_tw = reporter._tw
            reporter._tw = _NullWriter()
            config.option.no_summary = True
            reporter.summary_stats = _noop
        self._print_banner(config)
        self._state = "collecting"
        self._collection_started = time.monotonic()
        self.display.set_status(self._status)

    def pytest_collectreport(self, report: Any) -> None:
        """Remember which file is being collected and any collection error."""
        if report.failed:
            self.collection_errors.append(report)
        elif getattr(report, "nodeid", ""):
            self._collecting_node = report.nodeid
            if self._state == "collecting":
                self.display.set_status(self._status)

    def pytest_collection_finish(self, session: Any) -> None:
        """Switch from collection to the live progress bar."""
        items = list(getattr(session, "items", []))
        self.total = len(items)
        self._state = "running"
        files = {self._item_path(item) for item in items}
        elapsed = time.monotonic() - self._collection_started
        if self.collection_errors:
            message = (
                f"  {_ICONS['error']} "
                f"{len(self.collection_errors)} collection error(s)"
            )
            self.display.line(
                self.palette.paint(message, "bold", "bright_red")
            )
        tests = self.total
        file_count = len(files)
        discovered = (
            f"  Discovered {tests} test{'s' if tests != 1 else ''} "
            f"from {file_count} file{'s' if file_count != 1 else ''} "
            f"in {_format_duration(elapsed)}"
        )
        self.display.line(self.palette.paint(discovered, "dim"))
        self.display.line(
            self.palette.paint(
                "  " + _THIN * min(70, self.display.width() - 4), "gray"
            )
        )
        self.display.set_status(self._status)

    def pytest_runtest_logstart(
        self, nodeid: str, location: Any
    ) -> None:
        """Show which test is currently running."""
        self.current_nodeid = nodeid
        self.current_started = time.monotonic()
        self._state = "running"
        self.display.set_status(self._status)

    def pytest_runtest_logreport(self, report: Any) -> None:
        """Collect the three phases of each test and finalise on teardown."""
        nodeid = getattr(report, "nodeid", "")
        if not nodeid:
            return
        self._phases.setdefault(nodeid, {})[report.when] = report
        if report.when == "teardown":
            self._finalize(nodeid)

    def pytest_runtest_logfinish(
        self, nodeid: str, location: Any
    ) -> None:
        """Finalise a test if no teardown report was emitted."""
        if nodeid in self._phases:
            self._finalize(nodeid)
        if self.current_nodeid == nodeid:
            self.current_nodeid = None
            self.current_started = None
            if self._state != "finished":
                self.display.set_status(self._status)

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(
        self, session: Any, exitstatus: Any
    ) -> None:
        """Print failures and the final summary, then restore the terminal."""
        self._state = "finished"
        self.display.set_status(None)
        for nodeid in list(self._phases):
            self._finalize(nodeid)
        try:
            self._print_failures()
            self._print_summary(exitstatus)
        finally:
            self._restore_terminal()
            self.display.finish()

    def _item_path(self, item: Any) -> str:
        path = getattr(item, "path", None)
        if path is not None:
            return str(path)
        fspath = getattr(item, "fspath", None)
        if fspath is not None:
            return str(fspath)
        return str(getattr(item, "nodeid", "")).split("::")[0]

    def _finalize(self, nodeid: str) -> None:
        if nodeid in self._finalized:
            return
        phases = self._phases.pop(nodeid, None)
        if not phases:
            return
        outcome, report = self._classify(phases)
        duration = sum(
            float(getattr(item, "duration", 0.0) or 0.0)
            for item in phases.values()
        )
        self._finalized.add(nodeid)
        self.completed += 1
        self.counts[outcome] += 1
        if outcome in ("fail", "error"):
            self.failures.append((nodeid, outcome, report))
        self.current_nodeid = None
        self.current_started = None
        reason = self._skip_reason(phases, outcome)
        prefix = ""
        if not self.display.live and self.total:
            prefix = self.palette.paint(
                f"[{self.completed}/{self.total}] ", "dim"
            )
        self.display.line(
            prefix + self._result_line(outcome, nodeid, duration, reason)
        )
        if outcome in ("fail", "error"):
            hint = self._failure_hint(report)
            if hint:
                width = self.display.width() if self.display.live else 0
                if width:
                    hint = _truncate(hint, max(10, width - 8))
                self.display.line(
                    "      " + self.palette.paint(hint, "red")
                )
        if self._state != "finished":
            self.display.set_status(self._status)

    def _classify(
        self, phases: dict[str, Any]
    ) -> tuple[str, Any]:
        setup = phases.get("setup")
        call = phases.get("call")
        teardown = phases.get("teardown")
        for report in (setup, call, teardown):
            if report is not None and report.failed:
                if report.when == "call":
                    return "fail", report
                return "error", report
        for report in (call, setup):
            if report is not None and report.skipped:
                if getattr(report, "wasxfail", None) is not None:
                    return "xfail", report
                return "skip", report
        if call is not None and call.passed:
            if getattr(call, "wasxfail", None) is not None:
                return "xpass", call
            return "pass", call
        if setup is not None and setup.passed:
            return "pass", setup
        fallback = teardown or call or setup
        return "unknown", fallback

    def _skip_reason(
        self, phases: dict[str, Any], outcome: str
    ) -> str:
        if outcome not in ("skip", "xfail"):
            return ""
        report = phases.get("call") or phases.get("setup")
        if report is None:
            return ""
        wasxfail = getattr(report, "wasxfail", None)
        if wasxfail is not None:
            return str(wasxfail).strip()
        longrepr = getattr(report, "longrepr", None)
        if isinstance(longrepr, tuple) and len(longrepr) >= 3:
            return str(longrepr[2]).strip()
        if longrepr:
            return str(longrepr).strip()
        return ""

    def _failure_hint(self, report: Any) -> str:
        longrepr = getattr(report, "longrepr", None)
        crash = getattr(longrepr, "reprcrash", None)
        message = getattr(crash, "message", None)
        if message:
            first = str(message).strip().splitlines()
            if first:
                return first[0]
        text = str(longrepr) if longrepr is not None else ""
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return lines[-1] if lines else ""

    def _count(self, icon: str, value: int, color: str) -> str:
        styles = (color, "bold") if value else ("gray",)
        return self.palette.paint(f"{icon}{value}", *styles)

    def _status(self) -> str:
        palette = self.palette
        width = self.display.width()
        if self._state == "starting":
            return palette.paint("  Starting pytest...", "dim")
        if self._state == "collecting":
            frame = self.display.next_frame()
            head = f"  {frame} "
            body = "Collecting tests"
            node = _short_nodeid(self._collecting_node)
            if node:
                body += f" {_BULLET} {node}"
            body = _truncate(body, max(8, width - len(head) - 1))
            return palette.paint(head, "cyan") + palette.paint(body, "dim")
        if self._state != "running":
            return ""

        counts = self.counts
        npass = counts.get("pass", 0)
        nfail = counts.get("fail", 0) + counts.get("error", 0)
        nskip = counts.get("skip", 0)
        nxfail = counts.get("xfail", 0)
        nxpass = counts.get("xpass", 0)

        total = max(self.total, self.completed, 1)
        ratio = min(1.0, self.completed / total)
        bar_width = 22 if width >= 100 else 16 if width >= 80 else 10
        filled = int(round(bar_width * ratio))
        pct = int(round(100 * ratio))

        counts_plain = (
            f"{_ICONS['pass']}{npass} {_ICONS['fail']}{nfail} "
            f"{_ICONS['skip']}{nskip}"
        )
        counts_line = self._count(_ICONS["pass"], npass, "green")
        counts_line += " " + self._count(
            _ICONS["fail"], nfail, "bright_red"
        )
        counts_line += " " + self._count(
            _ICONS["skip"], nskip, "yellow"
        )
        if nxfail:
            counts_plain += f" {_ICONS['xfail']}{nxfail}"
            counts_line += " " + self._count(
                _ICONS["xfail"], nxfail, "magenta"
            )
        if nxpass:
            counts_plain += f" {_ICONS['xpass']}{nxpass}"
            counts_line += " " + self._count(
                _ICONS["xpass"], nxpass, "bright_yellow"
            )

        bar_plain = _FULL * filled + _EMPTY * (bar_width - filled)
        bar = palette.paint(_FULL * filled, "green")
        bar += palette.paint(_EMPTY * (bar_width - filled), "gray")
        progress_plain = f"{pct:3d}% {self.completed}/{self.total}"
        progress = palette.paint(f"{pct:3d}%", "bold", "white")
        progress += " " + palette.paint(
            f"{self.completed}/{self.total}", "dim"
        )

        if self.current_nodeid is not None:
            frame = self.display.next_frame()
            current_plain = _short_nodeid(self.current_nodeid)
            elapsed = time.monotonic() - (self.current_started or 0.0)
            elapsed_plain = " " + _format_duration(elapsed, compact=True)
        else:
            frame = self.display.next_frame()
            current_plain = "waiting for next test..." if not _UNICODE else (
                "waiting for next test…"
            )
            elapsed_plain = ""

        fixed_plain = (
            "  "
            + counts_plain
            + f"  {_SEP} "
            + bar_plain
            + " "
            + progress_plain
            + f"  {_SEP} "
            + frame
            + " "
        )
        available = width - len(fixed_plain) - len(elapsed_plain) - 1
        current_plain = _truncate(current_plain, max(0, available))
        return (
            "  "
            + counts_line
            + palette.paint(f"  {_SEP} ", "gray")
            + bar
            + " "
            + progress
            + palette.paint(f"  {_SEP} ", "gray")
            + palette.paint(frame + " ", "cyan")
            + palette.paint(current_plain, "white")
            + palette.paint(elapsed_plain, "dim")
        )

    def _result_line(
        self, outcome: str, nodeid: str, duration: float, reason: str
    ) -> str:
        palette = self.palette
        label = (
            f"{_ICONS[outcome]} {_OUTCOME_LABELS[outcome]}"
        )
        padded = label + " " * max(0, 10 - len(label))
        color = _OUTCOME_COLORS[outcome]
        suffix = ""
        if self._show_durations:
            suffix = f" ({_format_duration(duration)})"
        name_text = _short_nodeid(nodeid)
        if reason:
            name_text += f"  {_BULLET} {reason}"
        size = self.display.width() if self.display.live else 0
        if size:
            available = size - len(padded) - len(suffix) - 6
            name_text = _truncate(name_text, max(10, available))
        name_color = color if outcome in ("fail", "error") else "white"
        return (
            "  "
            + palette.paint(padded, "bold", color)
            + " "
            + palette.paint(name_text, name_color)
            + palette.paint(suffix, "dim")
        )

    def _print_banner(self, config: Any) -> None:
        palette = self.palette
        width = min(self.display.width() - 2, 72)
        self.display.line()
        self.display.line(palette.paint("  " + _H_LINE * width, "cyan"))
        self.display.line(
            palette.paint(
                f"  RAG AGAINST THE MACHINE  {_BULLET}  TEST SUITE",
                "bold",
                "white",
            )
        )
        meta = [
            self._engine,
            f"pytest {pytest.__version__}",
            f"Python {platform.python_version()}",
            str(config.rootpath),
        ]
        line = "  " + f"  {_BULLET}  ".join(meta)
        self.display.line(
            palette.paint(_truncate(line, width + 2), "dim")
        )
        self.display.line(palette.paint("  " + _H_LINE * width, "cyan"))
        self.display.line()

    def _print_failures(self) -> None:
        if not self.failures and not self.collection_errors:
            return
        palette = self.palette
        width = min(self.display.width() - 2, 72)
        self.display.line()
        self.display.line(
            palette.paint("  FAILURES", "bold", "bright_red")
        )
        for nodeid, outcome, report in self.failures:
            self.display.line()
            header = (
                f"  {_ICONS[outcome]} {outcome.upper()}  {nodeid}"
            )
            self.display.line(
                palette.paint(header, "bold", "bright_red")
            )
            self.display.line(
                palette.paint("  " + _THIN * width, "red")
            )
            self._print_report(report)
        for report in self.collection_errors:
            self.display.line()
            nodeid = getattr(report, "nodeid", "") or "<collection>"
            header = (
                f"  {_ICONS['error']} COLLECTION ERROR  {nodeid}"
            )
            self.display.line(
                palette.paint(header, "bold", "bright_red")
            )
            self.display.line(
                palette.paint("  " + _THIN * width, "red")
            )
            self._print_report(report)
        self.display.line()

    def _print_report(self, report: Any) -> None:
        palette = self.palette
        longrepr = getattr(report, "longrepr", None)
        text = str(longrepr).rstrip() if longrepr is not None else ""
        if text:
            for line in text.splitlines():
                self.display.line("  " + line)
        sections = getattr(report, "sections", []) or []
        for title, content in sections:
            if not content:
                continue
            self.display.line(
                palette.paint(
                    f"  {_THIN * 2} {title} {_THIN * 2}", "yellow"
                )
            )
            for line in str(content).rstrip().splitlines():
                self.display.line(palette.paint("  " + line, "dim"))

    def _verdict(self, code: int) -> tuple[str, str, str]:
        if self.collection_errors:
            return _ICONS["error"], "COLLECTION FAILED", "bright_red"
        if code == 0:
            return _ICONS["pass"], "ALL TESTS PASSED", "bright_green"
        if code == 5:
            return _ICONS["warn"], "NO TESTS COLLECTED", "yellow"
        if code in (1, 2):
            return _ICONS["fail"], "TESTS FAILED", "bright_red"
        return _ICONS["error"], f"PYTEST EXIT {code}", "bright_red"

    def _print_summary(self, exitstatus: Any) -> None:
        palette = self.palette
        elapsed = time.monotonic() - self.started
        width = min(self.display.width() - 2, 72)
        code = int(exitstatus)
        self.display.line()
        self.display.line(palette.paint("  " + _THICK * width, "cyan"))
        self.display.line(palette.paint("  SUMMARY", "bold", "white"))
        rows = (
            ("pass", "Passed"),
            ("fail", "Failed"),
            ("error", "Errors"),
            ("skip", "Skipped"),
            ("xfail", "Xfailed"),
            ("xpass", "Xpassed"),
        )
        for key, label in rows:
            value = self.counts.get(key, 0)
            if not value and key in ("error", "xpass"):
                continue
            color = _OUTCOME_COLORS[key]
            self.display.line(
                "  "
                + palette.paint(f"{label:<9}", color)
                + " "
                + palette.paint(str(value), "bold", color)
            )
        self.display.line(
            palette.paint(
                f"  {'Total':<9} {self.completed} test(s) "
                f"in {_format_duration(elapsed)}",
                "dim",
            )
        )
        if self.collection_errors:
            self.display.line(
                palette.paint(
                    "  Collection errors: "
                    f"{len(self.collection_errors)}",
                    "bold",
                    "red",
                )
            )
        self.display.line(palette.paint("  " + _THICK * width, "cyan"))
        icon, verdict, color = self._verdict(code)
        self.display.line(
            palette.paint(f"  {icon} {verdict}", "bold", color)
        )
        self.display.line()

    def _restore_terminal(self) -> None:
        reporter = self._reporter
        if reporter is None:
            return
        try:
            if self._original_tw is not None:
                reporter._tw = self._original_tw
                reporter.hasmarkup = self._original_tw.hasmarkup
                reporter._screen_width = self._original_tw.fullwidth
        finally:
            self._reporter = None
            self._original_tw = None


def pytest_configure(config: Any) -> None:
    """Register the plugin instance."""
    plugin = ProgressPlugin()
    config.pluginmanager.register(plugin, "rag-live-progress")
