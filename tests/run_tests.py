#!/usr/bin/env python3
"""Run the whole test suite with a live, colourful progress display.

Examples
--------
Run every test with the default engine::

    python tests/run_tests.py

Forward options to pytest::

    python tests/run_tests.py -k bm25 -x
    python tests/run_tests.py tests/test_indexer.py

Force the container-only workflow used by the Makefile::

    python tests/run_tests.py --engine docker --color always

Force colours even when stdout is redirected::

    python tests/run_tests.py --color always > tests.log

The visual layer lives in ``tests/live_progress_plugin.py``.  This launcher
only chooses an interpreter and forwards the remaining arguments to pytest.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
PLUGIN = "tests.live_progress_plugin"
DEFAULT_IMAGE = os.environ.get(
    "RAG_TEST_IMAGE",
    os.environ.get("IMAGE", "rag-against-the-machine:latest"),
)

_RESET = "\033[0m"
_BOLD = "\033[1m"
_RED = "\033[31m"


@dataclass(frozen=True)
class EngineChoice:
    """A selected interpreter or container runtime."""

    kind: str
    python: str | None = None
    image: str | None = None


def _run_capture(
    command: list[str], timeout: float = 20.0
) -> subprocess.CompletedProcess[bytes] | None:
    """Run ``command`` quietly and return its result, or ``None``."""
    try:
        return subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def _python_has_pytest(python: str) -> bool:
    """Return whether ``python`` can import pytest."""
    if not Path(python).exists():
        return False
    result = _run_capture([python, "-c", "import pytest"])
    return result is not None and result.returncode == 0


def _project_venv_python() -> str | None:
    """Return the project's virtualenv interpreter when present."""
    for relative in (".venv/bin/python", ".venv/Scripts/python.exe"):
        candidate = REPO_ROOT / relative
        if candidate.exists():
            return str(candidate)
    return None


def _docker_status(image: str) -> tuple[bool, bool]:
    """Return ``(docker_installed, image_available)``."""
    docker = shutil.which("docker")
    if docker is None:
        return False, False
    result = _run_capture([docker, "image", "inspect", image])
    return True, result is not None and result.returncode == 0


def _use_color(mode: str, stream: Any) -> bool:
    """Resolve an ``auto/always/never`` mode for a stream."""
    if mode == "always":
        return True
    if mode == "never":
        return False
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):
        return False


def _resolve_color(opts: argparse.Namespace) -> str:
    """Normalise the colour option."""
    if opts.no_color:
        return "never"
    if opts.color in ("always", "yes"):
        return "always"
    if opts.color in ("never", "no"):
        return "never"
    return "auto"


def _choose_engine(opts: argparse.Namespace) -> EngineChoice | None:
    """Pick the first usable engine for the requested mode."""
    if opts.python:
        raw = opts.python
        python = shutil.which(raw) or str(Path(raw).expanduser())
        if _python_has_pytest(python):
            return EngineChoice("local", python=python)
        return None

    if opts.engine == "local":
        python = sys.executable
        if _python_has_pytest(python):
            return EngineChoice("local", python=python)
        venv = _project_venv_python()
        if venv is not None and _python_has_pytest(venv):
            return EngineChoice("venv", python=venv)
        return None

    if opts.engine == "docker":
        installed, has_image = _docker_status(opts.image)
        if installed and has_image:
            return EngineChoice("docker", image=opts.image)
        return None

    if opts.engine == "uv":
        if shutil.which("uv") is not None:
            return EngineChoice("uv")
        return None

    if _python_has_pytest(sys.executable):
        return EngineChoice("local", python=sys.executable)
    venv = _project_venv_python()
    if venv is not None and _python_has_pytest(venv):
        return EngineChoice("venv", python=venv)
    installed, has_image = _docker_status(opts.image)
    if installed and has_image:
        return EngineChoice("docker", image=opts.image)
    if shutil.which("uv") is not None:
        return EngineChoice("uv")
    return None


def _pytest_arguments(extra: list[str]) -> list[str]:
    """Build the argument list passed to ``python -m pytest``."""
    forwarded = list(extra)
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    return ["-m", "pytest", "-p", PLUGIN, *forwarded]


def _build_env(
    choice: EngineChoice,
    color_mode: str,
    opts: argparse.Namespace,
) -> dict[str, str]:
    """Build the environment shared by every engine."""
    env = dict(os.environ)
    python_path = [str(REPO_ROOT), str(TESTS_DIR)]
    if env.get("PYTHONPATH"):
        python_path.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(python_path)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["RAG_TEST_ENGINE"] = choice.kind
    env["RAG_TEST_COLOR"] = color_mode
    if opts.no_durations:
        env["RAG_TEST_NO_DURATIONS"] = "1"
    if opts.ascii:
        env["RAG_TEST_ASCII"] = "1"
    return env


def _docker_command(
    choice: EngineChoice,
    pytest_args: list[str],
    color_mode: str,
    opts: argparse.Namespace,
) -> list[str]:
    """Build the ``docker run`` command used by the container workflow."""
    docker = shutil.which("docker") or "docker"
    assert choice.image is not None
    command = [docker, "run", "--rm", "--init"]
    if _use_color("auto", sys.stdout):
        command.append("-t")
    command.extend(
        [
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "PYTHONUNBUFFERED=1",
            "-e",
            "HF_HOME=/cache/huggingface",
            "-e",
            "HF_HUB_DISABLE_TELEMETRY=1",
            "-e",
            "TOKENIZERS_PARALLELISM=false",
            "-e",
            "UV_LINK_MODE=copy",
            "-e",
            "PYTHONPATH=/app:/app/tests",
            "-e",
            f"RAG_TEST_ENGINE={choice.kind}",
            "-e",
            f"RAG_TEST_COLOR={color_mode}",
        ]
    )
    if opts.no_durations:
        command.extend(["-e", "RAG_TEST_NO_DURATIONS=1"])
    if opts.ascii:
        command.extend(["-e", "RAG_TEST_ASCII=1"])

    hf_cache = Path(
        os.environ.get(
            "HF_CACHE", str(Path.home() / ".cache" / "huggingface")
        )
    ).expanduser()
    uv_cache = Path(
        os.environ.get(
            "UV_CACHE", str(Path.home() / ".cache" / "uv")
        )
    ).expanduser()
    for cache in (hf_cache, uv_cache):
        try:
            cache.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    command.extend(
        [
            "-v",
            f"{REPO_ROOT}:/app:z",
            "-v",
            f"{hf_cache}:/cache/huggingface:z",
            "-v",
            f"{uv_cache}:/cache/uv:z",
            "-w",
            "/app",
            choice.image,
            "uv",
            "run",
            "--no-sync",
            "--frozen",
            "python",
            *pytest_args,
        ]
    )
    return command


def _build_command(
    choice: EngineChoice,
    pytest_args: list[str],
    color_mode: str,
    opts: argparse.Namespace,
) -> list[str]:
    """Build the final subprocess command line."""
    if choice.kind == "docker":
        return _docker_command(choice, pytest_args, color_mode, opts)
    if choice.kind == "uv":
        return ["uv", "run", "--frozen", "python", *pytest_args]
    assert choice.python is not None
    return [choice.python, *pytest_args]


def _engine_error(opts: argparse.Namespace) -> str:
    """Explain why no engine was found and how to fix it."""
    lines = ["", "No usable test engine was found.", ""]
    if opts.python:
        lines.append(
            f"  --python {opts.python!r} does not have pytest installed."
        )
    else:
        installed, has_image = _docker_status(opts.image)
        if not installed:
            lines.append("  docker: not installed")
        elif not has_image:
            lines.append(
                f"  docker: image {opts.image} not found"
            )
        else:
            lines.append(
                "  docker: available but not selected by the current mode"
            )
        uv = shutil.which("uv")
        lines.append(f"  uv: {'installed' if uv else 'not installed'}")
        local = _python_has_pytest(sys.executable)
        lines.append(
            f"  local pytest: {'installed' if local else 'not installed'}"
        )
    lines.extend(
        [
            "",
            "Fix one of these:",
            "  make docker-build                      # build the test image",
            "  python tests/run_tests.py --engine docker",
            "  uv sync && uv run python tests/run_tests.py",
            "  python -m pip install pytest           # local interpreter",
        ]
    )
    return "\n".join(lines)


def _print_engines(image: str) -> None:
    """Print the engines detected on this machine."""
    local = sys.executable
    venv = _project_venv_python()
    installed, has_image = _docker_status(image)
    uv = shutil.which("uv")
    local_pytest = "yes" if _python_has_pytest(local) else "no"
    print(f"  local   {local}  (pytest: {local_pytest})")
    if venv is None:
        print("  venv    (not found)")
    else:
        venv_pytest = "yes" if _python_has_pytest(venv) else "no"
        print(f"  venv    {venv}  (pytest: {venv_pytest})")
    print(
        f"  docker  {'yes' if installed else 'no'}  "
        f"(image {image}: {'yes' if has_image else 'no'})"
    )
    print(f"  uv      {uv if uv else 'no'}")


def _build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="run_tests.py",
        description=(
            "Run the whole test suite with live progress, per-test "
            "results and colours."
        ),
        epilog=(
            "Any unrecognised option is forwarded to pytest, for example:\n"
            "  python tests/run_tests.py -k bm25 -x\n"
            "  python tests/run_tests.py tests/test_indexer.py\n"
            "  python tests/run_tests.py --engine docker --color always"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--engine",
        choices=("auto", "local", "uv", "docker"),
        default="auto",
        help="backend used to run pytest (default: auto)",
    )
    parser.add_argument(
        "--python",
        metavar="PATH",
        help="interpreter that must already have pytest installed",
    )
    parser.add_argument(
        "--image",
        default=DEFAULT_IMAGE,
        help=f"Docker image used by --engine docker (default: {DEFAULT_IMAGE})",
    )
    parser.add_argument(
        "--color",
        choices=("auto", "always", "never", "yes", "no"),
        default="auto",
        help="colour mode (default: auto)",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="shortcut for --color never",
    )
    parser.add_argument(
        "--no-durations",
        action="store_true",
        help="hide per-test durations",
    )
    parser.add_argument(
        "--ascii",
        action="store_true",
        help="use ASCII icons instead of Unicode symbols",
    )
    parser.add_argument(
        "--list-engines",
        action="store_true",
        help="show which engines are available and exit",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the launcher."""
    parser = _build_parser()
    opts, extra = parser.parse_known_args(argv)
    color_mode = _resolve_color(opts)

    if opts.list_engines:
        _print_engines(opts.image)
        return 0

    try:
        choice = _choose_engine(opts)
    except OSError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if choice is None:
        message = _engine_error(opts)
        if _use_color(color_mode, sys.stderr):
            message = f"{_BOLD}{_RED}{message}{_RESET}"
        print(message, file=sys.stderr)
        return 2

    pytest_args = _pytest_arguments(extra)
    env = _build_env(choice, color_mode, opts)
    command = _build_command(choice, pytest_args, color_mode, opts)

    try:
        completed = subprocess.run(
            command,
            cwd=str(REPO_ROOT),
            env=env,
            check=False,
        )
    except FileNotFoundError:
        print(
            f"Command not found: {command[0]}",
            file=sys.stderr,
        )
        return 2
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130

    code = completed.returncode
    if code < 0:
        code = 128 - code
    return code


if __name__ == "__main__":
    raise SystemExit(main())
