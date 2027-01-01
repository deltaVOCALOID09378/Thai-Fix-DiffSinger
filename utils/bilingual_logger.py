# -*- coding: utf-8 -*-
# ==============================================================================
# Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
# File Name: bilingual_logger.py
# Location: utils/bilingual_logger.py
# Description: Unified Bilingual (Thai + English) Diagnostic & Alerting Engine
#              Provides structured, source-tagged [TH]/[EN] logs, error codes,
#              and actionable fix hints for rapid debugging across CLI, GUI & Colab.
# ==============================================================================

import inspect
import os
import sys
import traceback
from pathlib import Path
from typing import Optional, TextIO

REPO_ROOT = Path(__file__).resolve().parent.parent

_LEVEL_BADGES = {
    "INFO": "ℹ️ INFO",
    "OK": "✅ OK",
    "SUCCESS": "✅ SUCCESS",
    "WARN": "⚠️ WARN",
    "WARNING": "⚠️ WARN",
    "ERROR": "❌ ERROR",
    "FATAL": "🛑 FATAL",
}


def ensure_utf8_stdio() -> None:
    """Safely configures stdout/stderr to UTF-8 on Windows to avoid Thai mojibake."""
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            try:
                if stream is not None and hasattr(stream, "reconfigure"):
                    stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _infer_caller_source(stack_depth: int = 2) -> str:
    """Returns relative_path:line (function) for the caller frame."""
    frame = inspect.currentframe()
    try:
        for _ in range(stack_depth):
            if frame is None:
                return ""
            frame = frame.f_back
        if frame is None:
            return ""
        filename = frame.f_code.co_filename
        lineno = frame.f_lineno
        func = frame.f_code.co_name
        try:
            rel = Path(filename).resolve().relative_to(REPO_ROOT).as_posix()
        except Exception:
            rel = os.path.basename(filename)
        if func and func != "<module>":
            return f"{rel}:{lineno} ({func})"
        return f"{rel}:{lineno}"
    finally:
        del frame


def format_bilingual(
    th: str,
    en: str,
    *,
    level: str = "INFO",
    code: Optional[str] = None,
    source: Optional[str] = None,
    fix_th: Optional[str] = None,
    fix_en: Optional[str] = None,
    _stack_depth: int = 2,
) -> str:
    """Formats a structured bilingual (Thai + English) diagnostic message."""
    lvl_key = (level or "INFO").upper()
    badge = _LEVEL_BADGES.get(lvl_key, lvl_key)
    resolved_source = source if source is not None else _infer_caller_source(_stack_depth)

    header_parts = [f"[{badge}]"]
    if code:
        header_parts.append(f"[{code}]")
    if resolved_source:
        header_parts.append(f"[{resolved_source}]")
    header = " ".join(header_parts)

    lines = [
        f"{header}",
        f"  [TH] {th}",
        f"  [EN] {en}",
    ]
    if fix_th or fix_en:
        if fix_th:
            lines.append(f"  [แก้ปัญหา / Fix-TH] {fix_th}")
        if fix_en:
            lines.append(f"  [Action   / Fix-EN] {fix_en}")
    return "\n".join(lines)


def format_bilingual_error(
    th: str,
    en: str,
    *,
    code: Optional[str] = None,
    source: Optional[str] = None,
    fix_th: Optional[str] = None,
    fix_en: Optional[str] = None,
) -> str:
    """Formats a bilingual error message suitable for passing to an Exception."""
    return format_bilingual(
        th,
        en,
        level="ERROR",
        code=code,
        source=source,
        fix_th=fix_th,
        fix_en=fix_en,
        _stack_depth=3,
    )


def log_bilingual(
    th: str,
    en: str,
    *,
    level: str = "INFO",
    code: Optional[str] = None,
    source: Optional[str] = None,
    fix_th: Optional[str] = None,
    fix_en: Optional[str] = None,
    stream: Optional[TextIO] = None,
    _stack_depth: int = 3,
) -> str:
    """Prints and returns a structured bilingual diagnostic message."""
    ensure_utf8_stdio()
    msg = format_bilingual(
        th,
        en,
        level=level,
        code=code,
        source=source,
        fix_th=fix_th,
        fix_en=fix_en,
        _stack_depth=_stack_depth,
    )
    target = stream if stream is not None else sys.stdout
    try:
        print(msg, file=target, flush=True)
    except UnicodeEncodeError:
        safe = msg.encode("ascii", errors="replace").decode("ascii")
        print(safe, file=target, flush=True)
    return msg


def log_info(th: str, en: str, *, code: Optional[str] = None, source: Optional[str] = None) -> str:
    return log_bilingual(th, en, level="INFO", code=code, source=source, _stack_depth=4)


def log_ok(th: str, en: str, *, code: Optional[str] = None, source: Optional[str] = None) -> str:
    return log_bilingual(th, en, level="OK", code=code, source=source, _stack_depth=4)


def log_warn(
    th: str,
    en: str,
    *,
    code: Optional[str] = None,
    source: Optional[str] = None,
    fix_th: Optional[str] = None,
    fix_en: Optional[str] = None,
) -> str:
    return log_bilingual(
        th, en, level="WARN", code=code, source=source, fix_th=fix_th, fix_en=fix_en, _stack_depth=4
    )


def log_error(
    th: str,
    en: str,
    *,
    code: Optional[str] = None,
    source: Optional[str] = None,
    fix_th: Optional[str] = None,
    fix_en: Optional[str] = None,
) -> str:
    return log_bilingual(
        th,
        en,
        level="ERROR",
        code=code,
        source=source,
        fix_th=fix_th,
        fix_en=fix_en,
        stream=sys.stderr,
        _stack_depth=4,
    )


def log_exception(
    exc: BaseException,
    th: str,
    en: str,
    *,
    code: Optional[str] = None,
    source: Optional[str] = None,
    fix_th: Optional[str] = None,
    fix_en: Optional[str] = None,
    show_traceback: bool = True,
) -> str:
    """Logs a bilingual error message with exception type/detail and optional traceback."""
    exc_detail = f"{type(exc).__name__}: {exc}"
    msg = log_bilingual(
        f"{th} ({exc_detail})",
        f"{en} ({exc_detail})",
        level="ERROR",
        code=code,
        source=source,
        fix_th=fix_th,
        fix_en=fix_en,
        stream=sys.stderr,
        _stack_depth=4,
    )
    if show_traceback:
        traceback.print_exc()
    return msg
