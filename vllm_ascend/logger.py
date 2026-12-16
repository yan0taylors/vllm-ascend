# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Logging configuration for vLLM-Ascend.

Provides two logging mechanisms:
1. Console: A dedicated handler on the vllm_ascend logger with
   [vllm-ascend] [module] prefix. No modification to vLLM's global
   logging state — safe for upstream tests and multiprocessing.
2. File: A rotating file handler on both vllm and vllm_ascend loggers,
   capturing all logs with Ascend formatting.
"""

import logging
import os
import socket
import sys
from datetime import datetime
from types import MethodType
from typing import Any, cast

from vllm import envs
from vllm.logger import _METHODS_TO_PATCH, _VllmLogger
from vllm.logging_utils import ColoredFormatter, NewLineFormatter

_FORMAT = "%(levelname)s %(asctime)s [%(fileinfo)s:%(lineno)d] %(message)s"
_DATE_FORMAT = "%m-%d %H:%M:%S"

_LOG_DIR = os.path.join(os.path.expanduser("~"), "ascend", "log", "vllm_ascend")
_LOG_MAX_BYTES = 20 * 1024 * 1024


def init_logger_ascend(name: str) -> _VllmLogger:
    """Return a stdlib logger for Ascend / runtime_guard modules.

    Uses ``logging.getLogger`` directly (plus vLLM's once-method patching)
    instead of delegating to ``vllm.logger.init_logger``. The Ascend logging
    framework (UCM) monkey-patches ``vllm.logger.init_logger`` to return a UCM
    logger whose level/format live in a C extension and bypass Python
    ``setLevel``/``Formatter``. Bypassing that patch keeps Ascend loggers on
    the stdlib tree, so they stay controllable via ``setLevel`` and
    ``VLLM_LOGGING_LEVEL``.
    """
    logger = logging.getLogger(name)
    for method_name, method in _METHODS_TO_PATCH.items():
        setattr(logger, method_name, MethodType(method, logger))
    return cast(_VllmLogger, logger)


def _resolve_log_level(level: str) -> int:
    return getattr(logging, str(level).upper(), logging.INFO)


def _normalize_module_logger(entry: str) -> str:
    name = str(entry).strip().strip(".")
    if not name:
        return ""
    if name == "vllm_ascend" or name.startswith("vllm_ascend.") or name.startswith("vllm."):
        return name
    return f"vllm_ascend.{name}"


def _iter_logger_names(prefix: str | None = None) -> list[str]:
    names: list[str] = []
    for name in list(logging.Logger.manager.loggerDict):
        if not isinstance(name, str):
            continue
        if prefix is None:
            names.append(name)
            continue
        if name == prefix or name.startswith(prefix + "."):
            names.append(name)
    return names


def _is_lwd_logger(name: str) -> bool:
    """LWD loggers keep levels chosen by VLLM_LWD_LOG_LEVEL / the file setup."""
    return name == "vllm.lwd" or name.startswith("vllm.lwd.")


def _is_lwd_handler(handler: logging.Handler) -> bool:
    """LWD file handlers carry their own level and must not follow ascend_log."""
    return type(handler).__name__ == "LwdLogFileHandler"


def _set_logger_tree_level(prefix: str, level: int) -> None:
    if not _is_lwd_logger(prefix):
        logging.getLogger(prefix).setLevel(level)
    dotted = prefix + "."
    for name in _iter_logger_names():
        if _is_lwd_logger(name):
            continue
        if name == prefix or name.startswith(dotted):
            logging.getLogger(name).setLevel(level)


def _merge_module_level_overrides(
    debug_modules: list[str] | None,
    module_levels: dict[str, str] | None,
) -> dict[str, str]:
    merged: dict[str, str] = {}
    for entry in debug_modules or ():
        prefix = _normalize_module_logger(entry)
        if prefix:
            merged[prefix] = "DEBUG"
    for raw_name, raw_level in (module_levels or {}).items():
        prefix = _normalize_module_logger(str(raw_name))
        if prefix:
            merged[prefix] = str(raw_level).strip().upper()
    return merged


_last_applied_ascend_log: tuple[str, tuple[str, ...], tuple[tuple[str, str], ...]] | None = None


def apply_ascend_log_level(
    level: str = "INFO",
    debug_modules: list[str] | None = None,
    module_levels: dict[str, str] | None = None,
) -> None:
    """Apply default level and optional per-module overrides for hot-reload / actions."""
    global _last_applied_ascend_log

    if logging.root.manager.disable:
        stuck_at = logging.getLevelName(logging.root.manager.disable)
        logging.disable(logging.NOTSET)
        logging.getLogger("vllm_ascend.logger").warning(
            "[ascend_log] cleared a stuck global logging.disable(%s)",
            stuck_at,
        )

    configure_ascend_logging()
    default_level = _resolve_log_level(level)
    debug_list = list(debug_modules or ())
    overrides = _merge_module_level_overrides(debug_list, module_levels)
    level_key = str(level).upper()
    debug_key = tuple(debug_list)
    modules_key = tuple(sorted(overrides.items()))
    needs_debug = default_level <= logging.DEBUG or any(
        _resolve_log_level(lvl) <= logging.DEBUG for lvl in overrides.values()
    )
    announce = _last_applied_ascend_log != (level_key, debug_key, modules_key)

    logging.root.setLevel(default_level)
    ascend = logging.getLogger("vllm_ascend")
    ascend.setLevel(default_level)
    ascend.propagate = False
    for h in ascend.handlers:
        if h.level > logging.DEBUG:
            h.setLevel(logging.DEBUG)

    vllm_logger = logging.getLogger("vllm")
    vllm_has_lwd_file = any(_is_lwd_handler(h) for h in vllm_logger.handlers)
    if vllm_has_lwd_file:
        # A lower logger level is required for the LWD file handler to still
        # see WARNING records, so lift the other handlers to keep the console
        # at ascend_log's level.
        vllm_logger.setLevel(min(default_level, logging.WARNING))
        for h in vllm_logger.handlers:
            if _is_lwd_handler(h):
                continue
            base_level = getattr(h, "_ascend_base_level", h.level)
            setattr(h, "_ascend_base_level", base_level)
            if default_level > logging.WARNING:
                h.setLevel(max(base_level, default_level))
            elif needs_debug:
                h.setLevel(min(base_level, logging.DEBUG))
            else:
                h.setLevel(base_level)
    else:
        vllm_logger.setLevel(default_level)
    for name in _iter_logger_names("vllm_ascend"):
        logging.getLogger(name).setLevel(default_level)
    for name in _iter_logger_names("vllm"):
        if name != "vllm" and not _is_lwd_logger(name):
            logging.getLogger(name).setLevel(default_level)

    for prefix, level_name in overrides.items():
        _set_logger_tree_level(prefix, _resolve_log_level(level_name))

    if needs_debug:
        for h in logging.root.handlers:
            if h.level > logging.DEBUG:
                h.setLevel(logging.DEBUG)
        for h in vllm_logger.handlers:
            if _is_lwd_handler(h):
                continue
            if h.level > logging.DEBUG:
                h.setLevel(logging.DEBUG)

    _last_applied_ascend_log = (level_key, debug_key, modules_key)
    if announce:
        logging.getLogger("vllm_ascend.logger").info(
            "[ascend_log] applied level=%s debug=%s modules=%s",
            level_key,
            debug_list,
            dict(overrides),
        )


def _use_color() -> bool:
    """Determine if colored output should be used."""
    if envs.NO_COLOR or envs.VLLM_LOGGING_COLOR == "0":
        return False
    if envs.VLLM_LOGGING_COLOR == "1":
        return True
    if envs.VLLM_LOGGING_STREAM == "ext://sys.stdout":
        return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
    elif envs.VLLM_LOGGING_STREAM == "ext://sys.stderr":
        return hasattr(sys.stderr, "isatty") and sys.stderr.isatty()
    return False


def _is_ascend_module(pathname: str) -> bool:
    if not pathname:
        return False
    return "vllm_ascend" in pathname.replace("\\", "/")


def _infer_module_name(pathname: str) -> str:
    """Infer module name from the file path of the log caller."""
    if not pathname:
        return "core"
    parts = pathname.replace("\\", "/").split("/")
    try:
        idx = parts.index("vllm_ascend")
        if idx + 1 >= len(parts):
            return "core"
        item = parts[idx + 1]
        if idx + 2 >= len(parts):
            return item[:-3] if item.endswith(".py") else item
        return item
    except ValueError:
        return "core"


def _format_with_ascend_prefix(self, record, super_format):
    if not _is_ascend_module(record.pathname):
        return super_format(record)
    module = _infer_module_name(record.pathname)
    if record.filename == module + ".py":
        prefix = "[vllm-ascend]"
    else:
        prefix = f"[vllm-ascend] [{module}]"
    orig_msg = record.msg
    orig_args = record.args
    try:
        record.msg = f"{prefix} - {record.getMessage()}"
        record.args = ()
        return super_format(record)
    finally:
        record.msg = orig_msg
        record.args = orig_args


class AscendFormatter(NewLineFormatter):
    """Extends NewLineFormatter with [vllm-ascend] prefix and module name."""

    def format(self, record):
        return _format_with_ascend_prefix(self, record, super().format)


class AscendColoredFormatter(ColoredFormatter):
    """Extends ColoredFormatter with [vllm-ascend] prefix and module name."""

    def format(self, record):
        return _format_with_ascend_prefix(self, record, super().format)


class RotatingAscendFileHandler(logging.FileHandler):
    """FileHandler that rotates log files when they exceed a size limit.

    Naming convention:
        vllm_ascend_{timestamp}_{instance}_{pid}.log          <- first file
        vllm_ascend_{timestamp}_{instance}_{pid}_002.log      <- second file
        vllm_ascend_{timestamp}_{instance}_{pid}_003.log      <- third file

    `instance` identifies the service instance and host, since instances of
    one deployment share a run directory but run in separate containers.
    """

    def __init__(
        self,
        log_dir: str,
        max_bytes: int = _LOG_MAX_BYTES,
        instance_tag: str | None = None,
    ) -> None:
        self._log_dir = log_dir
        self._max_bytes = max_bytes
        self._sequence = 1
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = instance_tag or socket.gethostname()
        self._base_name = f"vllm_ascend_{timestamp}_{tag}_{os.getpid()}"
        log_file = os.path.join(log_dir, f"{self._base_name}.log")
        super().__init__(log_file, encoding="utf-8")

    def emit(self, record) -> None:
        try:
            if self.stream is not None and os.path.isfile(self.baseFilename):
                if os.path.getsize(self.baseFilename) >= self._max_bytes:
                    self._rotate()
        except OSError:
            pass
        super().emit(record)

    def _rotate(self) -> None:
        self.stream.close()
        self.stream = None  # type: ignore[assignment]
        self._sequence += 1
        new_file = os.path.join(self._log_dir, f"{self._base_name}_{self._sequence:03d}.log")
        self.baseFilename = new_file
        self.stream = self._open()


_file_logging_configured = False
_file_handler: logging.Handler | None = None
_file_configured_dir: str | None = None


def _close_file_handler() -> None:
    global _file_handler, _file_logging_configured, _file_configured_dir
    if _file_handler is not None:
        for name in ("vllm", "vllm_ascend"):
            logging.getLogger(name).removeHandler(_file_handler)
        _file_handler.close()
    _file_handler = None
    _file_logging_configured = False
    _file_configured_dir = None


def _setup_file_logging(
    log_dir: str | None = None, instance_tag: str | None = None
) -> None:
    global _file_logging_configured, _file_handler, _file_configured_dir
    target_dir = log_dir or _LOG_DIR
    if _file_logging_configured and _file_configured_dir == target_dir:
        return
    if _file_handler is not None:
        _close_file_handler()
    os.makedirs(target_dir, exist_ok=True)
    file_handler = RotatingAscendFileHandler(target_dir, instance_tag=instance_tag)
    vllm_logger = logging.getLogger("vllm")
    ascend_logger = logging.getLogger("vllm_ascend")
    log_level = logging.INFO
    if vllm_logger.handlers:
        log_level = vllm_logger.handlers[0].level
    file_handler.setLevel(log_level)
    file_handler.setFormatter(AscendFormatter(fmt=_FORMAT, datefmt=_DATE_FORMAT))
    vllm_logger.addHandler(file_handler)
    ascend_logger.addHandler(file_handler)
    _file_handler = file_handler
    _file_configured_dir = target_dir
    _file_logging_configured = True


def _resolve_file_log_dir(lwd_config: Any = None) -> str:
    fallback = _LOG_DIR
    try:
        from vllm_ascend.ascend_config import get_ascend_config

        fallback = get_ascend_config().ascend_log_path
    except Exception:
        pass
    try:
        from vllm.lwd_log_file import lwd_run_directory

        run_dir = lwd_run_directory(lwd_config)
    except Exception:
        run_dir = None
    # All instances of one deployment on a device share the LWD run directory;
    # keep the Ascend file log beside them so logs of a deployment stay together.
    return run_dir or fallback


def _resolve_instance_tag(lwd_config: Any = None) -> str | None:
    try:
        from vllm.lwd_log_file import lwd_instance_tag

        return lwd_instance_tag(lwd_config)
    except Exception:
        return None


def configure_ascend_file_logging(lwd_config: Any = None) -> None:
    _setup_file_logging(
        _resolve_file_log_dir(lwd_config),
        _resolve_instance_tag(lwd_config),
    )


def configure_ascend_logging() -> None:
    """Configure vllm_ascend logger with Ascend formatters.

    Creates a dedicated handler for the vllm_ascend logger namespace,
    avoiding any modification to vLLM's global logging state.
    This approach is safe for upstream tests and multiprocessing.
    """
    ascend_logger = logging.getLogger("vllm_ascend")
    if ascend_logger.handlers:
        return

    # Parse stream parameter
    if envs.VLLM_LOGGING_STREAM == "ext://sys.stdout":
        stream = sys.stdout
    elif envs.VLLM_LOGGING_STREAM == "ext://sys.stderr":
        stream = sys.stderr
    else:
        stream = sys.stderr

    handler = logging.StreamHandler(stream)
    handler.setLevel(envs.VLLM_LOGGING_LEVEL)

    if _use_color():
        handler.setFormatter(AscendColoredFormatter(fmt=_FORMAT, datefmt=_DATE_FORMAT))
    else:
        handler.setFormatter(AscendFormatter(fmt=_FORMAT, datefmt=_DATE_FORMAT))

    ascend_logger.addHandler(handler)
    ascend_logger.setLevel(envs.VLLM_LOGGING_LEVEL)
    ascend_logger.propagate = False
