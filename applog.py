"""Central logging for PotreeEditor.

Replaces ad-hoc ``print()`` diagnostics with leveled, timestamped loggers:

    from applog import get_logger
    log = get_logger(__name__)
    log.info("...")

Optionally forwards records to the app's console drawer (thread-safe: the
caller's callback is responsible for marshalling onto the Qt thread, e.g.
via a queued signal):

    from applog import attach_console_handler, ConsoleForwardHandler
    handler = ConsoleForwardHandler(lambda rec: signaler.console_log.emit(...))
    attach_console_handler(handler)

The ff3d engine's ``##FF3D##`` stdout protocol (inside ``_RUNNER``) is NOT
logging and must never be routed through it.
"""
import logging
import sys

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_DATEFMT = "%H:%M:%S"
_ROOT_NAME = "potreeeditor"


def get_logger(name: str = _ROOT_NAME) -> logging.Logger:
    """Return a logger under the app root with a stdout handler (once)."""
    if name == _ROOT_NAME or name.startswith(_ROOT_NAME + "."):
        full = name
    else:
        full = f"{_ROOT_NAME}.{name}"
    log = logging.getLogger(full)
    if not log.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_FORMAT, _DATEFMT))
        log.addHandler(handler)
        log.setLevel(logging.INFO)
        log.propagate = False
    return log


class ConsoleForwardHandler(logging.Handler):
    """Forwards formatted records to a user callback (thread-safe by contract)."""

    def __init__(self, callback, min_level: int = logging.WARNING):
        super().__init__(level=min_level)
        self._callback = callback
        self.setFormatter(logging.Formatter(_FORMAT, _DATEFMT))

    def emit(self, record: logging.LogRecord):
        try:
            self._callback(record)
        except Exception:
            self.handleError(record)


_attached: list = []


def attach_console_handler(handler: ConsoleForwardHandler) -> None:
    """Attach a forwarding handler to the app root logger (idempotent)."""
    root = logging.getLogger(_ROOT_NAME)
    if handler not in _attached and handler not in root.handlers:
        root.addHandler(handler)
        _attached.append(handler)


def detach_console_handler(handler: ConsoleForwardHandler) -> None:
    root = logging.getLogger(_ROOT_NAME)
    if handler in root.handlers:
        root.removeHandler(handler)
    if handler in _attached:
        _attached.remove(handler)