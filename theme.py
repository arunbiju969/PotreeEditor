"""Shared UI style fragments for the PyQt6 shell.

The monolith had 148 inline ``setStyleSheet`` calls with heavily duplicated
literals (the same hint/button styles repeated 26x/12x/...). The most
repeated fragments live here as named constants so a palette change is a
one-file edit; one-off complex styles stay inline at their call site.
"""

# --- palette (slate dark theme) -------------------------------------------------
BG_PANEL = "#1e293b"
BG_CARD = "#0f172a"
FG_PRIMARY = "#e2e8f0"
FG_HINT = "#94a3b8"
ACCENT = "#38bdf8"

# --- repeated style fragments ---------------------------------------------------
#: muted helper text (was repeated 26x inline)
HINT = "color: #94a3b8; font-size: 11px;"
#: standard ribbon/panel button
BTN = "padding: 5px 10px; font-size: 11px;"
#: compact button (tab row, chip)
BTN_TIGHT = "font-size: 11px; padding: 3px 6px;"
#: emphasized action button
BTN_PRIMARY = "padding: 5px 10px; font-size: 11px; font-weight: 600;"
#: wide emphasized button
BTN_WIDE = "padding: 6px 10px; font-size: 11px; font-weight: 700;"
#: primary text
TEXT = "font-size: 11px; color: #e2e8f0;"
#: emphasized primary text
TEXT_BOLD = "color: #e2e8f0; font-size: 11px; font-weight: 600;"
