"""Activity & Segmentation Console drawer (P2#14 migration step 2).

Extracted from app_window.py: the console panel, its status-bar toggle
button, the unread badge, the category color map and every method that
writes to them. The controller follows the migration plan's "pass self
into a controller object" pattern — it holds a reference to the MainWindow
(`win`) for the shared chrome it does not own (main_vsplitter, status_bar,
lbl_status_live_msg, settings persistence) and owns everything else.

MainWindow keeps thin delegates (`log_console`, `toggle_console_panel`,
`_set_console_open`, ...) plus pass-through properties (`txt_console`,
`btn_toggle_console`, ...) so the ~70 `log_console` call sites and the
existing tests are unchanged.
"""
from typing import Optional

from PyQt6.QtWidgets import (
    QFrame, QLabel, QPushButton, QCheckBox, QPlainTextEdit,
    QVBoxLayout, QHBoxLayout, QApplication,
)
from PyQt6.QtCore import Qt

import theme


class ConsoleDrawer:
    def __init__(self, win):
        self.win = win
        self.panel: Optional[QFrame] = None
        self.txt_console: Optional[QPlainTextEdit] = None
        self.chk_autoscroll: Optional[QCheckBox] = None
        self.lbl_console_status: Optional[QLabel] = None
        self.btn_toggle_console: Optional[QPushButton] = None
        self._unread_logs = 0

    # ------------------------------------------------------------------ #
    # Construction (called from MainWindow.init_ui)
    # ------------------------------------------------------------------ #
    def create_panel(self) -> QFrame:
        """Build the console drawer panel; MainWindow adds it to the vsplitter."""
        panel = QFrame()
        panel.setObjectName("consolePanel")
        panel.setStyleSheet("""
            QFrame#consolePanel {
                background-color: #0b0f19;
                border-top: 2px solid #1e293b;
            }
        """)
        v = QVBoxLayout(panel)
        v.setContentsMargins(8, 4, 8, 4)
        v.setSpacing(4)

        # Header toolbar
        h_head = QHBoxLayout()
        h_head.setContentsMargins(4, 2, 4, 2)
        h_head.setSpacing(8)

        lbl_icon = QLabel("📟")
        lbl_icon.setStyleSheet("font-size: 13px; background: transparent;")

        lbl_title = QLabel("Activity & AI Segmentation Console")
        lbl_title.setStyleSheet("font-size: 12px; font-weight: 700; color: #f8fafc; background: transparent;")

        self.lbl_console_status = QLabel("Ready")
        self.lbl_console_status.setStyleSheet("""
            background-color: #1e293b;
            color: #38bdf8;
            border-radius: 3px;
            padding: 2px 6px;
            font-size: 10px;
            font-weight: 600;
        """)

        h_head.addWidget(lbl_icon)
        h_head.addWidget(lbl_title)
        h_head.addWidget(self.lbl_console_status)
        h_head.addStretch()

        btn_copy = QPushButton("Copy")
        btn_copy.setToolTip("Copy entire console log to clipboard")
        btn_copy.setStyleSheet("""
            QPushButton {
                background-color: #1e293b;
                color: #94a3b8;
                border: 1px solid #334155;
                border-radius: 3px;
                padding: 2px 8px;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #334155;
                color: #f8fafc;
            }
        """)
        btn_copy.clicked.connect(self.copy_logs)

        btn_clear = QPushButton("Clear")
        btn_clear.setToolTip("Clear console history")
        btn_clear.setStyleSheet(btn_copy.styleSheet())
        btn_clear.clicked.connect(self.clear_logs)

        self.chk_autoscroll = QCheckBox("Auto-scroll")
        self.chk_autoscroll.setChecked(True)
        self.chk_autoscroll.setStyleSheet(theme.HINT)

        btn_expand = QPushButton("⤢")
        btn_expand.setToolTip("Expand console height")
        btn_expand.setStyleSheet("""
            QPushButton {
                background: transparent;
                color: #94a3b8;
                font-size: 13px;
                font-weight: bold;
                border: none;
                padding: 0 4px;
            }
            QPushButton:hover {
                color: #38bdf8;
            }
        """)
        btn_expand.clicked.connect(self.expand)

        btn_close = QPushButton("✕")
        btn_close.setToolTip("Collapse console panel (drag splitter or click ▲ Console to restore)")
        btn_close.setStyleSheet("""
            QPushButton {
                background: transparent;
                color: #94a3b8;
                font-size: 13px;
                font-weight: bold;
                border: none;
                padding: 0 4px;
            }
            QPushButton:hover {
                color: #ef4444;
            }
        """)
        btn_close.clicked.connect(self.toggle)

        h_head.addWidget(self.chk_autoscroll)
        h_head.addWidget(btn_copy)
        h_head.addWidget(btn_clear)
        h_head.addWidget(btn_expand)
        h_head.addWidget(btn_close)
        v.addLayout(h_head)

        # Log text area
        self.txt_console = QPlainTextEdit()
        self.txt_console.setReadOnly(True)
        self.txt_console.setMaximumBlockCount(2000)
        self.txt_console.setStyleSheet("""
            QPlainTextEdit {
                background-color: #060911;
                color: #e2e8f0;
                border: 1px solid #1e293b;
                border-radius: 4px;
                font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', 'Courier New', monospace;
                font-size: 11px;
                padding: 4px 6px;
            }
        """)
        v.addWidget(self.txt_console)

        self.panel = panel
        return panel

    def attach_status_button(self, status_bar):
        """Create the ▲/▼ Console toggle button and add it to the status bar."""
        self.btn_toggle_console = QPushButton("▲ Console")
        self.btn_toggle_console.setObjectName("btnToggleConsole")
        self.btn_toggle_console.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_console.setToolTip("Show activity & AI segmentation console logs (resizable)")
        self.btn_toggle_console.setStyleSheet("""
            QPushButton#btnToggleConsole {
                background-color: #1e293b;
                color: #38bdf8;
                border: 1px solid #334155;
                border-radius: 4px;
                padding: 2px 10px;
                font-size: 11px;
                font-weight: 700;
            }
            QPushButton#btnToggleConsole:hover {
                background-color: #334155;
                color: #f8fafc;
                border-color: #0284c7;
            }
        """)
        self.btn_toggle_console.clicked.connect(self.toggle)
        status_bar.addWidget(self.btn_toggle_console)

    # ------------------------------------------------------------------ #
    # Behavior
    # ------------------------------------------------------------------ #
    def set_open(self, is_open: bool):
        """Show/hide the drawer and sync the status-bar button + splitter."""
        if self.panel is None:
            return
        self.panel.setVisible(bool(is_open))
        self._unread_logs = 0
        if self.btn_toggle_console is None:
            return
        if is_open:
            self.btn_toggle_console.setText("▼ Hide Console")
            self.btn_toggle_console.setStyleSheet("""
                QPushButton#btnToggleConsole {
                    background-color: #334155;
                    color: #f8fafc;
                    border: 1px solid #64748b;
                    border-radius: 4px;
                    padding: 2px 10px;
                    font-size: 11px;
                    font-weight: 700;
                }
            """)
            vsplitter = getattr(self.win, "main_vsplitter", None)
            if vsplitter is not None:
                sizes = vsplitter.sizes()
                if len(sizes) >= 2 and sizes[1] < 140:
                    total = sum(sizes) or 900
                    vsplitter.setSizes([max(total - 200, 200), 200])
        else:
            self.btn_toggle_console.setText("▲ Console")
            self.btn_toggle_console.setStyleSheet("""
                QPushButton#btnToggleConsole {
                    background-color: #1e293b;
                    color: #38bdf8;
                    border: 1px solid #334155;
                    border-radius: 4px;
                    padding: 2px 10px;
                    font-size: 11px;
                    font-weight: 700;
                }
                QPushButton#btnToggleConsole:hover {
                    background-color: #334155;
                    color: #f8fafc;
                    border-color: #0284c7;
                }
            """)

    def toggle(self):
        """Toggle the drawer; the choice is persisted by the window."""
        if self.panel is None:
            return
        self.set_open(not self.panel.isVisible())
        schedule = getattr(self.win, "_schedule_save_settings", None)
        if schedule is not None:
            schedule()

    def expand(self):
        """Flip the drawer between collapsed and tall (splitter-resizable)."""
        vsplitter = getattr(self.win, "main_vsplitter", None)
        if vsplitter is None:
            return
        sizes = vsplitter.sizes()
        if len(sizes) >= 2:
            total_h = sum(sizes) or 800
            current_h = sizes[1]
            new_h = 320 if current_h < 220 else 140
            vsplitter.setSizes([total_h - new_h, new_h])

    def copy_logs(self):
        if self.txt_console is None:
            return
        QApplication.clipboard().setText(self.txt_console.toPlainText())
        status_bar = getattr(self.win, "status_bar", None)
        if status_bar is not None:
            status_bar.showMessage("Copied console logs to clipboard.", 3000)

    def clear_logs(self):
        if self.txt_console is None:
            return
        self.txt_console.clear()
        if self.lbl_console_status is not None:
            self.lbl_console_status.setText("Ready")
            self.lbl_console_status.setStyleSheet(
                "background-color: #1e293b; color: #94a3b8; border-radius: 3px; "
                "padding: 2px 6px; font-size: 10px; font-weight: 600;")

    # Category → accent color (single source of truth for console styling)
    CATEGORY_COLORS = {
        "FF3D": "#10b981",      # emerald
        "STITCH": "#a855f7",    # purple
        "TILE": "#06b6d4",      # cyan
        "MEM": "#64748b",       # slate
        "MEASURE": "#facc15",   # yellow
        "QUERY": "#38bdf8",     # sky
        "OCTREE": "#0284c7",    # blue
        "RECON": "#f97316",     # orange
        "DB": "#6366f1",        # indigo
        "INDEX": "#3b82f6",     # royal blue
        "AI": "#a855f7",        # purple
        "GPU": "#f59e0b",       # amber
        "EXPORT": "#10b981",    # emerald
        "COMPLETE": "#10b981",  # emerald
        "WARN": "#fbbf24",      # amber
        "ERROR": "#ef4444",     # red
        "SUCCESS": "#10b981",   # emerald
        "SYSTEM": "#94a3b8",    # slate
        "INFO": "#94a3b8",      # slate
    }

    def log_console(self, category: str, message: str, level: str = "info",
                    step: Optional[int] = None, total: Optional[int] = None):
        """Append a formatted entry and update the status pill / live message."""
        from datetime import datetime
        now_str = datetime.now().strftime("%H:%M:%S")

        badge_color = self.CATEGORY_COLORS.get(category.upper(), "#94a3b8")
        step_str = f"[{step}/{total}] " if (step and total) else ""
        line = f"[{now_str}] [{category.upper()}] {step_str}{message}"

        if self.txt_console is not None:
            self.txt_console.appendPlainText(line)
            if self.chk_autoscroll is not None and self.chk_autoscroll.isChecked():
                self.txt_console.verticalScrollBar().setValue(
                    self.txt_console.verticalScrollBar().maximum()
                )

        if self.lbl_console_status is not None:
            short_msg = message if len(message) <= 60 else f"{message[:57]}..."
            self.lbl_console_status.setText(f"{category.upper()}: {step_str}{short_msg}")
            self.lbl_console_status.setStyleSheet(f"""
                background-color: rgba(30, 41, 59, 0.9);
                color: {badge_color};
                border: 1px solid {badge_color};
                border-radius: 3px;
                padding: 2px 6px;
                font-size: 10px;
                font-weight: 600;
            """)

        # Bottom-bar live step message (window-owned widget when present)
        live = getattr(self.win, "lbl_status_live_msg", None)
        if live is not None:
            live.setText(f"<b><span style='color:{badge_color}'>[{category.upper()}]</span></b> {step_str}{message}")
        else:
            status_bar = getattr(self.win, "status_bar", None)
            if status_bar is not None:
                status_bar.showMessage(f"[{category.upper()}] {step_str}{message}", 8000)

        # Unread badge while the drawer is closed
        if self.panel is not None and not self.panel.isVisible():
            if self.btn_toggle_console is not None:
                self._unread_logs += 1
                self.btn_toggle_console.setText(f"▲ Console ({self._unread_logs})")
                self.btn_toggle_console.setStyleSheet("""
                    QPushButton#btnToggleConsole {
                        background-color: #0284c7;
                        color: white;
                        border: 1px solid #38bdf8;
                        border-radius: 4px;
                        padding: 2px 10px;
                        font-size: 11px;
                        font-weight: 700;
                    }
                    QPushButton#btnToggleConsole:hover {
                        background-color: #0369a1;
                    }
                """)

    def on_log_event(self, data: dict):
        """Slot for BridgeSignaler.console_log (queued, thread-safe)."""
        cat = data.get("category", "INFO")
        msg = data.get("msg", "")
        level = data.get("level", "info")
        self.log_console(cat, msg, level=level)