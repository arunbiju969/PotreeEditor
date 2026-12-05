"""
Integration test for ConversionDialog UI, logging, stats population, and completion signal.
"""
import os
import sys
import tempfile
import shutil
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QEventLoop

from conversion_dialog import ConversionDialog, find_potree_converter

def _converter_or_skip():
    """Converter path or clean skip under both pytest and plain-script runs."""
    bin_path = find_potree_converter()
    if bin_path is not None:
        return bin_path
    msg = ("PotreeConverter not available (tools/ is gitignored; run "
           "setup_potree_converter.sh or set POTREE_CONVERTER)")
    if os.environ.get("POTREEEDITOR_PYTEST"):
        import pytest
        pytest.skip(msg)
    print(f"[SKIP] {msg}")
    return None


def test_conversion_dialog_lifecycle():
    app = QApplication.instance() or QApplication(sys.argv)

    converter_bin = _converter_or_skip()
    if converter_bin is None:
        return

    # Synthetic fixture LAS (replaces the old machine-specific hardcode)
    import laspy
    import numpy as np
    tmp_in = tempfile.mkdtemp(prefix="dialog_in_")
    test_laz = os.path.join(tmp_in, "fixture.las")
    rng = np.random.default_rng(7)
    n = 5_000
    las = laspy.create(point_format=6, file_version="1.4")
    las.x = rng.uniform(0, 30, n)
    las.y = rng.uniform(0, 30, n)
    las.z = rng.uniform(0, 15, n)
    las.intensity = rng.integers(0, 65535, n, dtype=np.uint16)
    las.classification = np.full(n, 5, dtype=np.uint8)
    las.write(test_laz)
    tmp_out = tempfile.mkdtemp(prefix="dialog_test_")

    try:
        dialog = ConversionDialog(
            converter_bin=converter_bin,
            input_las=test_laz,
            out_dir=tmp_out,
            auto_start=False
        )

        # 1. Verify initial UI state
        assert dialog.lbl_badge.text() == "READY"
        assert dialog.btn_open.isEnabled() is False
        assert dialog.btn_cancel.isEnabled() is True
        assert dialog.log_text.toPlainText() == ""

        # 2. Start conversion and wait for completion
        completed_signal = {}
        loop = QEventLoop()

        def on_completed(out_dir, stats):
            completed_signal["out_dir"] = out_dir
            completed_signal["stats"] = stats
            loop.quit()

        dialog.conversion_completed.connect(on_completed)
        dialog.start_conversion()
        loop.exec()

        # 3. Verify final UI state
        assert dialog.lbl_badge.text() == "COMPLETE"
        assert dialog.btn_open.isEnabled() is True
        assert dialog.btn_cancel.isEnabled() is False
        assert len(dialog.log_text.toPlainText()) > 100

        # 4. Verify structured stats populated
        assert dialog.kpi_points.text() != "--"
        assert dialog.kpi_duration.text() != "--"
        assert dialog.kpi_size.text() != "--"
        print(f"[PASS] Dialog points KPI: {dialog.kpi_points.text()}")
        print(f"[PASS] Dialog duration KPI: {dialog.kpi_duration.text()}")
        print(f"[PASS] Dialog rate KPI: {dialog.kpi_rate.text()}")
        print(f"[PASS] Dialog size KPI: {dialog.kpi_size.text()}")

        # 5. Verify signal payload
        assert completed_signal["out_dir"] == tmp_out
        assert "#points" in completed_signal["stats"]

        # 6. Test copy log functionality
        dialog._copy_log()
        clipboard_text = QApplication.clipboard().text()
        assert len(clipboard_text) == len(dialog.log_text.toPlainText())

        print("[PASS] ConversionDialog UI lifecycle and stats verification successful!")
    finally:
        shutil.rmtree(tmp_out, ignore_errors=True)
        shutil.rmtree(tmp_in, ignore_errors=True)

if __name__ == "__main__":
    test_conversion_dialog_lifecycle()
