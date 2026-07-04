from pathlib import Path

VENDOR_CHARTJS = Path("src/reporting/vendor/chart.umd.min.js")


def test_chartjs_vendor_present_and_plausible():
    """Le rapport inline ce fichier : un checkout sans lui produirait des rapports cassés."""
    assert VENDOR_CHARTJS.is_file()
    source = VENDOR_CHARTJS.read_text(encoding="utf-8")
    assert len(source) > 100_000          # UMD minifié ~205 Ko
    assert "4.4.1" in source              # version épinglée (= dashboard web)
    assert "</script" not in source       # sinon impossible à inliner dans <script>
