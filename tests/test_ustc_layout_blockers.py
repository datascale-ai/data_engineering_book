from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import audit_ustc_latex_layout_blockers as audit


class UstcLayoutBlockersTest(unittest.TestCase):
    def test_keepaspectratio_image_is_not_reported_as_fixed_height_risk(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            chapters = Path(tmpdir)
            (chapters / "chapter.tex").write_text(
                r"\includegraphics[width=\linewidth,height=0.55\textheight,keepaspectratio]{images/a.png}",
                encoding="utf-8",
            )
            with mock.patch.object(audit, "CHAPTERS", chapters):
                findings = audit.audit_tex_sources()

        self.assertNotIn("图片高度固定风险", [item.issue_type for item in findings])

    def test_repeated_xelatex_pass_warnings_are_deduplicated(self):
        warning = "Overfull \\hbox (12.5pt too wide) in paragraph at lines 10--10\n"
        with tempfile.TemporaryDirectory() as tmpdir:
            log = Path(tmpdir) / "build.log"
            log.write_text(warning * 3, encoding="utf-8")
            with mock.patch.object(audit, "LOG", log):
                findings = audit.audit_log()

        self.assertEqual(len(findings), 1)


if __name__ == "__main__":
    unittest.main()
