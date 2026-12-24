"""Keep the site's offline wheel checks aligned with the documented commands."""

import gzip
import re
import unittest

from scripts.tests import ROOT


class WorkloadGuide(unittest.TestCase):
    def test_static_choices(self):
        template = (ROOT / "site/templates/partials/workloads.html").read_text()
        commands = re.findall(r"<code>(python -m nuvec[^<]*)</code>", template)
        expected = []
        for work, label in (
            ("matmul", "FP32 matmul"),
            ("packed", "packed 4-bit product"),
            ("bf16", "BF16 cast"),
        ):
            suffix = "" if work == "matmul" else f" --workload {work}"
            for device in ("cpu", "metal"):
                expected.append(f"python -m nuvec --check {device}{suffix}")
                self.assertIn(f"{device} {label} passed", template)
                self.assertEqual(template.count(f'data-answer="{work}-{device}"'), 1)
        expected.append("python -m nuvec --check cuda")
        self.assertEqual(commands, expected)
        for key in ("cuda", "unknown"):
            self.assertEqual(template.count(f'data-answer="{key}"'), 1)
        self.assertIn("nuvec[bf16]", template)
        self.assertIn('role="status"', template)
        self.assertNotIn("Whisper", template)

    def test_guide_script(self):
        script = (ROOT / "site/static/workloads.js").read_bytes()
        self.assertLess(len(gzip.compress(script)), 4096)
        for unsafe in (b"innerHTML", b"eval(", b"fetch("):
            self.assertNotIn(unsafe, script)
