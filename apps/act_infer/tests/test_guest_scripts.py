#!/usr/bin/env python3
"""板端 guest 脚本纯 ASCII 门禁测试（busybox ash 无 LANG 约束）。"""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GUEST_SCRIPTS = [
    ROOT / "scripts" / "guest" / "run_guest.sh",
    ROOT / "scripts" / "guest" / "act_golden.sh",
]


class GuestScriptsTest(unittest.TestCase):
    def test_guest_scripts_are_pure_ascii(self):
        for path in GUEST_SCRIPTS:
            with self.subTest(path=path.name):
                data = path.read_bytes()
                bad = [i for i, b in enumerate(data) if b > 127]
                self.assertEqual(
                    bad, [], f"{path} 含 {len(bad)} 个非 ASCII 字节，"
                    f"首个偏移 {bad[0] if bad else '-'}")


if __name__ == "__main__":
    unittest.main()
