import json
import tempfile
import unittest
from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import inspect_snapshot as mod


class TestInspectSnapshot(unittest.TestCase):
    def test_wcag_contrast_ratio_known_pairs(self) -> None:
        self.assertEqual(mod.wcag_contrast_ratio("#000000", "#ffffff"), 21.0)
        self.assertEqual(mod.wcag_contrast_ratio("#ffffff", "#ffffff"), 1.0)
        # #94a3b8 on #ffffff is below WCAG AA 4.5:1
        low = mod.wcag_contrast_ratio("#94a3b8", "#ffffff")
        self.assertIsNotNone(low)
        assert low is not None
        self.assertLess(low, 4.5)

    def test_scan_html_protects_domain_terms_and_flags_candidates(self) -> None:
        html = """<!doctype html><html><head><meta name="viewport" content="width=device-width"></head>
        <body>
          <h1>全域智能财务中枢</h1>
          <button>CSV</button>
          <button>全景感知舱</button>
          <button>推进</button>
          <button>推进</button>
          <span style="color:#94a3b8;background:#ffffff;font-size:10px">次要说明</span>
        </body></html>"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.html"
            p.write_text(html, encoding="utf-8")
            res = mod.cmd_scan_html(p)

        self.assertTrue(res["ok"])
        self.assertTrue(res["has_viewport_meta"])
        self.assertEqual(res["above_fold_metrics"], "unknown_requires_rendered_viewport")
        flagged_labels = {c["verbatim_label"] for c in res["jargon_candidates"]}
        self.assertIn("全景感知舱", flagged_labels)
        self.assertIn("推进", flagged_labels)
        self.assertIn("全域智能财务中枢", flagged_labels)
        self.assertNotIn("CSV", flagged_labels)
        dup = {d["verbatim_label"]: d["count"] for d in res["duplicate_interactive_labels"]}
        self.assertEqual(dup.get("推进"), 2)
        flag_kinds = {f["kind"] for f in res["inline_style_flags"]}
        self.assertIn("small_inline_font", flag_kinds)
        self.assertIn("low_inline_contrast", flag_kinds)

    def test_check_session_enforces_f0_and_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            good = Path(td) / "good.jsonl"
            good.write_text(
                "\n".join(
                    [
                        json.dumps({"kind": "init", "frame": "f00.png"}),
                        json.dumps(
                            {
                                "kind": "f0_commit",
                                "purpose": "账单管理",
                                "visible_cue": "顶部按钮",
                                "first_move": "点账单",
                                "expected": "看到列表",
                            }
                        ),
                        json.dumps(
                            {
                                "kind": "pre_act",
                                "action_id": "a01",
                                "before_ref": "f00.png",
                                "visible_cue": "账单",
                                "expected": "切换表格",
                            }
                        ),
                        json.dumps(
                            {
                                "kind": "post_act",
                                "action_id": "a01",
                                "after_ref": "a01.png",
                                "actions_used": 1,
                                "backtracks_used": 0,
                            }
                        ),
                        json.dumps({"kind": "finish", "end_reason": "completed"}),
                    ]
                ),
                encoding="utf-8",
            )
            r_good = mod.cmd_check_session(good, max_actions=5, max_backtracks=1)
            self.assertTrue(r_good["ok"])

            bad = Path(td) / "bad.jsonl"
            bad.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "kind": "pre_act",
                                "action_id": "a01",
                                "before_ref": "f00.png",
                                "visible_cue": "按钮",
                                "expected": "跳转",
                            }
                        ),
                        json.dumps(
                            {
                                "kind": "post_act",
                                "action_id": "a01",
                                "after_ref": "a01.png",
                                "actions_used": 1,
                                "backtracks_used": 2,
                            }
                        ),
                    ]
                ),
                encoding="utf-8",
            )
            r_bad = mod.cmd_check_session(bad, max_actions=1, max_backtracks=1)
            self.assertFalse(r_bad["ok"])
            joined = " ".join(r_bad["issues"])
            self.assertIn("before f0_commit", joined)
            self.assertIn("Backtrack budget exceeded", joined)

    def test_check_findings_enforces_cap_and_disclaimer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "findings.json"
            payload = {
                "mode": "static_only",
                "validity_disclaimer": "合成静态走查仅作初筛，不替代真人眼动或点击测试。",
                "findings": [
                    {
                        "id": "F01",
                        "impact": "hesitation",
                        "repro_status": "pending",
                        "observed": "顶部促销条视觉权重高于内容卡",
                        "evidence_refs": ["landing.png"],
                        "minimal_fix": "降低促销条饱和度并突出首卡标题",
                    }
                ],
                "open_human_questions": ["需在真机验证首屏点击落点"],
            }
            p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            self.assertTrue(mod.cmd_check_findings(p)["ok"])

            payload["validity_disclaimer"] = ""
            p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            self.assertFalse(mod.cmd_check_findings(p)["ok"])

    def test_check_findings_enforces_round_cap_and_rubric_score(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "findings_v3.json"
            payload = {
                "mode": "static_only",
                "round": 2,
                "round_cap": 2,
                "rubric_score": {
                    "single_focus": 2,
                    "deweight_breathing": 2,
                    "task_disclosure": "untested",
                    "signal_honesty": 2,
                    "scored": 6,
                    "denominator": 6,
                },
                "validity_disclaimer": "合成静态走查仅作初筛，不替代真人眼动或点击测试。",
                "findings": [],
                "open_human_questions": ["需在真机确认单手可达性"],
            }
            p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            self.assertTrue(mod.cmd_check_findings(p)["ok"])

            payload["round_cap"] = 6
            payload["rubric_score"]["single_focus"] = 3
            p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            res = mod.cmd_check_findings(p)
            self.assertFalse(res["ok"])
            joined = " ".join(res["issues"])
            self.assertIn("round_cap", joined)
            self.assertIn("single_focus", joined)


if __name__ == "__main__":
    unittest.main()
