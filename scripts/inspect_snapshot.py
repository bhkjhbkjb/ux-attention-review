#!/usr/bin/env python3
"""Deterministic pre-scanner and audit validator for ux-attention-review.

Standard library only (Python 3.10+).
Provides three focused commands:
  - scan-html: extracts visible interactive labels, copy counts, AI-jargon candidates
    (strictly flagged as candidates, protecting common technical terms), and inline
    solid-color contrast / small-font candidates.
  - check-session: audits session.jsonl for Frame-0 pre-commit lock, pre-act
    expectation discipline, and action/backtrack budget compliance.
  - check-findings: validates findings.json structure, reproduction classification,
    evidence references, and mandatory synthetic-validity disclaimer.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

# Common legitimate domain terms that must NOT be auto-flagged as opaque jargon.
DOMAIN_TERM_ALLOWLIST = {
    "csv",
    "pdf",
    "json",
    "jsonl",
    "xml",
    "html",
    "sql",
    "api",
    "url",
    "http",
    "https",
    "markdown",
    "md",
    "xlsx",
    "docx",
    "png",
    "jpg",
    "svg",
    "utf-8",
    "ocr",
    "sso",
    "2fa",
    "otp",
    "rbac",
    "sla",
}

# Candidate-only lexicon for opaque coinage, inflated modifiers, and vague CTAs.
# Every hit requires human/agent semantic verification in context.
JARGON_PATTERNS: list[tuple[str, str]] = [
    ("opaque_coinage", r"(感知舱|星港|星河|星云|脉络|脉动|心律核|赋能方案|契约守护|房源雷达|温床)"),
    ("implementation_jargon", r"(向量检索|只读镜像|编排台|管线|orchestration|vector\s+retrieval|pipeline)"),
    ("inflated_modifiers", r"(全域|多维资产|智能中枢|深度赋能|极致体验|一站式闭环|next-gen|supercharged|seamless\s+synergy)"),
    ("vague_action", r"^(推进|继续|开始|确认|一键同步|立即一键同步|go|ok|continue|proceed)$"),
]

HEX_COLOR_RE = re.compile(r"#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})\b")
FONT_SIZE_PX_RE = re.compile(r"font-size\s*:\s*(\d+(?:\.\d+)?)px", re.IGNORECASE)
INLINE_COLOR_RE = re.compile(r"(?:^|;)\s*color\s*:\s*(#[0-9a-fA-F]{3,6})", re.IGNORECASE)
INLINE_BG_RE = re.compile(r"background(?:-color)?\s*:\s*(#[0-9a-fA-F]{3,6})", re.IGNORECASE)
HANZI_RE = re.compile(r"[\u4e00-\u9fff]")
LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")


def _expand_hex(code: str) -> tuple[int, int, int] | None:
    m = HEX_COLOR_RE.fullmatch(code.strip())
    if not m:
        return None
    raw = m.group(1)
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    return int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)


def wcag_contrast_ratio(fg_hex: str, bg_hex: str) -> float | None:
    """Compute WCAG 2.1 relative luminance contrast ratio for opaque hex colors."""
    fg = _expand_hex(fg_hex)
    bg = _expand_hex(bg_hex)
    if fg is None or bg is None:
        return None

    def rel_lum(rgb: tuple[int, int, int]) -> float:
        vals = []
        for c in rgb:
            s = c / 255.0
            vals.append(s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4)
        return 0.2126 * vals[0] + 0.7152 * vals[1] + 0.0722 * vals[2]

    l1, l2 = sorted([rel_lum(fg), rel_lum(bg)], reverse=True)
    return round((l1 + 0.05) / (l2 + 0.05), 2)


class StaticHtmlExtractor(HTMLParser):
    SKIP_TAGS = {"script", "style", "noscript", "svg", "template"}
    INTERACTIVE_TAGS = {"button", "a", "label", "summary", "option"}
    HEADING_TAGS = {"h1", "h2", "h3", "h4"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip_depth = 0
        self.stack: list[tuple[str, dict[str, str], list[str]]] = []
        self.all_text_parts: list[str] = []
        self.interactive_labels: list[dict[str, Any]] = []
        self.headings: list[dict[str, Any]] = []
        self.inline_style_flags: list[dict[str, Any]] = []
        self.has_viewport_meta = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if t == "meta" and attr_map.get("name", "").lower() == "viewport":
            self.has_viewport_meta = True
        if t in self.SKIP_TAGS:
            self.skip_depth += 1
            return
        if self.skip_depth > 0:
            return
        style = attr_map.get("style", "")
        if style:
            self._check_inline_style(t, style)
        if t in {"input", "textarea"}:
            ph = attr_map.get("placeholder", "").strip()
            aria = attr_map.get("aria-label", "").strip()
            if ph or aria:
                self.interactive_labels.append(
                    {"tag": t, "text": ph or aria, "source": "placeholder_or_aria"}
                )
        self.stack.append((t, attr_map, []))

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS:
            self.skip_depth = max(0, self.skip_depth - 1)
            return
        if self.skip_depth > 0 or not self.stack:
            return
        for idx in range(len(self.stack) - 1, -1, -1):
            if self.stack[idx][0] == t:
                tag_name, attr_map, buf = self.stack.pop(idx)
                text = " ".join("".join(buf).split())
                if text:
                    if tag_name in self.INTERACTIVE_TAGS or attr_map.get("role") in {
                        "button",
                        "tab",
                        "link",
                    }:
                        self.interactive_labels.append(
                            {"tag": tag_name, "text": text, "source": "inner_text"}
                        )
                    if tag_name in self.HEADING_TAGS:
                        self.headings.append({"tag": tag_name, "text": text})
                if self.stack and text:
                    self.stack[-1][2].append(" " + text)
                break

    def handle_data(self, data: str) -> None:
        if self.skip_depth > 0:
            return
        clean = " ".join(data.split())
        if not clean:
            return
        self.all_text_parts.append(clean)
        if self.stack:
            self.stack[-1][2].append(" " + clean)

    def _check_inline_style(self, tag: str, style: str) -> None:
        fm = FONT_SIZE_PX_RE.search(style)
        if fm and float(fm.group(1)) < 12.0:
            self.inline_style_flags.append(
                {
                    "tag": tag,
                    "kind": "small_inline_font",
                    "value_px": float(fm.group(1)),
                    "note": "静态内联字号低于 12px，需渲染后确认可读性",
                }
            )
        cm = INLINE_COLOR_RE.search(style)
        bm = INLINE_BG_RE.search(style)
        if cm and bm:
            ratio = wcag_contrast_ratio(cm.group(1), bm.group(1))
            if ratio is not None and ratio < 4.5:
                self.inline_style_flags.append(
                    {
                        "tag": tag,
                        "kind": "low_inline_contrast",
                        "fg": cm.group(1),
                        "bg": bm.group(1),
                        "ratio": ratio,
                        "threshold": 4.5,
                    }
                )


def _scan_jargon_candidates(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for item in items:
        text = item["text"].strip()
        if not text:
            continue
        low = text.lower()
        if low in DOMAIN_TERM_ALLOWLIST:
            continue
        for category, pattern in JARGON_PATTERNS:
            m = re.search(pattern, text, re.IGNORECASE)
            if m:
                key = (category, text)
                if key not in seen:
                    seen.add(key)
                    hits.append(
                        {
                            "category": category,
                            "verbatim_label": text,
                            "matched_token": m.group(0),
                            "tag": item["tag"],
                            "status": "candidate_only_verify_in_context",
                        }
                    )
    return hits


def cmd_scan_html(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"ok": False, "error": f"File not found: {path}"}
    raw = path.read_text(encoding="utf-8", errors="replace")
    parser = StaticHtmlExtractor()
    parser.feed(raw)

    full_text = " ".join(parser.all_text_parts)
    hanzi_count = len(HANZI_RE.findall(full_text))
    latin_word_count = len(LATIN_WORD_RE.findall(full_text))

    label_counts: dict[str, int] = {}
    for item in parser.interactive_labels:
        t = item["text"]
        label_counts[t] = label_counts.get(t, 0) + 1
    duplicate_labels = [
        {"verbatim_label": k, "count": v} for k, v in label_counts.items() if v > 1
    ]

    candidates = _scan_jargon_candidates(parser.interactive_labels + parser.headings)

    return {
        "ok": True,
        "mode": "static_html_prescan",
        "file": str(path),
        "has_viewport_meta": parser.has_viewport_meta,
        "above_fold_metrics": "unknown_requires_rendered_viewport",
        "touch_target_sizes": "unknown_requires_rendered_layout",
        "text_totals": {
            "hanzi_chars": hanzi_count,
            "latin_words": latin_word_count,
            "interactive_label_count": len(parser.interactive_labels),
            "heading_count": len(parser.headings),
        },
        "headings": parser.headings,
        "interactive_labels": parser.interactive_labels,
        "duplicate_interactive_labels": duplicate_labels,
        "jargon_candidates": candidates,
        "inline_style_flags": parser.inline_style_flags,
        "caveat": "静态 HTML 预扫不包含外部 CSS 级联、动态脚本状态或真实渲染遮挡；词条命中仅为待复核候选。",
    }


def cmd_check_session(
    path: Path, max_actions: int | None, max_backtracks: int | None
) -> dict[str, Any]:
    if not path.exists():
        return {"ok": False, "error": f"File not found: {path}"}

    issues: list[str] = []
    events: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        try:
            events.append(json.loads(s))
        except json.JSONDecodeError as exc:
            issues.append(f"Line {line_no}: invalid JSON ({exc.msg})")

    seen_f0 = False
    f0_before_act = True
    pre_acts = 0
    post_acts = 0
    backtracks = 0
    end_reason = None

    for idx, ev in enumerate(events):
        kind = ev.get("kind")
        if kind == "f0_commit":
            seen_f0 = True
            for req in ("purpose", "visible_cue", "first_move", "expected"):
                if not str(ev.get(req, "")).strip():
                    issues.append(f"Event #{idx} f0_commit missing non-empty '{req}'")
        elif kind == "pre_act":
            pre_acts += 1
            if not seen_f0:
                f0_before_act = False
                issues.append(f"Event #{idx} pre_act occurred before f0_commit")
            for req in ("visible_cue", "expected", "before_ref"):
                if not str(ev.get(req, "")).strip():
                    issues.append(f"Event #{idx} pre_act missing '{req}'")
        elif kind == "post_act":
            post_acts += 1
            backtracks = max(backtracks, int(ev.get("backtracks_used", 0) or 0))
        elif kind == "finish":
            end_reason = ev.get("end_reason")

    if not seen_f0:
        issues.append("Missing required f0_commit event (first-frame blind lock)")
    if pre_acts != post_acts:
        issues.append(f"Mismatched pre_act ({pre_acts}) vs post_act ({post_acts})")
    if max_actions is not None and post_acts > max_actions:
        issues.append(f"Action budget exceeded: {post_acts} > {max_actions}")
    if max_backtracks is not None and backtracks > max_backtracks:
        issues.append(f"Backtrack budget exceeded: {backtracks} > {max_backtracks}")
    if not end_reason:
        issues.append("Missing finish event with end_reason")

    return {
        "ok": len(issues) == 0,
        "file": str(path),
        "events_count": len(events),
        "f0_locked_before_act": seen_f0 and f0_before_act,
        "actions_recorded": post_acts,
        "backtracks_recorded": backtracks,
        "end_reason": end_reason,
        "issues": issues,
    }


VALID_MODES = {"interactive", "static_only", "single_session"}
VALID_IMPACTS = {"blocker", "backtrack", "hesitation"}
VALID_REPRO = {"reproduced", "pending", "tool_or_data", "preference"}


def cmd_check_findings(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"ok": False, "error": f"File not found: {path}"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {"ok": False, "error": f"Invalid JSON: {exc}"}

    issues: list[str] = []
    mode = data.get("mode")
    if mode not in VALID_MODES:
        issues.append(f"Invalid mode '{mode}', expected one of {sorted(VALID_MODES)}")

    disclaimer = str(data.get("validity_disclaimer", "")).strip()
    if len(disclaimer) < 12:
        issues.append("Missing or too-short validity_disclaimer")

    findings = data.get("findings")
    if not isinstance(findings, list):
        issues.append("'findings' must be a list")
        findings = []

    if len(findings) > 3:
        issues.append(f"Core findings exceed cap of 3 ({len(findings)} reported)")

    for i, item in enumerate(findings):
        if not isinstance(item, dict):
            issues.append(f"Finding #{i} must be an object")
            continue
        for req in ("id", "impact", "repro_status", "observed", "minimal_fix"):
            if not str(item.get(req, "")).strip():
                issues.append(f"Finding #{i} missing required '{req}'")
        if item.get("impact") not in VALID_IMPACTS:
            issues.append(f"Finding #{i} invalid impact '{item.get('impact')}'")
        if item.get("repro_status") not in VALID_REPRO:
            issues.append(f"Finding #{i} invalid repro_status '{item.get('repro_status')}'")
        ev = item.get("evidence_refs")
        if not isinstance(ev, list) or not ev:
            issues.append(f"Finding #{i} must include non-empty evidence_refs")

    if not isinstance(data.get("open_human_questions"), list) or not data.get("open_human_questions"):
        issues.append("Include at least one item in open_human_questions")

    round_num = data.get("round")
    round_cap = data.get("round_cap")
    if round_cap is not None:
        if not isinstance(round_cap, int) or isinstance(round_cap, bool) or not (1 <= round_cap <= 4):
            issues.append(f"Invalid round_cap '{round_cap}', expected integer 1..4")
    if round_num is not None:
        if not isinstance(round_num, int) or isinstance(round_num, bool) or round_num < 1:
            issues.append(f"Invalid round '{round_num}', expected positive integer")
        elif isinstance(round_cap, int) and not isinstance(round_cap, bool) and round_num > round_cap:
            issues.append(f"Round exceeded cap: {round_num} > {round_cap}")

    rubric = data.get("rubric_score")
    if rubric is not None:
        if not isinstance(rubric, dict):
            issues.append("'rubric_score' must be an object")
        else:
            dims = ("single_focus", "deweight_breathing", "task_disclosure", "signal_honesty")
            for dim in dims:
                val = rubric.get(dim)
                if val is None or val == "untested":
                    continue
                if not isinstance(val, int) or isinstance(val, bool) or not (0 <= val <= 2):
                    issues.append(f"Invalid rubric_score.{dim} '{val}', expected 0..2 or 'untested'")

    return {
        "ok": len(issues) == 0,
        "file": str(path),
        "mode": mode,
        "findings_count": len(findings),
        "issues": issues,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Deterministic UX review pre-scanner and validator.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_html = sub.add_parser("scan-html", help="Pre-scan static HTML labels and copy candidates")
    p_html.add_argument("html_file", type=Path)
    p_html.add_argument("--json", action="store_true")

    p_sess = sub.add_parser("check-session", help="Validate session.jsonl blind protocol compliance")
    p_sess.add_argument("session_file", type=Path)
    p_sess.add_argument("--max-actions", type=int, default=None)
    p_sess.add_argument("--max-backtracks", type=int, default=None)
    p_sess.add_argument("--json", action="store_true")

    p_find = sub.add_parser("check-findings", help="Validate findings.json schema and boundaries")
    p_find.add_argument("findings_file", type=Path)
    p_find.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "scan-html":
        res = cmd_scan_html(args.html_file)
    elif args.cmd == "check-session":
        res = cmd_check_session(args.session_file, args.max_actions, args.max_backtracks)
    else:
        res = cmd_check_findings(args.findings_file)

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        status = "PASS" if res.get("ok") else "FAIL"
        print(f"[{status}] {args.cmd}: {res.get('file', '')}")
        for issue in res.get("issues", []):
            print(f" - {issue}")
        if res.get("error"):
            print(f" - {res['error']}")

    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
