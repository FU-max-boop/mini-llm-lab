#!/usr/bin/env python3
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
AUDIT_JSON = RESULTS_DIR / "family_b_claim_audit.json"
AUDIT_MD = RESULTS_DIR / "family_b_claim_audit.md"


@dataclass(frozen=True)
class Claim:
    name: str
    artifact: str
    path: tuple[str, ...]
    expected: float
    tolerance: float = 1e-9
    required: bool = True


CORE_CLAIMS = [
    Claim(
        "Stage 1 visibility: 0 clues accuracy",
        "family_b_context_visibility_ladder_probe_stage1.json",
        ("summary", "no_clue_visible", "accuracy", "mean"),
        0.015625,
    ),
    Claim(
        "Stage 1 visibility: 1 clue accuracy",
        "family_b_context_visibility_ladder_probe_stage1.json",
        ("summary", "one_clue_visible", "accuracy", "mean"),
        0.5,
    ),
    Claim(
        "Stage 1 visibility: 2 clues accuracy",
        "family_b_context_visibility_ladder_probe_stage1.json",
        ("summary", "two_clues_visible", "accuracy", "mean"),
        0.9796875,
    ),
    Claim(
        "Stage 1 shortcut: 1 clue shortcut failure",
        "family_b_single_clue_shortcut_diagnostic_stage1.json",
        ("summary", "one_clue_visible", "shortcut_failure_rate", "mean"),
        1.0,
    ),
    Claim(
        "Stage 1 shortcut: 2 clues shortcut failure",
        "family_b_single_clue_shortcut_diagnostic_stage1.json",
        ("summary", "two_clues_visible", "shortcut_failure_rate", "mean"),
        0.040625,
    ),
    Claim(
        "Stage 1 shortcut: 2 clues correct separation",
        "family_b_single_clue_shortcut_diagnostic_stage1.json",
        ("summary", "two_clues_visible", "correct_separation_rate", "mean"),
        0.959375,
    ),
    Claim(
        "Head grid: 2 heads at full visibility",
        "family_b_head_visibility_grid_probe_stage1.json",
        ("summary", "seq_len_5", "variation_accuracy", "mean"),
        0.9796875,
    ),
    Claim(
        "Depth grid: 2 layers at full visibility",
        "family_b_depth_visibility_grid_probe_stage1.json",
        ("summary", "seq_len_5", "variation_accuracy", "mean"),
        0.9796875,
    ),
    Claim(
        "Bridge shortcut: classic 1 clue accuracy",
        "family_b_bridge_shortcut_probe.json",
        ("summary", "classic", "one_clue_visible", "accuracy", "mean"),
        0.5,
    ),
    Claim(
        "Bridge shortcut: classic 2 clues accuracy",
        "family_b_bridge_shortcut_probe.json",
        ("summary", "classic", "two_clues_visible", "accuracy", "mean"),
        0.9796875,
    ),
    Claim(
        "Bridge shortcut: modern 1 clue accuracy",
        "family_b_bridge_shortcut_probe.json",
        ("summary", "modern_bridge", "one_clue_visible", "accuracy", "mean"),
        0.5,
    ),
    Claim(
        "Bridge shortcut: modern 2 clues accuracy",
        "family_b_bridge_shortcut_probe.json",
        ("summary", "modern_bridge", "two_clues_visible", "accuracy", "mean"),
        1.0,
    ),
    Claim(
        "Bridge shortcut: modern 2 clues shortcut failure",
        "family_b_bridge_shortcut_probe.json",
        ("summary", "modern_bridge", "two_clues_visible", "shortcut_failure_rate", "mean"),
        0.0,
    ),
]


BRIDGE_VISIBILITY_CLAIMS = [
    Claim(
        "Bridge visibility: classic 0 clues accuracy",
        "family_b_bridge_visibility_probe.json",
        ("summary", "classic", "no_clue_visible", "accuracy", "mean"),
        0.015625,
        required=False,
    ),
    Claim(
        "Bridge visibility: classic 1 clue accuracy",
        "family_b_bridge_visibility_probe.json",
        ("summary", "classic", "one_clue_visible", "accuracy", "mean"),
        0.5,
        required=False,
    ),
    Claim(
        "Bridge visibility: classic 2 clues accuracy",
        "family_b_bridge_visibility_probe.json",
        ("summary", "classic", "two_clues_visible", "accuracy", "mean"),
        0.9796875,
        required=False,
    ),
    Claim(
        "Bridge visibility: modern 0 clues accuracy",
        "family_b_bridge_visibility_probe.json",
        ("summary", "modern_bridge", "no_clue_visible", "accuracy", "mean"),
        0.015625,
        required=False,
    ),
    Claim(
        "Bridge visibility: modern 1 clue accuracy",
        "family_b_bridge_visibility_probe.json",
        ("summary", "modern_bridge", "one_clue_visible", "accuracy", "mean"),
        0.5,
        required=False,
    ),
    Claim(
        "Bridge visibility: modern 2 clues accuracy",
        "family_b_bridge_visibility_probe.json",
        ("summary", "modern_bridge", "two_clues_visible", "accuracy", "mean"),
        1.0,
        required=False,
    ),
]


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def get_path(payload: dict[str, Any], path: tuple[str, ...]) -> Any:
    value: Any = payload
    for key in path:
        value = value[key]
    return value


def audit_claim(claim: Claim, artifacts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    artifact = artifacts.get(claim.artifact)
    if artifact is None:
        return {
            "name": claim.name,
            "artifact": claim.artifact,
            "path": ".".join(claim.path),
            "expected": claim.expected,
            "actual": None,
            "status": "FAIL" if claim.required else "WARN",
            "message": "artifact is missing",
        }
    try:
        actual = float(get_path(artifact, claim.path))
    except (KeyError, TypeError, ValueError) as exc:
        return {
            "name": claim.name,
            "artifact": claim.artifact,
            "path": ".".join(claim.path),
            "expected": claim.expected,
            "actual": None,
            "status": "FAIL" if claim.required else "WARN",
            "message": f"path is missing or non-numeric: {exc}",
        }
    status = "PASS" if math.isclose(actual, claim.expected, abs_tol=claim.tolerance) else "FAIL"
    if status == "FAIL" and not claim.required:
        status = "WARN"
    return {
        "name": claim.name,
        "artifact": claim.artifact,
        "path": ".".join(claim.path),
        "expected": claim.expected,
        "actual": actual,
        "status": status,
        "message": "",
    }


def bridge_visibility_scope_note(
    artifacts: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    bridge = artifacts.get("family_b_bridge_visibility_probe.json")
    if not bridge:
        return {
            "status": "WARN",
            "message": "family_b_bridge_visibility_probe.json is missing.",
        }
    config = bridge.get("config", {})
    variants = config.get("variants", [])
    seeds = config.get("seeds", [])
    if "modern_bridge" in variants and "classic" in variants and len(seeds) >= 5:
        return None
    return {
        "status": "WARN",
        "message": (
            "The bridge visibility artifact is not the full default bridge run. "
            f"variants={variants}, seeds={seeds}, max_epochs={config.get('max_epochs')}. "
            "Use bridge-shortcut claims as the main bridge evidence until the full "
            "visibility artifact is regenerated."
        ),
    }


def format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.9f}".rstrip("0").rstrip(".")
    return str(value)


def write_reports(payload: dict[str, Any]) -> None:
    AUDIT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Family B Public Claim Audit",
        "",
        "This report is generated by `python3 scripts/audit_public_claims.py`.",
        "It checks that the public result-card claims are backed by JSON artifacts.",
        "",
        f"Overall status: `{payload['overall_status']}`",
        "",
        "## Required Claims",
        "",
        "| Status | Claim | Artifact | Expected | Actual |",
        "|---|---|---|---:|---:|",
    ]
    for row in payload["required_claims"]:
        lines.append(
            "| {status} | {name} | `{artifact}` | `{expected}` | `{actual}` |".format(
                status=row["status"],
                name=row["name"],
                artifact=row["artifact"],
                expected=format_value(row["expected"]),
                actual=format_value(row["actual"]),
            )
        )

    lines.extend(
        [
            "",
            "## Bridge Visibility Claims",
            "",
            "These checks are scoped separately because the visibility artifact may be a full run or a smoke run.",
            "",
            "| Status | Claim | Artifact | Expected | Actual |",
            "|---|---|---|---:|---:|",
        ]
    )
    for row in payload["bridge_visibility_claims"]:
        lines.append(
            "| {status} | {name} | `{artifact}` | `{expected}` | `{actual}` |".format(
                status=row["status"],
                name=row["name"],
                artifact=row["artifact"],
                expected=format_value(row["expected"]),
                actual=format_value(row["actual"]),
            )
        )

    if payload["scope_notes"]:
        lines.extend(["", "## Scope Notes", ""])
        for note in payload["scope_notes"]:
            lines.append(f"- `{note['status']}`: {note['message']}")

    lines.append("")
    AUDIT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    artifact_names = sorted(
        {claim.artifact for claim in CORE_CLAIMS + BRIDGE_VISIBILITY_CLAIMS}
    )
    artifacts = {
        name: load_json(RESULTS_DIR / name)
        for name in artifact_names
        if (RESULTS_DIR / name).exists()
    }

    required_claims = [audit_claim(claim, artifacts) for claim in CORE_CLAIMS]
    bridge_visibility_claims = [
        audit_claim(claim, artifacts) for claim in BRIDGE_VISIBILITY_CLAIMS
    ]
    scope_notes = []
    note = bridge_visibility_scope_note(artifacts)
    if note is not None:
        scope_notes.append(note)

    has_required_failure = any(row["status"] == "FAIL" for row in required_claims)
    has_warning = (
        any(row["status"] == "WARN" for row in bridge_visibility_claims)
        or any(note["status"] == "WARN" for note in scope_notes)
    )
    overall_status = "FAIL" if has_required_failure else ("WARN" if has_warning else "PASS")

    payload = {
        "overall_status": overall_status,
        "required_claims": required_claims,
        "bridge_visibility_claims": bridge_visibility_claims,
        "scope_notes": scope_notes,
    }
    write_reports(payload)
    print(f"overall_status = {overall_status}")
    print(f"wrote {AUDIT_JSON.relative_to(ROOT)}")
    print(f"wrote {AUDIT_MD.relative_to(ROOT)}")
    if has_required_failure:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
