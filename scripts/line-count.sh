#!/usr/bin/env bash
# scripts/line-count.sh
# Deterministic budget accounting method for FrankenThreeD (Plan §17.2 / AGENTS.md).
# Tracks line counts honestly across distinct categories and crates:
# - New Rust Source (crates/*/src) & per-crate totals
# - New Rust Tests (crates/*/tests, *_test.rs)
# - New JS/TS Production (tools/ excluding tests & upstream) vs JS/TS Tests (tools + tests/unit + tests/e2e)
# - Authored WGSL (.wgsl files)
# - Retained Upstream Modules (upstream/three.js)
# - Documentation & Contracts (.md)
#
# Budgets (Plan §17.1 & §17.2):
# - Rust Planned Subtotal: 205,000 | Asupersync Foundation: 10,000 | Planned Total: 215,000 | Ceiling: 245,000
# - JS/TS Target: ~12,000 lines | Authored WGSL Target: ~15,000 lines

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JSON_MODE=false

for arg in "$@"; do
    case "$arg" in
        --json) JSON_MODE=true ;;
        --help|-h)
            echo "Usage: $0 [--json]"
            echo "Report line counts categorized by implementation ownership, crate, and language."
            exit 0
            ;;
    esac
done

python3 - "$REPO_ROOT" "$JSON_MODE" <<'PYEOF'
import json
import os
import sys

repo_root = sys.argv[1]
json_mode = sys.argv[2] == "true"

def count_file_lines(path):
    try:
        with open(path, "rb") as fh:
            return sum(1 for _ in fh)
    except OSError:
        return 0

new_rust_src = 0
rust_tests = 0
per_crate = {}

crates_dir = os.path.join(repo_root, "crates")
if os.path.isdir(crates_dir):
    for crate_name in sorted(os.listdir(crates_dir)):
        cpath = os.path.join(crates_dir, crate_name)
        if not os.path.isdir(cpath):
            continue
        c_src = 0
        c_test = 0
        for root, dirs, files in os.walk(cpath):
            dirs[:] = [d for d in dirs if d != "target"]
            for fname in files:
                if not fname.endswith(".rs"):
                    continue
                fpath = os.path.join(root, fname)
                lines = count_file_lines(fpath)
                if "/tests/" in fpath or fname.endswith("_test.rs") or fname.endswith("_tests.rs"):
                    c_test += lines
                else:
                    c_src += lines
        per_crate[crate_name] = {"src": c_src, "tests": c_test, "total": c_src + c_test}
        new_rust_src += c_src
        rust_tests += c_test

tests_dir = os.path.join(repo_root, "tests")
if os.path.isdir(tests_dir):
    for root, dirs, files in os.walk(tests_dir):
        for fname in files:
            if fname.endswith(".rs"):
                rust_tests += count_file_lines(os.path.join(root, fname))

total_new_rust = new_rust_src + rust_tests

js_prod = 0
js_tests_tools = 0
tools_dir = os.path.join(repo_root, "tools")
if os.path.isdir(tools_dir):
    for root, dirs, files in os.walk(tools_dir):
        dirs[:] = [d for d in dirs if d not in ("node_modules", "upstream")]
        for fname in files:
            if not fname.endswith((".js", ".mjs", ".ts")):
                continue
            fpath = os.path.join(root, fname)
            lines = count_file_lines(fpath)
            if ".test." in fname or ".browser." in fname:
                js_tests_tools += lines
            else:
                js_prod += lines

js_tests_suite = 0
for sub in ("unit", "e2e"):
    sdir = os.path.join(tests_dir, sub)
    if os.path.isdir(sdir):
        for root, dirs, files in os.walk(sdir):
            for fname in files:
                if fname.endswith((".js", ".mjs", ".ts")):
                    js_tests_suite += count_file_lines(os.path.join(root, fname))

new_js_ts_tools = js_prod + js_tests_tools
total_new_js_ts = js_prod + js_tests_tools + js_tests_suite

authored_wgsl = 0
doc_lines = 0
skip_dirs = {".git", "target", "node_modules", "generated", "upstream", ".beads"}
for root, dirs, files in os.walk(repo_root):
    dirs[:] = [d for d in dirs if d not in skip_dirs]
    for fname in files:
        fpath = os.path.join(root, fname)
        if fname.endswith(".wgsl"):
            authored_wgsl += count_file_lines(fpath)
        elif fname.endswith(".md"):
            doc_lines += count_file_lines(fpath)

retained_upstream = 0
upstream_dir = os.path.join(repo_root, "upstream")
if os.path.isdir(upstream_dir):
    for root, dirs, files in os.walk(upstream_dir, followlinks=True):
        dirs[:] = [d for d in dirs if d not in (".git", "node_modules")]
        for fname in files:
            if fname.endswith((".js", ".ts", ".glsl")):
                retained_upstream += count_file_lines(os.path.join(root, fname))

planned_subtotal = 205000
planned_ceiling = 245000
js_budget_target = 12000
wgsl_budget_target = 15000

crate_budgets = {
    "f3d-core": 10000,
    "f3d-math": 12000,
    "f3d-scene": 25000,
    "f3d-assets": 20000,
    "f3d-shader": 30000,
    "f3d-graph": 14000,
    "f3d-gpu": 27000,
    "f3d-runtime": 12000,
    "f3d-compiler": 24000,
    "f3d-cli": 7000,
    "f3d-conformance": 24000,
}

within_rust_ceiling = total_new_rust <= planned_ceiling
within_js_budget = js_prod <= js_budget_target

payload = {
    "new_rust_src": new_rust_src,
    "rust_tests": rust_tests,
    "total_new_rust": total_new_rust,
    "crates": {
        name: {**counts, "planned_budget": crate_budgets.get(name)}
        for name, counts in per_crate.items()
    },
    "new_js_ts": new_js_ts_tools,
    "new_js_ts_prod": js_prod,
    "new_js_ts_tests_tools": js_tests_tools,
    "new_js_ts_tests_suite": js_tests_suite,
    "total_new_js_ts": total_new_js_ts,
    "authored_wgsl": authored_wgsl,
    "retained_upstream": retained_upstream,
    "documentation": doc_lines,
    "budget": {
        "planned_subtotal": planned_subtotal,
        "ceiling": planned_ceiling,
        "remaining_budget": planned_ceiling - total_new_rust,
        "within_ceiling": within_rust_ceiling,
        "js_budget_target": js_budget_target,
        "within_js_budget": within_js_budget,
        "wgsl_budget_target": wgsl_budget_target,
    },
}

if json_mode:
    print(json.dumps(payload, indent=2))
else:
    print("=================================================================")
    print(" FrankenThreeD Code Budget & Line Count Report")
    print("=================================================================")
    print(f"{'New Rust Source (crates/*/src):':<38s} {new_rust_src:10d} lines")
    print(f"{'Rust Tests (unit & integration):':<38s} {rust_tests:10d} lines")
    print(f"{'Total New Rust:':<38s} {total_new_rust:10d} lines")
    for name, counts in per_crate.items():
        b = crate_budgets.get(name, 0)
        flag = " [OVER CRATE BUDGET]" if b and counts["total"] > b else ""
        print(f"  - {name:<34s} {counts['total']:10d} / {b:6d}{flag}")
    print("-----------------------------------------------------------------")
    print(f"{'New JS/TS Production (tools/):':<38s} {js_prod:10d} lines (budget ~{js_budget_target})")
    print(f"{'New JS/TS Tests (tools/):':<38s} {js_tests_tools:10d} lines")
    print(f"{'New JS/TS Tests (tests/unit+e2e):':<38s} {js_tests_suite:10d} lines")
    print(f"{'Total New JS/TS (all):':<38s} {total_new_js_ts:10d} lines")
    print(f"{'Authored WGSL (.wgsl files):':<38s} {authored_wgsl:10d} lines (budget ~{wgsl_budget_target})")
    print(f"{'Retained Upstream (upstream/):':<38s} {retained_upstream:10d} lines")
    print(f"{'Documentation & Contracts (.md):':<38s} {doc_lines:10d} lines")
    print("-----------------------------------------------------------------")
    print(f"{'Planned Rust Ceiling:':<38s} {planned_ceiling:10d} lines")
    print(f"{'Remaining Rust Budget:':<38s} {planned_ceiling - total_new_rust:10d} lines")
    print("=================================================================")
    if not within_rust_ceiling:
        print("ERROR: Rust line count exceeds 245,000 ceiling! Triggers review.")
        sys.exit(1)
    if not within_js_budget:
        print(f"WARNING: JS/TS production ({js_prod} lines; {total_new_js_ts} incl. tests) exceeds ~{js_budget_target} Plan §17.2 target!")
    else:
        print("Status: Within planned Rust and JS/TS budgets.")
PYEOF
