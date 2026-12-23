"""Run `uv audit` and upgrade vulnerable packages in uv.lock to fixed versions.

Requires `packaging` (run with `uv run --no-project --with packaging`). Writes a
report of anything that could not be fixed to $GITHUB_STEP_SUMMARY when set.
"""

import json
import os
import subprocess
from collections import defaultdict

from packaging.version import Version

AUDIT = ["uv", "audit", "--preview-features", "audit-command", "--locked"]


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")


def audit():
    """Return the list of vulnerabilities reported for the current uv.lock."""
    # uv audit exits non-zero when vulnerabilities are found, so don't use check=True.
    result = run(AUDIT + ["--output-format", "json"])
    if not result.stdout.strip():
        raise SystemExit(f"uv audit failed:\n{result.stderr}")
    return json.loads(result.stdout)["vulnerabilities"]


def required_versions(vulnerabilities):
    """Map package name -> minimum version that fixes every fixable advisory."""
    required = defaultdict(lambda: None)
    for vuln in vulnerabilities:
        fixes = [Version(v) for v in vuln["fix_versions"]]
        if not fixes:
            continue
        name = vuln["dependency"]["name"]
        needed = min(fixes)
        if required[name] is None or needed > required[name]:
            required[name] = needed
    return dict(required)


def upgrade(name, minimum):
    """Upgrade one package, falling back to "latest allowed" if the fix can't be
    satisfied in every resolution fork (e.g. the fix needs a newer Python)."""
    for spec in (f"{name}>={minimum}", name):
        result = run(["uv", "lock", "--upgrade-package", spec])
        if result.returncode == 0:
            print(f"upgraded {spec}")
            return
        print(f"could not upgrade {spec}:\n{result.stderr}")
    print(f"::warning::could not upgrade {name}")


def write_summary(remaining):
    lines = ["## uv audit", ""]
    if not remaining:
        lines.append("No known vulnerabilities remain in uv.lock.")
    else:
        lines += [
            "Vulnerabilities remaining after upgrades:",
            "",
            "| Package | Version | Advisory | Fixed in |",
            "| --- | --- | --- | --- |",
        ]
        for v in remaining:
            dep = v["dependency"]
            fixed = ", ".join(v["fix_versions"]) or "no fix available"
            lines.append(
                f"| {dep['name']} | {dep['version']} | {v['display_id']} | {fixed} |"
            )
    text = "\n".join(lines) + "\n"
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(text)


def main():
    vulnerabilities = audit()
    print(f"{len(vulnerabilities)} vulnerabilities found before upgrading")
    for name, minimum in sorted(required_versions(vulnerabilities).items()):
        upgrade(name, minimum)
    write_summary(audit())


if __name__ == "__main__":
    main()
