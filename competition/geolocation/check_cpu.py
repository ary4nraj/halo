"""Run the full offline source checks in the Halo image on a CPU-only x86 Linux VM."""

import argparse
import hashlib
import json
import os
import platform
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from stages import sha256, verify_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument(
        "--fixtures", required=True, type=Path, help="HF_HOME with the convention suite's public fixtures"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() != "x86_64" or not re.fullmatch("[0-9a-f]{40}", args.commit):
        parser.error("expected an x86 Linux VM and a full source commit")
    checkout = args.checkout.resolve(strict=True)
    if Path(__file__).resolve().parent != checkout / "competition/geolocation":
        parser.error("use the check script from the checkout being tested")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    record = {
        "run_id": args.run_id,
        "stage": "cpu-checks",
        "commit": args.commit,
        "image": args.image,
        "machine": platform.machine(),
        "kernel": platform.release(),
        "started_at_unix": time.time(),
        "status": "failed",
    }
    try:
        port_range = Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()
        record["ip_local_port_range"] = list(map(int, port_range))
        record["can_reset_peak_rss"] = os.access("/proc/self/clear_refs", os.W_OK)
        if int(port_range[0]) <= 20000 or not record["can_reset_peak_rss"]:
            raise RuntimeError("This Linux kernel does not meet Halo's CPU test requirements")
        fixtures = json.loads((args.fixtures / "fixture-revisions.json").read_text())
        for repo, revision in fixtures.items():
            cache = args.fixtures / "hub" / ("models--" + repo.replace("/", "--"))
            if (cache / "refs/main").read_text().strip() != revision:
                raise ValueError(f"Cached revision differs for {repo}")
        record["public_fixture_revisions"] = fixtures
        verify_source(out, checkout, hub_cache=args.fixtures.resolve())
        cases = ET.parse(out / "conventions.xml").findall(".//testcase")
        if not cases or any(c.find("skipped") is not None for c in cases):
            raise RuntimeError("Expected the entire convention suite with its public fixtures")
        record["convention_testcases"] = len(cases)
        record["status"] = "complete"
    finally:
        record["finished_at_unix"] = time.time()
        record["sha256"] = {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()}
        record["freeze_sha256"] = hashlib.sha256((Path(__file__).parent / "freeze.json").read_bytes()).hexdigest()
        (out / "receipt.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
