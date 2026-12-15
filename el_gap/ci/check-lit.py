#!/usr/bin/env python3
"""Pass/fail verdict for a lit JSON result file.

    check-lit.py <lit.json> <known-failures.txt>

Fails (exit 1) when a test FAILs, XPASSes, is UNRESOLVED or TIMEOUTs and is not
listed in known-failures.txt, or when no test ran. Known failures that pass
are reported but do not fail the run.
"""
import json
import sys

BAD = {"FAIL", "XPASS", "UNRESOLVED", "TIMEOUT"}


def key(path):
    # "llvm/test/CodeGen/RISCV/x.ll" and lit's "LLVM :: CodeGen/RISCV/x.ll"
    # both become "CodeGen/RISCV/x.ll".
    if " :: " in path:
        return path.split(" :: ", 1)[1]
    parts = path.split("/")
    return "/".join(parts[2:]) if len(parts) > 2 and parts[1] == "test" else path


def main():
    results, known_file = sys.argv[1], sys.argv[2]
    known = set()
    with open(known_file) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                known.add(key(line))

    with open(results) as f:
        tests = json.load(f).get("tests", [])

    counts = {}
    new_failures, known_seen = [], set()
    for t in tests:
        code = t.get("code", "?")
        counts[code] = counts.get(code, 0) + 1
        k = key(t["name"])
        if code in BAD:
            if k in known:
                known_seen.add(k)
            else:
                new_failures.append(f"{code}: {t['name']}")

    print("lit results: " + ", ".join(f"{c} {n}" for c, n in sorted(counts.items())))
    for k in sorted(known_seen):
        print(f"known failure (allowed): {k}")
    for k in sorted(known - known_seen):
        print(f"known failure did not fail (consider removing it from the list): {k}")
    if not tests:
        print("error: no tests ran")
        return 1
    if new_failures:
        print(f"error: {len(new_failures)} unexpected result(s):")
        for line in new_failures:
            print("  " + line)
        return 1
    print("lit: green")
    return 0


if __name__ == "__main__":
    sys.exit(main())
