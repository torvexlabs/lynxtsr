"""Fails when a pytest run skipped a test: CI has the model files, so every test must run.

    python -m pytest tests --junitxml=tests.xml
    python checks/no_skips.py tests.xml
"""
import sys
import xml.etree.ElementTree as ET


def main() -> int:
    root = ET.parse(sys.argv[1]).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    tests = sum(int(s.get("tests", 0)) for s in suites)
    skipped = sum(int(s.get("skipped", 0)) for s in suites)
    names = [c.get("name") for s in suites for c in s.iter("testcase") if c.find("skipped") is not None]
    print(f"{tests} tests, {skipped} skipped" + (": " + ", ".join(names) if names else ""))
    return 1 if skipped or not tests else 0


if __name__ == "__main__":
    sys.exit(main())
