# Brand Watch – build check: how many names on a phishing list match a monitored brand, with full provenance.
#   python -m brandwatch.check_known_phishing <phishing-links file> "<source>" <download date> [out.json]
# Records the input's SHA-256, raw line count and unique host count next to the result, so the figure in the thesis
# can be reproduced exactly. Hosts are normalised the same way as everywhere else (lower-case, www. removed).
import sys, json, hashlib, collections
from pathlib import Path
from urllib.parse import urlsplit
from .match import match_host, RULES_VERSION
from .brands import BRANDS

def main(path, source="", downloaded="", out=None):
    raw = Path(path).read_bytes()
    lines = raw.decode("utf-8", errors="ignore").splitlines()
    hosts = set()
    for l in lines:
        l = l.strip()
        if not l or l.startswith("#"):
            continue
        try:
            h = (urlsplit(l if "://" in l else "http://" + l).hostname or "").lower().rstrip(".")
        except ValueError:
            continue
        if h:
            hosts.add(h[4:] if h.startswith("www.") else h)
    by_brand, by_type, names = collections.Counter(), collections.Counter(), 0
    for h in hosts:
        ms = match_host(h)
        if ms:
            names += 1
            for m in ms:
                by_brand[m["brand"]] += 1; by_type[m["match_type"]] += 1
    res = {"source": source or str(path), "downloaded": downloaded, "input_file": Path(path).name,
           "input_sha256": hashlib.sha256(raw).hexdigest(), "raw_lines": len(lines), "unique_hosts": len(hosts),
           "matched_hosts": names, "brands_with_matches": len(by_brand), "by_brand": dict(by_brand.most_common()),
           "by_match_type": dict(by_type), "brands_without_matches": [b["brand"] for b in BRANDS if b["brand"] not in by_brand],
           "rules_version": RULES_VERSION}
    if out:
        Path(out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{names} of {len(hosts):,} unique hosts ({len(lines):,} lines) match {len(by_brand)} brands – rules {RULES_VERSION}")
    return res

if __name__ == "__main__":
    main(*sys.argv[1:5])
