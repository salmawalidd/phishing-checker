# Brand Watch – rebuild allowlist.txt from a list of popular domains (one per line) and record its provenance:
#   python -m brandwatch.make_allowlist top-1000000-domains.txt "zer0h/top-1000000-domains" 2026-12-06
# A popular domain that matches a brand rule is an ESTABLISHED site, not a new registration, so Brand Watch never
# reports it. These are "popular domains that match a brand rule" – not confirmed false positives: most were seen to be
# the brands' own sites abroad, some are spelling collisions, but each one is not individually verified.
# The allowlist changes which candidates can ever be found, so allowlist_provenance.json records exactly how it was made.
import sys, json, hashlib, datetime as dt
from pathlib import Path
from .match import match_host, RULES_VERSION

def main(path, source="", downloaded=""):
    raw = Path(path).read_bytes()
    lines = raw.decode("utf-8", errors="ignore").splitlines()
    doms = sorted({l.strip().lower().rstrip(".") for l in lines if l.strip() and not l.startswith("#")})
    hits = sorted({d for d in doms if match_host(d, use_allowlist=False)})
    here = Path(__file__).parent
    head = [
        "# Brand Watch allowlist – popular, established domains that match a brand rule. Never reported.",
        f"# {len(hits)} of {len(doms):,} unique popular domains ({source or path}, downloaded {downloaded or 'unknown'}),",
        f"# rules {RULES_VERSION}. Matching popular domains – not confirmed false positives. Provenance: allowlist_provenance.json",
        "# Regenerate with:  python -m brandwatch.make_allowlist <file> <source> <download date>"]
    (here / "allowlist.txt").write_text("\n".join(head + hits) + "\n", encoding="utf-8")
    prov = {"source": source or str(path), "downloaded": downloaded, "input_file": Path(path).name,
            "input_sha256": hashlib.sha256(raw).hexdigest(), "input_lines": len(lines), "unique_domains": len(doms),
            "normalisation": "strip spaces, lower-case, drop trailing dot, de-duplicate; IDN decoded by the matcher",
            "matches": len(hits), "rules_version": RULES_VERSION,
            "built_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    (here / "allowlist_provenance.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")
    print(f"{len(hits)} of {len(doms):,} popular domains matched a brand rule -> allowlist.txt (+ provenance)")

if __name__ == "__main__":
    main(*sys.argv[1:4])
