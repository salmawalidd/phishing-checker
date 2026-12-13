# Brand check for the 17 study brands – run on GitHub Actions (DNS, crt.sh, the registries and Google are reachable there).
# Writes brandwatch/data/brandcheck/<date>_results.csv (one row per look-alike that exists) and <date>_summary.json.
# Started by a push to brandwatch/brandcheck_request.txt or by the "Run workflow" button (workflow: Brand check).
import sys, json, time, datetime as dt
from pathlib import Path
import pandas as pd
from . import brandcheck as BC
from .brands import BRANDS

def main():
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    import live_check as live                              # Google Safe Browsing + registry helpers (platform module)
    out = root / "brandwatch" / "data" / "brandcheck"
    out.mkdir(parents=True, exist_ok=True)
    day = dt.date.today().isoformat()
    rows, summary = [], {"date": day, "version": BC.VERSION, "brands": {}}
    for b in BRANDS:
        t0 = time.time()
        try:
            r, info = BC.scan(b["brand"], ",".join(b["official"]), ",".join(b["keywords"]), ",".join(b.get("arabic", [])),
                              use_ct=True, live=live, max_names=900,
                              progress=lambda f, m, n=b["brand"]: print(f"  {n}: {m}", flush=True))
        except Exception as e:                             # one brand failing never stops the others
            print(f"{b['brand']}: FAILED {e}", flush=True)
            summary["brands"][b["brand"]] = {"error": str(e)}
            continue
        for x in r:
            x.update(brand=b["brand"], sector=b["sector"], country=b["country"])
        rows += r
        own = sum(x["same_ns_as_official"] == "yes" for x in r)
        rest = [x for x in r if x["same_ns_as_official"] != "yes"]
        summary["brands"][b["brand"]] = {**{k: info[k] for k in ("checked", "registered", "unknown", "ct_names", "found", "seconds")},
            "ct_failed": len(info["ct_notes"]), "probably_own": own, "lookalikes": len(rest),
            "by_priority": {p: sum(x["priority"] == p for x in rest) for p in ("Listed", "High", "Medium", "Low")},
            "live": sum(x["dns_status"] in ("live", "hosted") for x in rest),
            "new_30d": sum(isinstance(x.get("age_days"), int) and x["age_days"] <= 30 for x in rest)}
        print(f"{b['brand']}: {len(rest)} look-alikes ({own} probably own) in {time.time() - t0:.0f} s", flush=True)
    cols = ["brand", "sector", "country", "priority", "points", "reasons", "host", "domain", "platform", "how", "source", "logged",
            "dns_status", "dns_check", "mx", "nameservers", "ips", "registered", "age_days", "registrar", "abuse_email",
            "rdap_status", "google_status", "same_ns_as_official"]
    pd.DataFrame(rows).reindex(columns=cols).to_csv(out / f"{day}_results.csv", index=False, encoding="utf-8-sig")
    (out / f"{day}_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print("saved", len(rows), "rows")

if __name__ == "__main__":
    main()
