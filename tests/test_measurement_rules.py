# Brand Watch v3.7 – regression tests for the measurement rules (audits of 11 Dec: v3.2, v3.3, v3.4).
# Sections A–H: earlier audits; section I: the V3.4 audit; section J: the V3.5 audit (each fails on the version before). Network replaced by controlled answers; the engine is not loaded (stub scorer).
#   python tests/test_measurement_rules.py <repository copy> [results.csv]
import os, sys, shutil, datetime as dt
root = sys.argv[1]; os.chdir(root); sys.path.insert(0, root)
import pandas as pd
import dns.resolver, dns.exception
import brandwatch.sources as S, brandwatch.pipeline as P, brandwatch.enrich as E
from brandwatch import measures as M
from brandwatch.match import match_host, scope_keys

R = []
def rec(test, ok, got=""):
    R.append((test, "PASS" if ok else "FAIL", str(got)[:200])); print(("PASS " if ok else "FAIL ") + test, "" if ok else got)

# ---------------------------------------------------------------- A. collection, per-feed baselines, statuses
shutil.rmtree(P.DATA, ignore_errors=True)
P.CT_PAUSE = 0; P.CT_RETRY_PAUSE = 0          # no real waiting in tests
# Parts A–G simulate DAILY runs (one per day): a 24-hour gap is normal there, so the missed-poll limit is widened.
# Section H/I restore the real limit (9 h) and test the 6-hourly schedule.
P.MAX_POLL_GAP_H = 30
NRD = {"2026-11-30": ["aramex-track-one.com"], "2026-12-02": ["aramex-old-pdb.com"], "2026-12-03": ["aramex-gap-op.com"]}   # list of day X is read on X+1
S.fetch_nrd = lambda day: (NRD.get(day.isoformat(), []), True, "ok")
FEEDS = {}                      # day -> {"openphish": set | None (= download failed), "phishdb": ...}
TODAY = {"d": ""}
def feed(name):
    def fn():
        v = FEEDS.get(TODAY["d"], {}).get(name)
        return ([], False, f"{name} not available (test)") if v is None else ([(h, "https://" + h + "/") for h in v], True, "ok")
    return fn
S.fetch_openphish, S.fetch_phishdb = feed("openphish"), feed("phishdb")
DNSV = {"aramex-track-one.com": "unknown"}
dns_stub = lambda items: {(h, d): {"dns_status": DNSV.get(h, "no-dns"), "ips": "", "mx": "no", "nameservers": "",
                                   "dns_check": "inconclusive" if DNSV.get(h) == "unknown" else "complete"} for h, d, _ in items}
rdap_stub = lambda doms: {d: {"registered": "", "registrar": "", "abuse_email": "", "rdap_status": "ok"} for d in doms}
class Live:
    @staticmethod
    def safe_browsing(urls): return {u: {"status": "not_listed"} for u in urls}
kw = dict(scorer=lambda urls: [(0.5, "High")] * len(urls), live=Live, dns=dns_stub, rdap=rdap_stub, ct=False, quiet=True, urlscan_wait=0)
def run(day):
    TODAY["d"] = day
    return P.run(dt.date.fromisoformat(day), **kw)

# day 0: nothing found, both feeds down -> Google "not needed", no feed baseline yet
FEEDS["2026-11-30"] = {"openphish": None, "phishdb": None}
r0 = run("2026-11-30")
rec("Google with nothing to check = 'not needed', not 'full'", r0["google_status"] == "not needed"
    and M.source_status(r0)["Google Safe Browsing"] == "not needed", r0["google_status"])
# day 1: OpenPhish answers (its baseline), Phishing.Database still down
FEEDS["2026-12-01"] = {"openphish": {"aramex-old-op.com"}, "phishdb": None}
r1 = run("2026-12-01")
ref = pd.read_csv(P.DATA / "reference.csv", dtype=str, keep_default_na=False)
rec("A feed's baseline is ITS first successful download (OpenPhish day 1)",
    ref.loc[ref.host == "aramex-old-op.com", "baseline"].tolist() == ["yes"], ref.values.tolist())
rec("Initial DNS failures are counted in the run's dns_errors", int(r1["dns_errors"]) == 1, r1["dns_errors"])
ob = pd.read_csv(P.DATA / "observations.csv", dtype=str, keep_default_na=False)
rec("Initial failed check logged as check_error with dns_check", ob.loc[ob.host == "aramex-track-one.com", ["obs_status", "dns_check"]].values.tolist()
    == [["check_error", "inconclusive"]], ob.values.tolist())
# day 2: Phishing.Database answers for the first time -> its entries are baseline even though it is not the first run
FEEDS["2026-12-02"] = {"openphish": {"aramex-old-op.com", "aramex-new-op.com"}, "phishdb": {"aramex-old-pdb.com"}}
run("2026-12-02")
ref = pd.read_csv(P.DATA / "reference.csv", dtype=str, keep_default_na=False).set_index("host")
rec("Feed that failed on day 1: its first successful snapshot (day 2) is baseline, not 'new'",
    ref.loc["aramex-old-pdb.com", "baseline"] == "yes", ref.loc["aramex-old-pdb.com"].tolist())
rec("New OpenPhish entry on day 2: not baseline, previous download recorded",
    ref.loc["aramex-new-op.com", "baseline"] == "no" and ref.loc["aramex-new-op.com", "prev_ok"] == "2026-12-01", ref.loc["aramex-new-op.com"].tolist())
# day 3: OpenPhish down; day 4: back with a new entry -> listing date uncertain (outage)
FEEDS["2026-12-03"] = {"openphish": None, "phishdb": {"aramex-old-pdb.com"}}
run("2026-12-03")
FEEDS["2026-12-04"] = {"openphish": {"aramex-old-op.com", "aramex-new-op.com", "aramex-gap-op.com"}, "phishdb": {"aramex-old-pdb.com"}}
run("2026-12-04")
ref = pd.read_csv(P.DATA / "reference.csv", dtype=str, keep_default_na=False).set_index("host")
rec("Entry first seen after an outage records the gap (prev_ok = last good download)", ref.loc["aramex-gap-op.com", "prev_ok"] == "2026-12-02", ref.loc["aramex-gap-op.com"].tolist())
fl = pd.read_csv(P.DATA / "flagged.csv", dtype=str, keep_default_na=False)
refall = pd.read_csv(P.DATA / "reference.csv", dtype=str, keep_default_na=False)
lt = M.lead_time(fl, refall, "2026-11-30")
rec("Lead time: entry from a feed's first snapshot is pre-existing, never a negative lead", lt["pre_existing"] == 1 and all(x >= -24 for x in lt["all_lead_hours"]), lt)
rec("Lead time: listing seen after an outage is 'uncertain', left out", lt["uncertain_dates"] == 1, lt)
cv = M.coverage(fl, refall)
rec("Coverage: find made inside an outage window is 'uncertain', not counted as covered", cv["uncertain"] == 1 and cv["covered"] == 0, cv)
rec("Coverage excludes both feeds' baseline entries", cv["listed_fakes"] == 2, cv["listed_fakes"])

# ---------------------------------------------------------------- B. coverage identity: host + brand
def timed(df, at="T10:17:00"):
    """v3.4+ data carries time stamps; date-only rows are left out of hourly measures (section I)."""
    df = df.copy()
    for c in ("first_seen", "prev_ok", "google_first"):
        if c in df:
            df[c + "_at"] = [v + at if v else "" for v in df[c]]
    return df
f = pd.DataFrame([{"host": "aramex-vodafone.com", "domain": "aramex-vodafone.com", "brand": "Aramex", "first_seen": "2026-12-02", "channels": "nrd"},
                  {"host": "a.evil-aramex.com", "domain": "evil-aramex.com", "brand": "Aramex", "first_seen": "2026-12-02", "channels": "ct"}])
rf = pd.DataFrame([{"host": "aramex-vodafone.com", "domain": "aramex-vodafone.com", "brand": "Vodafone", "feed": "openphish", "first_seen": "2026-12-03", "baseline": "no", "prev_ok": "2026-12-02"},
                   {"host": "aramex-vodafone.com", "domain": "aramex-vodafone.com", "brand": "Aramex", "feed": "openphish", "first_seen": "2026-12-03", "baseline": "no", "prev_ok": "2026-12-02"},
                   {"host": "b.evil-aramex.com", "domain": "evil-aramex.com", "brand": "Aramex", "feed": "openphish", "first_seen": "2026-12-03", "baseline": "no", "prev_ok": "2026-12-02"},
                   {"host": "login.aramex-vodafone.com", "domain": "aramex-vodafone.com", "brand": "Aramex", "feed": "phishdb", "first_seen": "2026-12-03", "baseline": "no", "prev_ok": "2026-12-02"}])
c2 = M.coverage(timed(f), timed(rf))
rec("Coverage keeps one entry per host + brand (two brands on one host = two entries)", c2["listed_fakes"] == 4, c2["listed_fakes"])
rec("A find for one brand never covers another brand on the same host", c2["by_brand"]["Vodafone"]["covered"] == 0, c2["by_brand"])
rec("A sub-name find never covers a sibling (a.evil vs b.evil)", c2["covered"] == 2, c2)
rec("A registered-domain find covers a name under it; exact-host coverage reported apart", c2["exact_host_covered"] == 1, c2["exact_host_covered"])
rec("Shared identity rule", scope_keys("login.aramex-track.com") == ["login.aramex-track.com", "aramex-track.com"]
    and scope_keys("x.web.app") == ["x.web.app"], scope_keys("login.aramex-track.com"))

# ---------------------------------------------------------------- C. statistics
rec("Kappa undefined (one category only) -> None, not 1.0", M.kappa(["impersonation"] * 6, ["impersonation"] * 6) is None, "")
rec("Kappa still computed normally", M.kappa(list("aabbaabb"), list("aabbabab")) == 0.5, M.kappa(list("aabbaabb"), list("aabbabab")))
rec("AUC unweighted", M.auc([3, 1, 2], [1, 1, 0]) == 0.5, M.auc([3, 1, 2], [1, 1, 0]))
rec("Design-weighted AUC uses pair weights", M.auc([3, 1, 2], [1, 1, 0], [3, 1, 1]) == 0.75, M.auc([3, 1, 2], [1, 1, 0], [3, 1, 1]))

# ---------------------------------------------------------------- D. the REAL crt.sh parser
class Resp:
    def __init__(self, data): self.data = data
    def json(self):
        if isinstance(self.data, Exception): raise self.data
        return self.data
since = dt.date(2026, 12, 8)
rows = [{"entry_timestamp": "2026-12-09T10:00:00.123", "not_before": "2026-12-09T09:00:00",
         "name_value": "xn--mgba3aj3fl.com\nwww.xn--mgba3aj3fl.com\n*.xn--mgba3aj3fl.com"},
        {"entry_timestamp": "2026-12-08T07:00:00", "name_value": "xn--mgba3aj3fl.com"},                  # earlier log time, same name
        {"entry_timestamp": "2026-12-09T11:00:00", "name_value": "xn----0mc2ap2ene.net"},                 # hyphenated punycode
        {"entry_timestamp": "2026-11-01T00:00:00", "name_value": "old-xn--mgba3aj3fl.com"},              # too old
        {"not_before": "2026-12-09T05:00:00", "name_value": "nolog.xn--mgba3aj3fl.com"},                  # no log time
        "garbage", {"entry_timestamp": "2026-12-09T12:00:00", "name_value": "unrelated.com"}]
S._get = lambda *a, **k: Resp(rows)
h, ok, _, _ = S.fetch_ct("xn--mgba3aj3fl", since)
rec("CT parser: Arabic punycode, www and wildcard collapse to one site with the EARLIEST log time",
    ok and h.get("xn--mgba3aj3fl.com") == "2026-12-08T07:00:00" and "www.xn--mgba3aj3fl.com" not in h, h)
rec("CT parser: old certificates and unrelated names dropped; malformed rows skipped", "old-xn--mgba3aj3fl.com" not in h and "unrelated.com" not in h, h)
rec("CT parser: validity start is never stored as a log time", h.get("nolog.xn--mgba3aj3fl.com") == "", h.get("nolog.xn--mgba3aj3fl.com"))
h2, ok2, _, _ = S.fetch_ct("xn----0mc2ap2ene", since)
rec("CT parser: hyphenated Arabic punycode matched", ok2 and "xn----0mc2ap2ene.net" in h2, h2)
SEEN = {}
def get_rec(url, **k):
    SEEN.update(k.get("params", {})); return Resp(rows)
S._get = get_rec
r4 = S.fetch_ct("aramex", since)
rec("CT: prefix search ('aramex%', which crt.sh can answer) and the raw certificate count is returned",
    SEEN.get("q") == "aramex%" and len(r4) == 4 and r4[3] == len(rows), (SEEN.get("q"), r4[3:] if len(r4) > 3 else r4))
S._get = lambda *a, **k: Resp([])
e1, e2 = S.fetch_ct("aramex", since), S.fetch_ct("xn--mgba3aj3fl", since, latin=False)
rec("CT: an EMPTY answer to a Latin search is a failed search; an Arabic name may truly have none",
    e1[1] is False and "empty answer" in e1[2] and e2[1] is True, (e1[:3], e2[:3]))
S._get = lambda *a, **k: Resp({"error": "rate limited"})
rec("CT parser: unexpected answer = failed search", S.fetch_ct("aramex", since)[1] is False, "")
S._get = lambda *a, **k: Resp(ValueError("not JSON"))
rec("CT parser: invalid JSON = failed search", S.fetch_ct("aramex", since)[1] is False, "")

# ---------------------------------------------------------------- E. DNS classification (real dns_check, fake resolver)
NX, NA, NN, TO = dns.resolver.NXDOMAIN, dns.resolver.NoAnswer, dns.resolver.NoNameservers, dns.exception.Timeout
class FakeResolver:
    def __init__(self, table): self.t = table
    def resolve(self, name, rtype):
        v = self.t.get(rtype, NA)
        if isinstance(v, type) and issubclass(v, Exception): raise v()
        return v
def classify(table, platform=""):
    E._resolver = lambda: FakeResolver(table)
    return E.dns_check("x-aramex.com" if not platform else "x.web.app", "x-aramex.com" if not platform else "x.web.app", platform)
c = classify({"A": NN, "AAAA": NN, "NS": ["ns1.example.net"], "MX": NA})
rec("DNS: no name server answered (NoNameservers) -> unknown, not no-dns", c["dns_status"] == "unknown" and c["dns_check"] == "inconclusive", c)
c = classify({"A": TO, "AAAA": NA, "NS": ["ns1.example.net"], "MX": NA})
rec("DNS: address lookup timed out -> unknown, even when NS answered", c["dns_status"] == "unknown", c)
c = classify({"A": NX, "AAAA": NX, "NS": NX, "MX": NX})
rec("DNS: NXDOMAIN -> no-dns (definite), check complete", c["dns_status"] == "no-dns" and c["dns_check"] == "complete", c)
c = classify({"A": NA, "AAAA": NA, "NS": ["ns1.example.net"], "MX": NA})
rec("DNS: name exists but no address records -> no-dns", c["dns_status"] == "no-dns", c)
c = classify({"A": NA, "AAAA": ["2001:db8::1"], "NS": ["ns1.example.net"], "MX": NA})
rec("DNS: IPv6-only host -> live, IPv6 kept separately", c["dns_status"] == "live" and c["ipv6"] == "2001:db8::1" and c["ips"] == "", c)
c = classify({"A": ["203.0.113.5"], "AAAA": NA, "NS": TO, "MX": NA})
rec("DNS: address known but NS lookup failed -> live, check partial, name servers NOT confirmed", c["dns_status"] == "live" and c["dns_check"] == "partial" and c["ns_ok"] == "no", c)
from brandwatch.priority import score as PS
rec("Priority: live with unconfirmed name servers earns +1 (default-DNS weight), not +2",
    PS({**c, "brand": "Aramex"})[1] - PS({"dns_status": "no-dns", "brand": "Aramex"})[1] == 1 and "name servers not confirmed" in PS(c)[2], PS(c))
c = classify({"A": ["203.0.113.5"], "AAAA": NA, "NS": ["ns1.example.net"], "MX": NA})
rec("DNS: complete lookup -> name servers confirmed, +2", c["ns_ok"] == "yes" and PS(c)[1] - PS({"dns_status": "no-dns"})[1] == 2, (c, PS(c)))
c = classify({"A": TO, "AAAA": TO}, platform="web.app")
rec("DNS: platform site with failed lookups -> unknown", c["dns_status"] == "unknown", c)

# ---------------------------------------------------------------- F. Arabic matching (no shortcut)
ar = "ارامكس".encode("idna").decode()
rec("Arabic brand name in an IDN host is matched", "Aramex" in {m["brand"] for m in match_host(ar + ".com")}, ar)

# ---------------------------------------------------------------- G. own audit (11 Dec)
from brandwatch import clusters as K, make_sample
# G1. two certificate searches for one brand return the same name with NO log time -> no crash, time stays ""
CT_HITS = {"aramex": {"aramex-blank.com": ""}, "xn--mgba3aj3fl": {"aramex-blank.com": ""}}
S.fetch_ct = lambda kw_, since, **k: (CT_HITS.get(kw_, {}), True, "ok")
FEEDS["2026-12-05"] = {"openphish": None, "phishdb": None}
TODAY["d"] = "2026-12-05"
try:
    P.run(dt.date(2026, 12, 5), **{**kw, "ct": True}); crashed = ""
except Exception as e:
    crashed = repr(e)
fl = pd.read_csv(P.DATA / "flagged.csv", dtype=str, keep_default_na=False).set_index("host")
rec("Certificate find without log time (two searches) does not crash; log time stays empty",
    not crashed and fl.loc["aramex-blank.com", "ct_first_logged"] == "" and fl.loc["aramex-blank.com", "ct_queries"].count(":") == 2, crashed or fl.loc["aramex-blank.com"].to_dict())
# G2. one website matching two brands is never a cluster with itself; with another website it is ONE cluster of 2 sites
cf = pd.DataFrame([{"host": "aramex-vodafone.com", "brand": "Aramex", "platform": "", "ips_seen": "45.9.1.10", "nameservers": "", "registrar": "", "registered": "", "first_seen": "2026-12-02"},
                   {"host": "aramex-vodafone.com", "brand": "Vodafone", "platform": "", "ips_seen": "45.9.1.10", "nameservers": "", "registrar": "", "registered": "", "first_seen": "2026-12-02"}])
cid, _ = K.build(cf)
rec("One website matching two brands is not a cluster with itself", cid == ["", ""], cid)
cf2 = pd.concat([cf, pd.DataFrame([{"host": "salik-pay.com", "brand": "Salik", "platform": "", "ips_seen": "45.9.1.10", "nameservers": "",
                                    "registrar": "", "registered": "", "first_seen": "2026-12-03"}])], ignore_index=True)
cid2, _ = K.build(cf2)
rec("Same site's two rows share the cluster of a second website", cid2[0] and len(set(cid2)) == 1, cid2)
# G3. Google 'listed later' only after a real 'not listed' at detection
gf = pd.DataFrame([{"host": "a-aramex.com", "brand": "Aramex", "first_seen": "2026-12-02", "google_first": "2026-12-04", "google_at_detection": "unavailable"},
                   {"host": "b-aramex.com", "brand": "Aramex", "first_seen": "2026-12-02", "google_first": "2026-12-05", "google_at_detection": "not_listed"}])
gl = M.lead_time(timed(gf, "T04:17:00"), pd.DataFrame(columns=["host", "domain", "brand", "feed", "first_seen", "baseline", "prev_ok"]), "2026-12-01")["google"]
rec("Google 'listed later' needs a real 'not listed' at detection; failed checks reported apart",
    gl["listed_later"] == 1 and gl["not_checked_at_detection"] == 1 and gl["median_hours_later"] == 72.0, gl)
# G4. evidence-blind review sheet: screenshot IMAGE only (the result page shows urlscan's verdict), no reputation links
fl = pd.read_csv(P.DATA / "flagged.csv", dtype=str, keep_default_na=False)
fl.loc[fl.host == "aramex-gap-op.com", "urlscan_uuid"] = "abc-123"
fl.to_csv(P.DATA / "flagged.csv", index=False)
make_sample.main(150, evidence_blind=True)
todo = pd.read_csv(P.DATA / "labels_todo.csv", dtype=str, keep_default_na=False)
rec("Evidence-blind sheet: screenshot image link, no verdict pages or reputation links",
    todo.loc[todo.host == "aramex-gap-op.com", "screenshot"].tolist() == ["https://urlscan.io/screenshots/abc-123.png"]
    and not {"virustotal", "google_report", "urlscan_search"} & set(todo.columns), todo.columns.tolist())

# ---------------------------------------------------------------- H. two-speed schedule (v3.4)
from pathlib import Path
P.MAX_POLL_GAP_H = 9                                   # the real limit from here on (6-hourly runs)
CT_ORDER = []
def ct_stub(kw_, since, **k):
    CT_ORDER.append((TODAY["d"], kw_)); return (CT_HITS.get(kw_, {}), True, "ok")
S.fetch_ct = ct_stub
def run_at(stamp, mode, sched=None):
    """sched: the scheduled occurrence 'HH:MM' the workflow passes (None = manual run)."""
    TODAY["d"] = stamp
    return P.run(now=dt.datetime.fromisoformat(stamp), mode=mode, scheduled=sched, **{**kw, "ct": True})
CT_HITS.clear(); CT_HITS["aramex"] = {"aramex-h4.com": "2026-12-05T09:00:00"}
NRD["2026-12-05"] = ["aramex-nrd-only.com"]
# 12-05 04:17 (full, G1) had BOTH feeds down -> an outage before the next good download
FEEDS["2026-12-05T10:17:00"] = {"openphish": {"aramex-old-op.com", "aramex-new-op.com", "aramex-gap-op.com", "aramex-out.com"},
                                "phishdb": {"aramex-old-pdb.com"}}
h1 = run_at("2026-12-05T10:17:00", "light", "10:17")
fl = pd.read_csv(P.DATA / "flagged.csv", dtype=str, keep_default_na=False).set_index("host")
rec("Light run: no new-domain list, no re-checks, marked 'light' in slot 1",
    h1["mode"] == "light" and h1["slot"] == "1" and h1["nrd_ok"] == "not run" and h1["nrd_days"] == "" and str(h1["rechecked"]) == "0"
    and "aramex-nrd-only.com" not in fl.index and M.source_status(h1)["new-domain list"] == "not run", {k: h1[k] for k in ("mode", "slot", "nrd_ok", "rechecked")})
rec("Light run: certificate find time-stamped to the second", fl.loc["aramex-h4.com", "first_seen_at"] == "2026-12-05T10:17:00", fl.loc["aramex-h4.com", "first_seen_at"])
rec("A second run for the same scheduled occurrence is skipped", run_at("2026-12-05T11:40:00", "light", "10:17") is None, "")
FEEDS["2026-12-05T16:17:00"] = {"openphish": FEEDS["2026-12-05T10:17:00"]["openphish"] | {"aramex-h4.com"}, "phishdb": {"aramex-old-pdb.com"}}
run_at("2026-12-05T16:17:00", "light", "16:17")
ref = pd.read_csv(P.DATA / "reference.csv", dtype=str, keep_default_na=False).set_index("host")
rec("Feed entry after a run where the feed FAILED -> uncertain, reason failed_poll", ref.loc["aramex-out.com", "outage_before"] == "yes"
    and ref.loc["aramex-out.com", "uncertain_reason"] == "failed_poll", ref.loc["aramex-out.com"].to_dict())
rec("Feed entry after normal 6-hourly runs -> outage_before = no, previous download time kept",
    ref.loc["aramex-h4.com", "outage_before"] == "no" and ref.loc["aramex-h4.com", "prev_ok_at"] == "2026-12-05T10:17:00", ref.loc["aramex-h4.com"].to_dict())
fl = pd.read_csv(P.DATA / "flagged.csv", dtype=str, keep_default_na=False)
lt = M.lead_time(fl, pd.read_csv(P.DATA / "reference.csv", dtype=str, keep_default_na=False), "2026-11-30")
rec("Lead time measured in hours at 6-hour resolution (found 10:17, listed 16:17 -> 6 h)", 6.0 in lt["all_lead_hours"] and lt["unit"] == "hours", lt["all_lead_hours"])
# a delayed 22:17 light run lands after midnight in slot 0: the full run that morning must still happen
FEEDS["2026-12-06T00:40:00"] = FEEDS["2026-12-05T16:17:00"]
run_at("2026-12-06T00:40:00", "light", "22:17")
FEEDS["2026-12-06T04:17:00"] = FEEDS["2026-12-05T16:17:00"]
h3 = run_at("2026-12-06T04:17:00", "full", "04:17")
fl = pd.read_csv(P.DATA / "flagged.csv", dtype=str, keep_default_na=False).set_index("host")
rec("Full run is not blocked by a delayed light run in the same slot, and catches up the new-domain list",
    h3 is not None and h3["mode"] == "full" and "aramex-nrd-only.com" in fl.index, h3 and {k: h3[k] for k in ("mode", "slot", "nrd_days")})
rec("Only one full run per day", run_at("2026-12-06T05:30:00", "full") is None, "")
s = M.summary(fl.reset_index(), pd.read_csv(P.DATA / "reference.csv", dtype=str, keep_default_na=False),
              pd.read_csv(P.DATA / "runs.csv", dtype=str, keep_default_na=False))
rec("Summary reports full runs, last run time and the run interval", s["runs_full"] >= 7 and s["last_run_at"] == "2026-12-06T04:17:00"
    and s["run_interval_hours"] is not None, {k: s[k] for k in ("runs_full", "last_run_at", "run_interval_hours")})
yml = (Path(root) / ".github/workflows/brandwatch.yml").read_text()
rec("Workflow: one schedule line per occurrence, the occurrence passed to the run, waiting runs kept in order (queue: max)",
    all(f'"17 {h} * * *"' in yml for h in (4, 10, 16, 22)) and all(f'echo "at={t}"' in yml for t in ("04:17", "10:17", "16:17", "22:17"))
    and 'python -m brandwatch.pipeline ${{ steps.mode.outputs.mode }} "${{ steps.mode.outputs.at }}"' in yml
    and "group: brandwatch" in yml and "queue: max" in yml and "cancel-in-progress: false" in yml, "")
rec("Workflow: hourly backup trigger stands for the latest occurrence, using the creation time (looked up first)",
    '"47 * * * *"' in yml and 'CREATED: ${{ steps.created.outputs.at }}' in yml
    and yml.index("When GitHub created this run") < yml.index("Choose the mode and the scheduled occurrence"), "")
try:
    P.run(now=dt.datetime(2026, 12, 7, 4, 17), mode="hourly", **kw); bad = False
except ValueError:
    bad = True
rec("Unknown mode is refused", bad, "")

# ---------------------------------------------------------------- I. V3.4 final audit
# I1. GitHub delays the 10:17 run to 12:40: it still belongs to 10:17, and the 16:17 run is NOT skipped as a repeat
FEEDS["2026-12-06T12:40:00"] = FEEDS["2026-12-06T16:17:00"] = FEEDS["2026-12-05T16:17:00"]
d1 = run_at("2026-12-06T12:40:00", "light", "10:17")
d2 = run_at("2026-12-06T16:17:00", "light", "16:17")
rec("Delayed run keeps its occurrence (10:17 at 12:40 = slot 1) and the 16:17 run still runs",
    d1 is not None and d1["scheduled_at"] == "2026-12-06T10:17:00" and d1["slot"] == "1" and d2 is not None and d2["slot"] == "2",
    (d1 and d1["scheduled_at"], d2 and d2["slot"]))
# I2. the 22:17 run is dropped by GitHub: the next good download is 12 h later -> new entries 'missed_poll'
FEEDS["2026-12-07T04:17:00"] = {"openphish": FEEDS["2026-12-05T16:17:00"]["openphish"] | {"aramex-miss.com"}, "phishdb": {"aramex-old-pdb.com"}}
run_at("2026-12-07T04:17:00", "full", "04:17")
ref = pd.read_csv(P.DATA / "reference.csv", dtype=str, keep_default_na=False).set_index("host")
rec("Feed entry after a dropped run (12 h without a download) -> uncertain, reason missed_poll, gap recorded",
    ref.loc["aramex-miss.com", "uncertain_reason"] == "missed_poll" and ref.loc["aramex-miss.com", "outage_before"] == "yes"
    and float(ref.loc["aramex-miss.com", "poll_gap_hours"]) == 12.0, ref.loc["aramex-miss.com"].to_dict())
rec("Feed entry after a normal 6-hour gap -> not uncertain", ref.loc["aramex-h4.com", "uncertain_reason"] == "", ref.loc["aramex-h4.com"].to_dict())
s = M.summary(pd.read_csv(P.DATA / "flagged.csv", dtype=str, keep_default_na=False), ref.reset_index(),
              pd.read_csv(P.DATA / "runs.csv", dtype=str, keep_default_na=False))
g_ = s["feed_poll_gaps"].get("openphish", {})
rec("Summary reports each feed's REAL download gaps (median, 90th percentile, longest, gaps over 9 h)",
    g_.get("max", 0) >= 12.0 and g_.get("over_9h", 0) >= 1 and g_.get("median") is not None and g_.get("p90") is not None
    and M.feed_poll_gaps(pd.DataFrame({"run_at": ["2026-12-06T16:17:00", "2026-12-07T04:17:00", "2026-12-07T10:17:00"],
                                       "openphish_ok": ["yes"] * 3}))["openphish"] == {"n": 2, "median": 9.0, "p90": 11.4, "max": 12.0, "over_9h": 1},
    s["feed_poll_gaps"])
# I3. certificate-search order rotates at every run, not once a day
firsts = {}
for stamp, k in CT_ORDER:
    firsts.setdefault(stamp, k)
same_day = [firsts[x] for x in ("2026-12-06T12:40:00", "2026-12-06T16:17:00")]
rec("Certificate searches start at a different keyword in each run of the same day", same_day[0] != same_day[1], same_day)
# I4. Google: an empty answer is a failed check (not 'full'); finds of THIS run are not asked twice
CT_HITS["aramex"] = {"aramex-g1.com": "2026-12-07T09:00:00"}
ASK = []
class Empty:
    @staticmethod
    def safe_browsing(urls): ASK.extend(urls); return {}
FEEDS["2026-12-07T10:17:00"] = FEEDS["2026-12-07T04:17:00"]
TODAY["d"] = "2026-12-07T10:17:00"
g1 = P.run(now=dt.datetime(2026, 12, 7, 10, 17), mode="light", scheduled="10:17", **{**kw, "ct": True, "live": Empty})
rec("Google returns nothing for the URLs asked -> 'unavailable', not 'full'", g1["google_status"] == "unavailable", g1["google_status"])
rec("A find made in this run is checked by Google once (at detection), not again in the same run",
    ASK.count("https://aramex-g1.com/") == 1, ASK.count("https://aramex-g1.com/"))
# I5. coverage denominator = covered + missed; uncertain reported apart
f5 = timed(pd.DataFrame([{"host": "c1-aramex.com", "brand": "Aramex", "first_seen": "2026-12-02", "channels": "nrd"},
                         {"host": "u1-aramex.com", "brand": "Aramex", "first_seen": "2026-12-03", "channels": "nrd"}]))
r5 = timed(pd.DataFrame([{"host": "c1-aramex.com", "domain": "c1-aramex.com", "brand": "Aramex", "feed": "openphish", "first_seen": "2026-12-03", "baseline": "no", "prev_ok": "2026-12-03", "outage_before": "no"},
                         {"host": "m1-aramex.com", "domain": "m1-aramex.com", "brand": "Aramex", "feed": "openphish", "first_seen": "2026-12-03", "baseline": "no", "prev_ok": "2026-12-03", "outage_before": "no"},
                         {"host": "u1-aramex.com", "domain": "u1-aramex.com", "brand": "Aramex", "feed": "openphish", "first_seen": "2026-12-04", "baseline": "no", "prev_ok": "2026-12-02", "outage_before": "yes"}]))
c5 = M.coverage(f5, r5)
rec("Coverage share = covered / (covered + missed); the uncertain entry is reported apart, not in the denominator",
    c5["covered"] == 1 and c5["uncertain"] == 1 and c5["evaluable"] == 2 and c5["share"] == 0.5
    and c5["by_feed"]["openphish"] == {"n": 2, "covered": 1, "uncertain": 1, "share": 0.5}, c5)
# I6. an entry already in one feed's baseline that later appears on the OTHER feed is not 'new' overall
r6 = timed(pd.DataFrame([{"host": "x-aramex.com", "domain": "x-aramex.com", "brand": "Aramex", "feed": "phishdb", "first_seen": "2026-12-01", "baseline": "yes", "prev_ok": "", "outage_before": ""},
                         {"host": "x-aramex.com", "domain": "x-aramex.com", "brand": "Aramex", "feed": "openphish", "first_seen": "2026-12-05", "baseline": "no", "prev_ok": "2026-12-05", "outage_before": "no"}]))
f6 = timed(pd.DataFrame([{"host": "x-aramex.com", "brand": "Aramex", "first_seen": "2026-12-04", "channels": "ct"}]))
c6, l6 = M.coverage(f6, r6), M.lead_time(f6, r6, "2026-12-01")
rec("Cross-feed baseline: left out of overall coverage and lead time (pre-existing), kept in the per-feed figure",
    c6["listed_fakes"] == 0 and c6["already_in_other_baseline"] == 1 and l6["pre_existing"] == 1 and l6["finds_later_listed"] == 0
    and c6["by_feed"].get("openphish", {}).get("n") == 1, (c6, l6))
# I7. records from before v3.4 have a date but no time: never turned into midnight, counted as date_only
f7 = pd.DataFrame([{"host": "d-aramex.com", "brand": "Aramex", "first_seen": "2026-12-04", "channels": "nrd", "first_seen_at": ""}])
r7 = timed(pd.DataFrame([{"host": "d-aramex.com", "domain": "d-aramex.com", "brand": "Aramex", "feed": "openphish", "first_seen": "2026-12-04", "baseline": "no", "prev_ok": "2026-12-04", "outage_before": "no"}]))
l7 = M.lead_time(f7, r7, "2026-12-01")
r7b = pd.DataFrame([{"host": "d-aramex.com", "domain": "d-aramex.com", "brand": "Aramex", "feed": "openphish", "first_seen": "2026-12-04", "baseline": "no", "prev_ok": "2026-12-04"}])
c7 = M.coverage(timed(f7.drop(columns="first_seen_at")), r7b)
rec("Date-only records: no invented midnight time; left out of lead time and coverage and counted",
    l7["date_only"] == 1 and l7["finds_later_listed"] == 0 and c7["date_only_excluded"] == 1 and c7["listed_fakes"] == 0
    and M.TS("2026-12-04") is None, (l7["date_only"], c7["date_only_excluded"]))

# ---------------------------------------------------------------- J. V3.5 final audit
# J1. every source is stamped when ITS answer returns (a ticking clock: +1 minute per reading), not with the run start
class Tick:
    def __init__(self, t): self.t = t
    def __call__(self):
        self.t += dt.timedelta(minutes=1); return self.t
FEEDS["2026-12-08T10:17:00"] = {"openphish": FEEDS["2026-12-07T04:17:00"]["openphish"] | {"aramex-j1.com"}, "phishdb": {"aramex-old-pdb.com"}}
FEEDS["2026-12-08T04:17:00"] = FEEDS["2026-12-07T04:17:00"]          # a normal run 6 h before, so the gap is normal
run_at("2026-12-08T04:17:00", "full", "04:17")
CT_HITS["aramex"] = {"aramex-j1.com": "2026-12-08T09:00:00"}
TODAY["d"] = "2026-12-08T10:17:00"
j1 = P.run(now=dt.datetime(2026, 12, 8, 10, 17), mode="light", scheduled="10:17", queued="2026-12-08T10:18:30Z",
           clock=Tick(dt.datetime(2026, 12, 8, 10, 17)), **{**kw, "ct": True})
fl = pd.read_csv(P.DATA / "flagged.csv", dtype=str, keep_default_na=False).set_index("host")
ref = pd.read_csv(P.DATA / "reference.csv", dtype=str, keep_default_na=False)
rj = ref[(ref.host == "aramex-j1.com") & (ref.feed == "openphish")].iloc[0]
found_at, listed_at = fl.loc["aramex-j1.com", "first_seen_at"], rj["first_seen_at"]
rec("Find stamped when its certificate search returned; feed entry when the feed snapshot was retrieved; neither is the run start",
    found_at > j1["run_at"] and listed_at == j1["openphish_checked_at"] and found_at < listed_at
    and j1["ct_started_at"] <= found_at <= j1["ct_finished_at"] and j1["google_checked_at"] > listed_at,
    {"run_at": j1["run_at"], "found": found_at, "listed": listed_at, "op": j1["openphish_checked_at"], "g": j1["google_checked_at"]})
gap_expect = round((dt.datetime.fromisoformat(j1["openphish_checked_at"]) - dt.datetime(2026, 12, 8, 4, 17)).total_seconds() / 3600, 1)
rec("Poll gap measured between the two feed retrievals, not between run starts", float(rj["poll_gap_hours"]) == gap_expect, (rj["poll_gap_hours"], gap_expect))
lt = M.lead_time(pd.read_csv(P.DATA / "flagged.csv", dtype=str, keep_default_na=False), ref, "2026-11-30")
expect = round((dt.datetime.fromisoformat(listed_at) - dt.datetime.fromisoformat(found_at)).total_seconds() / 3600, 1)
rec("Lead time = feed observation time − Brand Watch observation time (same run: minutes, not 0)", expect > 0 and expect in lt["all_lead_hours"], (expect, lt["all_lead_hours"]))
rec("A run records GitHub's creation time and its start delay", j1["queued_at"] == "2026-12-08T10:18:30" and str(j1["start_delay_min"]) == "0",
    {k: j1[k] for k in ("queued_at", "start_delay_min")})
runs_ = pd.read_csv(P.DATA / "runs.csv", dtype=str, keep_default_na=False)
rec("A scheduled run WITHOUT a creation time says its occurrence was reconstructed",
    runs_.loc[runs_.scheduled_at == "2026-12-07T10:17:00", "notes"].str.contains("reconstructed").all(), "")
# J2. a run delayed by more than a day keeps its own date; the next day's real occurrence still runs
TODAY["d"] = "2026-12-10T05:00:00"
j2 = P.run(now=dt.datetime(2026, 12, 10, 5, 0), mode="full", scheduled="04:17", queued="2026-12-09T04:20:00Z", **{**kw, "ct": True})
TODAY["d"] = "2026-12-10T05:10:00"
j3 = P.run(now=dt.datetime(2026, 12, 10, 5, 10), mode="full", scheduled="04:17", queued="2026-12-10T04:18:00Z", **{**kw, "ct": True})
rec("Run created 9 Dec 04:20 but started 10 Dec 05:00 -> occurrence 9 Dec 04:17, delay noted; the 10 Dec full run still runs",
    j2 is not None and j2["scheduled_at"] == "2026-12-09T04:17:00" and "after its scheduled time" in j2["notes"]
    and j3 is not None and j3["scheduled_at"] == "2026-12-10T04:17:00",
    (j2 and j2["scheduled_at"], j3 and j3["scheduled_at"]))
# J3. a legacy run with a date but no time: the gap is UNKNOWN (never midnight) and a new listing is uncertain
keep = P.DATA
P.DATA = Path(root) / "brandwatch" / "data_legacy_test"
shutil.rmtree(P.DATA, ignore_errors=True); P.DATA.mkdir(parents=True)
pd.DataFrame([{"date": "2026-12-01", "openphish_ok": "yes", "phishdb_ok": "no", "mode": ""}]).to_csv(P.DATA / "runs.csv", index=False)
FEEDS["2026-12-02T10:17:00"] = {"openphish": {"aramex-leg.com"}, "phishdb": None}
TODAY["d"] = "2026-12-02T10:17:00"
P.run(now=dt.datetime(2026, 12, 2, 10, 17), mode="light", scheduled="10:17", **{**kw, "ct": False})
rl = pd.read_csv(P.DATA / "reference.csv", dtype=str, keep_default_na=False).set_index("host")
rec("Last good download with no recorded time: no invented midnight; gap unknown; listing uncertain (unknown_poll_time)",
    rl.loc["aramex-leg.com", "prev_ok_at"] == "" and rl.loc["aramex-leg.com", "poll_gap_hours"] == ""
    and rl.loc["aramex-leg.com", "uncertain_reason"] == "unknown_poll_time" and rl.loc["aramex-leg.com", "outage_before"] == "yes",
    rl.loc["aramex-leg.com"].to_dict())
shutil.rmtree(P.DATA, ignore_errors=True); P.DATA = keep
# J4. one pre-existing rule: a baseline entry on login.evil-aramex.com makes evil-aramex.com pre-existing in BOTH measures
r8 = timed(pd.DataFrame([{"host": "login.evil-aramex.com", "domain": "evil-aramex.com", "brand": "Aramex", "feed": "phishdb", "first_seen": "2026-12-01", "baseline": "yes", "prev_ok": "", "outage_before": ""},
                         {"host": "evil-aramex.com", "domain": "evil-aramex.com", "brand": "Aramex", "feed": "openphish", "first_seen": "2026-12-05", "baseline": "no", "prev_ok": "2026-12-05", "outage_before": "no"}]))
f8 = timed(pd.DataFrame([{"host": "evil-aramex.com", "brand": "Aramex", "first_seen": "2026-12-04", "channels": "ct"}]))
c8, l8 = M.coverage(f8, r8), M.lead_time(f8, r8, "2026-12-01")
rec("Parent of a baseline host is pre-existing in lead time AND coverage (one rule); the other feed's own figure keeps it",
    l8["pre_existing"] == 1 and c8["listed_fakes"] == 0 and c8["already_in_other_baseline"] == 1 and c8["by_feed"]["openphish"]["n"] == 1, (c8, l8["pre_existing"]))
r9 = r8.assign(feed="openphish")
rec("Per feed, the same rule applies to the feed's own baseline", M.coverage(f8, r9)["by_feed"].get("openphish", {}).get("n", 0) == 0, M.coverage(f8, r9)["by_feed"])
yml2 = (Path(root) / ".github/workflows/brandwatch.yml").read_text()
rec("Workflow passes GitHub's creation time of the run (actions: read) to the pipeline",
    "actions: read" in yml2 and "--jq .created_at" in yml2 and '"${{ steps.created.outputs.at }}"' in yml2, "")

# ---------------------------------------------------------------- K. first live run (13 Dec): empty crt.sh answers
keep = P.DATA
P.DATA = Path(root) / "brandwatch" / "data_ct_test"
shutil.rmtree(P.DATA, ignore_errors=True); P.DATA.mkdir(parents=True)
S.fetch_ct = lambda kw_, since, latin=True: (({}, False, f"crt.sh gave an empty answer for '{kw_}' (counted as failed)", 0)
                                             if latin else ({}, True, "0 certificates, 0 new names", 0))
FEEDS["2026-12-13T10:17:00"] = {"openphish": set(), "phishdb": set()}
TODAY["d"] = "2026-12-13T10:17:00"
k1 = P.run(now=dt.datetime(2026, 12, 13, 10, 17), mode="light", scheduled="10:17", **{**kw, "ct": True})
nl = sum(1 for _, _, sc in P.ct_queries() if sc == "latin")
rec("Run where crt.sh answers every Latin search with an empty list: not 'full', empty answers counted and noted",
    k1["ct_status"] == "partial" and k1["ct_empty"] == nl and k1["ct_ok"] == len(P.ct_queries()) - nl
    and "came back empty" in k1["notes"], {k: k1[k] for k in ("ct_status", "ct_ok", "ct_empty", "ct_rows", "notes")})
# hourly backup trigger (dates after every other scenario, so no earlier test is affected)
b1 = run_at("2027-01-20T10:47:00", "light", "10:17")      # backup makes up a dropped 10:17 run
b2 = run_at("2027-01-20T11:30:00", "light", "10:17")      # GitHub's late 10:17 run afterwards: skipped
b3 = run_at("2027-01-21T00:47:00", "light", "22:17")      # after midnight: belongs to the PREVIOUS day's 22:17
rec("Backup run makes up a dropped occurrence; the late original is then skipped; after midnight = previous day's 22:17",
    b1 is not None and b1["scheduled_at"] == "2027-01-20T10:17:00" and b2 is None
    and b3 is not None and b3["scheduled_at"] == "2027-01-20T22:17:00",
    (b1 and b1["scheduled_at"], b2, b3 and b3["scheduled_at"]))
shutil.rmtree(P.DATA, ignore_errors=True); P.DATA = keep

print("TOTAL", sum(1 for r in R if r[1] == "PASS"), "/", len(R))
if len(sys.argv) > 2:
    pd.DataFrame(R, columns=["test", "result", "detail"]).to_csv(sys.argv[2], index=False)
