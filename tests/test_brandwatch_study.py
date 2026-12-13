# Brand Watch v3.7 – simulated 5-day study with the REAL engine; network sources replaced by controlled test data.
import os, sys, json, shutil, datetime as dt, random
root = sys.argv[1]; os.chdir(root); sys.path.insert(0, root)
import pandas as pd
import brandwatch.sources as S, brandwatch.pipeline as P, brandwatch.enrich as E
from brandwatch import measures as M, make_sample
R = []
def rec(test, ok, got=""): R.append((test, "PASS" if ok else "FAIL", str(got)[:160]))
def F(): return pd.read_csv(P.DATA / "flagged.csv", dtype=str, keep_default_na=False).set_index("host")

shutil.rmtree(P.DATA, ignore_errors=True)
P.CT_PAUSE = 0
P.MAX_POLL_GAP_H = 60     # this study simulates ONE run a day (with a skipped day): daily gaps are normal here, not missed polls
rng = random.Random(7)
normal = [f"{w}{rng.randint(1, 999)}.{t}" for w in ("shopnow", "bestdeals", "travelhub", "coffeeshop", "techzone")
          for t in ("com", "xyz", "top", "shop")] * 300                           # ~6,000 ordinary new names a day
HOMO = "аramex-pay.com".encode("idna").decode()                                   # Cyrillic "а"
ARAB = "ارامكس-شحن.com".encode("idna").decode()
DAYS = {"2026-12-05": ["aramex-delivery-ae.com", "emiratespost-pay.top", "vodafone-eg-bill.xyz", "etisallat-offer.com",
                       "cibeg-secure.net", HOMO, ARAB],
        "2026-12-06": ["aramex-parcel-ae.com", "em1ratespost-track.top", "instapay-eg.online", "takipcibegeni.com", "vodafone.ua", "ooredoo.tn"],
        "2026-12-07": ["alrajhi-update.com", "absher-verify.top"],
        "2026-12-08": ["salik-fines.top", "egyptpost-parcel.com", "fawry-help.com", "old-aramex-fake.com", "aramex-vodafone-track.com"]}
FAIL = {"2026-12-07"}
def fake_nrd(day):
    d = day.isoformat()
    if d in FAIL and not os.environ.get("BACK"):
        return [], False, "new-domain list not available (HTTP 503)"
    return normal + DAYS.get(d, []), True, "ok"
CT_EXTRA = {}
CT_SEEN = []
def fake_ct(kw, since, **k):
    CT_SEEN.append(kw)
    if kw == "talabat": return {}, False, "crt.sh failed (timeout)"
    if kw == "xn--mgba3aj3fl": return {"xn--mgba3aj3fl.com": "2026-12-05T10:00:00", "www.xn--mgba3aj3fl.com": "2026-12-05T10:00:00"}, True, "ok"   # ارامكس
    if kw == "xn----0mc2ap2ene": return {"xn----0mc2ap2ene.net": "2026-12-05T11:00:00"}, True, "ok"                                         # بنك-مصر
    base = {"aramex": {"aramex-track.ewp.live": "2026-12-05T08:00:00"}, "vodafone": {"myvodafone-eg.web.app": "2026-12-05T09:30:00"}}.get(kw, {})
    return {**base, **CT_EXTRA.get(kw, {})}, True, "ok"
FEED = {"openphish": set(), "phishdb": set()}
S.fetch_nrd, S.fetch_ct = fake_nrd, fake_ct
S.fetch_openphish = lambda: ([(h, "https://" + h + "/login") for h in FEED["openphish"]], True, "ok")
S.fetch_phishdb = lambda: ([(h, "http://" + h) for h in FEED["phishdb"]], True, "ok")
DNS = {"aramex-delivery-ae.com": ("live", "45.9.1.10", "yes", "ns1.evilhost.net;ns2.evilhost.net"),
       "aramex-parcel-ae.com": ("live", "45.9.1.10", "no", "ns1.other.net;ns2.other.net"),
       "emiratespost-pay.top": ("no-dns", "", "no", ""),
       "cibeg-secure.net": ("parked", "", "no", "ns1.sedoparking.com;ns2.sedoparking.com"),
       "vodafone-eg-bill.xyz": ("live", "104.21.5.5", "yes", "kim.ns.cloudflare.com;tom.ns.cloudflare.com"),
       "instapay-eg.online": ("live", "104.21.5.5", "no", "ann.ns.cloudflare.com;bob.ns.cloudflare.com"),
       "alrajhi-update.com": ("live", "203.0.113.7", "yes", "kate.ns.cloudflare.com;rob.ns.cloudflare.com"),
       "egyptpost-parcel.com": ("default-dns", "192.64.119.20", "yes", "dns1.registrar-servers.com;dns2.registrar-servers.com"),
       "absher-verify.top": ("no-dns", "", "no", "kate.ns.cloudflare.com;rob.ns.cloudflare.com")}
LATER = {}                                                                        # host -> status from a later day
def fake_dns(items):
    out = {}
    for h, d, plat in items:
        if plat:
            out[(h, d)] = {"dns_status": "hosted", "ips": "199.36.158.100", "mx": "no", "nameservers": ""}; continue
        st, ips, mx, ns = LATER.get(h) or DNS.get(h, ("no-dns", "", "no", ""))
        out[(h, d)] = {"dns_status": st, "ips": ips, "mx": mx, "nameservers": ns}
    return out
def fake_rdap(doms):
    return {d: {"registered": "2026-11-20" if "absher" in d or "alrajhi" in d else "",
                "registrar": "Evil Registrar LLC" if ("absher" in d or "alrajhi" in d) else "Some Registrar",
                "abuse_email": "abuse@registrar.example", "rdap_status": "ok"} for d in doms}
class Live:
    listed, partial = set(), False
    @staticmethod
    def safe_browsing(urls):
        return {u: {"status": "unavailable" if Live.partial and i % 2 else "listed" if any(h in u for h in Live.listed) else "not_listed", "threats": []}
                for i, u in enumerate(urls)}
SCANS = {}
os.environ["URLSCAN_API_KEY"] = "test"
E.urlscan_submit = lambda url: SCANS.setdefault(url, f"uuid-{len(SCANS)}")
E.urlscan_result = lambda u: ({"verdict": "malicious", "score": 100, "brands": "Aramex", "title": "Aramex – pay customs fee"}
                              if u == SCANS.get("https://aramex-delivery-ae.com/") and CALLS.append(u) is None and len(CALLS) > 1
                              else {"verdict": "pending"})
CALLS = []
kw = dict(live=Live, dns=fake_dns, rdap=fake_rdap, quiet=True, urlscan_wait=0)

FEED["phishdb"] = {"old-aramex-fake.com", "pay.emiratespost.ae.vape.com"}
r1 = P.run(dt.date(2026, 12, 6), **kw); f = F()
rec("Day 1: planted fakes found, ordinary names ignored",
    {"aramex-delivery-ae.com", "emiratespost-pay.top", "vodafone-eg-bill.xyz", "etisallat-offer.com", "cibeg-secure.net"} <= set(f.index)
    and not any(h.startswith(("shopnow", "coffeeshop")) for h in f.index), len(f))
rec("CT searches include every Arabic brand name (xn-- form), joined and hyphenated", "xn--mgba3aj3fl" in CT_SEEN and "xn----0mc2ap2ene" in CT_SEEN
    and int(r1["ct_arabic_searches"]) == 21 and int(r1["ct_searches"]) == len(P.ct_queries()), (r1["ct_arabic_searches"], r1["ct_searches"]))
rec("Arabic-name certificate find recorded with its query (provenance)", "xn--mgba3aj3fl.com" in f.index and "arabic:xn--mgba3aj3fl" in f.loc["xn--mgba3aj3fl.com", "ct_queries"]
    and f.loc["xn--mgba3aj3fl.com", "brand"] == "Aramex", f.loc["xn--mgba3aj3fl.com", ["ct_queries", "channels"]].tolist() if "xn--mgba3aj3fl.com" in f.index else "missing")
rec("Hyphenated Arabic query matches certificate names (hyphens kept)", "xn----0mc2ap2ene.net" in f.index and f.loc["xn----0mc2ap2ene.net", "brand"] == "Banque Misr", "")
rec("Partial CT failure reported as partial, not 'answered'", r1["ct_status"] == "partial" and M.source_status(r1)["certificate logs"] == "partial", (r1["ct_status"], r1["ct_ok"], r1["ct_searches"]))
rec("Homograph domain (Cyrillic а) caught", f.loc[HOMO, "match_type"] == "homograph", f.loc[HOMO, ["brand", "match_type"]].tolist())
rec("Arabic domain caught", f.loc[ARAB, "match_type"] == "arabic" and f.loc[ARAB, "brand"] == "Aramex", f.loc[ARAB, "keyword"])
rec("Own server + MX + action word + new -> High", f.loc["aramex-delivery-ae.com", "priority"] == "High" and "MX configured +1" in f.loc["aramex-delivery-ae.com", "reasons"], f.loc["aramex-delivery-ae.com", "reasons"])
rec("Rules version stamped on every find", (f["rules_version"] != "").all(), f["rules_version"].iloc[0])
rec("Certificate-log finds keep the CT timestamp", f.loc["aramex-track.ewp.live", "ct_first_logged"] == "2026-12-05T08:00:00" and f.loc["aramex-track.ewp.live", "channels"] == "ct", f.loc["aramex-track.ewp.live", ["channels", "ct_first_logged"]].tolist())
rec("New-domain finds keep the list date", f.loc["aramex-delivery-ae.com", "nrd_day"] == "2026-12-05" and f.loc["aramex-delivery-ae.com", "channels"] == "nrd", "")
rec("Parked -> Low", f.loc["cibeg-secure.net", "priority"] == "Low", f.loc["cibeg-secure.net", "reasons"])
rec("Not live yet but deceptive set-up -> Medium", f.loc["emiratespost-pay.top", "priority"] == "Medium", f.loc["emiratespost-pay.top", "reasons"])
rec("Every find has a written reason", (f["reasons"] != "").all(), "")
rec("Platform site: owner = the site, platform recorded", f.loc["myvodafone-eg.web.app", "domain"] == "myvodafone-eg.web.app" and f.loc["myvodafone-eg.web.app", "platform"] == "web.app"
    and f.loc["aramex-track.ewp.live", "platform"] == "ewp.live", f.loc["aramex-track.ewp.live", ["domain", "platform", "dns_status"]].tolist())
rec("Platform site: no registry lookup, no e-mail point", f.loc["myvodafone-eg.web.app", "registered"] == "" and "e-mail" not in f.loc["myvodafone-eg.web.app", "reasons"], f.loc["myvodafone-eg.web.app", "reasons"])
rec("Engine score kept separately", f["model_score"].astype(float).between(0, 1).all() and (f["model_level"] != "").all(), f["model_level"].value_counts().to_dict())
rec("urlscan submitted only for active Medium+ finds", set(SCANS) and all(f.loc[u.split("/")[2], "dns_status"] in ("live", "hosted", "default-dns") for u in SCANS), list(SCANS))
rec("Same server (non-CDN IP) -> one cluster", f.loc["aramex-delivery-ae.com", "cluster"] == "" , "only one member so far")
rec("Cloudflare-hosted find not clustered on day 1 (fixture must exist)", "vodafone-eg-bill.xyz" in f.index and f.loc["vodafone-eg-bill.xyz", "cluster"] == "", "")

FEED["openphish"] = {"emiratespost-pay.top", "aramex-someone-else.ewp.live", "other-vodafone.web.app"}; Live.listed = {"vodafone-eg-bill.xyz"}
CT_EXTRA["aramex"] = {"aramex-delivery-ae.com": "2026-12-07T11:00:00"}            # seen again through the other channel
LATER["emiratespost-pay.top"] = ("live", "198.51.100.9", "yes", "ns1.x.net;ns2.x.net")
LATER["etisallat-offer.com"] = ("unknown", "", "", "")                             # DNS service fails for this one
r2 = P.run(dt.date(2026, 12, 8), **kw); f = F()
ob = pd.read_csv(P.DATA / "observations.csv", dtype=str, keep_default_na=False)
e = ob[(ob.host == "etisallat-offer.com") & (ob.date == "2026-12-08")]
rec("Failed DNS check is recorded as check_error, and not read as a change", len(e) == 1 and e.obs_status.iloc[0] == "check_error"
    and f.loc["etisallat-offer.com", "dns_status"] == "no-dns" and int(r2["dns_errors"]) == 1, e.values.tolist())
del LATER["etisallat-offer.com"]
rec("Day 2: missing list day written in notes", "not available" in r2["notes"], r2["notes"])
rec("Weaponisation: dormant find became live", f.loc["emiratespost-pay.top", "became_live"] == "2026-12-08" and str(r2["became_live"]) == "1", r2["became_live"])
rec("Listed by Google -> 'Listed' (threat intel), not 'confirmed impersonation'", f.loc["vodafone-eg-bill.xyz", "priority"] == "Listed" and f.loc["vodafone-eg-bill.xyz", "intel_status"] == "listed"
    and f.loc["vodafone-eg-bill.xyz", "reasons"].startswith("on threat intelligence: Google"), f.loc["vodafone-eg-bill.xyz", "reasons"][:60])
rec("Overlap: source text regenerated from both channels", f.loc["aramex-delivery-ae.com", "source"] == "certificate logs + new-domain list", f.loc["aramex-delivery-ae.com", "source"])
rec("Overlap: a find seen by both channels is recorded once with both", f.loc["aramex-delivery-ae.com", "channels"] == "ct;nrd" and f.loc["aramex-delivery-ae.com", "ct_first_logged"] == "2026-12-07T11:00:00",
    f.loc["aramex-delivery-ae.com", ["channels", "ct_first_logged"]].tolist())
rec("Allowlisted established domains are never reported", "vodafone.ua" not in f.index and "ooredoo.tn" not in f.index, "")
rec("First DNS state preserved after it changes", f.loc["emiratespost-pay.top", "first_dns_status"] == "no-dns" and f.loc["emiratespost-pay.top", "dns_status"] == "live", "")
rec("Same server -> cluster with reason", f.loc["aramex-delivery-ae.com", "cluster"] != "" and f.loc["aramex-delivery-ae.com", "cluster"] == f.loc["aramex-parcel-ae.com", "cluster"]
    and "shared server 45.9.1.10" in f.loc["aramex-parcel-ae.com", "cluster_reason"], f.loc["aramex-parcel-ae.com", ["cluster", "cluster_reason"]].tolist())
rec("Another site on the same platform does NOT confirm ours", f.loc["aramex-track.ewp.live", "openphish_first"] == "" and f.loc["myvodafone-eg.web.app", "openphish_first"] == "",
    f.loc["aramex-track.ewp.live", ["openphish_first", "priority"]].tolist())
rec("Platform sites are never clustered by the platform's servers", f.loc["aramex-track.ewp.live", "cluster"] == "" and f.loc["myvodafone-eg.web.app", "cluster"] == "", "")
rec("Two finds on the same Cloudflare IP are NOT one operator (both fixtures must exist)", {"vodafone-eg-bill.xyz", "instapay-eg.online"} <= set(f.index)
    and f.loc["vodafone-eg-bill.xyz", "cluster"] == "" and f.loc["instapay-eg.online", "cluster"] == "",
    f.loc[["vodafone-eg-bill.xyz", "instapay-eg.online"], "cluster"].tolist() if {"vodafone-eg-bill.xyz", "instapay-eg.online"} <= set(f.index) else "missing")

os.environ["BACK"] = "1"
DNS["fawry-help.com"] = ("unknown", "", "", "")                                    # first check fails
FEED["phishdb"] |= {"aramex-parcel-ae.com", "brand-new-aramex-fake.com", "aramex.hacked-site.org", "emiratespost-pay.ae"}
r3 = P.run(dt.date(2026, 12, 9), **kw); f = F()
rec("Registrar default DNS -> +1 not +2 (fixture must exist)", "egyptpost-parcel.com" in f.index and "default DNS (may be a placeholder) +1" in f.loc["egyptpost-parcel.com", "reasons"],
    f.loc["egyptpost-parcel.com", "reasons"] if "egyptpost-parcel.com" in f.index else "found on day 3")
rec("Day 3: missed list day caught up", "2026-12-07" in r3["nrd_days"] and "alrajhi-update.com" in f.index, r3["nrd_days"])
rec("Same name servers + registrar within 14 days -> cluster", f.loc["alrajhi-update.com", "cluster"] != "" and f.loc["alrajhi-update.com", "cluster"] == f.loc["absher-verify.top", "cluster"],
    f.loc["alrajhi-update.com", "cluster_reason"])
rec("urlscan verdict picked up next day -> Listed", f.loc["aramex-delivery-ae.com", "urlscan_verdict"] == "malicious" and f.loc["aramex-delivery-ae.com", "priority"] == "Listed",
    f.loc["aramex-delivery-ae.com", ["urlscan_verdict", "priority"]].tolist())
rec("No duplicates", not f.reset_index().duplicated(["host", "brand"]).any(), len(f))
rec("Running twice on one day does nothing", P.run(dt.date(2026, 12, 9), **kw) is None)
LATER["aramex-parcel-ae.com"] = ("no-dns", "", "no", "")                          # goes offline
LATER["fawry-help.com"] = ("live", "198.51.100.77", "no", "ns1.y.net;ns2.y.net")    # was never OBSERVED inactive
Live.partial = True
r4 = P.run(dt.date(2026, 12, 10), **kw)
f = F()
rec("Google partial failure reported as partial", r4["google_status"] == "partial" and "Google Safe Browsing partial" in r4["notes"], (r4["google_status"], r4["notes"]))
rec("'Became active' needs an observed inactive state (not after unknown)", f.loc["fawry-help.com", "became_live"] == "" and f.loc["fawry-help.com", "dns_status"] == "live",
    f.loc["fawry-help.com", ["first_dns_status", "became_live"]].tolist())
rec("www. and bare name from one certificate = one find", "www.xn--mgba3aj3fl.com" not in f.index and "xn--mgba3aj3fl.com" in f.index, "")
rec("Went inactive recorded (alert stays)", f.loc["aramex-parcel-ae.com", "went_inactive"] == "2026-12-10" and f.loc["aramex-parcel-ae.com", "first_seen"] == "2026-12-08", f.loc["aramex-parcel-ae.com", ["went_inactive", "priority"]].tolist())
ob = pd.read_csv(P.DATA / "observations.csv", dtype=str, keep_default_na=False)
rec("Observation history is append-only", len(ob[ob.host == "aramex-parcel-ae.com"]) >= 3 and set(ob[ob.host == "aramex-parcel-ae.com"].dns_status) >= {"live", "no-dns"}, ob[ob.host == "aramex-parcel-ae.com"][["date", "dns_status"]].values.tolist())
s = json.loads((P.DATA / "summary.json").read_text())
ew, cv = s["lead_time"], s["coverage"]
rec("Lead time in hours: aramex-parcel-ae found 12-08 04:17, listed 12-09 04:17 -> 24 h ahead", ew["found_before_listing"] >= 1 and ew["median_hours_ahead"] == 24.0 and ew["unit"] == "hours", ew)
rec("Coverage with interval and explained misses", cv["listed_fakes"] == 7 and cv["covered"] == 2 and cv["ci"] and
    any("someone else's site" in k for k in cv["misses"]) and any("country ending" in k for k in cv["misses"]), cv)
rec("Lead time: a find already on a feed at baseline is pre-existing, not a negative lead", ew["pre_existing"] >= 1 and -72.0 not in ew["all_lead_hours"]
    and ew["basis"].startswith("OpenPhish"), {k: ew[k] for k in ("pre_existing", "listed_before_we_found", "all_lead_hours")})
rec("Lead time: Google reported apart (censored)", "listed_at_detection" in ew["google"], ew["google"])
rec("Channel contribution by query script", s["channels"]["ct_arabic_query"] >= 2, s["channels"])
rec("Summary counts", s["listed"] >= 2 and s["became_live"] == 1 and s["went_inactive"] == 1 and len(s["clusters"]) == 2, {k: s[k] for k in ("finds", "listed", "active_now", "became_live", "went_inactive")})
rec("Channel contribution and overlap", s["channels"]["both"] == 1 and s["channels"]["certificate_logs_only"] == 4, s["channels"])
rec("Coverage per feed and per brand", set(cv["by_feed"]) == {"openphish", "phishdb"} and "Aramex" in cv["by_brand"], cv["by_feed"])
rec("Run time stamp for freshness", s["last_finished_utc"] != "" and s["rules_version"].startswith("bw-"), s["last_finished_utc"])
rec("Data-health log shows the failed day honestly", [h["nrd_ok"] for h in s["health"]] == ["yes", "no", "yes", "yes"], [h["nrd_ok"] for h in s["health"]])
# labels -> precision, per level, AUCs, kappa
make_sample.main(150)
todo = pd.read_csv(P.DATA / "labels_todo.csv", dtype=str, keep_default_na=False)
rec("Small study -> ALL finds labelled (no sampling)", len(todo) == len(f), (len(todo), len(f)))
dz = pd.read_csv(P.DATA / "sample_design.csv", dtype=str, keep_default_na=False)
rec("Design file written (census, evidence links shown) and kept off the sheet", set(dz.design) == {"census"} and set(dz.evidence_links) == {"yes"}
    and "stratum" not in todo.columns, dz.columns.tolist())
rec("Two brands on one host -> two review rows", (todo.host == "aramex-vodafone-track.com").sum() == 2, "")
rec("Labelling sheet is blind (no priority, reasons, intel or scores)", not {"priority", "reasons", "points", "model_score", "dns_status", "intel_status", "google_first"} & set(todo.columns), list(todo.columns))
lab = {"cibeg-secure.net": "legitimate", "myvodafone-eg.web.app": "legitimate", "instapay-eg.online": "unknown", "salik-fines.top": "inactive"}
todo["label"] = [lab.get(h, "impersonation" if i % 3 else "suspicious") for i, h in enumerate(todo.host)]
todo["label2"] = todo["label"]; todo.loc[todo.index[:2], "label2"] = "suspicious"
todo.to_csv(P.DATA / "labels.csv", index=False)
pr = M.precision(F().reset_index())
rec("Strict precision headline + broad second, both with intervals", pr["precision"] is not None and pr["ci"][0] <= pr["precision"] <= pr["ci"][1]
    and pr["precision_broad"] >= pr["precision"] and pr["ci_broad"], {k: pr[k] for k in ("judged", "precision", "precision_broad")})
rec("Precision per priority level", set(pr["by_priority"]) >= {"Low"}, pr["by_priority"])
rec("Precision at every score threshold", len(pr["by_threshold"]) >= 3 and pr["by_threshold"][0]["n"] == pr["judged"], [(t["min_points"], t["n"], t["precision"]) for t in pr["by_threshold"]][:5])
rec("'unknown' not judged, 'inactive' counts against", pr["counts"].get("unknown") == 1 and pr["judged"] == pr["labelled"] - 1, pr["counts"])
cl = pd.read_csv(P.DATA / "clusters_todo.csv", dtype=str, keep_default_na=False); cl["label"] = ["related", "unrelated"][:len(cl)]
cl.to_csv(P.DATA / "cluster_labels.csv", index=False)
cq = M.cluster_quality(); rec("Cluster review measured", cq["reviewed"] == 2 and cq["precision"] == 0.5, cq)
rec("AUC of URL model vs priority points computed", pr["auc_model_score"] is not None and pr["auc_priority_points"] is not None, (pr["auc_model_score"], pr["auc_priority_points"]))
rec("Review described as score-blind, not evidence-blind", "NOT blind to external threat intelligence" in pr["blinding"], pr["blinding"][:80])
rec("Cluster metric named 'manual cluster precision', unit = cluster", cq["metric"] == "manual cluster precision" and cq["unit"] == "cluster", "")
rec("Cohen's kappa for second labeller", pr["kappa"] is not None and pr["kappa"] < 1, pr["kappa"])
rec("Wilson interval known value (8/10 -> 0.49–0.94)", M.wilson(8, 10) == [0.49, 0.943], M.wilson(8, 10))
rec("AUC known value", M.auc([0.9, 0.8, 0.3, 0.1], [1, 1, 0, 0]) == 1.0 and M.auc([0.5, 0.5], [1, 0]) == 0.5, "")

# ---- synthetic checks of the evaluation maths (independent of the simulated study) ----
import shutil as _sh
bk = P.DATA.parent / "data_bk"; _sh.copytree(P.DATA, bk, dirs_exist_ok=True)
for fn in ("sample_design.csv",): (P.DATA / fn).unlink(missing_ok=True)
syn = pd.DataFrame([
    {"host": "a.com", "brand": "Aramex", "priority": "High", "points": "5", "model_score": "0.9", "intel_status": "not listed"},
    {"host": "a.com", "brand": "Vodafone", "priority": "Low", "points": "1", "model_score": "0.9", "intel_status": "not listed"},
    {"host": "b.com", "brand": "CIB", "priority": "Listed", "points": "1", "model_score": "0.2", "intel_status": "listed"},
    {"host": "c.com", "brand": "Salik", "priority": "Medium", "points": "2", "model_score": "0.6", "intel_status": "not listed"},
    {"host": "d.com", "brand": "Fawry", "priority": "Medium", "points": "3", "model_score": "0.4", "intel_status": "not listed"}])
pd.DataFrame([{"host": "a.com", "brand": "Aramex", "label": "impersonation"}, {"host": "a.com", "brand": "Vodafone", "label": "legitimate"},
              {"host": "b.com", "brand": "CIB", "label": "legitimate"}, {"host": "c.com", "brand": "Salik", "label": "impersonation"},
              {"host": "d.com", "brand": "Fawry", "label": "legitimate"}]).to_csv(P.DATA / "labels.csv", index=False)
p2 = M.precision(syn)
rec("Labels joined on host + brand (same host, two brands)", p2["by_priority"]["High"] == {"n": 1, "precision": 1.0, "ci": M.wilson(1, 1)}
    and p2["by_priority"]["Low"]["precision"] == 0.0 and p2["unmatched_labels"] == 0, p2["by_priority"])
rec("Priority AUC uses raw points only (listing not added)", p2["auc_priority_points"] == M.auc([5, 1, 1, 2, 3], [1, 0, 0, 1, 0])
    and p2["auc_points_plus_intel"] == M.auc([5, 1, 11, 2, 3], [1, 0, 0, 1, 0]) and p2["auc_priority_points"] != p2["auc_points_plus_intel"],
    (p2["auc_priority_points"], p2["auc_points_plus_intel"]))
t3 = [t for t in p2["by_threshold"] if t["min_points"] == 3][0]
rec("Score thresholds do not force listed finds in", t3["n"] == 2, t3)
rec("Precision by threat-intel status reported apart", p2["by_intel"]["listed"]["n"] == 1, p2["by_intel"])
# stratified design: High N=100 (2 reviewed, both impersonation), Low N=300 (2 reviewed, 1 of 2)
syn2 = pd.DataFrame([{"host": f"h{i}.com", "brand": "Aramex", "priority": lv, "points": "4", "model_score": "0.5", "intel_status": "not listed"}
                     for i, lv in enumerate(["High", "High", "Low", "Low"])])
pd.DataFrame([{"host": f"h{i}.com", "brand": "Aramex", "label": lb} for i, lb in enumerate(["impersonation", "impersonation", "impersonation", "legitimate"])]
             ).to_csv(P.DATA / "labels.csv", index=False)
pd.DataFrame([{"host": f"h{i}.com", "brand": "Aramex", "stratum": lv, "N_h": n, "n_h": 2, "design": "stratified", "evidence_links": "no"}
              for i, (lv, n) in enumerate([("High", 100), ("High", 100), ("Low", 300), ("Low", 300)])]).to_csv(P.DATA / "sample_design.csv", index=False)
p3 = M.precision(syn2)
rec("Stratified sample -> population-weighted precision (0.625, not 0.75)", p3["precision"] == 0.625 and p3["precision_unweighted"] == 0.75
    and p3["ci"][0] <= 0.625 <= p3["ci"][1] and "stratified" in p3["design"] and "evidence-blind" in p3["blinding"], (p3["precision"], p3["ci"], p3["design"]))
_sh.rmtree(P.DATA); _sh.move(str(bk), str(P.DATA))
import brandwatch.make_allowlist as MA, hashlib
pv = json.loads((P.DATA.parent / "allowlist_provenance.json").read_text())
al = [l for l in (P.DATA.parent / "allowlist.txt").read_text().splitlines() if l and not l.startswith("#")]
rec("Allowlist provenance: count, rules version and input hash recorded", pv["matches"] == len(al) and len(pv["input_sha256"]) == 64 and pv["unique_domains"] == 1000000, (pv["matches"], len(al)))
out = pd.DataFrame(R, columns=["test", "result", "detail"]); out.to_csv(sys.argv[2], index=False)
print(out.to_string()); print("TOTAL", (out.result == "PASS").sum(), "/", len(out))
