# Brand check (on-demand) – functional tests with the network replaced. Run from a copy of the repository:
#     python tests/test_brandcheck.py <copy> tests/results/brandcheck.csv
import sys, os, re, datetime as dt
root = sys.argv[1] if len(sys.argv) > 1 else "."
os.chdir(root); sys.path.insert(0, root)
import pandas as pd
from brandwatch import brandcheck as B, enrich as E, sources as S
R = []
def rec(t, ok, d=""): R.append((t, "PASS" if ok else "FAIL", str(d)[:160]))

TODAY = dt.date.today()
EXIST = {"aramex.xyz", "aramex-track.com", "aram3x.com", "aramx.net", "aramex.net", "aramex-pay.online"}
UNKNOWN = {"aramex.vip"}
def fake_registered(d):
    return "yes" if d in EXIST else "unknown" if d in UNKNOWN else "no"
DNS = {"aramex-track.com": {"dns_status": "live", "mx": "yes", "nameservers": "ns1.evil-host.ru", "ns_ok": "yes"},
       "aram3x.com": {"dns_status": "default-dns", "mx": "no", "nameservers": "dns1.registrar-servers.com", "ns_ok": "yes"},
       "aramx.net": {"dns_status": "parked", "mx": "no", "nameservers": "ns1.sedoparking.com", "ns_ok": "yes"},
       "aramex.net": {"dns_status": "live", "mx": "yes", "nameservers": "ns1.aramex.com;ns2.aramex.com", "ns_ok": "yes"},
       "aramex.com": {"dns_status": "live", "mx": "yes", "nameservers": "ns1.aramex.com;ns2.aramex.com", "ns_ok": "yes"},
       "aramex.xyz": {"dns_status": "no-dns", "mx": "no", "nameservers": "", "ns_ok": "yes"},
       "aramex-pay.online": {"dns_status": "live", "mx": "no", "nameservers": "ns1.cheap.host", "ns_ok": "yes"},
       "aramex-ksa-delivery.web.app": {"dns_status": "hosted", "mx": "no", "nameservers": "", "ns_ok": "n/a"}}
def fake_dns(host, domain, platform=""):
    d = DNS.get(host) or DNS.get(domain) or {"dns_status": "unknown", "mx": "no", "nameservers": "", "ns_ok": "no"}
    return {"dns_check": "complete", "ips": "", "ipv6": "", **d}
CT_CALLS = []
def fake_ct(keyword, since, latin=True):
    CT_CALLS.append(keyword)
    if keyword == "aramex":
        return ({"aramex-ksa-delivery.web.app": "2026-12-10T08:00:00", "www.aramex.com": "2026-12-11T00:00:00",
                 "mail.aramex.net": "2026-12-01T00:00:00", "aramex-track.com": "2026-12-09T00:00:00"}, True, "ok", 4)
    return ({}, False, f"crt.sh failed for '{keyword}' (timeout)", 0)
class FakeLive:
    def safe_browsing(self, urls):
        return {u: {"status": "listed" if "aramex-pay" in u else "not_listed", "threats": []} for u in urls}
def fake_rdap(domains, live, deadline=90, workers=6):
    reg = {"aramex-track.com": 3, "aram3x.com": 200, "aramex-pay.online": 10, "aramex.net": 4000}
    return {d: {"registered": (TODAY - dt.timedelta(days=reg[d])).isoformat() if d in reg else "", "registrar": "NameCheap",
                "abuse_email": "abuse@registrar.example", "rdap_status": "ok" if d in reg else "not found"} for d in domains}
B._registered, E.dns_check, S.fetch_ct, E.rdap_many = fake_registered, fake_dns, fake_ct, fake_rdap
B.time.sleep = lambda s: None

# -------- generator
b = B.make_brand("Aramex", "https://www.aramex.com/eg/en")
rec("Brand from name + official site", b["keywords"] == ["aramex"] and b["official"] == ["aramex.com"], b)
c = B.candidates(b)
rec("Official site is never a candidate", "aramex.com" not in c, len(c))
rec("Candidates cover misspellings, look-alike letters, hyphens and brand + word",
    all(x in c for x in ("aramx.com", "aram3x.com", "ara-mex.com", "aramex-track.com", "aramex.xyz")), "")
rec("Short names (< 4 letters) are not used as keywords", B.make_brand("CIB", "cibeg.com")["keywords"] == ["cibeg"], "")
rec("Extra spellings are added", B.make_brand("Etisalat", "etisalat.ae", "e&, eand")["keywords"] == ["etisalat", "eand"], "")
try:
    B.scan("", ""); bad = False
except ValueError:
    bad = True
rec("Empty input refused with a message", bad, "")

# -------- matcher (certificate-log names)
rec("Matcher: brand + word", B.matches("aramex-track.xyz", b) == ("combo", "track"), B.matches("aramex-track.xyz", b))
rec("Matcher: official site and its subdomains never match", B.matches("www.aramex.com", b) is None, "")
rec("Matcher: unrelated name does not match", B.matches("example-shop.com", b) is None, "")

# -------- full scan with simulated network
rows, info = B.scan("Aramex", "aramex.com", live=FakeLive())
by = {r["host"]: r for r in rows}
rec("Only names that exist are returned", set(by) == EXIST | {"aramex-ksa-delivery.web.app"} - set() - {"aramex.com"}, sorted(by))
rec("Certificate-log copy on a free platform is added (official names dropped)",
    "aramex-ksa-delivery.web.app" in by and by["aramex-ksa-delivery.web.app"]["source"] == "certificate log"
    and "www.aramex.com" not in by and "mail.aramex.net" not in by, "")
rec("Same name servers as the official site -> 'probably yours'", by["aramex.net"]["same_ns_as_official"] == "yes"
    and by["aramex-track.com"]["same_ns_as_official"] == "", "")
rec("Google-listed look-alike is 'Listed'", by["aramex-pay.online"]["priority"] == "Listed", by["aramex-pay.online"]["priority"])
rec("Live, mail, brand-new, action word -> High with reasons", by["aramex-track.com"]["priority"] == "High"
    and "MX configured" in by["aramex-track.com"]["reasons"] and "action word 'track'" in by["aramex-track.com"]["reasons"],
    by["aramex-track.com"]["reasons"])
rec("Look-alike letters earn the deceptive-spelling point", "deceptive spelling (lookalike)" in by["aram3x.com"]["reasons"], by["aram3x.com"]["reasons"])
rec("Parked look-alike ranks Low", by["aramx.net"]["priority"] == "Low", by["aramx.net"]["priority"])
rec("'Probably yours' rows sort last", rows[-1]["host"] == "aramex.net", [r["host"] for r in rows])
rec("Names without an answer are counted, not read as free", info["unknown"] == 1, info["unknown"])
rec("Scan info: version, rules, counts", info["version"].startswith("bc-") and info["checked"] == len(c) and info["found"] == len(rows), info)

# failed certificate search is reported, never read as 'nothing found'
rows2, info2 = B.scan("Fawry", "fawry.com", live=FakeLive())
rec("Failed certificate search is noted", len(info2["ct_notes"]) == 1 and "failed" in info2["ct_notes"][0], info2["ct_notes"])
rows3, info3 = B.scan("Aramex", "aramex.com", use_ct=False, live=FakeLive())
rec("Certificate search can be switched off", "aramex-ksa-delivery.web.app" not in {r["host"] for r in rows3} and info3["ct_names"] == 0, "")

# fixes after the first 17-brand scan (bc-1.1)
cf = B.candidates(B.make_brand("Fawry", "fawry.com"))
rec("Short names: no misspellings (awry.com), look-alike letters kept (f4wry.com)", "awry.com" not in cf and "f4wry.com" in cf, "")
cs = B.candidates(B.make_brand("Saudi Post", "splonline.com.sa", "splonline, saudipost"), 900)
rec("Each keyword gets its own share of names", sum(d.startswith("saudipost") for d in cs) > 100 and sum(d.startswith("splonline") for d in cs) > 100, "")
rec("Registered more than 2 years ago: one point down, reason shown", "years ago −1" in by["aramex.net"]["reasons"]
    and by["aramex.net"]["points"] == 2, (by["aramex.net"]["points"], by["aramex.net"]["reasons"]))

# several official sites: none is ever reported
bv = B.make_brand("Vodafone", "vodafone.com.eg, vodafone.com, vodafone.qa")
cv = B.candidates(bv)
rec("Several official sites: all excluded", bv["official"] == ["vodafone.com.eg", "vodafone.com", "vodafone.qa"]
    and not ({"vodafone.com", "vodafone.qa"} & set(cv)), bv["official"])

# the 17-brand job (brandcheck_run) with the same simulated network
import types, json, shutil
sys.modules["live_check"] = FakeLive()
from brandwatch import brandcheck_run as RUN
from brandwatch.brands import BRANDS
outdir = __import__("pathlib").Path(root) / "brandwatch" / "data" / "brandcheck"
shutil.rmtree(outdir, ignore_errors=True)
RUN.main()
summ = json.loads(next(outdir.glob("*_summary.json")).read_text())
res = pd.read_csv(next(outdir.glob("*_results.csv")))
rec("17-brand job: every brand scanned, results + summary saved", len(summ["brands"]) == len(BRANDS)
    and all("error" not in v for v in summ["brands"].values()) and set(res.brand) >= {"Aramex"}, list(summ["brands"])[:3])
sa = summ["brands"]["Aramex"]
rec("17-brand job: official sites from the brand list are never reported (aramex.net is official)",
    "aramex.net" not in set(res.host) and sa["lookalikes"] == sa["found"] - sa["probably_own"], sa)
shutil.rmtree(outdir, ignore_errors=True)

# -------- web page
import app
page, path = app.bc_view("Aramex", "aramex.com", "", "", True, progress=lambda *a, **k: None)
hrefs = re.findall(r'href="([^"]+)"', page)
rec("Page headline counts look-alikes (not 'probably yours')", re.search(r"<h2>(\d+) look-alike", page).group(1) == str(len(rows) - 1), "")
rec("No link points at a look-alike site", all(h.startswith(("https://safebrowsing.google.com", "mailto:", "https://urlscan.io/result/")) for h in hrefs), hrefs[:3])
rec("Website names shown defanged", "aramex-track[.]com" in page and ">aramex-track.com<" not in page, "")
rec("Report links sit behind the evidence step", page.count('<details class="act-d">') >= 1 and "false report can harm" in page, "")
rec("'Probably yours' section explains itself", "Probably yours" in page and "same DNS set-up" in page, "")
d = pd.read_csv(path)
rec("Download has every row and readable columns", len(d) == len(rows) and {"priority", "reasons", "host", "registered"} <= set(d.columns), list(d.columns)[:6])
empty_page, _ = app.bc_view("Zzzqx", "zzzqx-example.com", "", "", False, progress=lambda *a, **k: None)
rec("No look-alikes: friendly message", "None of the look-alike names we tried exist" in empty_page, "")

for t, r, dd in R:
    print(f"{r} {t} {dd if r == 'FAIL' else ''}")
print("TOTAL", sum(1 for r in R if r[1] == "PASS"), "/", len(R))
if len(sys.argv) > 2:
    pd.DataFrame(R, columns=["test", "result", "detail"]).to_csv(sys.argv[2], index=False)
