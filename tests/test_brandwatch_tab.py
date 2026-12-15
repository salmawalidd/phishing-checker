import os, sys, re, shutil
os.chdir(sys.argv[1]); sys.path.insert(0, sys.argv[1])
os.environ["BRANDWATCH_DATA_URL"] = "https://raw.githubusercontent.com/nobody-xyz/none/main/brandwatch/data"   # unreachable -> local
import app, pandas as pd
R = []
def rec(t, ok, d=""): R.append((t, "PASS" if ok else "FAIL", str(d)[:140]))
h2 = lambda p: re.search(r"<h2>(.*?)</h2>", p).group(1)
page, f = app.bw_view("All", "All", "All", "All", "Whole study")
rec("Headline counts Listed + High, says 'suspected' and 'review'", re.match(r"\d+ suspected brand cop(y|ies) needs? review", h2(page)) is not None, h2(page))
rec("Report links sit behind a 'check the evidence first' step", page.count('<details class="act-d">') > 0 and "false report can harm" in page, page.count('<details class="act-d">'))
rec("Score terms: Listed, MX configured, Brand Impersonation Priority Score", "Brand Impersonation Priority Score" in page and "MX configured" in page and "Confirmed" not in page and "can send e-mail" not in page, "")
rec("Rules version shown", "rules bw-3.7" in page, "")
hrefs = re.findall(r'href="([^"]+)"', page)
rec("No link points at a fake site", all(h.startswith(("https://safebrowsing.google.com", "mailto:", "https://urlscan.io/result/")) for h in hrefs), len(hrefs))
rec("Google report link carries the encoded URL", any("report_phish/?url=https%3A//" in h for h in hrefs), "")
rec("Registrar abuse e-mail prefilled", any(h.startswith("mailto:abuse@registrar.example?subject=") for h in hrefs), "")
rec("Arabic domain shown readably", "ارامكس" in page and "xn--" in page, "")
rec("Every feed row has a reason", page.count('class="reasons-cell"') == len(pd.read_csv(f)) and 'reasons-cell"></td>' not in page, page.count('class="reasons-cell"'))
d = pd.read_csv(f)
import urllib.parse as _u
mail = _u.unquote(page)
rec("Registrar e-mail is non-accusatory", "potential brand-impersonation concern" in mail and "not independently established" in mail
    and " impersonates " not in mail.split("mailto:")[1] if "mailto:" in mail else False, "")
rec("Health headline shows partial sources (not 'all answered')", "certificate logs partial" in page and "Google Safe Browsing partial" in page and "fully available" not in page, "")
rec("Health table has a partial state and search counts", 'dot2 part' in page and "/" in page.split("Data sources")[1][:3000], "")
rec("Measures renamed and caveated", all(k in page for k in ("Manual cluster precision", "Rule score vs URL model", "Points + listing combined",
    "not the real-world share", "Raw Brand Impersonation Priority Score points only", "NOT blind to external threat intelligence")), "")
rec("Download = all finds with readable columns", len(d) == len(pd.read_csv("brandwatch/data/flagged.csv")) and "ct_queries" in d and {"priority", "reasons", "abuse_email", "cluster"} <= set(d.columns), list(d.columns)[:6])
p2, f2 = app.bw_view("Aramex", "All", "All", "All", "Whole study"); rec("Brand filter", set(pd.read_csv(f2).brand) == {"Aramex"}, len(pd.read_csv(f2)))
p3, f3 = app.bw_view("All", "Banks", "All", "All", "Whole study"); rec("Sector filter", set(pd.read_csv(f3).sector) == {"Bank"} and set(pd.read_csv(f3).sector_group) == {"Banks"}, set(pd.read_csv(f3).brand))
p4, f4 = app.bw_view("All", "All", "Listed", "All", "Whole study"); rec("Priority filter", set(pd.read_csv(f4).priority) == {"Listed"}, len(pd.read_csv(f4)))
p5, f5 = app.bw_view("All", "All", "All", "Live website", "Whole study"); rec("Status filter", set(pd.read_csv(f5).dns_status) <= {"live", "hosted"} and len(pd.read_csv(f5)) > 0, set(pd.read_csv(f5).dns_status))
rec("Platform site shown with its platform", "Site on web.app" in page or "Site on ewp.live" in page, "")
p6, f6 = app.bw_view("All", "All", "All", "All", "Last 7 days"); rec("Period filter", pd.read_csv(f6).first_seen.min() >= "2026-12-04", "")
p7, f7 = app.bw_view("Salik", "All", "Listed", "All", "Whole study"); rec("Empty selection handled", "No finds match" in p7, "")
rec("Clusters shown with evidence, framed as a lead", "shared server 45.9.1.10" in page and "name servers + registrar" in page and "not proof of one attacker" in page, "")
rec("Quality section: renamed measures, intervals, thresholds", all(k in page for k in ("Threat-intelligence lead time", "Reference-feed coverage", "Precision (strict)", "95% CI", "Why listed brand copies were missed", "Precision at each score threshold", "Collection channels")), "")
rec("Feed rows show collection channel", "certificate log" in page.lower() or "new-domain list" in page.lower(), "")
rec("Dropdown choices", app.bw_brands()[0] == "All" and app.bw_sectors() == ["All", "Banks", "Payments", "Telecom", "Delivery & post", "Government services"], app.bw_sectors())
rec("Results by sector panel", all(g in page for g in ("Results by sector", "Banks", "Payments", "Telecom", "Delivery &amp; post", "Government services")), "")
import datetime as _dt
# stale data: last finished run 3 days ago -> warning banner
shutil.copytree("brandwatch/data", "/tmp/bwstale", dirs_exist_ok=True)
ru = pd.read_csv("/tmp/bwstale/runs.csv", dtype=str, keep_default_na=False)
ru["finished_utc"] = (_dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(days=3)).isoformat(timespec="seconds"); ru.to_csv("/tmp/bwstale/runs.csv", index=False)
app.BW_LOCAL = app.Path("/tmp/bwstale"); app._bw.update(data=None, at=0)
ps, _ = app.bw_view("All", "All", "All", "All", "Whole study"); rec("Stale data warning after 36 h", "Not updated for 3.0 days" in ps, "")
app.BW_LOCAL = app.Path("brandwatch/data"); app._bw.update(data=None, at=0)
pf, _ = app.bw_view("All", "All", "All", "All", "Whole study"); rec("No warning when fresh", "Not updated for" not in pf, "")
# old (v1) data files must still load
old = pd.read_csv("brandwatch/data/flagged.csv", dtype=str, keep_default_na=False)[["host", "domain", "brand", "country", "sector", "keyword", "match_type", "source", "first_seen", "registered", "age_days", "model_score"]]
shutil.copytree("brandwatch/data", "/tmp/bwold", dirs_exist_ok=True); old.to_csv("/tmp/bwold/flagged.csv", index=False)
app.BW_LOCAL = app.Path("/tmp/bwold"); app._bw.update(data=None, at=0)
p8, _ = app.bw_view("All", "All", "All", "All", "Whole study"); rec("Older data format still loads (Confirmed -> Listed)", "brand cop" in h2(p8), h2(p8))
app._bw.update(data=None, at=0); app.BW_LOCAL = app.Path("nowhere")
p9, f9 = app.bw_view(); rec("No data: friendly message", "not connected yet" in p9 and f9 is None, "")
out = pd.DataFrame(R, columns=["test", "result", "detail"]); print(out.to_string()); print("TOTAL", (out.result == "PASS").sum(), "/", len(out))
