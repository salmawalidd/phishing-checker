# Full test of the Hugging Face Space app in a clean environment (pinned versions), run from a copy of the Space folder.
import os, sys, re, json, time, glob, types
import numpy as np, pandas as pd
os.chdir(sys.argv[1]); sys.path.insert(0, sys.argv[1])
os.environ.pop("GSB_API_KEY", None); os.environ.pop("HF_TOKEN", None); os.environ.pop("FEEDBACK_REPO", None)
import app, live_check as L, feedback as FB
import requests
gr = app.gr
R = []
def rec(area, case, expect, fn):
    t = time.time()
    try: got, ok = fn()
    except Exception as e: got, ok = f"ERROR {type(e).__name__}: {str(e)[:120]}", False
    R.append({"area": area, "test": case, "expected": expect, "result": str(got)[:160], "pass": "PASS" if ok else "FAIL",
              "secs": round(time.time() - t, 2)})
def h2(s): m = re.search(r"<h2>(.*?)</h2>", s); return m.group(1) if m else ""
def err(fn, word):
    try: fn(); return "no error shown", False
    except gr.Error as e: return f"message: {e}", word.lower() in str(e).lower()
CJ = "Can't judge"

# ---------------- A. fidelity: same numbers as the Colab run ----------------
from sklearn.metrics import f1_score, roc_auc_score
test = app.df[app.df.url.isin(app.TEST_URLS)]
_, _, o = app.score(test.url)
f1 = f1_score(test.label, o.probability >= .5); auc = roc_auc_score(test.label, o.probability)
rec("Fidelity", "Test-set F1 with the pinned versions", "0.903 (Colab)", lambda: (f"F1 {f1:.3f}, AUC {auc:.3f}, n={len(test)}",
    abs(f1 - 0.9033) < 0.0015 and abs(auc - 0.969) < 0.0015 and len(test) == 3225))
lv = o.level.value_counts().to_dict()
share = {l: test.label.values[(o.level == l).values].mean() for l in app.LEVELS}
rec("Fidelity", "Share of phishing per level (test)", "Critical 96.9%, Low 6.1%", lambda: (
    ", ".join(f"{l} {share[l]*100:.1f}%" for l in app.LEVELS), abs(share["Critical"] - .969) < .002 and abs(share["Low"] - .061) < .002))

# ---------------- B. the 32 acceptance scenarios (live check off) ----------------
A = lambda u: app.check_one(u, False)[0]
CL = lambda f, p, g=None: app.check_list(f, p, g, False)
GC = app.group_choices
known_test = sorted(app.TEST_URLS)[0]; train = [u for u in app.KNOWN if u not in app.TEST_URLS][0]
rec('One link','Legitimate site','Low risk',lambda:(h2(A('https://www.vodafone.com.eg/en/home')),'Low' in h2(A('https://www.vodafone.com.eg/en/home'))))
rec('One link','Fake brand login','Critical or High',lambda:(h2(A('https://vodafone-eg.secure-verify.top/login')),h2(A('https://vodafone-eg.secure-verify.top/login')).split()[0] in('Critical','High')))
rec('One link','Empty box','Ask for a link',lambda:err(lambda:A('   '),'paste a link'))
rec('One link','No http(s)://','Ask for the full link',lambda:err(lambda:A('example.com/login'),'full link'))
rec('One link','ftp:// link','Ask for the full link',lambda:err(lambda:A('ftp://files.example.com/a'),'full link'))
rec('One link','Shortened link (bit.ly)',"Can't judge",lambda:(h2(A('https://bit.ly/3abcDEF')),'judge' in h2(A('https://bit.ly/3abcDEF'))))
rec('One link','IP address',"Can't judge",lambda:(h2(A('http://45.12.33.7/login')),'judge' in h2(A('http://45.12.33.7/login'))))
rec('One link','IP hidden in a name (nip.io)',"Can't judge",lambda:(h2(A('http://45.12.33.7.nip.io/login')),'judge' in h2(A('http://45.12.33.7.nip.io/login'))))
rec('One link','PDF file',"Can't judge",lambda:(h2(A('https://example.com/files/offer.pdf')),'judge' in h2(A('https://example.com/files/offer.pdf'))))
long='https://example.com/'+'a'*2100
rec('One link','Link over 2,000 characters',"Can't judge",lambda:(h2(A(long)),'judge' in h2(A(long))))
rec('One link','Tracking tags (utm, fbclid)','Tags listed',lambda:('Ignored tracking tags' in A('https://www.amazon.eg/deals?utm_source=fb&fbclid=IwAR3xYz'),'Ignored tracking tags' in A('https://www.amazon.eg/deals?utm_source=fb&fbclid=IwAR3xYz')))
rec('One link','Spaces and capitals','Scored',lambda:(h2(A('   HTTPS://WWW.GOOGLE.COM/   ')),'risk' in h2(A('   HTTPS://WWW.GOOGLE.COM/   '))))
rec('One link','Arabic domain name','Scored, no crash',lambda:(h2(A('https://مثال.مصر/عرض')),'risk' in h2(A('https://مثال.مصر/عرض'))))
rec('One link','Punycode domain','Scored',lambda:(h2(A('https://xn--mgbh0fb.xn--wgbh1c/offer')),'risk' in h2(A('https://xn--mgbh0fb.xn--wgbh1c/offer'))))
rec('One link','Held-out test link','Fair-test note',lambda:('held-out test set' in A(known_test),'held-out test set' in A(known_test)))
rec('One link','Training link','Not-fair note',lambda:('used to build the checker' in A(train),'used to build the checker' in A(train)))
rec('One link','Gambling site','Out-of-scope note',lambda:('gambling website' in A('https://casino-bonus-win.com/slot'),'gambling website' in A('https://casino-bonus-win.com/slot')))
rec('One link','Tunnel link','Tunnel note',lambda:('tunnel' in A('https://6e2b1b4070ae2d4c06.gradio.live/').lower(),'tunnel' in A('https://6e2b1b4070ae2d4c06.gradio.live/').lower()))
rec('One link','Live check off','No live block, no placeholder left',lambda:(lambda s:('clean' if 'Live check' not in s and '<!--LIVE-->' not in s else 'left over','Live check' not in s and '<!--LIVE-->' not in s))(A('https://www.google.com')))
os.makedirs('acc', exist_ok=True)
rep = lambda p: pd.read_csv(p)
mixed="https://www.google.com\nexample.com\nhttps://bit.ly/x1\nhttps://paypal-login.verify-acc.xyz/signin\n\n  https://www.cibeg.com/en  \nhttps://www.google.com"
rec('List','Pasted mixed list','6 rows, 2 cannot judge',lambda:(lambda r:(f"{len(r)} rows, {(r.level==CJ).sum()} cj",len(r)==6 and (r.level==CJ).sum()==2))(rep(CL(None,mixed)[2])))
pd.DataFrame({'url':['https://www.google.com','https://paypal-login.verify-acc.xyz/signin','https://www.amazon.eg'],'channel':['Facebook','Instagram','Facebook']}).to_csv('acc/a.csv',index=False)
rec('List','CSV url + channel','channel kept',lambda:(lambda r:(list(r.columns),len(r)==3 and 'channel' in r.columns))(rep(CL('acc/a.csv',None,'channel')[2])))
rec('List','Group-by options','channel preselected',lambda:(lambda u:(u['value'],u['value']=='channel'))(GC('acc/a.csv')))
rec('List','Summary by channel','both channels',lambda:(lambda s:('Facebook' in s and 'Instagram' in s,'Facebook' in s and 'Instagram' in s))(CL('acc/a.csv',None,'channel')[0]))
pd.DataFrame({'Link':['https://www.google.com','https://www.bbc.com']}).to_csv('acc/b.csv',index=False,encoding='utf-8-sig')
rec('List','Excel CSV with BOM, "Link"','found',lambda:(lambda r:(len(r),len(r)==2 and r['link'].str.startswith('http').all()))(rep(CL('acc/b.csv',None)[2])))
open('acc/c.csv','w').write('https://www.google.com\nhttps://www.bbc.com\nhttps://paypal-login.verify-acc.xyz/signin\n')
rec('List','CSV no header','3 rows',lambda:(lambda r:(len(r),len(r)==3))(rep(CL('acc/c.csv',None)[2])))
open('acc/d.csv','w').write('url;channel\nhttps://www.google.com;Facebook\nhttps://www.bbc.com;Email\n')
rec('List','; separator','read correctly',lambda:(lambda r:(len(r),len(r)==2 and 'channel' in r.columns))(rep(CL('acc/d.csv',None)[2])))
pd.DataFrame({'URL':['https://www.google.com','https://paypal-login.verify-acc.xyz/signin'],'campaign':['Winter','Winter']}).to_excel('acc/e.xlsx',index=False)
pd.DataFrame({0:['https://www.google.com','https://www.bbc.com']}).to_excel('acc/f.xlsx',index=False,header=False)
rec('List','Excel no header','2 rows',lambda:(lambda r:(len(r),len(r)==2))(rep(CL('acc/f.xlsx',None)[2])))
rec('List','Group-by, no header','no crash',lambda:(GC('acc/c.csv')['value'],True))
rec('List','Excel .xlsx','campaign kept',lambda:(lambda r:(len(r),len(r)==2 and 'campaign' in r.columns))(rep(CL('acc/e.xlsx',None,'campaign')[2])))
rec('List','Nothing given','ask for input',lambda:err(lambda:CL(None,'  \n '),'upload'))
rec('List','> 2,000 links','limit message',lambda:err(lambda:CL(None,'\n'.join(f'https://site{i}.com' for i in range(2001))),'2000'))
rec('List','Demo campaign list','34 links, simulated channel',lambda:(lambda r:(len(r),len(r)==33 or len(r)==34))(rep(CL('demo_campaign_links.csv',None,'channel (simulated)')[2])))

# ---------------- C. live check against the REAL network here (blocked) – must fail safely ----------------
os.environ["GSB_API_KEY"] = "test-key"
page = app.check_one("https://www.google.com/search", True)[0]
rec("Live, real network", "Services unreachable", "Page works; says unavailable",
    lambda: (re.sub("<[^>]+>", " ", page[page.find("Live check"):page.find("Live check")+900])[:150],
             "Live check" in page and "unavailable" in page.lower() or "did not answer" in page or "could not be reached" in page))

# ---------------- D. live check with simulated answers ----------------
class Resp:
    def __init__(s, code=200, js=None, bad=False): s.status_code, s._js, s._bad = code, js, bad
    def json(s):
        if s._bad: raise ValueError("bad json")
        return s._js
    def raise_for_status(s):
        if s.status_code >= 400: raise requests.HTTPError(str(s.status_code))
SIM = {"gsb": "ok", "boot": "ok", "rdap": {}}
SENT = []
def fake_post(url, params=None, json=None, timeout=None, headers=None):
    SENT.append(json)
    m = SIM["gsb"]
    if m == "timeout": raise requests.Timeout()
    if m in (400, 403, 429): return Resp(m, {"error": {}})
    if m == "badjson": return Resp(200, bad=True)
    urls = [e["url"] for e in json["threatInfo"]["threatEntries"]]
    hits = [{"threatType": t, "platformType": "ANY_PLATFORM", "threat": {"url": u}, "cacheDuration": "300s", "threatEntryType": "URL"}
            for u in urls for k, t in (("phish", "SOCIAL_ENGINEERING"), ("malw", "MALWARE")) if k in u]
    return Resp(200, {"matches": hits} if hits else {})
def iso(days): return (pd.Timestamp.utcnow() - pd.Timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
def fake_get(url, timeout=None, headers=None):
    if url == L.BOOTSTRAP_URL:
        if SIM["boot"] == "fail": raise requests.ConnectionError()
        return Resp(200, {"services": [[["com", "net"], ["https://rdap.verisign.com/com/v1/"]], [["top"], ["https://rdap.nic.top/"]],
                                       [["xyz"], ["http://x/", "https://rdap.centralnic.com/xyz/"]]]})
    dom = url.rsplit("/", 1)[-1]
    beh = SIM["rdap"].get(dom, ("days", 4000))
    if beh[0] == "timeout": raise requests.Timeout()
    if beh[0] == "404": return Resp(404, {})
    if beh[0] == "500": return Resp(500, {})
    if beh[0] == "nodate": return Resp(200, {"events": [{"eventAction": "last changed", "eventDate": iso(3)}]})
    if beh[0] == "dateonly": return Resp(200, {"events": [{"eventAction": "registration", "eventDate": "2025-01-02"}]})
    return Resp(200, {"objectClassName": "domain", "events": [{"eventAction": "expiration", "eventDate": iso(-300)},
                                                             {"eventAction": "registration", "eventDate": iso(beh[1])}]})
L.requests.post, L.requests.get = fake_post, fake_get
def reset():
    L._gsb_cache.clear(); L._rdap_cache.clear(); L._boot.update(servers=None, loaded=0.0); SENT.clear()
def live_txt(s):
    i = s.find('class="block live"'); return re.sub(r"\s+", " ", re.sub("<[^>]+>", " ", s[i:s.find("</section>", i)]))
def one(u): return app.check_one(u, True)

reset(); SIM.update(gsb="ok", boot="ok", rdap={"brand-new-shop.com": ("days", 3)})
p, st, *_ = one("https://brand-new-shop.com/offer")
rec("Live, simulated", "New domain (3 days), not listed", "Not listed + 'registered 3 days ago' + advice",
    lambda: (live_txt(p)[:150], "Not on Google" in p and "3 days ago" in p and "Combined advice" in p and "Advisory provided by" not in p))
rec("Live, simulated", "Request body format", "client + threatInfo per Google docs",
    lambda: (list(SENT[0].keys()), set(SENT[0]) == {"client", "threatInfo"} and SENT[0]["threatInfo"]["threatEntries"] == [{"url": "https://brand-new-shop.com/offer"}]
             and SENT[0]["threatInfo"]["platformTypes"] == ["ANY_PLATFORM"]))
rec("Live, simulated", "Feedback state", "level, score, live info stored",
    lambda: (st, st["level"] in app.LEVELS and st["safe_browsing"] == "not_listed" and st["domain_age_days"] == 3))
reset(); p = one("https://phish-login-verify.xyz/signin")[0]
rec("Live, simulated", "Listed by Google (phishing)", "Warning + qualifying words + attribution + learn-more link",
    lambda: (live_txt(p)[:150], "Suspected phishing" in p and "Advisory provided by" in p and L.ADVISORY in p and "antiphishing.org" in p
             and "Treat it as Critical" in p))
reset(); p = one("https://phish-malw.xyz/a")[0]
rec("Live, simulated", "Two threat types", "Both shown, one attribution", lambda: (live_txt(p)[:150], "Suspected phishing" in p and "Possible malware" in p and p.count("Advisory provided by") == 1))
for code, word in ((400, "rejected"), (403, "not allowed"), (429, "quota"), ("timeout", "did not answer"), ("badjson", "unreadable")):
    reset(); SIM["gsb"] = code; p = one("https://www.example.com/a")[0]
    rec("Live, simulated", f"Safe Browsing error: {code}", f"says '{word}', page still works", lambda p=p, word=word: (live_txt(p)[:120], word in p and "risk</h2>" in p))
SIM["gsb"] = "ok"
os.environ.pop("GSB_API_KEY"); reset(); p = one("https://www.example.com/a")[0]
rec("Live, simulated", "No API key set", "says not set up, no request sent", lambda: (live_txt(p)[:100], "not set up" in p and not SENT))
os.environ["GSB_API_KEY"] = "test-key"
reset(); SIM["rdap"] = {"example.com": ("days", 9000)}; p = one("https://www.example.com/login")[0]
rec("Live, simulated", "Old domain", "'about 24 years ago – established'", lambda: (live_txt(p)[:150], "years ago" in p and "established" in p))
for beh, word in ((("404",), "not found in the registry"), (("nodate",), "does not publish"), (("timeout",), "did not answer"), (("500",), "error 500"), (("dateonly",), "2025-01-02")):
    reset(); SIM["rdap"] = {"test-domain.com": beh}; p = one("https://test-domain.com/x")[0]
    rec("Live, simulated", f"RDAP: {beh[0]}", f"shows '{word}'", lambda p=p, word=word: (live_txt(p)[:140], word in p))
reset(); p = one("https://shop.example.eg/x")[0]
rec("Live, simulated", "Ending without RDAP (.eg)", "says the registry does not offer RDAP", lambda: (live_txt(p)[:140], "does not offer RDAP" in p))
reset(); SIM["boot"] = "fail"; p = one("https://www.example.com/x")[0]
rec("Live, simulated", "Registry directory down", "says could not be reached", lambda: (live_txt(p)[:140], "could not be reached" in p))
SIM["boot"] = "ok"
reset(); SIM["rdap"] = {"wixsite.com": ("days", 3)}; p = one("https://someone.wixsite.com/paypal/login")[0]
rec("Live, simulated", "Hosting platform (wixsite.com, 3 days old)", "age shown as the platform's, no new-website warning",
    lambda: (live_txt(p)[:160], "the hosting platform" in p and "Brand-new" not in p and "only 3 days" not in p))
reset(); p = one("https://bit.ly/phish123")[0]
rec("Live, simulated", "Shortened link listed by Google", "Can't judge + Google warning + no age lookup", lambda: (live_txt(p)[:160], "judge" in h2(p) and "Suspected phishing" in p and "Not checked for shortened" in p))
reset(); SIM["rdap"] = {"tld-test.com": ("days", 2)}
p = one("https://tld-test.com/login?utm_source=fb")[0]
rec("Live, simulated", "Tracking tags not sent to Google", "cleaned link sent", lambda: (SENT[0]["threatInfo"]["threatEntries"], SENT[0]["threatInfo"]["threatEntries"] == [{"url": "https://tld-test.com/login"}]))
reset(); one("https://www.example.com/cache"); n1 = len(SENT); one("https://www.example.com/cache")
rec("Live, simulated", "Caching", "second check sends no new request", lambda: (f"{n1} then {len(SENT)}", n1 == 1 and len(SENT) == 1))
# list mode with live check
reset(); SIM["rdap"] = {"fresh-offer.com": ("days", 5)}
lst = "https://www.google.com\nhttps://phish-safe-looking.com/home\nhttps://fresh-offer.com/login/verify\nhttps://bit.ly/x\nexample.com"
s, a, path = app.check_list(None, lst, None, True); r = pd.read_csv(path)
rec("Live list", "Google-listed link comes first", "row 1 = listed link", lambda: (r.link.iloc[0], "phish-safe-looking" in r.link.iloc[0] and r.safe_browsing.iloc[0].startswith("listed")))
rec("Live list", "Listed Low link still in alert list", "shown with badge + attribution", lambda: ("phish-safe-looking" in a and "Google Safe Browsing: suspected phishing" in a, "phish-safe-looking" in a and "Google Safe Browsing: suspected phishing" in a and "advisory provided by" in a))
rec("Live list", "Report has live columns", "4 new columns", lambda: (list(r.columns)[:12], all(c in r.columns for c in ("live_warning", "safe_browsing", "domain_registered", "domain_age_days"))))
rec("Live list", "Summary mentions the live check", "counts shown", lambda: (re.sub("<[^>]+>", "", s[s.find("Live check"):s.find("Live check")+160]), "Live check:" in s and "unsafe-site lists" in s))
rec("Live list", "Model scores unchanged by the live check", "same risk_% with live on/off", lambda: (lambda r0: ("same" if (r0.set_index("link")["risk_%"].fillna(-1) == r.set_index("link")["risk_%"].fillna(-1)).all() else "different",
    (r0.set_index("link")["risk_%"].fillna(-1).sort_index() == r.set_index("link")["risk_%"].fillna(-1).sort_index()).all()))(pd.read_csv(app.check_list(None, lst, None, False)[2])))
rec("Live list", "Live off: no live columns in report", "no extra columns", lambda: (lambda r0: (list(r0.columns), "safe_browsing" not in r0.columns))(pd.read_csv(app.check_list(None, lst, None, False)[2])))
reset(); big = "\n".join(f"https://shop{i}.top/login/verify-account" for i in range(600))
t0 = time.time(); s, a, path = app.check_list(None, big, None, True); el = time.time() - t0; r = pd.read_csv(path)
rec("Live list", "600 links (2 Safe Browsing requests, age capped at 100)", "< 60 s, 2 requests", lambda: (f"{el:.1f}s, {len(SENT)} requests, ages {r.domain_age_days.notna().sum()}",
    len(SENT) == 2 and r.domain_age_days.notna().sum() <= 100 and el < 60))

# ---------------- E. feedback ----------------
reset(); p, st, *_ = one("https://www.example.com/fb")
rec("Feedback", "No answer chosen", "asks to choose", lambda: err(lambda: app.send_feedback(st, None, ""), "choose an answer"))
rec("Feedback", "Before any check", "asks to check first", lambda: err(lambda: app.send_feedback(None, "Not sure", ""), "check a link first"))
st2, msg = app.send_feedback(st, app.FEEDBACK_CHOICES[1], "  I know this one  ")
rows = [json.loads(l) for l in open(FB.FILE, encoding="utf-8")]
rec("Feedback", "Saved locally (no token)", "1 line with answer + link", lambda: (rows[-1], len(rows) == 1 and rows[-1]["answer"] == app.FEEDBACK_CHOICES[1]
    and rows[-1]["link"] == "https://www.example.com/fb" and rows[-1]["comment"] == "I know this one" and "time_utc" in rows[-1]))
st3, msg2 = app.send_feedback(st2, app.FEEDBACK_CHOICES[1], "")
rec("Feedback", "Double click", "not saved twice", lambda: (msg2, "Already saved" in msg2 and len(open(FB.FILE).readlines()) == 1))
rec("Feedback", "New check resets", "can send again", lambda: (lambda s: (s.get("sent"), not s.get("sent")))(one("https://www.example.com/fb2")[1]))

out = pd.DataFrame(R); out.to_csv(sys.argv[2], index=False)
print(out.groupby("area")["pass"].value_counts().unstack(fill_value=0))
print(out[out["pass"] == "FAIL"].to_string())
print("TOTAL", (out["pass"] == "PASS").sum(), "/", len(out))
