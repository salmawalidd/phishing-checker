# Brand Watch – the four public, free data sources. Every function returns (data, ok, note):
# a source that is down never stops the daily run, it is just written down as missing for that day.
import base64, io, time, zipfile
from urllib.parse import urlsplit
import requests

UA = {"User-Agent": "brand-watch-thesis/1.0 (GIU bachelor research; contact via GitHub repo)"}

def _get(url, timeout=60, tries=3, **kw):
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, timeout=timeout, headers=UA, **kw)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            last = type(e).__name__
        time.sleep(5 * (i + 1))
    raise RuntimeError(last or "failed")

# 1) Newly registered domains: the WhoisDS FREE daily list – a partial sample (tens of thousands of names a day, generic
#    endings such as .com/.xyz/.top only), not the complete daily registration volume, and no country endings.
NRD_URL = "https://whoisds.com/whois-database/newly-registered-domains/{code}/nrd"

def nrd_code(day):
    """WhoisDS names each file by base64 of '<date>.zip' + newline, minus its last character (same as nrd-list-downloader)."""
    return base64.b64encode(f"{day.isoformat()}.zip\n".encode()).decode()[:-1]

def fetch_nrd(day):
    try:
        r = _get(NRD_URL.format(code=nrd_code(day)), timeout=120)
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            text = z.read(z.namelist()[0]).decode("utf-8", "ignore")
        names = [l.strip().lower() for l in text.splitlines() if l.strip() and "." in l]
        return names, bool(names), f"{len(names):,} new domains"
    except Exception as e:
        return [], False, f"new-domain list not available ({e})"

# 2) Certificate Transparency (crt.sh): new HTTPS certificates whose name contains a brand keyword.
#    Catches fakes on sub-domains and free hosting (aramex-pay.some-host.com) that the domain list cannot see.
CRT_URL = "https://crt.sh/"

CT_LAST = {}   # diagnostics of the last fetch_ct call (rows, newest/oldest log time, recent rows) – written to ct_log.csv

def fetch_ct(keyword, since, latin=True):
    """({name: first log time}, ok, note, raw rows) for certificates logged since `since` whose names START with
    `keyword` (a Latin word, or an Arabic brand name in xn-- form – hyphens inside xn-- labels are meaningful, so the
    raw name is checked as well). crt.sh allows ~5 requests a minute.
    bw-3.7, after the first live run: crt.sh answered every substring search ('%aramex%') with an EMPTY list – such
    searches are too heavy for it – and an empty list had been counted as success. Now (1) the search is a prefix
    search ('aramex%'), which crt.sh can answer; names with the brand later in the name (secure-aramex.com) come only
    from the new-domain list; and (2) an empty answer to a LATIN search counts as a failed search: every Latin keyword
    has at least the brand's own certificates, so zero rows means crt.sh did not really answer. (An Arabic name may
    truly have none.) Note: sites on platforms with wildcard certificates (*.web.app) never appear under their own name
    here – a stated blind spot of this channel."""
    CT_LAST.clear()
    try:
        r = _get(CRT_URL, timeout=90, tries=1,
                 params={"q": f"{keyword}%", "output": "json", "exclude": "expired", "deduplicate": "Y"})
        rows = r.json()
    except Exception as e:
        return {}, False, f"crt.sh failed for '{keyword}' ({e})", 0
    if not isinstance(rows, list):
        return {}, False, f"crt.sh gave an unexpected answer for '{keyword}'", 0
    if latin and not rows:
        return {}, False, f"crt.sh gave an empty answer for '{keyword}' (counted as failed)", 0
    hosts = {}           # name -> earliest CT LOG time (entry_timestamp); "" when crt.sh gave none
    times = sorted(str(c.get("entry_timestamp") or "")[:19] for c in rows if isinstance(c, dict) and c.get("entry_timestamp"))
    issued = sorted(str(c.get("not_before") or "")[:19] for c in rows if isinstance(c, dict) and c.get("not_before"))
    CT_LAST.update(rows=len(rows), newest=times[-1] if times else "", oldest=times[0] if times else "",
                   recent=sum(t[:10] >= since.isoformat() for t in times),
                   newest_issued=issued[-1] if issued else "",           # how far behind is crt.sh? (no log time given)
                   recent_issued=sum(t[:10] >= since.isoformat() for t in issued))
    for c in rows:
        if not isinstance(c, dict):
            continue
        logged = str(c.get("entry_timestamp") or "")[:19]
        # recency filter: the log time; if crt.sh omits it, the certificate's validity start (not_before) is used ONLY
        # to decide whether it is recent – it is never stored as a log time
        recent_key = logged or str(c.get("not_before") or "")[:19]
        if not recent_key or recent_key[:10] < since.isoformat():
            continue
        for n in str(c.get("name_value", "")).lower().split("\n"):
            n = n.strip().lstrip("*.")
            if n.startswith("www."):                  # www.x and x are one site: certificates usually name both
                n = n[4:]
            if n and "." in n and (keyword in n or keyword in n.replace("-", "").replace(".", "")):
                old = hosts.get(n)
                hosts[n] = logged if old is None else (min(old, logged) if old and logged else (old or logged))
    return hosts, True, f"{len(rows)} certificates, {len(hosts)} new names", len(rows)

# 3) Reference phishing lists – NOT used to collect or match candidate websites. They are used separately to record
#    threat-intelligence status (the "Listed" level, triage) and to evaluate Brand Watch (lead time, coverage).
OPENPHISH_URL = "https://openphish.com/feed.txt"
# The project's official download address (its README, "File Sources"). The old GitHub raw copy under
# mitchellkrogza/Phishing.Database answers HTTP 404 since 22 Dec 2026; it stays as a fallback in case it returns.
PHISHDB_URLS = ["https://phish.co.za/latest/phishing-links-ACTIVE.txt",
                "https://raw.githubusercontent.com/Phishing-Database/Phishing.Database/master/phishing-links-ACTIVE.txt"]
PHISHDB_URL = PHISHDB_URLS[0]

def _urls(text):
    out = []
    for l in text.splitlines():
        l = l.strip()
        if not l or l.startswith("#"):
            continue
        u = l if "://" in l else "http://" + l
        try:
            h = (urlsplit(u).hostname or "").lower()
        except ValueError:
            continue
        if h:
            out.append((h, l))
    return out

def fetch_openphish():
    try:
        r = _get(OPENPHISH_URL, timeout=60)
        u = _urls(r.text)
        return u, bool(u), f"{len(u):,} OpenPhish links"
    except Exception as e:
        return [], False, f"OpenPhish not available ({e})"

def fetch_phishdb():
    errors = []
    for url in PHISHDB_URLS:                                 # official address first, then the GitHub copy
        try:
            r = _get(url, timeout=180)
            u = _urls(r.text)
            if u:
                return u, True, f"{len(u):,} Phishing.Database links"
            errors.append("empty list")
        except Exception as e:
            errors.append(str(e))
    return [], False, f"Phishing.Database not available ({'; '.join(errors)})"
