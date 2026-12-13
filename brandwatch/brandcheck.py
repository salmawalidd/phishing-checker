# Brand check – the on-demand side of Brand Watch: a team types in ITS OWN brand and gets the look-alike websites
# that exist right now. Same rules as the monitor (match.py, enrich.py, priority.py); only the input differs:
#   monitor      reads every NEW website name (daily list + certificate logs) and keeps the 17 study brands' copies
#   brand check  generates the names a scammer would register for ONE brand (dnstwist-style), checks which of them
#                exist, and adds certificate-log names that start with the brand – a snapshot, not a daily watch.
# Nothing is ever opened: only DNS, the registry (RDAP), certificate logs and Google Safe Browsing are asked.
import re, time, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import dns.resolver, dns.exception
from . import match as M, enrich as E, priority as P, sources as S

VERSION = "bc-1.1 (2026-12-13)"
# endings tried for the brand name itself, for misspellings, and for brand + word
END_NAME = ["com", "net", "org", "co", "info", "online", "site", "xyz", "top", "shop", "store", "app", "live", "cc", "vip",
            "click", "icu", "eg", "com.eg", "ae", "sa", "com.sa", "qa"]
END_VARIANT = ["com", "net", "online", "xyz", "top", "site"]
END_COMBO = ["com", "net", "online", "xyz", "top", "site"]
WORDS = ["login", "pay", "payment", "track", "tracking", "verify", "secure", "support", "online", "account", "app",
         "egypt", "eg", "ksa", "uae", "delivery", "service"]
GLYPH = {"o": ["0"], "l": ["1"], "i": ["1", "l"], "e": ["3"], "a": ["4"], "s": ["5"], "m": ["rn"], "w": ["vv"], "g": ["q"],
         "b": ["8"], "t": ["7"]}
VOWELS = "aeiou"
HOW = {"name": "brand name on another ending", "combo": "brand name + a word", "typo": "misspelling",
       "lookalike": "look-alike letters", "hyphen": "extra hyphen", "ct": "certificate log"}
MAX_RDAP = 60

def clean_keyword(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())

def official_domain(site):
    site = (site or "").strip().lower()
    site = re.sub(r"^[a-z]+://", "", site).split("/")[0].split(":")[0]
    if not site:
        return ""
    e = M.EXT(site)
    return ".".join(p for p in (e.domain, e.suffix) if p)

def make_brand(name, site, extra="", arabic=""):
    """The brand as the matching rules expect it. keywords: the name without spaces + the official site's name.
    site may list several official websites (comma-separated): none of them is ever reported."""
    offs = [o for o in dict.fromkeys(official_domain(x) for x in re.split(r"[,;\s]+", site or "")) if o]
    off = offs[0] if offs else ""
    kws = [clean_keyword(name)]
    if off:
        kws.append(clean_keyword(M.EXT(off).domain))
    kws += [clean_keyword(x) for x in re.split(r"[,;\n]", extra or "")]
    kws = [k for k in dict.fromkeys(kws) if len(k) >= 4]
    return {"brand": (name or "").strip() or (kws[0] if kws else ""), "keywords": kws, "official": offs,
            "arabic": [a.strip() for a in re.split(r"[,;\n]", arabic or "") if a.strip()],
            "typo": [k for k in kws if len(k) >= 6]}

TYPO_MIN = 6        # misspellings only for names of 6+ letters: shorter or everyday words (fawry, salik, cibeg) give
                    # names of unrelated businesses (awry.com, cbeg.com) – seen in the first 17-brand scan, 13 Dec 2026
OLD_DAYS = 730      # a look-alike registered more than 2 years ago is usually an unrelated, established website

def variants(k):
    """Misspellings of one keyword: {label: how}. Each is a plausible name a scammer would register."""
    out = {}
    typo_ok = len(k) >= TYPO_MIN
    add = lambda v, how: out.setdefault(v, how) if v and v != k and len(v) >= 3 else None
    for i in range(len(k)):
        for g in GLYPH.get(k[i], []):
            add(k[:i] + g + k[i + 1:], "lookalike")                     # 0 for o, 1 for l, rn for m … (always)
        if not typo_ok:
            continue
        add(k[:i] + k[i + 1:], "typo")                                  # a letter left out
        add(k[:i] + k[i] + k[i:], "typo")                               # a letter doubled
        if i < len(k) - 1:
            add(k[:i] + k[i + 1] + k[i] + k[i + 2:], "typo")            # two letters swapped
        if k[i] in VOWELS:
            for v in VOWELS:
                if v != k[i]:
                    add(k[:i] + v + k[i + 1:], "typo")                  # a vowel changed
        if 0 < i < len(k):
            add(k[:i] + "-" + k[i:], "hyphen")                          # aram-ex
    return out

def candidates(brand, max_names=700):
    """{domain: (how, word)} – the names to look up, most likely first. Each keyword gets its own share of
    max_names, so a second keyword (saudipost after splonline) is never cut off by the first."""
    off = set(brand["official"])
    own_end = [M.EXT(d).suffix for d in off if M.EXT(d).suffix]
    share = max(1, max_names // max(1, len(brand["keywords"])))
    total = {}
    for k in brand["keywords"]:
        out = {}
        for end in dict.fromkeys(own_end + END_NAME):
            out.setdefault(f"{k}.{end}", ("name", ""))
        for w in WORDS:
            for sep in ("-", ""):
                for end in END_COMBO:
                    out.setdefault(f"{k}{sep}{w}.{end}", ("combo", w))
                    out.setdefault(f"{w}{sep}{k}.{end}", ("combo", w))
        for v, how in variants(k).items():
            for end in dict.fromkeys(own_end[:1] + END_VARIANT):
                out.setdefault(f"{v}.{end}", (how, ""))
        kept = [(d, x) for d, x in out.items() if d not in off and d not in M.ALLOWLIST and d not in total]
        total.update(kept[:share])                       # the brand's own sites and popular domains never appear
    return total

def _registered(domain):
    """yes | no | unknown – does the name exist in DNS at all? (one NS lookup; NXDOMAIN = not registered)"""
    r = dns.resolver.Resolver()
    r.lifetime, r.timeout = 4.0, 2.0
    try:
        r.resolve(domain, "NS")
        return "yes"
    except dns.resolver.NXDOMAIN:
        return "no"
    except (dns.resolver.NoAnswer,):
        return "yes"
    except (dns.resolver.NoNameservers, dns.exception.Timeout, dns.exception.DNSException):
        return "unknown"

def registered_many(domains, workers=32):
    with ThreadPoolExecutor(workers) as ex:
        return dict(zip(domains, ex.map(_registered, domains)))

def ct_hosts(brand, days=90, pause=13):
    """Certificate-log names starting with the brand (last `days` days) -> ({host: logged}, notes)."""
    since = dt.date.today() - dt.timedelta(days=days)
    found, notes = {}, []
    qs = [(k, True) for k in brand["keywords"]]
    for a in brand["arabic"]:
        try:
            qs.append((M._arabic(a).encode("idna").decode("ascii"), False))
        except UnicodeError:
            pass
    for i, (q, latin) in enumerate(qs):
        if i:
            time.sleep(pause)                              # crt.sh allows about 5 requests a minute
        hosts, ok, note = S.fetch_ct(q, since, latin=latin)[:3]
        if not ok:
            notes.append(note)
        found.update(hosts)
    return found, notes

def matches(host, brand):
    """Does a certificate-log host copy this brand? -> (how, word) or None. Same rules as the monitor."""
    host = M.decode_idn(host.lower())
    reg, words, _ = M.parts(host)
    if not reg or reg in brand["official"] or reg in M.ALLOWLIST or any(host == d or host.endswith("." + d) for d in brand["official"]):
        return None
    latin = words.translate(M.CONFUSABLE)
    raw, lat = M._plain(words), M._plain(latin)
    for k in brand["keywords"]:
        if k in raw:
            return ("name" if lat == k else "combo", M.action_word(latin, k))
        if k in lat or any(k in M._lookalike(latin, c) for c in ("l", "i")):
            return ("lookalike", M.action_word(latin, k))
        if k in brand["typo"] and M._typo_in(latin, k):
            return ("typo", M.action_word(latin, k))
    ar = M._arabic(words)
    if ar and any(M._arabic(a) and M._arabic(a) in ar for a in brand["arabic"]):
        return ("name", "")
    return None

def scan(name, site, extra="", arabic="", use_ct=True, live=None, max_names=700, progress=None):
    """-> (rows, info). rows: one dict per look-alike that EXISTS (registered), ranked like the monitor."""
    t0 = time.time()
    say = progress or (lambda *_: None)
    brand = make_brand(name, site, extra, arabic)
    if not brand["keywords"]:
        raise ValueError("Enter a brand name of at least 4 letters, or its official website.")
    cand = candidates(brand, max_names)
    say(0.1, f"Looking up {len(cand)} possible look-alike names")
    reg = registered_many(list(cand))
    found = {d: {"how": h, "word": w, "source": "generated"} for d, (h, w) in cand.items() if reg[d] == "yes"}
    ct_notes, ct_n = [], 0
    if use_ct:
        say(0.45, "Searching the certificate logs")
        hosts, ct_notes = ct_hosts(brand)
        ct_n = len(hosts)
        seen = {M.owner(h)[0] or h for h in found}           # one row per website: skip mail.x.com when x.com is listed
        for h, logged in sorted(hosts.items()):
            m = matches(h, brand)
            dom = M.owner(h)[0] or h
            if m and h not in found and (dom not in seen or M.owner(h)[1]):
                found[h] = {"how": m[0], "word": m[1], "source": "certificate log", "logged": logged}
                seen.add(dom)
    say(0.6, f"Checking {len(found)} existing look-alikes (DNS, mail)")
    items = []
    for h in found:
        dom, plat = M.owner(h)
        items.append((h, dom, plat))
    dnsr = E.dns_many(items) if items else {}
    off_ns = set()
    for d in brand["official"]:
        off_ns |= set(E.dns_check(d, d).get("nameservers", "").split(";")) - {""}
    rows = []
    for h, dom, plat in items:
        f, r = found[h], dnsr[(h, dom)]
        own_ns = set(r.get("nameservers", "").split(";")) - {""}
        rows.append({"host": h, "domain": dom, "platform": plat, "how": HOW.get(f["how"], f["how"]),
                     "match_type": {"typo": "typo", "lookalike": "lookalike"}.get(f["how"], "name"),
                     "action_word": f["word"], "source": f["source"], "logged": f.get("logged", ""),
                     "same_ns_as_official": "yes" if own_ns and off_ns and own_ns <= off_ns else "", **r})
    if live is not None and rows:
        doms = [r["domain"] for r in rows if not r["platform"]][:MAX_RDAP]
        say(0.75, f"Asking the registry about {len(doms)} websites")
        rd = E.rdap_many(doms, live, deadline=90)
        say(0.88, "Checking Google Safe Browsing")
        try:
            g = live.safe_browsing([f"http://{r['host']}/" for r in rows])
        except Exception:
            g = {}
        today = dt.date.today()
        for r in rows:
            d = rd.get(r["domain"], {})
            r.update({k: d.get(k, "") for k in ("registered", "registrar", "abuse_email", "rdap_status")})
            try:
                r["age_days"] = (today - dt.date.fromisoformat(r["registered"])).days if r["registered"] else ""
            except ValueError:
                r["age_days"] = ""
            gs = g.get(f"http://{r['host']}/") or {}
            r["google_first"] = today.isoformat() if gs.get("status") == "listed" else ""
            r["google_status"] = gs.get("status", "not checked")
    for r in rows:
        lvl, pts, why = P.score(r)
        age = r.get("age_days")
        if isinstance(age, int) and age > OLD_DAYS and lvl != "Listed":
            # on-demand only (the monitor sees new names by construction): an old registration is usually an
            # unrelated business, so it is ranked down – not hidden
            pts -= 1
            why = (why + "; " if why and why != "brand name only" else "") + f"registered {age // 365} years ago −1"
            lvl = "High" if pts >= 4 else "Medium" if pts >= 2 else "Low"
        r.update(priority=lvl, points=pts, reasons=why)
    order = {p: i for i, p in enumerate(P.LEVELS)}
    rows.sort(key=lambda r: (r["same_ns_as_official"] == "yes", order.get(r["priority"], 9), -int(r["points"]), r["host"]))
    info = {"brand": brand["brand"], "keywords": brand["keywords"], "official": brand["official"], "checked": len(cand),
            "registered": sum(v == "yes" for v in reg.values()), "unknown": sum(v == "unknown" for v in reg.values()),
            "ct_names": ct_n, "ct_notes": ct_notes, "found": len(rows), "seconds": round(time.time() - t0),
            "version": VERSION, "rules": M.RULES_VERSION, "date": dt.date.today().isoformat()}
    say(1.0, "Done")
    return rows, info
