# Brand Watch – the Brand Impersonation Priority Score: transparent, expert-set points with written reasons.
# It is a triage ORDER, not a calibrated probability: the weights are judgement-based and are checked afterwards
# against blind manual review (precision at each score threshold, AUC – see measures.py).
# Why not our URL model? Every find already contains a brand name, which is one of the model's strongest phishing
# signals, so it rates almost all of them Critical (circular). The model score is still stored and evaluated
# separately against the hand labels (measures.py) – the thesis reports whether it adds anything.
#
#   Listed     – threat intelligence already lists it as malicious (Google Safe Browsing, OpenPhish,
#                Phishing.Database or a urlscan verdict). This shows a known threat, NOT that it impersonates the brand;
#                brand impersonation is only established by manual review.
#   Points (max 7):
#     +2  live website       resolves to a server on the owner's own DNS, or a site published on a hosting platform
#     +1  default DNS        resolves only via the registrar's default DNS (often a placeholder page)
#     +1  MX configured      mail-exchange records exist (mail routing is set up; it does not prove mail is sent)
#     +1  deceptive spelling look-alike letters, other-alphabet letters or a one-letter typo of the brand
#     +1  action word        login, pay, track, parcel, verify … next to the brand
#     +1  risky ending       an ending where ≥90% of our dataset's links were phishing (n ≥ 20 each)
#     +1  brand-new          registered in the last 30 days
#     −1  parked             pointed at a domain-parking / for-sale service
#   High ≥ 4 · Medium 2–3 · Low ≤ 1
# From dataset_v4.csv (22,256 links, balanced): endings with ≥ 20 links of which ≥ 90% were phishing.
# These ending indicators come from the constructed (50/50) research dataset and are NOT population-level estimates of
# how much of an ending is malicious – e.g. 90% in our data does not mean 90% of real .xyz sites are phishing.
RISKY_ENDINGS = {"cfd", "help", "bond", "icu", "sbs", "top", "cn", "cyou", "click", "life", "xyz", "shop", "us", "vip"}
NEW_DAYS = 30
LEVELS = ["Listed", "High", "Medium", "Low"]

def _int(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None

def score(r):
    """r: a find (dict or pandas row). -> (level, points, reasons as one string)."""
    g = lambda k: str(r.get(k, "") or "")
    confirmed = [n for k, n in (("google_first", "Google"), ("openphish_first", "OpenPhish"), ("phishdb_first", "Phishing.Database"))
                 if g(k)] + (["urlscan"] if g("urlscan_verdict") == "malicious" else [])
    pts, why = 0, []
    st = g("dns_status")
    if st == "live" and g("ns_ok") == "no":
        # it resolves, but the name-server lookup failed: whether it is the owner's own DNS or the registrar's
        # default (placeholder) DNS is NOT established, so it gets the lower default-DNS weight, not +2
        pts += 1; why.append("resolves; name servers not confirmed +1")
    elif st == "live":
        pts += 2; why.append("resolves to its own server +2")
    elif st == "hosted":
        pts += 2; why.append(f"site published on {g('platform') or 'a hosting platform'} +2")
    elif st == "default-dns":
        pts += 1; why.append("resolves via the registrar's default DNS (may be a placeholder) +1")
    elif st == "parked":
        pts -= 1; why.append("parked −1")
    if g("mx") == "yes" and st in ("live", "default-dns", "no-dns") and not g("platform"):
        pts += 1; why.append("MX configured +1")
    if g("match_type") in ("lookalike", "homograph", "typo"):
        pts += 1; why.append(f"deceptive spelling ({g('match_type')}) +1")
    if g("action_word"):
        pts += 1; why.append(f"action word '{g('action_word')}' +1")
    ending = g("domain").rsplit(".", 1)[-1] if "." in g("domain") else ""
    if ending in RISKY_ENDINGS:
        pts += 1; why.append(f"risky ending .{ending} +1")
    age = _int(g("age_days"))
    if age is not None and age <= NEW_DAYS:
        pts += 1; why.append(f"registered {age} day{'' if age == 1 else 's'} before detection +1")
    if confirmed:
        level = "Listed"
        why.insert(0, "on threat intelligence: " + ", ".join(confirmed))
    else:
        level = "High" if pts >= 4 else "Medium" if pts >= 2 else "Low"
    return level, pts, "; ".join(why) or "brand name only"
