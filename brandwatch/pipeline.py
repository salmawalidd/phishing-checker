# Brand Watch – one run (GitHub Actions). Rules version: see match.RULES_VERSION.
# TWO SPEEDS, matched to how often each source changes (see the design document, "Schedule"):
#   full  – once a day, 04:17 UTC: everything below (the new-domain list is published once a day, and a site's
#           on/off state over 30 days needs only a daily look)
#   light – every 6 hours in between (10:17, 16:17, 22:17 UTC): certificate logs, the two feeds, Google, scoring.
#           Feeds change every few hours and the average phishing campaign lasts about 21 hours (Oest et al. 2020),
#           so daily snapshots would miss short-lived listings and measure lead time only in whole days.
# One run per (UTC date, 6-hour slot); every new find and feed entry is time-stamped (UTC, to the second).
#   1. COLLECT   two independent channels: (a) yesterday's newly-registered-domain list, (b) certificate names logged
#                in the last 3 days, searched with every Latin keyword AND every Arabic brand name (as its xn-- form).
#                Each find records which channel(s) and which certificate searches saw it, with source timestamps.
#   2. ENRICH    new finds: DNS state, MX records, registry record (RDAP), Google Safe Browsing, URL-model score
#   3. RE-CHECK  every find from the last 30 days: did it become active, or go inactive? Every check – including a
#                failed one (obs_status = check_error) – is appended to observations.csv; nothing is overwritten.
#   4. INTEL     read OpenPhish + Phishing.Database and Google: when does each find first appear there?
#                (threat-intelligence status – this is NOT proof of brand impersonation; that comes from review)
#   5. DECIDE    Brand Impersonation Priority Score (priority.py) + shared-infrastructure clusters (clusters.py)
#   6. SAVE      brandwatch/data/*.csv + summary.json (read by the Brand Watch tab)
# Run from the repository root:  python -m brandwatch.pipeline [full|light]
import sys, json, time, datetime as dt
from pathlib import Path
import pandas as pd

from . import sources as S, enrich as E, priority as P, clusters as K
from .brands import BRANDS
from .match import match_host, owner, scope_keys, RULES_VERSION

DATA = Path(__file__).parent / "data"
FLAG_COLS = ["host", "domain", "platform", "brand", "country", "sector", "keyword", "match_type", "action_word",
             "source", "channels", "ct_queries", "nrd_day", "ct_first_logged", "first_seen", "first_seen_at", "registered", "age_days", "registrar",
             "abuse_email", "nameservers", "ips", "ipv6", "ips_seen", "mx", "dns_status", "dns_check", "ns_ok", "first_dns_status", "dns_checked", "became_live",
             "went_inactive", "model_score", "model_level", "google_at_detection", "intel_status", "google_first", "google_first_at",
             "openphish_first", "phishdb_first", "urlscan_uuid", "urlscan_verdict", "urlscan_score", "urlscan_brands",
             "urlscan_title", "priority", "points", "reasons", "cluster", "cluster_reason", "rules_version"]
REF_COLS = ["host", "domain", "brand", "feed", "first_seen", "first_seen_at", "baseline", "prev_ok", "prev_ok_at",
            "outage_before", "uncertain_reason", "poll_gap_hours", "example_url"]
RUN_COLS = ["date", "run_at", "scheduled_at", "queued_at", "start_delay_min", "slot", "mode", "finished_utc", "rules_version", "nrd_days", "nrd_names", "nrd_ok", "ct_ok", "ct_searches",
            "ct_skipped", "ct_arabic_ok", "ct_arabic_searches", "ct_rows", "ct_empty", "ct_names", "ct_status", "google_status", "dns_errors", "candidates", "new_finds", "rechecked", "became_live", "went_inactive", "openphish_ok",
            "phishdb_ok", "google_ok", "urlscan_submitted", "seconds", "notes",
            # when each source was actually observed (its answer returned) – not the run start
            "nrd_checked_at", "ct_started_at", "ct_finished_at", "openphish_checked_at", "phishdb_checked_at", "google_checked_at"]
OBS_COLS = ["date", "at", "host", "brand", "obs_status", "dns_check", "dns_status", "ips", "ipv6", "mx", "intel_status"]
BRAND_INFO = {b["brand"]: b for b in BRANDS}
CT_PAUSE = 13               # crt.sh allows about 5 requests a minute
CT_RETRY_PAUSE = 30         # pause before the second-pass retry of a search that failed twice
CT_LOG_COLS = ["date", "run_at", "slot", "rules_version", "keyword", "script", "attempt", "ok", "rows", "newest_logged",
               "oldest_logged", "recent_rows", "newest_issued", "recent_issued", "new_names", "note"]   # one line per crt.sh call (diagnostics)
CT_BUDGET = 40 * 60         # stop certificate searches after 40 minutes (crt.sh can be slow); logged in the notes
RECHECK_DAYS = 30           # how long a find keeps being re-checked (full runs only)
SLOT_HOURS = 6              # runs every 6 hours (04:17 full; 10:17, 16:17, 22:17 light - all UTC)
MAX_POLL_GAP_H = 9          # a feed not read for longer than 6 h + 3 h tolerance = a MISSED poll: listing time uncertain
MODES = ("full", "light")
URLSCAN_PER_DAY = 40
ACTIVE = ("live", "hosted")
CHANNEL = {"nrd": "new-domain list", "ct": "certificate logs"}
INACTIVE = ("no-dns", "parked")

def ct_queries():
    """Certificate searches: every Latin keyword, plus every Arabic brand name as a whole label in its xn-- (punycode)
    form – joined and hyphenated for multi-word names. Certificates store Arabic names only in xn-- form, and punycode
    encodes a whole label, so a search can find 'ارامكس.com' but never 'ارامكس-شحن.com' (those come from the new-domain
    list, which is decoded before matching). Returns [(brand, query, script)]."""
    q = [(b["brand"], k, "latin") for b in BRANDS for k in b["keywords"]]
    for b in BRANDS:
        for a in b.get("arabic", []):
            for v in dict.fromkeys((a.replace(" ", ""), a.replace(" ", "-"))):
                try:
                    q.append((b["brand"], v.encode("idna").decode("ascii"), "arabic"))
                except UnicodeError:
                    pass
    return list(dict.fromkeys(q))

def source_text(chans):
    return " + ".join(CHANNEL[x] for x in sorted(chans) if x in CHANNEL)

def _read(name, cols):
    p = DATA / name
    if p.exists() and p.stat().st_size:
        d = pd.read_csv(p, dtype=str, keep_default_na=False)
        for c in cols:
            if c not in d:
                d[c] = ""
        return d[cols]
    return pd.DataFrame(columns=cols)

def _write(d, name):
    DATA.mkdir(parents=True, exist_ok=True)
    d.to_csv(DATA / name, index=False)

def default_scorer(urls):
    """Our frozen v4.2 engine (the platform's app.py in the repository root)."""
    root = str(Path(__file__).resolve().parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)
    import app                                              # loads the engine; does not start the website
    _, _, o = app.score(pd.Series(list(urls)))
    return [(round(float(p), 4), lv) for p, lv in zip(o["probability"], o["level"])]

def _days(a, b):
    try:
        return str((dt.date.fromisoformat(b[:10]) - dt.date.fromisoformat(a[:10])).days)
    except ValueError:
        return ""

def _urlscan_update(flagged, i):
    res = E.urlscan_result(flagged.at[i, "urlscan_uuid"])
    flagged.at[i, "urlscan_verdict"] = res["verdict"]
    for k in ("score", "brands", "title"):
        if k in res:
            flagged.at[i, f"urlscan_{k}"] = str(res[k])

def _utcnow():
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, microsecond=0)

def _parse_utc(v):
    """'2026-12-11T04:19:02Z' (GitHub) -> naive UTC datetime; anything unusable -> None."""
    try:
        d = dt.datetime.fromisoformat(str(v).strip().replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return (d.astimezone(dt.timezone.utc).replace(tzinfo=None) if d.tzinfo else d).replace(microsecond=0)

def run(today=None, scorer=None, live=None, dns=None, rdap=None, ct=True, quiet=False, urlscan_wait=90,
        mode="full", now=None, scheduled=None, queued=None, clock=None):
    """mode: 'full' (daily: everything) or 'light' (every 6 hours: certificate-log candidates and the two feeds; new
    candidates are enriched with DNS and registry data; Google checks; scoring. No new-domain list, no re-checks of
    earlier finds, no urlscan).
    now: the run's UTC time (default: the real time; with only `today` given, 04:17 UTC of that day).
    scheduled: 'HH:MM' (UTC) of the scheduled occurrence this run belongs to (passed by the workflow). Duplicates are
    detected by that occurrence, NOT by the hour the run actually starts: a 10:17 run that GitHub delays to 12:40
    still belongs to 10:17, so the 16:17 run is not mistaken for a repeat. Manual runs (no 'scheduled') always run,
    except a second full run on the same day.
    queued: ISO time GitHub CREATED the run (passed by the workflow). The occurrence is the latest 'scheduled' time at
    or before it, so even a run that waits more than a day in the queue keeps its own date. Without it the occurrence
    is reconstructed from the start time (correct for delays under 24 h) and the run notes say so.
    clock: returns the current UTC time; every source observation is stamped with clock() when its answer returns
    (default: the real clock; in simulations with an explicit `now`, frozen at `now`)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    t0 = time.time()
    say = (lambda *a: None) if quiet else print
    real = now is None and today is None
    if now is None:
        now = (dt.datetime.combine(today, dt.time(4, 17)) if today else _utcnow())
    now = now.replace(tzinfo=None, microsecond=0)                 # stored as naive UTC "YYYY-MM-DDTHH:MM:SS"
    if clock is None:
        clock = _utcnow if real else (lambda: now)
    stamp = lambda: clock().replace(tzinfo=None, microsecond=0).isoformat(timespec="seconds")
    today = now.date()
    qd = _parse_utc(queued)                          # when GitHub created the run (None for manual / unknown)
    if scheduled:                                    # the latest occurrence of HH:MM at or before the run's CREATION
        hh, mm = (int(x) for x in str(scheduled).split(":"))
        base = qd or now
        sched = base.replace(hour=hh, minute=mm, second=0)
        if sched > base:
            sched -= dt.timedelta(days=1)
        SCHED = sched.isoformat(timespec="seconds")
    else:
        sched, SCHED = None, ""
    QUEUED = qd.isoformat(timespec="seconds") if qd else ""
    delay_min = round((now - sched).total_seconds() / 60) if sched else ""
    T, AT = today.isoformat(), now.isoformat(timespec="seconds")   # AT = run start; each source has its own time
    SLOT = str((sched or now).hour // SLOT_HOURS)
    DAY = (sched or now).date().isoformat()          # the study day this run belongs to (for one full run per day)
    full = mode == "full"
    scorer = scorer or default_scorer
    if live is None:
        import live_check as live                          # Google Safe Browsing + RDAP helpers (platform module)
    dns = dns or E.dns_many
    rdap = rdap or (lambda doms: E.rdap_many(doms, live))
    flagged, ref, runs = _read("flagged.csv", FLAG_COLS), _read("reference.csv", REF_COLS), _read("runs.csv", RUN_COLS)
    obs = _read("observations.csv", OBS_COLS)
    # full: one per study day, never blocked by a light run; light: one per scheduled occurrence
    run_day = runs["scheduled_at"].str[:10].where(runs["scheduled_at"] != "", runs["date"])
    full_done = ((run_day == DAY) & runs["mode"].isin(["full", ""])).any()            # "" = runs from before v3.4
    occ_done = bool(SCHED) and (runs["scheduled_at"] == SCHED).any()
    if (full and full_done) or occ_done:
        say(f"Already ran {'the full run for ' + DAY if full_done and full else 'the occurrence ' + SCHED}; nothing to do."); return None
    notes, new_obs, dns_errors = [], [], 0
    if scheduled and not qd:
        notes.append("occurrence reconstructed from the start time (run creation time not available)")
    if delay_min != "" and delay_min > 60 * SLOT_HOURS:
        notes.append(f"started {delay_min / 60:.1f} h after its scheduled time")
    nrd_at = ct_t0 = ct_t1 = g_at = ""
    feed_at = {}

    # ---- 1. COLLECT from two independent channels ----
    done_days = {d for v in runs["nrd_days"] for d in str(v).split(";") if d}
    want = [today - dt.timedelta(days=k) for k in (1, 2, 3)]          # yesterday + catch up 2 missed days
    nrd_days, nrd_names, cands = [], 0, {}
    def add(host, m, channel, stamp, query="", seen_at=""):
        if host.startswith("www."):                          # www.x and x are one site (certificates name both)
            host = host[4:]
        c = cands.setdefault((host, m["brand"]), {**m, "host": host, "channels": set(), "queries": set(), "nrd_day": "", "ct_first_logged": "", "seen_at": ""})
        if seen_at and (not c["seen_at"] or seen_at < c["seen_at"]):
            c["seen_at"] = seen_at                           # when Brand Watch first OBSERVED it in this run
        c["channels"].add(channel)
        if query: c["queries"].add(query)
        if channel == "nrd":
            c["nrd_day"] = stamp
        else:
            known = [x for x in (c["ct_first_logged"], stamp) if x]      # crt.sh may give no log time ("")
            c["ct_first_logged"] = min(known) if known else ""
    for day in (want if full else []):                      # the new-domain list is daily: full runs only
        if day.isoformat() in done_days:
            continue
        names, ok, note = S.fetch_nrd(day)
        got_at = stamp()
        say(f"  new domains {day}: {note}")
        if not ok:
            if day == want[0]: notes.append(note)
            continue
        nrd_days.append(day.isoformat()); nrd_names += len(names)
        for n in names:
            for m in match_host(n):
                add(n, m, "nrd", day.isoformat(), seen_at=got_at)
        nrd_at = got_at
    kws = ct_queries()
    # rotate the order at EVERY run (day x 4 + slot), so a time-out never keeps hitting the same searches
    shift = (today.toordinal() * 4 + int(SLOT)) * 7 % len(kws)
    kws = kws[shift:] + kws[:shift]
    ct_ok = ct_ar_ok = ct_names = ct_skipped = ct_rows = ct_empty = 0
    ct_ar_n = sum(1 for _, _, sc in kws if sc == "arabic")
    if ct:
        since, ct_end = today - dt.timedelta(days=3), time.time() + CT_BUDGET
        ct_t0 = stamp()
        ct_log = _read("ct_log.csv", CT_LOG_COLS)
        log_rows = []
        def ct_call(kw, script, attempt):
            res = S.fetch_ct(kw, since, latin=script == "latin")
            d = dict(getattr(S, "CT_LAST", {}) or {})
            log_rows.append({"date": T, "run_at": AT, "slot": SLOT, "rules_version": RULES_VERSION, "keyword": kw,
                             "script": script, "attempt": attempt, "ok": "yes" if res[1] else "no",
                             "rows": d.get("rows", res[3] if len(res) > 3 else ""), "newest_logged": d.get("newest", ""),
                             "oldest_logged": d.get("oldest", ""), "recent_rows": d.get("recent", ""),
                             "newest_issued": d.get("newest_issued", ""), "recent_issued": d.get("recent_issued", ""),
                             "new_names": len(res[0]), "note": "" if res[1] else res[2]})
            return res
        results = {}
        for i, (brand, kw, script) in enumerate(kws):
            if time.time() > ct_end:
                ct_skipped += 1; continue
            res = ct_call(kw, script, 1)
            if not res[1] and time.time() + 90 < ct_end:          # one retry: crt.sh often fails once, then answers
                time.sleep(CT_PAUSE); res = ct_call(kw, script, 2)
            results[(brand, kw, script)] = (res, stamp())       # time stamp = when THIS answer returned
            if i < len(kws) - 1:
                time.sleep(CT_PAUSE)
        # second pass for searches that failed twice: crt.sh is often busy for a few minutes, then answers again
        for key in [k for k, (r, _) in results.items() if not r[1]]:
            if time.time() + 120 > ct_end:
                break
            time.sleep(CT_RETRY_PAUSE)
            res = ct_call(key[1], key[2], 3)
            if res[1]:
                results[key] = (res, stamp())
        for (brand, kw, script), (res, got_at) in results.items():
            hosts, ok, note = res[:3]
            ct_rows += res[3] if len(res) > 3 else 0              # raw certificates returned (visible in runs.csv)
            ct_empty += (not ok) and "empty answer" in note
            ct_ok += ok; ct_ar_ok += ok and script == "arabic"; ct_names += len(hosts)
            for h, logged in hosts.items():
                for m in match_host(h):
                    if m["brand"] == brand:
                        add(h, m, "ct", logged, f"{script}:{kw}", seen_at=got_at)
        if log_rows:
            _write(pd.concat([ct_log, pd.DataFrame(log_rows, columns=CT_LOG_COLS)], ignore_index=True), "ct_log.csv")
        ct_t1 = stamp()
        say(f"  certificate logs: {ct_ok}/{len(kws)} searches worked ({ct_ar_ok}/{ct_ar_n} Arabic), "
            f"{ct_rows} certificates, {ct_names} names")
        if ct_ok < len(kws):
            notes.append(f"certificate logs: {len(kws) - ct_ok} of {len(kws)} searches failed"
                         + (f" ({ct_empty} came back empty – crt.sh did not really answer)" if ct_empty else "")
                         + (f" ({ct_skipped} skipped, time limit)" if ct_skipped else ""))

    # a find seen again through the OTHER channel: record the overlap (needed to compare the channels)
    known = {(h, b): i for i, (h, b) in enumerate(zip(flagged["host"], flagged["brand"]))}
    for key, c in cands.items():
        if key in known:
            i = flagged.index[known[key]]
            have = set(x for x in flagged.at[i, "channels"].split(";") if x)
            for ch in c["channels"] - have:
                have.add(ch)
                if ch == "nrd" and not flagged.at[i, "nrd_day"]: flagged.at[i, "nrd_day"] = c["nrd_day"]
                if ch == "ct" and not flagged.at[i, "ct_first_logged"]: flagged.at[i, "ct_first_logged"] = c["ct_first_logged"]
            flagged.at[i, "channels"] = ";".join(sorted(have))
            flagged.at[i, "source"] = source_text(have)            # keep the text in step with the channels
            q = set(x for x in flagged.at[i, "ct_queries"].split(";") if x) | c["queries"]
            flagged.at[i, "ct_queries"] = ";".join(sorted(q))

    # ---- 2. ENRICH new finds ----
    new = [c for k, c in cands.items() if k not in known]
    say(f"  candidates {len(cands)}, new {len(new)}")
    rows = []
    if new:
        urls = [f"https://{c['host']}/" for c in new]
        scores = scorer(urls)
        g = live.safe_browsing(urls)
        g_new_at = stamp()
        own = [owner(c["host"]) for c in new]
        d_info = dns([(c["host"], d, plat) for c, (d, plat) in zip(new, own)])
        d_at = stamp()
        r_info = rdap([d for d, plat in own if not plat])          # a platform's registry record says nothing about the site
        for c, (d, plat), u, (p, lv) in zip(new, own, urls, scores):
            info = BRAND_INFO[c["brand"]]
            rd = r_info.get(d) or {}
            reg = rd.get("registered") or c["nrd_day"]
            gs = (g.get(u) or {}).get("status", "")
            di = d_info.get((c["host"], d), {})
            chans = sorted(c["channels"])
            rows.append({**{k: "" for k in FLAG_COLS}, **di,
                         "host": c["host"], "domain": d, "platform": plat, "brand": c["brand"], "country": info["country"],
                         "sector": info["sector"], "keyword": c["keyword"], "match_type": c["match_type"],
                         "action_word": c["action_word"], "source": source_text(chans),
                         "channels": ";".join(chans), "ct_queries": ";".join(sorted(c["queries"])), "nrd_day": c["nrd_day"], "ct_first_logged": c["ct_first_logged"],
                         "first_seen": T, "first_seen_at": c["seen_at"] or AT, "registered": reg, "age_days": _days(reg, T) if reg else "",
                         "registrar": rd.get("registrar", ""), "abuse_email": rd.get("abuse_email", ""),
                         "first_dns_status": di.get("dns_status", ""), "dns_checked": T, "model_score": p,
                         "ips_seen": di.get("ips", "") if di.get("dns_status") in ACTIVE else "",
                         "model_level": lv, "google_at_detection": gs, "google_first": T if gs == "listed" else "", "google_first_at": g_new_at if gs == "listed" else "",
                         "rules_version": RULES_VERSION})
            failed = di.get("dns_status", "unknown") == "unknown"
            dns_errors += failed                                   # initial checks count too, not only re-checks
            new_obs.append({"date": T, "at": d_at, "host": c["host"], "brand": c["brand"],
                            "obs_status": "check_error" if failed else "ok", "dns_check": di.get("dns_check", ""),
                            "dns_status": di.get("dns_status", ""), "ips": di.get("ips", ""), "ipv6": di.get("ipv6", ""),
                            "mx": di.get("mx", ""), "intel_status": "listed" if gs == "listed" else ""})
        flagged = pd.concat([flagged, pd.DataFrame(rows, columns=FLAG_COLS).astype(str)], ignore_index=True)
    new_keys = {(r["host"], r["brand"]) for r in rows}           # checked by Google at detection in THIS run

    # ---- 3. RE-CHECK every find from the last 30 days (active ones too: did they go offline?) ----
    cutoff = (today - dt.timedelta(days=RECHECK_DAYS)).isoformat()
    recheck = flagged.index[(flagged["first_seen"] < T) & (flagged["first_seen"] >= cutoff)] if full else flagged.index[:0]
    became = gone = 0
    if len(recheck):
        d_info = dns([(flagged.at[i, "host"], flagged.at[i, "domain"], flagged.at[i, "platform"]) for i in recheck])
        r_at = stamp()
        for i in recheck:
            ni = d_info.get((flagged.at[i, "host"], flagged.at[i, "domain"]))
            if not ni or ni["dns_status"] == "unknown":
                # a failed or inconclusive check is RECORDED (not skipped), so a DNS outage is never read as
                # "the site went offline"; the find keeps its last interpretable state
                dns_errors += 1
                new_obs.append({"date": T, "at": r_at, "host": flagged.at[i, "host"], "brand": flagged.at[i, "brand"],
                                "obs_status": "check_error", "dns_check": (ni or {}).get("dns_check", "inconclusive"),
                                "dns_status": "unknown", "ips": "", "ipv6": "", "mx": ""})
                continue
            before = flagged.at[i, "dns_status"]
            # "became active" needs an OBSERVED inactive state before it (an earlier failed check is not one)
            if ni["dns_status"] in ACTIVE and before in INACTIVE and not flagged.at[i, "became_live"]:
                flagged.at[i, "became_live"] = T; became += 1
            if before in ACTIVE and ni["dns_status"] in ("no-dns", "parked") and not flagged.at[i, "went_inactive"]:
                flagged.at[i, "went_inactive"] = T; gone += 1       # offline does NOT mean the alert was wrong
            if not flagged.at[i, "first_dns_status"]:
                flagged.at[i, "first_dns_status"] = before
            for k, v in ni.items():
                flagged.at[i, k] = v
            if ni["dns_status"] in ACTIVE and ni["ips"]:          # every address it was ever active on (for clusters)
                seen = set(x for x in flagged.at[i, "ips_seen"].split(";") if x) | set(ni["ips"].split(";"))
                flagged.at[i, "ips_seen"] = ";".join(sorted(seen))
            flagged.at[i, "dns_checked"] = T
            new_obs.append({"date": T, "at": r_at, "host": flagged.at[i, "host"], "brand": flagged.at[i, "brand"], "obs_status": "ok",
                            **{k: ni.get(k, "") for k in ("dns_check", "dns_status", "ips", "ipv6", "mx")}})
    say(f"  re-checked {len(recheck)} earlier finds: {became} became active, {gone} went inactive")

    # ---- 4. THREAT INTELLIGENCE ----
    feeds_ok = {}
    for feed, fn in (("openphish", S.fetch_openphish), ("phishdb", S.fetch_phishdb)):
        urls, ok, note = fn()
        f_at = stamp()                                       # when THIS feed's snapshot was retrieved
        feeds_ok[feed] = ok
        if ok:
            feed_at[feed] = f_at
        say(f"  {note}")
        if not ok:
            notes.append(note); continue
        seen = set(zip(ref.loc[ref["feed"] == feed, "host"], ref.loc[ref["feed"] == feed, "brand"]))   # (host, brand)
        # each feed's baseline = ITS first successful download (not the first pipeline run): a feed that failed on
        # day 1 gets its baseline on the day it first answers, so old entries are never counted as new
        okcol = f"{feed}_ok"
        okrows = runs[runs[okcol] == "yes"] if okcol in runs else runs.iloc[0:0]
        is_baseline = okrows.empty
        prev_ok = "" if is_baseline else max(okrows["date"])
        # previous good download time: the feed's own retrieval time; for v3.4 runs (no per-feed time) the run start,
        # a recorded time within the same run; for older runs with only a date: UNKNOWN – never an invented midnight
        ccol = f"{feed}_checked_at"
        got = runs[ccol] if ccol in runs else pd.Series([""] * len(runs), index=runs.index)
        when = got.where(got != "", runs["run_at"])
        prev_ok_at = "" if is_baseline else max(when[okrows.index])
        prev_unknown = (not is_baseline) and prev_ok_at == ""
        # outage = a run AFTER the last good download tried this feed and failed: only then is the listing time uncertain
        # (no run in between is just the schedule's normal resolution, not an outage)
        # the listing time is uncertain when this feed went unobserved for longer than one normal interval:
        #   failed_poll – a run tried the feed after its last good download and failed
        #   missed_poll – no run read it for > MAX_POLL_GAP_H hours (GitHub delayed, dropped or replaced runs)
        #   unknown_poll_time – the last good download has no recorded time (data from before v3.4)
        gap_h = round((dt.datetime.fromisoformat(f_at) - dt.datetime.fromisoformat(prev_ok_at[:19])).total_seconds() / 3600, 1) if prev_ok_at else ""
        run_t = runs["run_at"]                                   # runs never overlap, so run order = time order
        later = (run_t > prev_ok_at) if prev_ok_at else pd.Series([False] * len(runs), index=runs.index)
        failed = (not is_baseline) and bool((later & (runs[okcol] == "no")).any())
        missed = (not is_baseline) and gap_h != "" and gap_h > MAX_POLL_GAP_H
        reason = ("unknown_poll_time" if prev_unknown else "failed_poll" if failed else "missed_poll" if missed else "")
        outage = "" if is_baseline else ("yes" if reason else "no")
        by_host = {}
        for h, u in urls:
            by_host.setdefault(h, u)
        hits = [{"host": h, "domain": owner(h)[0], "brand": m["brand"], "feed": feed, "first_seen": T, "first_seen_at": f_at,
                 "baseline": "yes" if is_baseline else "no", "prev_ok": prev_ok, "prev_ok_at": prev_ok_at,
                 "outage_before": outage, "uncertain_reason": reason, "poll_gap_hours": gap_h, "example_url": u[:300]}
                for h, u in by_host.items() for m in match_host(h) if (h, m["brand"]) not in seen]
        if hits:
            ref = pd.concat([ref, pd.DataFrame(hits, columns=REF_COLS)], ignore_index=True)
        col = f"{feed}_first"
        # listed = the feed holds the find's own name or a name under it (same identity rule as coverage): a listed
        # sibling (b.evil.com) does not make a.evil.com listed
        covered_names = {k for h in by_host for k in scope_keys(h)}
        mask = (flagged[col] == "") & flagged["host"].isin(covered_names)
        flagged.loc[mask, col] = T
    # full | partial | unavailable | not configured | not needed (nothing was due for a check – NOT a success)
    google_status = "not needed"
    # finds made in THIS run were checked at detection already: no second request in the same run
    is_new = pd.Series([(h, b) in new_keys for h, b in zip(flagged["host"], flagged["brand"])], index=flagged.index, dtype=bool)
    todo = flagged.index[(flagged["google_first"] == "") & ~is_new]
    if len(todo):
        asked = [f"https://{h}/" for h in flagged.loc[todo, "host"]]
        g = live.safe_browsing(asked) or {}
        g_at = stamp()
        st = [(g.get(u) or {}).get("status") for u in asked]          # judged against what was ASKED: a missing
        good = sum(s in ("listed", "not_listed") for s in st)          # answer counts as a failed check
        google_status = ("not configured" if st and all(s == "off" for s in st) else
                         "full" if good == len(asked) else "partial" if good else "unavailable")
        if google_status != "full":
            notes.append(f"Google Safe Browsing {google_status}" + (f" ({good} of {len(asked)} checks)" if google_status == "partial" else ""))
        for i in todo:
            if (g.get(f"https://{flagged.at[i, 'host']}/") or {}).get("status") == "listed":
                flagged.at[i, "google_first"], flagged.at[i, "google_first_at"] = T, g_at
    google_ok = google_status in ("full", "not needed")

    # optional urlscan.io ("unlisted" scans, only when the URLSCAN_API_KEY secret is set)
    submitted = 0
    if full and E.urlscan_key():                           # urlscan: once a day (daily cap)
        for i in flagged.index[(flagged["urlscan_uuid"] != "") & flagged["urlscan_verdict"].isin(["", "pending"])]:
            _urlscan_update(flagged, i)
        lv = flagged.apply(lambda r: P.score(r)[0], axis=1) if len(flagged) else pd.Series(dtype=str)
        cand = flagged.index[flagged["dns_status"].isin(["live", "hosted", "default-dns"]) & (flagged["urlscan_uuid"] == "")
                             & lv.isin(["Listed", "High", "Medium"])]
        for i in list(cand)[:URLSCAN_PER_DAY]:
            uuid = E.urlscan_submit(f"https://{flagged.at[i, 'host']}/")
            if uuid:
                flagged.at[i, "urlscan_uuid"], flagged.at[i, "urlscan_verdict"] = uuid, "pending"; submitted += 1
            time.sleep(2)
        if submitted and urlscan_wait:
            time.sleep(urlscan_wait)
            for i in flagged.index[flagged["urlscan_verdict"] == "pending"]:
                _urlscan_update(flagged, i)

    # ---- 5. DECIDE ----
    if len(flagged):
        flagged["intel_status"] = ["listed" if (r["google_first"] or r["openphish_first"] or r["phishdb_first"]
                                                or r["urlscan_verdict"] == "malicious") else "not listed"
                                   for _, r in flagged.iterrows()]
        sc = [P.score(r) for _, r in flagged.iterrows()]
        flagged["priority"] = [s[0] for s in sc]
        flagged["points"] = [str(s[1]) for s in sc]
        flagged["reasons"] = [s[2] for s in sc]
        cid, cwhy = K.build(flagged)
        flagged["cluster"], flagged["cluster_reason"] = cid, cwhy
        listed_today = dict(zip(flagged["host"], flagged["intel_status"]))
        for o in new_obs:
            o["intel_status"] = listed_today.get(o["host"], "")

    # ---- 6. SAVE ----
    _write(flagged, "flagged.csv"); _write(ref, "reference.csv")
    if new_obs:
        obs = pd.concat([obs, pd.DataFrame(new_obs, columns=OBS_COLS).astype(str)], ignore_index=True)
    _write(obs, "observations.csv")
    ct_status = ("not run" if not ct else "full" if ct_ok == len(kws) else "partial" if ct_ok else "unavailable")
    run_row = {"date": T, "run_at": AT, "scheduled_at": SCHED, "queued_at": QUEUED, "start_delay_min": delay_min, "slot": SLOT, "mode": mode, "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               "rules_version": RULES_VERSION, "nrd_days": ";".join(nrd_days), "nrd_names": nrd_names,
               "nrd_ok": ("yes" if (want[0].isoformat() in nrd_days or want[0].isoformat() in done_days) else "no") if full else "not run",
               "ct_ok": ct_ok, "ct_searches": len(kws) if ct else 0, "ct_skipped": ct_skipped, "ct_arabic_ok": ct_ar_ok,
               "ct_arabic_searches": ct_ar_n if ct else 0, "ct_rows": ct_rows if ct else 0, "ct_empty": ct_empty, "ct_names": ct_names, "ct_status": ct_status,
               "google_status": google_status, "dns_errors": dns_errors, "candidates": len(cands),
               "new_finds": len(rows), "rechecked": len(recheck), "became_live": became, "went_inactive": gone,
               "openphish_ok": "yes" if feeds_ok.get("openphish") else "no",
               "phishdb_ok": "yes" if feeds_ok.get("phishdb") else "no", "google_ok": "yes" if google_ok else "no",
               "urlscan_submitted": submitted, "seconds": round(time.time() - t0), "notes": " | ".join(notes),
               "nrd_checked_at": nrd_at, "ct_started_at": ct_t0, "ct_finished_at": ct_t1,
               "openphish_checked_at": feed_at.get("openphish", ""), "phishdb_checked_at": feed_at.get("phishdb", ""),
               "google_checked_at": g_at}
    runs = pd.concat([runs, pd.DataFrame([run_row]).astype(str)], ignore_index=True)
    _write(runs, "runs.csv")
    from .measures import summary
    (DATA / "summary.json").write_text(json.dumps(summary(flagged, ref, runs), indent=1, ensure_ascii=False))
    say(f"Done {AT} ({mode}): {len(rows)} new finds, {became} became active, {gone} went inactive, {round(time.time() - t0)} s")
    return run_row

if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else "full"
    arg = lambda k: sys.argv[k] if len(sys.argv) > k and sys.argv[k] else None
    run(mode=m, scheduled=arg(2), queued=arg(3))
