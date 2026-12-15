# Brand Watch – the evaluation, recomputed after every run (data/summary.json). Unit of analysis: one unique
# candidate (website name + brand), not an alert.
# Times: every source observation is stamped (UTC, to the second) when THAT source's answer returned – a find when the
# certificate search or new-domain download that produced it returned, a feed entry when that feed's snapshot was
# retrieved. Runs are every 6 hours (full 04:17 UTC, light 10:17/16:17/22:17), so hourly measures have a resolution of
# about 6 hours. Times are when Brand Watch observed something, never when a source published it or an attack began.
# Records with a date but no time (before v3.4) are never given an invented time: they are left out and counted.
#   Threat-intelligence lead time  feed observation time − Brand Watch observation time, in hours, for finds that later
#        appear on OpenPhish or Phishing.Database. Google is reported apart (only checked once there is a find).
#   Reference-feed coverage        of reference entries (host + brand) that newly appear during the study, the share
#        Brand Watch observed first: covered ÷ (covered + missed); uncertain entries reported apart. Per feed, brand
#        and channel; every miss explained. Coverage of those feeds, not of all phishing.
#   Pre-existing (both measures, one rule): a name + brand is pre-existing when a baseline entry of the same brand is
#        that name or a name under it (scope_keys of the baseline host) – e.g. login.evil.com in a baseline makes
#        evil.com pre-existing. Overall measures use both feeds' baselines; per-feed figures only that feed's own.
#   Uncertain listing time: failed_poll (a run tried the feed and failed), missed_poll (> 9 h without a good
#        download), unknown_poll_time (the last good download has no recorded time).
#   Channel contribution           finds per collection channel and their overlap.
#   Precision                      on blind manual review (labels.csv), strict and broad, with 95% Wilson intervals,
#        at every score threshold; plus AUC of the priority score and of the URL model; Cohen's kappa for 2 reviewers.
#   Cluster precision              share of reviewed clusters whose members are judged related (cluster_labels.csv).
import math, datetime as dt
from pathlib import Path
import pandas as pd
from .match import match_host, parts, scope_keys

DATA = Path(__file__).parent / "data"
D = lambda s: dt.date.fromisoformat(s) if s else None
# review labels (older names accepted): impersonation | suspicious | legitimate | inactive | unknown
LABEL_MAP = {"impersonation": "impersonation", "phishing": "impersonation", "confirmed": "impersonation",
             "suspicious": "suspicious", "legitimate": "legitimate", "inactive": "inactive", "parked": "inactive",
             "unknown": "unknown", "unclear": "unknown"}

def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0, mid - half), 3), round(min(1, mid + half), 3)]

def auc(scores, labels, weights=None):
    """Probability that a random positive scores higher than a random negative (ties count half).
    With weights (design weights of a stratified review sample) every positive-negative pair counts w_pos x w_neg,
    which estimates the AUC over all finds rather than over the reviewed sample."""
    w = list(weights) if weights is not None else [1.0] * len(list(scores))
    pos = [(s, wi) for s, l, wi in zip(scores, labels, w) if l == 1]
    neg = [(s, wi) for s, l, wi in zip(scores, labels, w) if l == 0]
    if not pos or not neg:
        return None
    wins = sum(wp * wn * ((p > n) + 0.5 * (p == n)) for p, wp in pos for n, wn in neg)
    return round(wins / (sum(x for _, x in pos) * sum(x for _, x in neg)), 3)

def kappa(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x and y]
    if len(pairs) < 5:
        return None
    cats = sorted({c for p in pairs for c in p})
    n = len(pairs)
    po = sum(x == y for x, y in pairs) / n
    pe = sum((sum(x == c for x, _ in pairs) / n) * (sum(y == c for _, y in pairs) / n) for c in cats)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None   # one category only: kappa undefined, not "perfect"

def TS(v):
    """'YYYY-MM-DDTHH:MM:SS' -> datetime (naive UTC). A DATE alone gives None: a time is never invented from a date."""
    v = "" if v is None or str(v).lower() in ("nan", "none", "nat") else str(v)
    return dt.datetime.fromisoformat(v[:19]) if "T" in v else None

def _when(r, col):
    """The recorded time stamp (column col + '_at'), or None when the record has only a date (data from before v3.4).
    Date-only records are left out of every hourly measure and counted as date_only – never turned into midnight."""
    return TS(r.get(col + "_at"))

def _hours(a, b):
    return round((a - b).total_seconds() / 3600, 1)

def _outage(r):
    """True when the listing time is uncertain: the feed went unobserved for longer than one normal interval since its
    last good download – a run tried it and failed (failed_poll), or no run read it for > 9 h (missed_poll)."""
    return str(r.get("outage_before", "") or "") == "yes"

def _baseline_keys(ref, scoped=True, feed=None):
    """(name, brand) pairs pre-existing in a baseline snapshot (any feed, or only `feed`). With scoped=True every parent
    name of the listed host counts too – the ONE pre-existing rule used by both lead time and coverage."""
    out = set()
    for h, b, bl, f in zip(ref["host"], ref["brand"], ref["baseline"], ref["feed"]):
        if bl == "yes" and (feed is None or f == feed):
            for k in (scope_keys(h) if scoped else [h]):
                out.add((k, b))
    return out

def _ref_index(ref):
    """(name, brand) -> earliest TIMED, non-baseline feed sighting: (time, outage?, previous good download time)."""
    idx = {}
    for _, r in ref[ref["baseline"] != "yes"].iterrows():
        t = _when(r, "first_seen")
        if t is None:
            continue
        v = (t, _outage(r), _when(r, "prev_ok"))
        for k in scope_keys(r["host"]):
            key = (k, r["brand"])
            if key not in idx or t < idx[key][0]:
                idx[key] = v
    return idx

def lead_time(flagged, ref, start):
    """Threat-intelligence lead time against the two reference FEEDS (OpenPhish, Phishing.Database), whose full lists
    are downloaded at every run, so their listing times are observed independently of Brand Watch.
    Unit: one find (host + brand). A feed entry counts for a find only for the same brand, when the find's name is the
    entry's host or a parent of it (scope_keys). lead = feed listing time − Brand Watch first-report time, in HOURS
    (resolution = the time between runs; see summary['feed_poll_gaps'] for the real distribution). Left out, and
    reported separately:
      • finds made on the study's first day (may be old fakes);
      • finds already in EITHER feed's baseline snapshot (pre_existing) – listed before that feed was observed;
      • listings first seen after a failed or missed poll (uncertain_dates, by reason);
      • records with a date but no time stamp (date_only – data from before v3.4).
    Google Safe Browsing is reported on its own: it is only queried for finds Brand Watch already has, so a Google
    listing that existed before the find would be recorded at detection (a lead of 0 that hides a negative one)."""
    idx, base = _ref_index(ref), _baseline_keys(ref)
    reasons = {}
    for _, x in ref.iterrows():
        rs = str(x.get("uncertain_reason", "") or "")
        if rs:
            reasons[(x["host"], x["brand"])] = rs
    lead, pre, unc, date_only = [], 0, 0, 0
    for _, r in flagged[flagged["first_seen"] > start].iterrows():
        key = (r["host"], r["brand"])
        if key in base:
            pre += 1; continue
        v = idx.get(key)
        if not v:
            continue
        found = _when(r, "first_seen")
        if found is None:
            date_only += 1; continue
        listed_at, outage, _ = v
        if outage:
            unc += 1
            continue
        lead.append(_hours(listed_at, found))
    ahead = [x for x in lead if x > 0]
    g = flagged[flagged["first_seen"] > start]
    gad = g["google_at_detection"] if "google_at_detection" in g else pd.Series([""] * len(g), index=g.index)
    g_det = int((gad == "listed").sum())
    # "listed later" only when the check at detection really answered "not listed" (a failed check proves nothing)
    g_later = []
    for (_, r), a in zip(g.iterrows(), gad):
        t1, t0 = _when(r, "google_first"), _when(r, "first_seen")
        if a == "not_listed" and t1 is not None and t0 is not None and t1 > t0:
            g_later.append(_hours(t1, t0))
    g_unk = int(sum(1 for a in gad if a not in ("listed", "not_listed")))
    med = lambda xs: float(pd.Series(xs).median()) if xs else None
    return {"basis": "OpenPhish + Phishing.Database snapshots at every run; same brand; find name = entry host or its parent",
            "unit": "hours", "finds_later_listed": len(lead), "found_before_listing": len(ahead),
            "same_run": sum(1 for x in lead if x == 0), "listed_before_we_found": sum(1 for x in lead if x < 0),
            "pre_existing": pre, "uncertain_dates": unc, "date_only": date_only,
            "uncertain_reasons": {k: int(v) for k, v in pd.Series(list(reasons.values())).value_counts().items()} if reasons else {},
            "median_hours_all": med(lead), "median_hours_ahead": med(ahead),
            "mean_hours_ahead": round(float(pd.Series(ahead).mean()), 1) if ahead else None,
            "all_lead_hours": lead,
            "google": {"listed_at_detection": g_det, "listed_later": len(g_later), "not_checked_at_detection": g_unk,
                       "median_hours_later": med(g_later)}}

def _find_index(flagged):
    """(name, brand) -> (earliest TIMED first-report time, channels) of Brand Watch finds."""
    idx = {}
    for _, r in flagged.iterrows():
        t = _when(r, "first_seen")
        if t is None:
            continue
        key, v = (r["host"], r["brand"]), (t, r.get("channels", ""))
        if key not in idx or t < idx[key][0]:
            idx[key] = v
    return idx

def _cover_one(idx, r, exact=False):
    """-> ('covered' | 'uncertain' | 'missed', channels). Covered = a find for the SAME brand, on the entry's host or a
    parent of it (exact=True: the same host only), reported no later than the feed listing (the same run counts).
    After a failed or missed poll the listing happened somewhere between the last good download and the first
    sighting: only a find at or before that last good download is certainly first; a later one is 'uncertain'."""
    keys = [r["host"]] if exact else scope_keys(r["host"])
    hits = [idx[(k, r["brand"])] for k in keys if (k, r["brand"]) in idx]
    if not hits:
        return "missed", ""
    seen, ch = min(hits, key=lambda x: x[0])
    listed = _when(r, "first_seen")
    if seen > listed:
        return "missed", ch
    if _outage(r):
        prev = _when(r, "prev_ok")
        if prev is None or seen > prev:
            return "uncertain", ch
    return "covered", ch

def _share(st):
    """Covered / (covered + missed): uncertain entries are left out of the denominator and reported apart."""
    k, m = int((st == "covered").sum()), int((st == "missed").sum())
    return k, k + m, (round(k / (k + m), 3) if k + m else None)

def coverage(flagged, ref):
    """Reference-feed coverage. Unit: one reference entry = (host, brand), newly appearing on a feed during the study:
    a pair already in EITHER feed's baseline is not new and is left out of the overall measure (per-feed figures use
    only that feed's own baseline). Primary rule: covered when Brand Watch reported the SAME brand on that host or a
    parent name no later than the listing. Denominator = covered + missed; uncertain entries (failed or missed poll)
    are reported apart. Also reported: exact-host coverage. Records with no time stamp (before v3.4) are left out."""
    out = {"unit": "reference entry = host + brand", "listed_fakes": 0, "evaluable": 0, "covered": 0, "uncertain": 0,
           "share": None, "ci": None, "exact_host_covered": 0, "exact_host_evaluable": 0, "exact_host_share": None,
           "fake_domains": 0, "fake_domains_covered": 0, "fake_domains_share": None, "fake_domains_ci": None,
           "date_only_excluded": 0, "already_in_other_baseline": 0, "misses": {}, "by_feed": {}, "by_brand": {}, "by_channel": {}}
    timed = ref[[_when(x, "first_seen") is not None for _, x in ref.iterrows()]] if len(ref) else ref
    out["date_only_excluded"] = int(((ref["baseline"] != "yes").sum() if len(ref) else 0) - ((timed["baseline"] != "yes").sum() if len(timed) else 0))
    if timed.empty:
        return out
    base_pairs = _baseline_keys(ref)                       # the same scoped rule as lead time
    nb = timed[timed["baseline"] != "yes"].copy()
    nb["_t"] = [_when(x, "first_seen") for _, x in nb.iterrows()]
    nb = nb.sort_values("_t").drop(columns="_t")
    in_base = pd.Series([(h, b) in base_pairs for h, b in zip(nb["host"], nb["brand"])], index=nb.index)
    out["already_in_other_baseline"] = int(nb[in_base].drop_duplicates(["host", "brand"]).shape[0])
    r = nb[~in_base].drop_duplicates(["host", "brand"])
    idx = _find_index(flagged)
    for feed, g in nb.groupby("feed"):                      # per feed: only THIS feed's own baseline is excluded
        own_base = _baseline_keys(ref, feed=feed)
        g = g[[(h, b) not in own_base for h, b in zip(g["host"], g["brand"])]].drop_duplicates(["host", "brand"])
        s_ = pd.Series([_cover_one(idx, x)[0] for _, x in g.iterrows()], index=g.index)
        kf, nf, shf = _share(s_)
        out["by_feed"][feed] = {"n": nf, "covered": kf, "uncertain": int((s_ == "uncertain").sum()), "share": shf}
    if r.empty:
        return out
    res = [_cover_one(idx, x) for _, x in r.iterrows()]
    st = pd.Series([a for a, _ in res], index=r.index)
    ex = pd.Series([_cover_one(idx, x, exact=True)[0] for _, x in r.iterrows()], index=r.index)
    own = pd.Series([any(m["brand"] == x["brand"] for m in match_host(x["domain"])) for _, x in r.iterrows()], index=r.index)
    def why(x):
        if not any(m["brand"] == x["brand"] for m in match_host(x["domain"])):
            return "brand only inside someone else's site (hacked site or free hosting)"
        if len(parts(x["domain"])[2].split(".")[-1]) == 2:
            return "country ending (.eg, .sa, .ae …) – not in the free new-domain list"
        return "registered before the study, or not in either channel"
    k, n, sh = _share(st)
    ke, ne, she = _share(ex)
    k2, n2, sh2 = _share(st[own])
    out.update(listed_fakes=len(r), evaluable=n, covered=k, uncertain=int((st == "uncertain").sum()), share=sh, ci=wilson(k, n),
               exact_host_covered=ke, exact_host_evaluable=ne, exact_host_share=she,
               fake_domains=int(own.sum()), fake_domains_covered=k2, fake_domains_share=sh2, fake_domains_ci=wilson(k2, n2),
               misses={k: int(v) for k, v in r[st == "missed"].apply(why, axis=1).value_counts().items()} if (st == "missed").any() else {})
    for b, g in r.groupby("brand"):
        kb, nbb, _ = _share(st.loc[g.index])
        out["by_brand"][b] = {"n": nbb, "covered": kb}
    for (a, ch), ok in zip(res, st == "covered"):
        if ok:
            for c in (ch or "unknown").split(";"):
                out["by_channel"][c] = out["by_channel"].get(c, 0) + 1
    return out

def feed_poll_gaps(runs):
    """The REAL observation intervals of each feed (hours between successful downloads, by each download's own time;
    v3.4 runs: the run start), not the nominal 6 hours. Runs with no recorded time are left out."""
    out = {}
    if not len(runs) or "run_at" not in runs:
        return out
    for feed in ("openphish", "phishdb"):
        col = f"{feed}_ok"
        if col not in runs:
            continue
        ok = runs[runs[col] == "yes"]
        got = ok[f"{feed}_checked_at"] if f"{feed}_checked_at" in ok else pd.Series([""] * len(ok), index=ok.index)
        ts = sorted(t for t in (TS(x) for x in got.where(got != "", ok["run_at"])) if t is not None)
        gaps = [_hours(b, a) for a, b in zip(ts[:-1], ts[1:])]
        if gaps:
            sg = pd.Series(gaps)
            out[feed] = {"n": len(gaps), "median": float(sg.median()), "p90": float(sg.quantile(0.9)), "max": float(sg.max()),
                         "over_9h": int((sg > 9).sum())}
    return out

def channels(flagged):
    ch = flagged["channels"].fillna("")
    nrd, ct = ch.str.contains("nrd"), ch.str.contains("ct")
    q = flagged["ct_queries"].fillna("") if "ct_queries" in flagged else pd.Series([""] * len(flagged), index=flagged.index)
    return {"new_domain_list_only": int((nrd & ~ct).sum()), "certificate_logs_only": int((ct & ~nrd).sum()),
            "both": int((nrd & ct).sum()), "unknown": int((~nrd & ~ct).sum()),
            "ct_latin_query": int(q.str.contains("latin:").sum()), "ct_arabic_query": int(q.str.contains("arabic:").sum())}

def _labels(name, cols):
    p = DATA / name
    if not p.exists():
        return None
    l = pd.read_csv(p, dtype=str, keep_default_na=False)
    return l[[c for c in cols if c in l]].copy()

BOOT_REPS, BOOT_SEED = 2000, 7

def _weighted(y, w, strata, reps=BOOT_REPS, seed=BOOT_SEED):
    """Design-weighted share Σw·y / Σw with a stratified bootstrap 95% interval (resampling within each stratum)."""
    import random
    y, w, strata = list(y), list(w), list(strata)
    if not y or sum(w) == 0:
        return None, None
    est = sum(a * b for a, b in zip(y, w)) / sum(w)
    groups = {}
    for i, h in enumerate(strata):
        groups.setdefault(h, []).append(i)
    rnd, sims = random.Random(seed), []
    for _ in range(reps):
        idx = [rnd.choice(g) for g in groups.values() for _ in g]
        sw = sum(w[i] for i in idx)
        if sw: sims.append(sum(y[i] * w[i] for i in idx) / sw)
    sims.sort()
    ci = [round(sims[int(0.025 * len(sims))], 3), round(sims[min(len(sims) - 1, int(0.975 * len(sims)))], 3)] if sims else None
    return round(est, 3), ci

def precision(flagged):
    """Blind manual review. Unit = one candidate (host + brand); labels are joined on BOTH, never on the host alone.
    Strict = impersonation / judged; broad = (impersonation + suspicious) / judged. 'unknown' is not judged;
    'inactive' and 'legitimate' count against.
    Sampling: with ≤ 150 finds every one is reviewed (census: Wilson intervals). With a stratified sample,
    sample_design.csv holds each candidate's stratum (priority when sampled) and the stratum size N_h; every
    estimate is then weighted by N_h / judged_h and its interval comes from a stratified bootstrap.
    Score thresholds use the raw priority points only – threat-intelligence listing is reported separately, not
    folded into the score."""
    l = _labels("labels.csv", ("host", "brand", "label", "label2"))
    if l is None:
        return {"labelled": 0}
    if "brand" not in l:
        l["brand"] = ""
    l["label"] = l["label"].str.strip().str.lower().map(lambda x: LABEL_MAP.get(x, x))
    l = l[l["label"] != ""].drop_duplicates(["host", "brand"])
    if l.empty:
        return {"labelled": 0}
    fl = flagged[["host", "brand", "priority", "points", "model_score", "intel_status"] if "intel_status" in flagged
                 else ["host", "brand", "priority", "points", "model_score"]].drop_duplicates(["host", "brand"])
    m = l.merge(fl, on=["host", "brand"], how="left")
    unmatched = int(m["priority"].isna().sum())
    m = m.fillna("")
    design = _labels("sample_design.csv", ("host", "brand", "stratum", "N_h", "design", "evidence_links"))
    if design is not None and len(design):
        m = m.merge(design.drop_duplicates(["host", "brand"]), on=["host", "brand"], how="left").fillna("")
    else:                                                # no design file: treat as a census, links assumed shown
        m["stratum"], m["N_h"], m["design"], m["evidence_links"] = m["priority"], "", "census", "yes"
    sampled = (m["design"] == "stratified").any()
    links_shown = (m["evidence_links"] != "no").any()
    m.loc[m["stratum"] == "", "stratum"] = m["priority"]
    judged = m[m["label"] != "unknown"].copy()
    n = len(judged)
    if sampled:                                          # w = N_h / judged_h
        jh = judged["stratum"].value_counts()
        Nh = pd.to_numeric(judged["N_h"], errors="coerce")
        judged["w"] = [nh / jh[h] if nh == nh and nh > 0 else 1.0 for nh, h in zip(Nh, judged["stratum"])]
    else:
        judged["w"] = 1.0
    imp = (judged["label"] == "impersonation").astype(int)
    brd = judged["label"].isin(["impersonation", "suspicious"]).astype(int)
    def est(mask=None, y=imp):
        g = judged if mask is None else judged[mask]
        yy = y.loc[g.index]
        if not len(g):
            return None, None, 0
        if sampled:
            p, ci = _weighted(yy, g["w"], g["stratum"])
        else:
            k = int(yy.sum()); p, ci = round(k / len(g), 3), wilson(k, len(g))
        return p, ci, len(g)
    p, ci, _ = est(); pb, cib, _ = est(y=brd)
    ks = int(imp.sum())
    out = {"labelled": len(l), "counts": l["label"].value_counts().to_dict(), "judged": n, "unmatched_labels": unmatched,
           "design": "stratified sample (design-weighted, stratified bootstrap CI)" if sampled else "census (all finds reviewed, Wilson CI)",
           "blinding": ("score-blind with a standard evidence protocol: reviewers saw no priority, points, reasons, "
                        "intel status or model score, but did see external evidence links (urlscan, VirusTotal, Google) – "
                        "so the review is NOT blind to external threat intelligence") if links_shown else
                       "score-blind and evidence-blind (no external reputation links on the sheet)",
           "precision": p, "ci": ci, "precision_unweighted": round(ks / n, 3) if n else None,
           "precision_broad": pb, "ci_broad": cib,
           "legitimate_share": round(int((judged["label"] == "legitimate").sum()) / n, 3) if n else None}
    pts = pd.to_numeric(judged["points"], errors="coerce").fillna(-9)
    out["by_threshold"] = []
    for k in range(-1, 8):                               # raw points only (Listed is NOT forced in)
        pk, cik, nk = est(pts >= k)
        if nk:
            out["by_threshold"].append({"min_points": k, "n": nk, "precision": pk, "ci": cik})
    lst = judged.get("intel_status", pd.Series([""] * n, index=judged.index)) == "listed"
    out["by_intel"] = {}
    for name, mk in (("listed", lst), ("not listed", ~lst)):
        pk, cik, nk = est(mk)
        if nk: out["by_intel"][name] = {"n": nk, "precision": pk, "ci": cik}
    out["by_priority"] = {}
    for lv in judged["priority"].unique():
        pk, cik, nk = est(judged["priority"] == lv)
        if nk: out["by_priority"][lv] = {"n": nk, "precision": pk, "ci": cik}
    # ranking tests on a clean contrast: real copy vs legitimate (unweighted: AUC is a ranking property of the sample)
    r = judged[judged["label"].isin(["impersonation", "legitimate"])]
    y = [1 if x == "impersonation" else 0 for x in r["label"]]
    num = lambda s_: pd.to_numeric(s_, errors="coerce").fillna(0).tolist()
    rl = r.get("intel_status", pd.Series([""] * len(r), index=r.index)) == "listed"
    rw = r["w"].tolist() if sampled else None                                # design weights: population-level AUC
    out["auc_basis"] = ("design-weighted (estimates all finds)" if sampled else "all finds reviewed (census)")
    out["auc_priority_points"] = auc(num(r["points"]), y, rw)                # the rule-based score alone
    out["auc_model_score"] = auc(num(r["model_score"]), y, rw)
    out["auc_points_plus_intel"] = auc([p_ + (10 if x else 0) for p_, x in zip(num(r["points"]), rl)], y, rw)   # combined, labelled as such
    if sampled:
        out["auc_priority_points_unweighted"] = auc(num(r["points"]), y)     # AUC of the reviewed sample itself
    rn = r[~rl.values]
    out["auc_priority_points_not_listed"] = auc(num(rn["points"]), [1 if x == "impersonation" else 0 for x in rn["label"]],
                                                rn["w"].tolist() if sampled else None)
    out["auc_n"] = {"impersonation": int(sum(y)), "legitimate": len(y) - int(sum(y)), "not_listed": len(rn)}
    if "label2" in l:
        l2 = l["label2"].str.strip().str.lower().map(lambda x: LABEL_MAP.get(x, x) if x else "")
        out["kappa"] = kappa(l["label"].tolist(), l2.tolist())
        pr2 = [(x, y_) for x, y_ in zip(l["label"], l2) if x and y_]
        out["raw_agreement"] = round(sum(x == y_ for x, y_ in pr2) / len(pr2), 3) if pr2 else None
        if out["kappa"] is None and len(pr2) >= 5:
            out["kappa_note"] = "not defined: both reviewers used a single category"
        out["double_labelled"] = int((l2 != "").sum())
        dl = m[m["label2"].str.strip() != ""] if "label2" in m else m.iloc[0:0]
        out["double_labelled_by_priority"] = dl["priority"].value_counts().to_dict()
    return out

def cluster_quality():
    l = _labels("cluster_labels.csv", ("cluster", "label"))
    if l is None:
        return {"reviewed": 0}
    l["label"] = l["label"].str.strip().str.lower()
    l = l[l["label"].isin(["related", "unrelated"])].drop_duplicates("cluster")      # one label per cluster
    k, n = int((l["label"] == "related").sum()), len(l)
    # "Manual cluster precision": unit = one cluster. It says how many reviewed clusters look like one campaign; it does
    # NOT measure related finds split across clusters, or cluster boundaries – not a general clustering accuracy.
    return {"metric": "manual cluster precision", "unit": "cluster", "reviewed": n, "related": k,
            "precision": round(k / n, 3) if n else None, "ci": wilson(k, n)}

def source_status(run):
    """Per-source state for one run: full | partial | unavailable | not configured | not run."""
    g = lambda k, d="": str(run.get(k, d) or d)
    try:
        ok, n = int(float(g("ct_ok", "0"))), int(float(g("ct_searches", "0")))
    except ValueError:
        ok, n = 0, 0
    ct = g("ct_status") or ("not run" if n == 0 else "full" if ok == n else "partial" if ok else "unavailable")
    gs = g("google_status") or ("full" if g("google_ok", "yes") == "yes" else "unavailable")
    yn = lambda k: "full" if g(k) == "yes" else ("not run" if g(k) == "not run" else "unavailable")
    return {"new-domain list": yn("nrd_ok"), "certificate logs": ct, "certificate searches": f"{ok}/{n}",
            "OpenPhish": yn("openphish_ok"), "Phishing.Database": yn("phishdb_ok"), "Google Safe Browsing": gs}

def summary(flagged, ref, runs):
    f = flagged
    start = runs["date"].min() if len(runs) else ""
    last = runs["date"].max() if len(runs) else ""
    week_ago = (D(last) - dt.timedelta(days=6)).isoformat() if last else ""
    lv = f["priority"].value_counts().to_dict()
    clusters = []
    for cid, g in f[f["cluster"] != ""].groupby("cluster"):
        clusters.append({"cluster": cid, "size": int(g["host"].nunique()), "brands": sorted(g["brand"].unique()),
                         "reason": g["cluster_reason"].iloc[0], "first": g["first_seen"].min(), "last": g["first_seen"].max(),
                         "hosts": list(dict.fromkeys(g["host"]))[:12]})
    by_brand = []
    for b, g in f.groupby("brand"):
        by_brand.append({"brand": b, "sector": g["sector"].iloc[0], "finds": len(g),
                         "active": int(g["dns_status"].isin(["live", "hosted"]).sum()),
                         **{k: int((g["priority"] == k).sum()) for k in ("Listed", "High", "Medium", "Low")}})
    from .brands import BRANDS as _BR, SECTOR_ORDER as _SO, sector_group as _sg
    by_sector = []
    for grp in _SO:
        g = f[f["sector"].map(_sg) == grp] if len(f) else f
        by_sector.append({"sector": grp, "brands": sorted(b["brand"] for b in _BR if _sg(b["sector"]) == grp), "finds": len(g),
                          "active": int(g["dns_status"].isin(["live", "hosted"]).sum()) if len(g) else 0,
                          **{k: int((g["priority"] == k).sum()) if len(g) else 0 for k in ("Listed", "High", "Medium", "Low")}})
    hcols = [c for c in ("date", "run_at", "mode", "finished_utc", "nrd_ok", "ct_ok", "ct_searches", "ct_status", "ct_arabic_ok", "ct_arabic_searches",
                         "openphish_ok", "phishdb_ok", "google_ok", "google_status", "dns_errors", "notes") if c in runs]
    ra = runs.loc[runs["run_at"] != "", "run_at"] if "run_at" in runs and len(runs) else pd.Series(dtype=str)   # timed runs only
    gaps = [_hours(TS(b_), TS(a_)) for a_, b_ in zip(sorted(ra)[:-1], sorted(ra)[1:])] if len(ra) > 1 else []
    return {"feed_poll_gaps": feed_poll_gaps(runs), "run_interval_hours": float(pd.Series(gaps).median()) if gaps else None,
            "runs_full": int(runs["mode"].isin(["full", ""]).sum()) if "mode" in runs else len(runs),
            "last_run_at": ra.max() if len(ra) else "",
            "updated": last, "last_finished_utc": runs["finished_utc"].iloc[-1] if len(runs) and "finished_utc" in runs else "",
            "study_start": start, "runs": len(runs),
            "rules_version": runs["rules_version"].iloc[-1] if len(runs) and "rules_version" in runs else "",
            "finds": len(f), "new_this_week": int((f["first_seen"] >= week_ago).sum()) if week_ago else 0,
            "priority": lv, "dns_status": f["dns_status"].value_counts().to_dict(),
            "active_now": int(f["dns_status"].isin(["live", "hosted"]).sum()), "listed": int(lv.get("Listed", 0)),
            "became_live": int((f["became_live"] != "").sum()), "went_inactive": int((f["went_inactive"] != "").sum()),
            "match_types": f["match_type"].value_counts().to_dict(), "channels": channels(f),
            "by_brand": sorted(by_brand, key=lambda x: -x["finds"]),
            "by_sector": by_sector,
            "clusters": sorted(clusters, key=lambda c: -c["size"])[:20],
            "lead_time": lead_time(f, ref, start), "coverage": coverage(f, ref), "precision": precision(f),
            "cluster_quality": cluster_quality(), "health": runs.tail(14)[hcols].to_dict("records") if len(runs) else [],
            "sources_last_run": source_status(runs.iloc[-1].to_dict()) if len(runs) else {}}


if __name__ == "__main__":
    # After labelling (labels.csv / cluster_labels.csv), refresh the numbers without waiting for the next daily run:
    #   python -m brandwatch.measures
    import json
    rd = lambda n: pd.read_csv(DATA / n, dtype=str, keep_default_na=False) if (DATA / n).exists() else pd.DataFrame()
    s = summary(rd("flagged.csv"), rd("reference.csv"), rd("runs.csv"))
    (DATA / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False))
    p = s.get("precision", {})
    print("summary.json refreshed:", s.get("finds"), "finds;", p.get("judged", 0), "judged; strict precision", p.get("precision"))
