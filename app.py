# Phishing and Brand Impersonation Checker – web app (bachelor thesis "Cybersecurity in Digital Marketing", GIU 2026)
# Built from the dashboard notebook (cells E1–E4) + the platform additions (live check, Brand monitor, Check a brand, About).
# Needs in the same folder: engine_v4.joblib, dataset_v4.csv, common.py, features_v4.py, extract_features.py, live_check.py
# Optional settings (environment variables): GSB_API_KEY (Google Safe Browsing),
#   BRANDWATCH_DATA_URL (where the daily Brand Watch results are published)

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")   # small servers: one thread is faster than many
# Step E1 – Load the frozen v4.2 engine and define how ONE link is scored
# link -> clean -> 47 features + character patterns -> LightGBM + character model -> stacked probability
#      -> risk level + top 3 SHAP reasons + one reason sentence + recommended action
import re, html, io, joblib
import numpy as np, pandas as pd
from urllib.parse import urlsplit
import gradio as gr, shap
import common as C, features_v4 as F

def url_text(u):                      # needed to load the character model (same function as in the notebook)
    return u.lower().split("://", 1)[-1]
import __main__; __main__.url_text = url_text

ENG = joblib.load("engine_v4.joblib")
TAB, NGR, (PLATT, ISO, STACK) = ENG["tabular"], ENG["ngram"], ENG["combiners"]
FEATS = ENG["features"]
EXPLAINER = shap.TreeExplainer(TAB)
df = pd.read_csv("dataset_v4.csv", keep_default_na=False, na_values=[""])
KNOWN = dict(zip(df["url"], df["label"]))          # links in the dataset
# the time-based test set of the ML notebook (same rule, same seed): these links were NOT used to build the engine
SEED = 42
_ls = df.loc[df.label == 0, "site"].drop_duplicates().sample(frac=1, random_state=SEED)
HELD_OUT_SITES = set(_ls.head(int(len(_ls) * 0.15))) | set(df.loc[(df.label == 1) & (df.period == "recent"), "site"])
TEST_URLS = set(df.loc[df.site.isin(HELD_OUT_SITES), "url"])
print("engine:", ENG["final"], "|", len(FEATS), "features | cost threshold", round(ENG["threshold_cost"], 2))
if ENG.get("version") != "4.2":
    print("NOTE: this engine is older than v4.2 – re-run ml_v4_2.ipynb to get the newest engine_v4.joblib")

# ---- risk levels (fixed cut-offs) and what the team should do ----
LEVELS = ["Critical", "High", "Medium", "Low"]
def level_of(p):
    return "Critical" if p >= .75 else "High" if p >= .50 else "Medium" if p >= .25 else "Low"
ACTION = {"Critical": "Don't click, share or publish it. Send it to your IT or security team, then report it.",
          "High":     "Don't click or publish it yet – check it by hand first.",
          "Medium":   "Check it by hand if it leads to a login, payment or data form.",
          "Low":      "Lower risk – still double-check before typing a password or card details."}
# short next steps for lists and tiles (the full sentence is in ACTION)
SHORT = {"Critical": "Don’t use it – send to IT and report", "High": "Check by hand before using it",
         "Medium": "Check it if it asks for a login or payment", "Low": "Looks normal",
         "Can't judge": "Expand the link, then check it"}
# share of links per level that were phishing: development (out-of-fold) / time-based test.
# Read from the engine file, so the dashboard always shows the numbers of the engine it uses.
SHARE = {"Critical": ("97%", "97%"), "High": ("65%", "66%"), "Medium": ("36%", "40%"), "Low": ("5%", "6%")}   # engines before v4.2
if "risk_share" in ENG:
    SHARE = {lvl: (f"{d * 100:.0f}%", f"{t * 100:.0f}%") for lvl, (d, t) in ENG["risk_share"].items()}

# ---- plain-language names and reasons for the 47 features ----
NICE = {"url_length": "link length", "num_digits": "numbers in the link", "num_special_chars": "special characters",
        "num_slashes": "slashes", "num_params": "extra parameters", "num_subdomains": "parts before the website name",
        "has_https": "secure connection (HTTPS)", "has_suspicious_words": "words like login or verify",
        "suspicious_word_count": "words like login or verify (count)", "repeated_chars": "repeated characters",
        "has_hex": "random-looking code", "tld_length": "length of the ending", "is_common_tld": "common ending (.com, .org …)",
        "num_directories": "folders in the page address", "path_length": "page address length",
        "entropy": "how random the website name looks", "letter_digit_ratio": "letters per number",
        "host_length": "website name length", "domain_label_length": "main name length", "host_hyphens": "hyphens in the website name",
        "host_digits": "numbers in the website name", "host_dots": "dots in the website name",
        "domain_label_entropy": "how random the main name looks", "is_hosting_platform": "free website builder",
        "punycode": "look-alike international letters", "tld_type": "type of ending", "tld_in_subdomain_or_path": "'.com' in the wrong place",
        "brand_mismatch": "brand name on someone else's website", "brand_in_path": "brand name in the page address",
        "brand_lookalike": "look-alike brand name", "is_homepage": "homepage only",
        "cms_path": "website-system folder (/wp-includes/ …)", "php_page": ".php page", "html_page": ".html page",
        "double_slash_in_path": "'//' in the page address", "at_symbol": "'@' in the link", "tilde": "'~' in the link", "has_port": "port number",
        "redirect_param": "redirect to another site", "url_in_query": "another link hidden inside", "email_in_url": "e-mail address in the link",
        "query_length": "length of the extra data", "digit_ratio": "share of numbers", "uppercase_ratio": "share of capital letters",
        "longest_token": "longest word", "path_tokens": "words in the page address", "path_entropy": "how random the page address looks"}
YESNO = {"has_https", "has_suspicious_words", "repeated_chars", "has_hex", "is_common_tld", "is_hosting_platform", "punycode",
         "tld_in_subdomain_or_path", "brand_mismatch", "brand_in_path", "brand_lookalike", "is_homepage", "cms_path", "php_page",
         "html_page", "double_slash_in_path", "at_symbol", "tilde", "has_port", "redirect_param", "url_in_query", "email_in_url"}
TLD_TYPE = {0: "classic (.com, .org …)", 1: "country (.eg, .sa …)", 2: "new (.top, .xyz …)"}

def fmt(f, v):
    if f == "tld_type": return TLD_TYPE.get(int(v), str(v))
    if f in YESNO: return "yes" if v else "no"
    return f"{v:.2f}".rstrip("0").rstrip(".") if isinstance(v, float) and v != int(v) else str(int(v)) if float(v) == int(v) else str(v)

def reason_up(f, v):      # a feature that pushes towards phishing, in plain words
    special = {"has_https": "no secure connection (no HTTPS)", "is_hosting_platform": "it is on a free website builder",
               "brand_mismatch": "a brand name on a website that doesn't belong to the brand",
               "entropy": "a random-looking website name", "domain_label_entropy": "a random-looking website name",
               "path_entropy": "a random-looking page address", "suspicious_word_count": "words like login, verify or account",
               "brand_lookalike": "a look-alike of a brand name", "punycode": "international look-alike characters",
               "cms_path": "a hidden website-system folder", "redirect_param": "a redirect parameter",
               "url_in_query": "another link hidden inside it", "email_in_url": "an e-mail address inside it",
               "tld_in_subdomain_or_path": "'.com' in the wrong place", "has_suspicious_words": "suspicious words (login, verify, wallet …)",
               "brand_in_path": "a brand name in the path", "php_page": "a .php page", "double_slash_in_path": "'//' inside the path",
               "has_hex": "random-looking code", "at_symbol": "an '@' in the link", "is_homepage": "a bare homepage",
               "tld_type": f"a {TLD_TYPE.get(int(v), '').split(' (')[0]} domain ending"}
    if f in special and (f != "has_https" or not v): return special[f]
    if f in YESNO: return NICE[f]
    return PLAIN_UP.get(f, f"an unusual {NICE[f]}")

PLAIN_UP = {"url_length": "an unusually long link", "num_digits": "many numbers in the link",
            "num_special_chars": "many special characters", "num_slashes": "many slashes in the link",
            "num_params": "extra data added to the link", "num_subdomains": "extra parts before the website name",
            "tld_length": "an unusual ending", "num_directories": "many folders in the page address",
            "path_length": "a long page address", "letter_digit_ratio": "many numbers compared with letters",
            "host_length": "an unusual length of the website name", "domain_label_length": "an unusual length of the main name",
            "host_hyphens": "hyphens in the website name", "host_digits": "numbers in the website name",
            "host_dots": "extra dots in the website name", "query_length": "a lot of extra data after the '?'",
            "digit_ratio": "many numbers in the link", "uppercase_ratio": "capital letters in the link",
            "longest_token": "an unusually long word in the link", "path_tokens": "many words in the page address",
            "repeated_chars": "repeated characters"}

def reason_down(f, v):    # a feature that pushes towards legitimate
    if f == "has_https" and v: return "it uses a secure connection (HTTPS)"
    if f in YESNO and not v: return f"no {NICE[f]}"
    return f"a normal {NICE[f]}"

TRACKING = re.compile(r"^(utm_\w+|fbclid|gclid|gbraid|wbraid|dclid|msclkid|igshid|igsh|ttclid|twclid|li_fat_id|mc_cid|mc_eid|_ga|_gl|si)$", re.I)
def strip_tracking(url):
    s = urlsplit(url)
    if not s.query: return url, []
    kept, removed = [], []
    for part in s.query.split("&"):
        (removed.append(part.split("=")[0]) if TRACKING.match(part.split("=")[0]) else kept.append(part))
    return C.normalize_url(s._replace(query="&".join(kept)).geturl().rstrip("?")), removed

def prepare(url):
    """Clean one link with the SAME rules as the dataset. Returns (clean_url, removed_tags, problem or None)."""
    url = C.normalize_url(str(url or ""))
    if not re.match(r"^https?://[^/\s]+\.[^/\s]+", url, flags=re.I):
        return url, [], "Not a full link (needs http:// or https://)"
    url, removed = strip_tracking(url)
    host = C.host_of(url)
    if C.reg_domain(url) in C.SHORTENERS: return url, removed, "Shortened link – expand it first"
    if C.is_ip(host) or host.endswith(C.IP_DNS): return url, removed, "IP address instead of a name – check by hand"
    if not C.eligible(url): return url, removed, "Not a web page the engine was built for (a file such as a PDF, or a link over 2,000 characters)"
    return url, removed, None

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

def score(urls):
    """Score clean links. Returns features, part scores and, per link: probability, level, top 3 reasons, sentence, action."""
    urls = list(urls)
    X = pd.DataFrame([F.extract_all(u) for u in urls])[FEATS]
    p_tab = TAB.predict_proba(X)[:, 1]
    p_ngr = NGR.predict_proba(pd.Series(urls))[:, 1]
    p = STACK.predict_proba(np.column_stack([logit(p_tab), logit(p_ngr)]))[:, 1]
    sv = EXPLAINER(X).values
    if sv.ndim == 3: sv = sv[:, :, 1]
    rows = []
    for i in range(len(urls)):
        x = X.iloc[i]
        # a yes/no feature is only given as a reason when its value points the same way (e.g. "no HTTPS" up, "uses HTTPS" down)
        def shown(f, towards_phishing):
            if f not in YESNO: return True
            bad = (x[f] == 0) if f == "has_https" else (x[f] == 1)
            return bad if towards_phishing else not bad
        up = [FEATS[j] for j in np.argsort(-sv[i]) if sv[i, j] > 0 and shown(FEATS[j], True)][:3]
        down = [FEATS[j] for j in np.argsort(sv[i]) if sv[i, j] < 0 and shown(FEATS[j], False)][:1]
        r_up = list(dict.fromkeys(reason_up(f, X.iloc[i][f]) for f in up))
        lvl = level_of(p[i])
        if lvl in ("Critical", "High"):
            sentence = "Flagged mainly because of " + (", ".join(r_up[:-1]) + " and " + r_up[-1] if len(r_up) > 1 else (r_up[0] if r_up else "the overall pattern of the link")) + "."
        elif lvl == "Medium":
            sentence = ("Some warning signs (" + (", ".join(r_up) or "weak ones") + "), but " + (reason_down(down[0], X.iloc[i][down[0]]) if down else "also normal signs") + ".")
        else:
            sentence = "Looks like a normal link" + ("; " + reason_down(down[0], X.iloc[i][down[0]]) if down else "") + "."
        r_down = [reason_down(f, X.iloc[i][f]) for f in down]
        rows.append({"probability": float(p[i]), "level": lvl, "reasons": r_up, "reasons_down": r_down, "sentence": sentence, "action": ACTION[lvl],
                     "p_features": float(p_tab[i]), "p_characters": float(p_ngr[i])})
    return X, sv, pd.DataFrame(rows)

# Step E2 – One link in detail: risk level, the link taken apart, SHAP reasons, the two parts of the engine
TUNNELS = (".gradio.live", ".ngrok.io", ".ngrok-free.app", ".ngrok.app", ".trycloudflare.com", ".loca.lt",
           ".duckdns.org", ".no-ip.org", ".ddns.net", ".synology.me", ".serveo.net")

def defang_url(u):
    """The checked link as safe text: dots in the website name become [.] (the page part is left as it is)."""
    sp = urlsplit(u)
    host = (sp.netloc or "").replace(".", "[.]")
    rest = u.split(sp.netloc, 1)[1] if sp.netloc and sp.netloc in u else ""
    return html.escape(host + rest)

def cap(s):
    return s[:1].upper() + s[1:]          # capital first letter only (keeps 'HTTPS')

def url_parts_html(url, feats):
    # take the URL apart: scheme / subdomain / domain / TLD / path / query
    s = urlsplit(url)
    ext = C.EXT(s.hostname or "")
    parts = [("not secure" if s.scheme == "http" else "connection", s.scheme + "://", "risk" if s.scheme == "http" else "")]
    if ext.subdomain: parts.append(("prefix", ext.subdomain + ".", ""))
    parts.append(("website name", ext.domain, "key"))
    if ext.suffix: parts.append(("ending", "." + ext.suffix, ""))
    if s.path: parts.append(("page", s.path, ""))
    if s.query: parts.append(("extra data", "?" + s.query, ""))
    segs = "".join(f'<span class="seg {c}"><span class="txt">{html.escape(t)}</span>'
                   f'<span class="cap">{n}</span></span>' for n, t, c in parts)
    return f'<div class="url-anatomy">{segs}</div>'

def analyze_url(url, info=None):
    if not (url or "").strip():
        raise gr.Error("Paste a link to check it.")
    url, removed, problem = prepare(url)
    if problem and problem.startswith("Not a full link"):
        raise gr.Error("Paste the full link, including http:// or https://")
    if problem:   # shortened link / IP address: the models never saw these, so don't guess
        if info is not None: info.update(link=url, level="Can't judge", probability=None, is_platform=False)
        return (f'<div class="result"><section class="verdict unsure"><div class="v-head"><span class="v-label">Result</span>'
                f'<h2>Can’t judge this link</h2></div><div class="v-grid"><div class="v-do"><h4>Why not</h4>'
                f'<p>{problem}. A link like this hides the real website, so any rating would be a guess.</p></div>'
                f'<div class="v-do"><h4>What to do</h4><p>Expand it first (for example with a link-expander site), '
                f'then check the full address here.</p></div></div></section><!--LIVE--></div>')

    X, sv, o = score([url])
    r = o.iloc[0]
    if info is not None:
        info.update(link=url, level=r.level, probability=round(float(r.probability), 4),
                    is_platform=bool(X.iloc[0]["is_hosting_platform"]))
    prob = r.probability * 100
    lvl = r.level
    kind = lvl.lower()
    known = ""
    if url in KNOWN:
        lab = "phishing" if KNOWN[url] == 1 else "legitimate"
        if url in TEST_URLS:
            known = (f'<p class="known">Test link: it comes from our held-out test set (known {lab}) and was never '
                     f'used to build the checker, so this is a fair test.</p>')
        else:
            known = (f'<p class="known">This exact link was used to build the checker (known {lab}), '
                     f'so this result is not a fair test. Try a link it has not seen.</p>')
    scope = C.out_of_scope(url)
    if scope in ("gambling", "adult"):
        known += (f'<p class="known">This looks like a {scope} website. The checker was not built for such sites, '
                  f'so treat the result with extra care.</p>')

    if C.host_of(url).endswith(TUNNELS):
        known += ('<p class="known">This is a temporary tunnel or self-hosted address. Developers use these for demos, '
                  'but scammers use them too – check who sent the link before trusting it.</p>')

    if removed:
        known += (f'<p class="known">Ignored tracking tags added by ad platforms '
                  f'({html.escape(", ".join(removed))}) – they say nothing about the website.</p>')

    verdict = f'''
    <section class="verdict {kind}">
      <div class="v-top"><div class="v-head"><span class="v-label">Result</span><h2>{lvl} risk</h2>
        <p class="v-mean">{MEANING[lvl]}</p></div><code class="v-link" title="Shown as text, so it can’t be opened by accident">{defang_url(url)}</code></div>
      {ladder_html(lvl)}
      <div class="v-grid">
        <div class="v-do"><h4>What to do</h4><p>{html.escape(r.action)}</p></div>
        <div class="v-why"><h4>{"Why it was flagged" if lvl in ("Critical", "High") else "What we noticed"}</h4>{why_html(r)}</div>
      </div>
      <p class="v-track">{track_record(lvl)}</p>
      {known}
    </section>'''

    anatomy = f'''
    <section class="block">
      <h3>What the link is made of</h3>
      <p class="sub">We only read this text – the page itself is never opened.</p>
      {url_parts_html(url, X)}
    </section>'''

    # SHAP reasons for the LightGBM part (top 8 features by impact) – analysts only, behind "Technical details"
    contrib = sorted(zip(FEATS, sv[0], X.iloc[0]), key=lambda t: -abs(t[1]))[:8]
    scale = max(abs(c) for _, c, _ in contrib) or 1
    rows = ""
    for f, c, v in contrib:
        w = abs(c) / scale * 50
        side = "up" if c > 0 else "down"
        rows += (f'<div class="r"><span class="name">{cap(NICE[f])} <em>{fmt(f, v)}</em></span>'
                 f'<span class="bar"><span class="b {side}" style="width:{w:.1f}%"></span></span>'
                 f'<span class="val {side}">{c:+.2f}</span></div>')
    parts = [("Feature model (LightGBM, 47 features)", r.p_features), ("Character model (n-grams)", r.p_characters),
             ("Final engine (stacked)", r.probability)]
    mrows = "".join(
        f'<div class="m"><span class="name">{n}</span>'
        f'<span class="track"><span class="mid"></span><span class="dot {"up" if p >= .5 else "down"}" style="left:{p * 100:.1f}%"></span></span>'
        f'<span class="pct">{p:.2f}</span></div>' for n, p in parts)
    cells = "".join(f'<div class="f"><span>{cap(NICE[f])}</span><b>{fmt(f, v)}</b></div>' for f, v in X.iloc[0].items())
    tech = f'''
    <details class="block tech"><summary>Technical details <span>model scores, SHAP explanation and all 47 measurements</span></summary>
      <p class="sub">Engine score <b>{r.probability:.2f}</b> on a 0–1 scale. The score ranks risk; it is not a real-world
        probability, because the engine was trained on balanced data. Levels are score bands: Low below 0.25, Medium 0.25–0.50,
        High 0.50–0.75, Critical 0.75 and above.</p>
      <div class="two">
        <div><h4>What the feature model saw</h4>
          <p class="sub">SHAP values of the LightGBM part (internal units): how much each measurement pushed the score
          <span class="k up">towards phishing</span> or <span class="k down">towards legitimate</span>. The character model is not part of
          these explanations.</p><div class="reasons">{rows}</div></div>
        <div><h4>The two parts of the engine</h4>
          <p class="sub">The final score combines both parts with learned weights. The dashed line marks 0.5.</p>
          <div class="models">{mrows}</div></div>
      </div>
      <h4>All 47 measurements</h4><div class="fgrid">{cells}</div>
    </details>'''

    return f'<div class="result">{verdict}<div class="duo"><!--LIVE-->{anatomy}</div>{tech}</div>'

def ladder_html(level):
    """The four levels as a scale, with this link's level marked – no percentage (the score is not a probability)."""
    steps = "".join(f'<li class="{l.lower()}{" on" if l == level else ""}"><span>{l}</span></li>' for l in LEVELS[::-1])
    return f'<ol class="ladder" aria-label="Risk level: {level}">{steps}</ol>'

def why_html(r):
    ups = [cap(x) for x in r.reasons]
    downs = [cap(x) for x in (r.reasons_down if isinstance(r.reasons_down, list) else [])]
    if r.level in ("Critical", "High", "Medium"):
        items = "".join(f'<li class="up">{html.escape(x)}</li>' for x in ups)
        items += "".join(f'<li class="down">{html.escape(x)}</li>' for x in downs if r.level == "Medium")
    else:
        items = "".join(f'<li class="down">{html.escape(x)}</li>' for x in downs) or '<li class="down">Nothing unusual stood out</li>'
    return f'<ul class="whylist">{items}</ul>'

def track_record(level):
    share = int(SHARE[level][1].rstrip("%"))
    if level == "Low":
        return (f"How reliable is this? In our tests, {share} in 100 links rated Low were still phishing – "
                f"Low means lower priority, not guaranteed safe.")
    return f"How reliable is this? In our tests, {share} in 100 links rated {level} turned out to be phishing."

# Step E3 – The dashboard engine: check a whole list of links at once
# (upload CSV/Excel or paste links) -> risk level, action and reason per link,
# a summary for the team, a ranked alert list and a downloadable report
import os, tempfile, csv

ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3, "Can't judge": 4}
MAX_LINKS = 2000

def read_table(file):
    """Read an uploaded CSV/Excel file. Handles ',' or ';' separators and files without a header row."""
    path = file if isinstance(file, str) else file.name
    excel = path.lower().endswith((".xlsx", ".xls"))
    sep = ","
    if not excel:                           # ',' or ';' (Excel in Arabic/European settings saves with ';')
        sample = open(path, encoding="utf-8-sig", errors="ignore").read(4096)
        try: sep = csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
        except csv.Error: sep = ","
    read = (lambda **k: pd.read_excel(path, dtype=str, **k)) if excel else \
           (lambda **k: pd.read_csv(path, dtype=str, sep=sep, encoding="utf-8-sig", **k))
    t = read()
    if any(re.match(r"^\s*https?://", str(c), flags=re.I) for c in t.columns):   # first row is a link, not a header
        t = read(header=None)
        t.columns = ["url"] + [f"column_{i}" for i in range(1, t.shape[1])]
    return t

def group_choices(file):
    """Columns the user can group the summary by (everything except the link column)."""
    if file is None:
        return gr.update(choices=["(none)"], value="(none)")
    t = read_table(file).head(5)
    cols = [c for c in t.columns if str(c).strip().lower() not in ("url", "link", "links", "urls")]
    pref = next((c for c in cols if any(k in str(c).lower() for k in ("channel", "platform", "source"))), cols[0] if cols else "(none)")
    return gr.update(choices=["(none)"] + cols, value=pref)

def read_links(file, pasted):
    """Return a table with a 'link' column (+ any extra columns from the upload, e.g. channel)."""
    if file is not None:
        t = read_table(file).fillna("")
        col = next((c for c in t.columns if str(c).strip().lower() in ("url", "link", "links", "urls")), t.columns[0])
        t = t.rename(columns={col: "link"})
    else:
        lines = [l.strip() for l in (pasted or "").splitlines() if l.strip()]
        t = pd.DataFrame({"link": lines})
    if t.empty:
        raise gr.Error("Upload a CSV/Excel file or paste at least one link.")
    if len(t) > MAX_LINKS:
        raise gr.Error(f"Please check at most {MAX_LINKS} links at a time.")
    return t

def check_list(file, pasted, group_by=None, live=False):
    t = read_links(file, pasted)
    prep = [prepare(u) for u in t["link"]]
    t["checked_link"] = [p[0] for p in prep]
    t["problem"] = [p[2] for p in prep]
    ok = t["problem"].isna()
    t["level"], t["risk_%"], t["reason"] = "Can't judge", np.nan, t["problem"]
    for k in (1, 2, 3):
        t[f"reason_{k}"] = ""
    if ok.any():
        _, _, o = score(list(t.loc[ok, "checked_link"]))
        t.loc[ok, "level"] = o["level"].values
        t.loc[ok, "risk_%"] = (o["probability"].values * 100).round(0)
        t.loc[ok, "reason"] = o["sentence"].values
        for k in (1, 2, 3):
            t.loc[ok, f"reason_{k}"] = [rs[k - 1] if len(rs) >= k else "" for rs in o["reasons"]]
    t["action"] = [ACTION.get(l, "Check by hand – the tool cannot score this link.") for l in t["level"]]
    add_live_columns(t, live)                     # Google Safe Browsing + domain age (outside the model)
    order = lambda s: s.map(ORDER) if s.name == "level" else -s.fillna(-1) if s.name == "risk_%" else s
    t = t.sort_values(["_prio", "level", "risk_%"], key=order).reset_index(drop=True)   # Google-listed links first

    base = ("link", "checked_link", "problem", "level", "risk_%", "reason", "reason_1", "reason_2", "reason_3", "action",
            "safe_browsing", "domain_registered", "domain_age_days", "live_warning", "_prio")
    extra = [c for c in t.columns if c not in base]
    live_cols = ["live_warning", "safe_browsing", "domain_registered", "domain_age_days"] if live else []
    report = t[["level", "risk_%", "link", "reason_1", "reason_2", "reason_3", "reason", "action"] + live_cols + extra]
    path = os.path.join(tempfile.gettempdir(), "link_risk_report.csv")
    report.to_csv(path, index=False, encoding="utf-8-sig")
    return summary_html(t, extra, group_by), alerts_html(t, extra, group_by), path

def kpis_html(items):
    """items: (number, label, hint, alert?) – the four headline numbers at the top of a result."""
    return '<div class="kpis4">' + "".join(
        f'<div class="kpi{" alert" if a else ""}"><span class="k">{k}</span><b>{x}</b><span class="h">{h}</span></div>'
        for x, k, h, a in items) + '</div>'

LEVEL_COL = {"Critical": "#9B1C1C", "High": "#C2410C", "Medium": "#B7791F", "Low": "#2E8B66", "Can't judge": "#AEB8C4"}

def summary_html(t, extra, group_by=None):
    n = len(t)
    counts = t["level"].value_counts()
    c = {l: int(counts.get(l, 0)) for l in LEVELS + ["Can't judge"]}
    urgent, medium = c["Critical"] + c["High"], c["Medium"]
    headline = (f"{urgent} of {n} links need attention" if urgent else f"No Critical or High links among {n}")
    subline = (f"Start with the {c['Critical']} Critical and {c['High']} High link{'s' if urgent != 1 else ''}" if urgent else "Nothing urgent") + \
              (f" · {medium} Medium link{'s' if medium != 1 else ''} may need a quick check" if medium else "")
    head = f'<div class="reshead"><div><h2>{headline}</h2><p class="sub">{subline}</p></div></div>'
    kp = kpis_html([(urgent, "Need attention", "Critical or High", True),
                    (medium, "Medium", SHORT["Medium"], False),
                    (c["Low"], "Low", "Look normal", False),
                    (c["Can't judge"], "Can’t judge", "Short links or IP addresses – expand first", False)])
    bar = "".join(f'<span style="width:{c[l] / n * 100:.2f}%;background:{LEVEL_COL[l]}" title="{l}: {c[l]}"></span>'
                  for l in LEVELS + ["Can't judge"] if c[l])
    legend = "".join(f'<span><i style="background:{LEVEL_COL[l]}"></i>{l}<b>{c[l]}</b></span>' for l in LEVELS + ["Can't judge"]
                     if c[l] or l != "Can't judge")
    risk = (f'<section class="card"><h3>Risk across the list</h3><p class="sub">All {n} links</p>'
            f'<div class="stack">{bar}</div><div class="legend">{legend}</div>{live_summary(t)}'
            f'<p class="note">How reliable are the levels? In our tests, {int(SHARE["Critical"][1].rstrip("%"))} in 100 Critical links '
            f'and {int(SHARE["Low"][1].rstrip("%"))} in 100 Low links were phishing.</p></section>')
    by = ""
    group_col = group_by if group_by in extra and group_by != "(none)" else None
    if group_col:
        g = pd.crosstab(t[group_col], t["level"]).reindex(columns=LEVELS + ["Can't judge"], fill_value=0)
        g["total"] = g.sum(axis=1)
        g["hot"] = g["Critical"] + g["High"]
        g["share"] = g["hot"] / g["total"]
        g = g.sort_values(["share", "total"], ascending=False).head(12)
        rows = "".join(f'<div class="brow"><span class="bn">{html.escape(str(i))}</span><span class="bt"><span style="width:{r["share"] * 100:.0f}%;'
                       f'background:{"var(--high)" if r["share"] >= .5 else "var(--brand)"}"></span></span>'
                       f'<span class="bv"><b>{r["share"]:.0%}</b> <em>{int(r["hot"])} of {int(r["total"])}</em></span></div>'
                       for i, r in g.iterrows())
        by = (f'<section class="card"><h3>Riskiest {html.escape(str(group_col))}</h3><p class="sub">Share of each group’s links '
              f'that are Critical or High</p><div class="bars">{rows}</div></section>')
    return (f'{head}{HEAD_MARK}<div class="result">{kp}<div class="{"grid2" if by else "grid1"}">{risk}{by}</div></div>')

def alerts_html(t, extra, group_by=None, limit=60):
    alert = (t["level"] != "Low") | (t["_prio"] == 0)          # Low links listed by Google are shown too
    show = t[alert].head(limit)
    if show.empty:
        return '<div class="result"><section class="card"><h3>Links to review</h3><p class="sub">Nothing to review – every link is Low risk.</p></section></div>'
    ctx = group_by if group_by in extra else (extra[0] if extra else None)   # shown next to each link
    rows = ""
    for _, r in show.iterrows():
        cls = "cant" if r["level"] == "Can't judge" else r["level"].lower()
        sub = html.escape(str(r[ctx])) if ctx else ""
        link = r["link"] if r["link"].lower().startswith("http") else r["link"]
        shown = defang_url(link) if link.lower().startswith("http") else html.escape(link)
        rows += (f'<tr><td><span class="pill {cls}">{r["level"]}</span></td>'
                 f'<td><code>{shown[:110] + ("…" if len(shown) > 110 else "")}</code>'
                 f'<div class="why">{html.escape(str(r["reason"]))}{live_badges(r)}</div></td>'
                 f'<td class="ctxc">{sub}</td><td class="act">{html.escape(SHORT.get(r["level"], r["action"]))}</td></tr>')
    more = int(alert.sum()) - len(show)
    note = f'<p class="sub">Showing the first {limit}. {more} more are in the downloadable report.</p>' if more > 0 else ""
    return (f'<div class="result"><section class="card"><h3>Links to review</h3>'
            f'<p class="sub">Most urgent first · shown as text so they can’t be opened by accident · Low links are in the download</p>'
            f'<div class="tablewrap"><table class="alerts"><thead><tr><th>Level</th><th>Link and main reason</th>'
            f'<th class="ctxc">{html.escape(str(ctx)) if ctx else ""}</th><th>Next step</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></div>{note}{gsb_attr(show)}</section></div>')

# ---- a demo list for trying the dashboard: links from the TIME-BASED TEST SET of notebook v4.1
#      (phishing first reported from 1 Aug 2026 + legitimate websites held out), never used to build the engine,
#      plus tricky cases (ad tracking tags, a shortened link, a broken link). The channel column is SIMULATED.
pool = df[df.site.isin(HELD_OUT_SITES)]           # the time-based test set defined in E1
rng = np.random.default_rng(7)
demo = pd.concat([pool[pool.label == 1].sample(14, random_state=7), pool[pool.label == 0].sample(16, random_state=7)])
demo = pd.DataFrame({"url": demo["url"].values})
demo = pd.concat([demo, pd.DataFrame({"url": [
    demo["url"].iloc[-1] + "?utm_source=facebook&utm_medium=cpc&fbclid=IwAR3xYz",
    "https://bit.ly/3xYzAbC", "www.example-shop.com/offer"]})], ignore_index=True)
demo["channel (simulated)"] = rng.choice(["Facebook ad", "Instagram comments", "Email campaign", "Influencer post", "WhatsApp"], len(demo))
demo = demo.sample(frac=1, random_state=7).reset_index(drop=True)
demo.to_csv("demo_campaign_links.csv", index=False, encoding="utf-8-sig")


# Step P – The live check (platform addition, week 2)
# The research engine above reads ONLY the URL text. The live check adds two outside sources NEXT TO its score:
# Google Safe Browsing (is the link on Google's lists right now?) and RDAP (how old is the domain?).
# They are shown separately and never change the model score, so the thesis results stay URL-only.
from concurrent.futures import ThreadPoolExecutor
import live_check as L

POOL = ThreadPoolExecutor(max_workers=6)
NEW_DOMAIN_DAYS, YOUNG_DOMAIN_DAYS, OLD_DOMAIN_DAYS = 30, 180, 730

def _gsb_row(g):
    if g is None:
        return '<span class="lmuted">Not checked.</span>'
    if g["status"] == "listed":
        parts = ""
        for t in g["threats"]:
            title, desc, link, link_text = L.GSB_TEXT.get(t, ("Possibly unsafe", "Google lists this page as possibly unsafe.", "", ""))
            more = f' <a href="{link}" target="_blank" rel="noopener">{link_text}</a>' if link else ""
            parts += f'<b class="bad">{title}</b><p>{desc}{more}</p>'
        return parts + (f'<p class="attr">Advisory provided by <a href="{L.ADVISORY}" target="_blank" rel="noopener">Google</a></p>')
    if g["status"] == "not_listed":
        return ('<b class="ok">Not on Google’s lists right now</b>'
                '<p>This does not prove the link is safe – new phishing pages are often online before they are listed.</p>')
    return f'<span class="lmuted">{html.escape(g["note"])}</span>'

def _age_row(a, platform):
    if a is None:
        return '<span class="lmuted">Not checked for shortened links or IP addresses.</span>'
    if a["status"] == "ok":
        d = a["age_days"]
        if platform:
            return (f'<b>Registered {L.age_words(d)}</b> <span class="lmuted">({a["registered"]})</span>'
                    f'<p>This is the age of <code>{html.escape(platform)}</code>, the hosting platform – not of whoever made this page, '
                    f'so it says little about this link.</p>')
        cls, word = ("bad", "very new") if d < NEW_DOMAIN_DAYS else ("warn", "fairly new") if d < YOUNG_DOMAIN_DAYS else ("ok", "established")
        return (f'<b class="{cls}">Registered {L.age_words(d)}</b> <span class="lmuted">({a["registered"]} – {word})</span>'
                + ('<p>Brand-new websites are a common sign of scams.</p>' if cls == "bad" else ""))
    if a["status"] == "not_found":
        return f'<b class="warn">Website not found in the registry</b><p>{html.escape(a["note"])}</p>'
    return f'<span class="lmuted">{html.escape(a["note"])}</span>'

def _advice(level, g, a, platform):
    """One combined sentence. Rules are simple and visible on purpose (no hidden second model)."""
    if g and g["status"] == "listed":
        return ("Google lists this link as possibly unsafe. Treat it as Critical whatever the rating above: "
                "don't click or publish it, block it and report it.", "bad")
    if a and a["status"] == "ok" and not platform:
        d = a["age_days"]
        if d < NEW_DOMAIN_DAYS and level in ("Critical", "High"):
            return (f"Both point the same way: {level.lower()} risk and a website only {L.age_words(d).replace(' ago', '')} old. Send it to your IT or security team.", "bad")
        if d < NEW_DOMAIN_DAYS:
            lv = "unknown" if level == "Can't judge" else level.lower()
            return (f"The rating is {lv}, but the website was registered only "
                    f"{L.age_words(d)}. Brand-new websites are a common scam sign – check it by hand before trusting it.", "warn")
        if d >= OLD_DOMAIN_DAYS and level in ("Critical", "High"):
            return ("The link is flagged, but the website is years old. It may be a hacked page on an old website "
                    "or a false alarm – check it by hand.", "warn")
    if a and a["status"] == "not_found":
        return ("The registry has no record of this website, so it may already have been taken down. Don’t trust it.", "warn")
    return ("", "")

def live_block_html(level, g, a, platform):
    adv, cls = _advice(level, g, a, platform)
    adv_html = f'<div class="advice {cls}"><b>Combined advice:</b> {adv}</div>' if adv else ""
    return (f'<section class="block live"><h3>Live check</h3>'
            f'<p class="sub">Two outside sources, checked just now. They add context but don’t change the rating above.</p>'
            f'<div class="lrow"><span class="lname">Google Safe Browsing</span><div class="lval">{_gsb_row(g)}</div></div>'
            f'<div class="lrow"><span class="lname">Website age</span><div class="lval">{_age_row(a, platform)}</div></div>'
            f'{adv_html}</section>')

def check_one(url, live=True):
    """'Check one link': model result + (optional) live check."""
    raw = (url or "").strip()
    fut_g = fut_a = None
    if live and raw:
        clean, _, problem = prepare(raw)
        if not (problem or "").startswith("Not a full link"):
            fut_g = POOL.submit(L.safe_browsing, [clean])          # runs while the model is scoring
            if problem is None:
                fut_a = POOL.submit(L.domain_age, C.reg_domain(clean))
    info = {}
    page = analyze_url(url, info)                                  # raises a friendly error for empty / partial links
    g = a = None
    if fut_g:
        try: g = fut_g.result(timeout=L.TIMEOUT + 2).get(info["link"])
        except Exception: g = {"status": "unavailable", "threats": [], "note": "Google Safe Browsing did not answer in time."}
    if fut_a:
        try: a = fut_a.result(timeout=L.TIMEOUT * 2 + 2)
        except Exception: a = {"status": "unavailable", "registered": "", "age_days": None, "note": "The registry did not answer in time."}
    platform = ""
    if info.get("is_platform"):
        platform = C.platform_of(info["link"]) or C.reg_domain(info["link"])
    live_html = live_block_html(info["level"], g, a, platform) if live else ""
    page = page.replace("<!--LIVE-->", live_html, 1)
    return page

# ---- live check for a whole list ----
MAX_AGE_LOOKUPS = 100      # domain-age look-ups per list (registries limit how fast we may ask)

def add_live_columns(t, live):
    """Adds safe_browsing / domain_registered / domain_age_days / live_warning and a sort helper _prio (0 = listed by Google)."""
    t["safe_browsing"], t["domain_registered"], t["domain_age_days"], t["live_warning"], t["_prio"] = "", "", np.nan, "", 1
    t.attrs["live"] = {"on": bool(live)}
    if not live:
        return t
    valid = t["checked_link"].str.match(r"^https?://", case=False) & ~t["problem"].fillna("").str.startswith("Not a full link")
    g = L.safe_browsing(t.loc[valid, "checked_link"]) if valid.any() else {}
    words = {"listed": None, "not_listed": "not listed", "off": "switched off", "unavailable": "unavailable"}
    for i in t.index[valid]:
        r = g.get(t.at[i, "checked_link"])
        if not r: continue
        if r["status"] == "listed":
            names = [L.GSB_TEXT.get(x, ("possibly unsafe",))[0] for x in r["threats"]]
            t.at[i, "safe_browsing"] = "listed: " + "; ".join(names)
            t.at[i, "live_warning"] = "Google Safe Browsing: " + names[0].lower()
            t.at[i, "_prio"] = 0
        else:
            t.at[i, "safe_browsing"] = words[r["status"]]
    ok = t["problem"].isna()
    want = ok & ((t["level"] != "Low") | (t["_prio"] == 0))
    for i in t.index[want]:                                 # hosting platforms: the domain age is the platform's, so skip
        u = t.at[i, "checked_link"]
        if C.platform_of(u) or F.extract_all(u).get("is_hosting_platform"):
            want.at[i] = False
    doms = list(dict.fromkeys(C.reg_domain(u) for u in t.loc[want, "checked_link"]))[:MAX_AGE_LOOKUPS]
    ages = L.domain_ages(doms)
    for i in t.index[want]:
        a = ages.get(C.reg_domain(t.at[i, "checked_link"]))
        if not a: continue
        if a["status"] == "ok":
            t.at[i, "domain_registered"], t.at[i, "domain_age_days"] = a["registered"], a["age_days"]
            if a["age_days"] < NEW_DOMAIN_DAYS and not t.at[i, "live_warning"]:
                t.at[i, "live_warning"] = f"domain registered {L.age_words(a['age_days'])}"
        elif a["status"] == "not_found":
            t.at[i, "domain_registered"] = "not found"
            if not t.at[i, "live_warning"]:
                t.at[i, "live_warning"] = "domain not found in the registry"
        else:
            t.at[i, "domain_registered"] = "unavailable"
    t.attrs["live"] = {"on": True, "gsb_on": bool(L.gsb_key()), "age_checked": len(doms),
                       "age_skipped": max(0, len(dict.fromkeys(C.reg_domain(u) for u in t.loc[want, "checked_link"])) - len(doms))}
    return t

def live_summary(t):
    info = t.attrs.get("live", {})
    if not info.get("on"):
        return ""
    listed = int((t["_prio"] == 0).sum())
    new = int((t["domain_age_days"] < NEW_DOMAIN_DAYS).sum())
    g = (f"<b>{listed}</b> link{'s' if listed != 1 else ''} on Google’s unsafe-site lists" if info.get("gsb_on")
         else "Google’s unsafe-site check is switched off on this server")
    a = (f"<b>{new}</b> website{'s' if new != 1 else ''} registered in the last {NEW_DOMAIN_DAYS} days "
         f"(age checked for {info.get('age_checked', 0)} of the riskier links"
         + (f", {info['age_skipped']} more not checked" if info.get("age_skipped") else "") + ")")
    return f'<p class="sub livesum">Live check: {g} · {a}.</p>'

def live_badges(r):
    w = r.get("live_warning", "")
    if not w:
        return ""
    cls = "bad" if w.startswith("Google") or "registered" in w else "warn"
    return f' <span class="lb {cls}">{html.escape(w)}</span>'

def gsb_attr(show):
    if "_prio" in show and (show["_prio"] == 0).any():
        return (f'<p class="attr">Google Safe Browsing labels: advisory provided by '
                f'<a href="{L.ADVISORY}" target="_blank" rel="noopener">Google</a>. '
                f'Google cannot guarantee that its information is complete and error-free.</p>')
    return ""

import datetime as dt
from pathlib import Path
from urllib.parse import quote
# Step B – The Brand Watch tab (second branch). It only READS what the daily GitHub job saves
# (brandwatch/data/flagged.csv, runs.csv, summary.json): from BRANDWATCH_DATA_URL if set, else the local folder.
import io, json, time as _time
import requests as _rq

BW_URL = os.environ.get("BRANDWATCH_DATA_URL", "").strip().rstrip("/")
BW_LOCAL = Path("brandwatch/data")
_bw = {"at": 0.0, "data": None}
PERIODS = {"Last 7 days": 7, "Last 30 days": 30, "Whole study": None}
PRIOS = ["Listed", "High", "Medium", "Low"]
PRIO_CLS = {"Listed": "critical", "High": "high", "Medium": "medium", "Low": "low"}
STATUS_TXT = {"live": "Website is live", "hosted": "Live site on a hosting platform", "default-dns": "Parked at the registrar",
              "parked": "Parked / for sale", "no-dns": "No website yet", "unknown": "Status unknown", "": "Not checked"}
STATUS_FILTER = {"Live website": ["live", "hosted"], "Parked at the registrar": ["default-dns"],
                 "Parked / for sale": ["parked"], "No website yet": ["no-dns"]}
ACTIVE = ("live", "hosted")
HOW_TXT = {"name": "brand name", "lookalike": "look-alike letters", "homograph": "letters from another alphabet",
           "typo": "misspelled brand", "arabic": "Arabic brand name"}
# the scoring reasons (stored for the study in brandwatch/priority.py) in everyday words, for the table only
REASON_TXT = [(r"^resolves to its own server", "Website is live"),
              (r"^resolves; name servers not confirmed", "Website responds (set-up not confirmed)"),
              (r"^site published on (.+)", r"Live site on \1"),
              (r"^resolves via the registrar's default DNS.*", "Parked page at the registrar"),
              (r"^parked", "Parked or for sale"), (r"^MX configured", "Set up to receive e-mail"),
              (r"^deceptive spelling \(typo\)", "Misspelled brand name"),
              (r"^deceptive spelling \(lookalike\)", "Look-alike letters in the brand"),
              (r"^deceptive spelling \(homograph\)", "Letters from another alphabet"),
              (r"^action word '(.+)'", r"Uses the word ‘\1’"), (r"^risky ending (\S+)", r"Risky ending (\1)"),
              (r"^registered (\d+) days? before detection", r"Registered \1 days before we found it"),
              (r"^registered (\d+) years? ago", r"Registered \1 years ago – often an unrelated older site")]
BW_COLS = ["host", "domain", "platform", "brand", "country", "sector", "keyword", "match_type", "action_word", "source", "first_seen",
           "registered", "age_days", "registrar", "abuse_email", "nameservers", "ips", "mx", "dns_status", "became_live",
           "went_inactive", "channels", "intel_status", "rules_version",
           "model_score", "model_level", "google_first", "openphish_first", "phishdb_first", "urlscan_uuid",
           "urlscan_verdict", "urlscan_title", "priority", "points", "reasons", "cluster", "cluster_reason"]
try:
    from brandwatch.brands import BRANDS as BW_BRANDS, SECTOR_ORDER, sector_group
    from brandwatch.match import decode_idn
except Exception:
    BW_BRANDS, decode_idn = [], (lambda h: h)
    SECTOR_ORDER, sector_group = [], (lambda x: x)

def bw_load(force=False):
    """(finds, runs, summary, where) – cached for 10 minutes."""
    if not force and _bw["data"] is not None and _time.time() - _bw["at"] < 600:
        return _bw["data"]
    f = runs = None; s = {}; where = ""
    if BW_URL:
        try:
            get = lambda n: _rq.get(f"{BW_URL}/{n}", timeout=10, headers={"Cache-Control": "no-cache"})
            r1, r2, r3 = get("flagged.csv"), get("runs.csv"), get("summary.json")
            if r1.status_code == 200 and r2.status_code == 200:
                f = pd.read_csv(io.StringIO(r1.text), dtype=str, keep_default_na=False)
                runs = pd.read_csv(io.StringIO(r2.text), dtype=str, keep_default_na=False)
                s = r3.json() if r3.status_code == 200 else {}
                where = "online"
        except Exception as e:
            print("Brand Watch: could not read", BW_URL, e)
    if f is None and (BW_LOCAL / "flagged.csv").exists():
        f = pd.read_csv(BW_LOCAL / "flagged.csv", dtype=str, keep_default_na=False)
        runs = pd.read_csv(BW_LOCAL / "runs.csv", dtype=str, keep_default_na=False)
        p = BW_LOCAL / "summary.json"
        s = json.loads(p.read_text()) if p.exists() else {}
        where = "local copy"
    if f is not None:
        for c in BW_COLS:
            if c not in f:
                f[c] = ""
        f.loc[f["priority"] == "Confirmed", "priority"] = "Listed"          # older data
        f.loc[~f["priority"].isin(PRIOS), "priority"] = "Low"
        for c in ("first_dns_status",):
            if c not in f: f[c] = ""
        f["sector_group"] = f["sector"].map(sector_group)
        _bw.update(at=_time.time(), data=(f, runs, s, where))
    return (f, runs, s, where)

def defang(h):
    return html.escape(str(h)).replace(".", "[.]")            # shown as text, never as a link to the fake site

def _choices(col):
    f = bw_load()[0]
    return ["All"] + (sorted(x for x in f[col].unique() if x) if f is not None and len(f) else [])

def bw_brands():  return _choices("brand")
def bw_sectors(): return ["All"] + (SECTOR_ORDER or _choices("sector")[1:])

def _pill(p, pts=""):
    extra = f'<span class="pts">{pts} point{"" if str(pts) in ("1", "-1", "−1") else "s"}</span>' if pts not in ("", None) and p != "Listed" else ""
    return f'<span class="pill {PRIO_CLS.get(p, "low")}">{p}</span>{extra}'

def _chip(text, cls=""):
    return f'<span class="chip {cls}">{html.escape(text)}</span>'

def _ci(ci):
    return f" (95% CI {ci[0]:.0%}–{ci[1]:.0%})" if ci else ""

def _daily_svg(f, last, start, days=30):
    """One bar per day since the study started (at least 7 days, at most 30), stacked by priority."""
    end, first = dt.date.fromisoformat(last), dt.date.fromisoformat(start)
    days = min(days, max(7, (end - first).days + 1))
    dates = [(end - dt.timedelta(days=days - 1 - i)).isoformat() for i in range(days)]
    cnt = {d: {p: 0 for p in PRIOS} for d in dates}
    for d, p in zip(f["first_seen"], f["priority"]):
        if d in cnt:
            cnt[d][p] += 1
    mx = max([sum(v.values()) for v in cnt.values()] + [1])
    W, H, L, B, T = 480, 210, 26, 24, 34
    bw = (W - L) / days
    colors = {"Listed": "#8E1B1B", "High": "#C2410C", "Medium": "#B7791F", "Low": "#AEB8C4"}
    pre = sum(1 for d in dates if d < start)
    band = (f'<rect x="{L}" y="{T}" width="{pre * bw:.1f}" height="{H - B - T}" fill="#F1F3F6"/>'
            f'<text x="{L + pre * bw / 2:.1f}" y="{T + 14}" text-anchor="middle">before the study</text>') if pre else ""
    bars = ""
    for i, d in enumerate(dates):
        y, tot = H - B, sum(cnt[d].values())
        for p in PRIOS[::-1]:
            v = cnt[d][p]
            if v:
                h = v / mx * (H - B - T - 4)
                y -= h
                bars += (f'<rect x="{L + i * bw + 2:.1f}" y="{y:.1f}" width="{max(bw - 4, 2):.1f}" height="{h:.1f}" rx="1.5" '
                         f'fill="{colors[p]}"><title>{d}: {v} {p}</title></rect>')
        if tot:
            bars += f'<text x="{L + i * bw + bw / 2:.1f}" y="{y - 4:.1f}" text-anchor="middle" style="fill:#111A2B">{tot}</text>'
    step = 1 if days <= 14 else 7
    ticks = "".join(f'<text x="{L + i * bw + bw / 2:.1f}" y="{H - 6}" text-anchor="middle">'
                    f'{dt.date.fromisoformat(dates[i]).strftime("%-d %b")}</text>' for i in range(0, days, step))
    grid = f'<line x1="{L}" x2="{W}" y1="{H - B}" y2="{H - B}" stroke="#D5DCE4"/>'
    legend = "".join(f'<rect x="{L + k * 74}" y="2" width="10" height="10" rx="2" fill="{colors[p]}"/>'
                     f'<text x="{L + k * 74 + 14}" y="11">{p}</text>' for k, p in enumerate(PRIOS))
    return (f'<svg viewBox="0 0 {W} {H}" class="daily" role="img" aria-label="New suspects per day, by priority">'
            f'{legend}{band}{grid}{bars}{ticks}</svg>')

def _brand_bars(v):
    g = v.groupby("brand")["priority"].value_counts().unstack(fill_value=0).reindex(columns=PRIOS, fill_value=0)
    if g.empty:
        return '<p class="sub">No finds in this selection.</p>'
    g["total"] = g.sum(axis=1)
    g = g.sort_values(["Listed", "High", "total"], ascending=False)
    mx = max(int(g["total"].max()), 1)
    out = ""
    for b, r in g.iterrows():
        segs = "".join(f'<span class="s-{PRIO_CLS[p]}" style="width:{r[p] / mx * 100:.1f}%" title="{p}: {int(r[p])}"></span>'
                       for p in PRIOS if r[p])
        hot = int(r["Listed"] + r["High"])
        out += (f'<div class="bwrow"><span class="bn">{html.escape(b)}</span><span class="bt">{segs}</span>'
                f'<span class="bv">{int(r["total"])} <em>· {hot} urgent</em></span></div>')
    return out

def _sector_html(v):
    """Results by sector group – every group is shown, also those with no finds (a zero is a result too)."""
    groups = SECTOR_ORDER or sorted(v["sector_group"].unique())
    rows, mx = [], 1
    for grp in groups:
        g = v[v["sector_group"] == grp]
        brands = [b["brand"] for b in BW_BRANDS if sector_group(b["sector"]) == grp]
        pc = g["priority"].value_counts()
        rows.append((grp, brands, len(g), pc, int(pc.get("Listed", 0) + pc.get("High", 0)), int(g["dns_status"].isin(ACTIVE).sum()),
                     g["brand"].value_counts()))
        mx = max(mx, len(g))
    body = ""
    for grp, brands, n, pc, urgent, live, per in rows:
        segs = "".join(f'<span class="s-{PRIO_CLS[p]}" style="width:{pc.get(p, 0) / mx * 100:.1f}%" title="{p}: {int(pc.get(p, 0))}"></span>'
                       for p in PRIOS if pc.get(p, 0))
        who = ", ".join(f"{html.escape(b)}" + (f" <b>{int(per.get(b, 0))}</b>" if per.get(b, 0) else "") for b in brands)
        body += (f'<tr><td class="sn">{html.escape(grp)}<span>{who}</span></td>'
                 f'<td class="sbar"><span class="bt">{segs}</span></td><td class="num">{n}</td><td class="num">{urgent}</td>'
                 f'<td class="num">{live}</td><td class="num">{int(pc.get("Listed", 0))}</td></tr>')
    return ('<div class="tablewrap"><table class="sectab"><thead><tr><th>Sector and brands watched</th><th>Priority mix</th>'
            '<th class="num">Suspected copies</th><th class="num">Need review</th><th class="num">Live</th><th class="num">On blocklists</th>'
            f'</tr></thead><tbody>{body}</tbody></table></div>')

def _count_bars(counts, total, cls="s-brand", hot=None):
    """Simple horizontal bars (label, bar, count), longest first – used by 'Check a brand'."""
    items = sorted(((k, v) for k, v in counts.items() if v), key=lambda kv: -kv[1])
    if not items:
        return '<p class="sub">Nothing to show.</p>'
    mx = max(v for _, v in items)
    return "".join(f'<div class="bwrow"><span class="bn">{html.escape(str(k))}</span><span class="bt">'
                   f'<span class="{"s-high" if hot and k == hot else cls}" style="width:{v / mx * 100:.1f}%" title="{html.escape(str(k))}: {v}"></span></span>'
                   f'<span class="bv">{v} <em>· {v / max(total, 1):.0%}</em></span></div>' for k, v in items)

def _act_links(r):
    """Reporting is never automatic: the links sit behind a 'check the evidence first' step and open a form or an
    e-mail draft that a person must still send."""
    url = f"https://{r['host']}/"
    links = [f'<a href="https://safebrowsing.google.com/safebrowsing/report_phish/?url={quote(url)}" target="_blank" rel="noopener">Report to Google</a>']
    if r["abuse_email"]:
        subj = quote(f"Possible brand-impersonation concern: {r['domain']}")
        body = quote(f"Hello,\n\nWe identified the domain {r['domain']} (registered {r['registered'] or 'recently'}) as a "
                     f"potential brand-impersonation concern involving {r['brand']}.\n\nIt matched these indicators:\n"
                     f"{r['reasons']}\n\nWe have not independently established malicious ownership or intent. Could your "
                     f"abuse team please review the domain and check whether it violates your abuse policies?\n\nThank you.\n")
        links.append(f'<a href="mailto:{html.escape(r["abuse_email"])}?subject={subj}&amp;body={body}">Email registrar abuse</a>')
    if r["urlscan_uuid"]:
        links.append(f'<a href="https://urlscan.io/result/{html.escape(r["urlscan_uuid"])}/" target="_blank" rel="noopener">Safe screenshot</a>')
    inner = "".join(f"<div>{l}</div>" for l in links)
    return (f'<details class="act-d"><summary>Report this site</summary><p class="lmuted">Report only after checking the '
            f'evidence – a false report can harm a real business. Nothing is sent automatically.</p>{inner}</details>')

def _evidence(r):
    ev = []
    if r["google_first"]:    ev.append(_chip(f"Google Safe Browsing · {r['google_first']}", "bad"))
    if r["openphish_first"]: ev.append(_chip(f"OpenPhish · {r['openphish_first']}", "bad"))
    if r["phishdb_first"]:   ev.append(_chip(f"Phishing.Database · {r['phishdb_first']}", "bad"))
    if r["urlscan_verdict"] == "malicious": ev.append(_chip("urlscan: malicious", "bad"))
    elif r["urlscan_verdict"] == "pending": ev.append(_chip("urlscan: scan pending"))
    if not ev: ev.append('<span class="lmuted">Not on any blocklist yet</span>')
    ch = [c for c in str(r.get("channels", "")).split(";") if c]
    if ch:
        nm = {"nrd": "the daily new-domain list", "ct": "new security certificates (certificate logs)"}
        ev.append(f'<div class="lmuted">Found in {" and ".join(nm.get(c, c) for c in ch)}</div>')
    return "".join(ev)

def plain_reasons(text):
    out = []
    for part in [x.strip() for x in str(text).split(";") if x.strip()]:
        m = re.match(r"^(.*?)\s*([+−-]\d+)$", part)
        why, pts = (m.group(1), m.group(2)) if m else (part, "")
        for pat, rep in REASON_TXT:
            if re.match(pat, why):
                why = re.sub(pat, rep, why); break
        out.append(f'<li>{html.escape(why)}<span class="rp">{html.escape(pts)}</span></li>')
    return f'<ul class="rlist">{"".join(out)}</ul>'

def _status_html(st, platform=""):
    label = f"Site on {platform}" if st == "hosted" and platform else STATUS_TXT.get(st, st)
    cls = "live" if st in ACTIVE else "park" if st in ("default-dns", "parked") else "none"
    return f'<span class="st {cls}">{html.escape(label)}</span>'

LROW_HEAD = ('<div class="lhead"><span>Priority</span><span>Website</span><span>Type</span><span>What’s on it</span>'
             '<span></span></div>')

def lrow_html(prio, points, site, meta, kind, status, reasons, evidence, act):
    """One suspected copy: a single line that opens to show why it was flagged, the evidence and how to report it."""
    return (f'<details class="lrow"><summary><span class="c1">{_pill(prio, points)}</span>'
            f'<span class="c2">{site}<span class="m">{meta}</span></span><span class="c3">{html.escape(kind)}</span>'
            f'<span class="c4">{status}</span><span class="c5"><span class="sbtn p">Review &amp; report</span></span></summary>'
            f'<div class="lbody"><div><h4>Why it’s suspicious · {html.escape(str(points))} point{"s" if str(points) != "1" else ""}</h4>'
            f'<div class="reasons-cell">{reasons}</div></div><div><h4>Evidence</h4>{evidence}</div>'
            f'<div><h4>Report</h4>{act}</div></div></details>')

def _feed_rows(v, limit=120):
    order = {p: i for i, p in enumerate(PRIOS)}
    v = v.assign(_o=v["priority"].map(order), _p=pd.to_numeric(v["points"], errors="coerce").fillna(0))
    v = v.sort_values(["_o", "_p", "first_seen"], ascending=[True, False, False]).head(limit)
    rows = ""
    for _, r in v.iterrows():
        st = r["dns_status"]
        chips = []
        if r["became_live"]: chips.append(_chip(f"went live {r['became_live']}", "bad"))
        if r["went_inactive"]: chips.append(_chip(f"went offline {r['went_inactive']}"))
        if r["mx"] == "yes" and st not in ("parked", "hosted"): chips.append(_chip("Set up for e-mail"))
        if r["cluster"]: chips.append(_chip(f"group {r['cluster']}", "clu"))
        reg = f" · registered {r['registered']}" if r["registered"] else ""
        shown = decode_idn(r["host"])
        idn = f'<span class="m idn">{defang(r["host"])}</span>' if shown != r["host"] else ""
        site = f'<code dir="auto">{defang(shown)}</code>{idn}'
        meta = (f'{html.escape(r["brand"])} · found {r["first_seen"]} via {html.escape(r["source"])}{reg}'
                + (f'<span class="chips">{"".join(chips)}</span>' if chips else ""))
        kind = HOW_TXT.get(r["match_type"], r["match_type"]) if r["match_type"] != "name" else "Brand name"
        rows += lrow_html(r["priority"], r["points"], site, meta, cap(str(kind)), _status_html(st, r["platform"]),
                          plain_reasons(r["reasons"]), _evidence(r), _act_links(r))
    return rows

def _clusters_html(v):
    c = v[v["cluster"] != ""]
    if c.empty:
        return '<p class="sub">No two suspected copies share a server or a registration set-up yet.</p>'
    cards = ""
    for cid, g in sorted(c.groupby("cluster"), key=lambda x: -x[1]["host"].nunique())[:9]:
        sites = list(dict.fromkeys(g["host"]))                 # a find = website + brand: count each website once
        hosts = "".join(f"<li><code dir='auto'>{defang(decode_idn(h))}</code></li>" for h in sites[:6])
        more = f"<li class='lmuted'>+{len(sites) - 6} more</li>" if len(sites) > 6 else ""
        cards += (f'<div class="ccard"><div class="ctop"><b>{cid}</b><span>{len(sites)} websites</span></div>'
                  f'<div class="sub">{html.escape(", ".join(sorted(g["brand"].unique())))} · '
                  f'{g["first_seen"].min()} → {g["first_seen"].max()}</div>'
                  f'<div class="cwhy">{html.escape(g["cluster_reason"].iloc[0])}</div><ul>{hosts}{more}</ul></div>')
    return f'<div class="cgrid">{cards}</div>'

SRC_NAMES = ["new-domain list", "certificate logs", "OpenPhish", "Phishing.Database", "Google Safe Browsing"]
DOT = {"full": "ok", "partial": "part", "unavailable": "bad", "not configured": "off", "not run": "off", "not needed": "off"}
FINE = ("full", "not needed", "not run")   # "not needed" = nothing was due; "not run" = not part of this run's mode

def _src_state(run):
    """Per-source state of one run: full | partial | unavailable | not configured (same rules as measures.source_status)."""
    g = lambda k, d="": str(run.get(k, d) or d)
    try:
        ok, n = int(float(g("ct_ok", "0"))), int(float(g("ct_searches", "0")))
    except ValueError:
        ok, n = 0, 0
    ct = g("ct_status") or ("not run" if n == 0 else "full" if ok == n else "partial" if ok else "unavailable")
    yn = lambda k: "full" if g(k) == "yes" else ("not run" if g(k) == "not run" else "unavailable")
    return {"new-domain list": yn("nrd_ok"), "certificate logs": ct, "OpenPhish": yn("openphish_ok"),
            "Phishing.Database": yn("phishdb_ok"),
            "Google Safe Browsing": g("google_status") or ("full" if g("google_ok", "yes") == "yes" else "unavailable"),
            "_ct": f"{ok}/{n}"}

def _gaps_txt(s):
    """The real observation intervals of the feeds, from summary['feed_poll_gaps']."""
    g = s.get("feed_poll_gaps") or {}
    if not g:
        return ""
    med = max(v["median"] for v in g.values()); mx = max(v["max"] for v in g.values())
    over = sum(v.get("over_9h", 0) for v in g.values())
    return (f" (feeds read every {med:g} h in the median, longest gap {mx:g} h"
            + (f"; {over} gaps over 9 h" if over else "") + ")")

def _hrs(h):
    """Hours as plain words: '18 h', or '2.5 days' from 48 hours on."""
    return f"{h:g} h" if abs(h) < 48 else f"{h / 24:.1f} days"

def _quality_html(s, runs):
    lt = s.get("lead_time") or s.get("early_warning") or {}
    cv, pr, cq, ch = s.get("coverage", {}), s.get("precision", {}), s.get("cluster_quality", {}), s.get("channels", {})
    med = lt.get("median_hours_ahead")
    feeds = "; ".join(f'{k}: {v["covered"]} of {v["n"]}' for k, v in (cv.get("by_feed") or {}).items())
    gl = lt.get("google") or {}
    gtxt = (f' Google (reported apart – only checked once the monitoring has a find): {gl.get("listed_at_detection", 0)} already '
            f'listed when found, {gl.get("listed_later", 0)} listed later.') if gl else ""
    pre = lt.get("pre_existing", 0)
    auc_t = lambda k: f'{pr[k]:.2f}' if pr.get(k) is not None else "–"
    an = pr.get("auc_n") or {}
    cards = [
        ("Threat-intelligence lead time", f'{lt.get("found_before_listing", 0)} of {lt.get("finds_later_listed", 0)}',
         "finds that later appeared on OpenPhish or Phishing.Database were reported here first"
         + (f" – median {_hrs(med)} earlier" if med is not None else "")
         + f' ({lt.get("same_run", 0)} in the same run, {lt.get("listed_before_we_found", 0)} listed before we found them). '
           f'Times of our runs, not the start of an attack' + _gaps_txt(s) + '.'
         + (f' {lt["uncertain_dates"]} with an uncertain listing time (a failed or missed poll) are left out.' if lt.get("uncertain_dates") else "")
         + (f" {pre} {'was' if pre == 1 else 'were'} already on a feed when the study began and {'is' if pre == 1 else 'are'} left out." if pre else "") + gtxt),
        ("Reference-feed coverage", f'{cv["share"]:.0%}' if cv.get("share") is not None else "–",
         f'{cv.get("covered", 0)} of {cv.get("evaluable", cv.get("listed_fakes", 0))} brand copies (site + brand) that newly appeared on the reference feeds were reported first, '
         f'for the same brand{_ci(cv.get("ci"))}' + (f" ({feeds})" if feeds else "")
         + (f'; same exact site name: {cv["exact_host_covered"]} of {cv.get("exact_host_evaluable", "–")}' if cv.get("exact_host_covered") is not None else "")
         + (f'; {cv["uncertain"]} undecidable after a failed or missed poll, left out of the share' if cv.get("uncertain") else "")
         + (f'; {cv["already_in_other_baseline"]} already in the other feed at the start, left out' if cv.get("already_in_other_baseline") else "")
         + ". Coverage of these feeds, not of all phishing."),
        ("Precision (strict)", f'{pr["precision"]:.0%}' if pr.get("precision") is not None else "–",
         (f'impersonation among {pr["judged"]} reviewed finds{_ci(pr.get("ci"))}; with "suspicious" counted: '
          f'{pr["precision_broad"]:.0%}{_ci(pr.get("ci_broad"))}' + (f'; reviewer agreement κ = {pr["kappa"]}' if pr.get("kappa") is not None else "")
          + (f'; κ {pr["kappa_note"]} (raw agreement {pr["raw_agreement"]:.0%})' if pr.get("kappa_note") else "")
          + ". Review: " + ("design-weighted sample" if "stratified" in pr.get("design", "") else "all finds") + ", score-blind.")
         if pr.get("precision") is not None else "Score-blind manual review is added at the end of the study."),
        ("Rule score vs URL model", f'{auc_t("auc_priority_points")} vs {auc_t("auc_model_score")}',
         f'AUC on the review labels ({pr.get("auc_basis", "reviewed finds")}; impersonation vs legitimate; 1 = perfect, 0.5 = chance), points alone – threat-intel '
         f'listing is not included. Among finds not listed by threat intel: {auc_t("auc_priority_points_not_listed")}. '
         f'Points + listing combined: {auc_t("auc_points_plus_intel")}.'
         + (f' Based on {an.get("impersonation", 0)} impersonation vs {an.get("legitimate", 0)} legitimate.' if an else "")),
        ("Collection channels", f'{ch.get("new_domain_list_only", 0)} / {ch.get("certificate_logs_only", 0)} / {ch.get("both", 0)}',
         "finds seen only in the new-domain list / only in certificate logs / in both"
         + (f'; certificate finds from Latin searches {ch.get("ct_latin_query", 0)}, from Arabic-name searches {ch.get("ct_arabic_query", 0)}' if "ct_latin_query" in ch else "")),
        ("Lifecycle", f'{s.get("became_live", 0)} ↑ {s.get("went_inactive", 0)} ↓',
         "became active after an observed inactive state / went inactive (going offline does not make an alert wrong; "
         "failed checks are logged, never read as offline)"),
        ("Manual cluster precision", f'{cq["precision"]:.0%}' if cq.get("precision") is not None else "–",
         (f'{cq.get("related", 0)} of {cq.get("reviewed", 0)} reviewed clusters judged related{_ci(cq.get("ci"))}. '
          "Unit: one cluster. Does not measure related finds split across clusters." ) if cq.get("reviewed") else "Clusters are reviewed by hand at the end."),
    ]
    q = "".join(f'<div class="qcard"><span class="k">{k}</span><b>{v}</b><span class="h">{html.escape(h)}</span></div>' for k, v, h in cards)
    thr, _last = [], None
    for t in pr.get("by_threshold") or []:          # show a threshold only where it changes which finds count
        if t["n"] != _last: thr.append(t); _last = t["n"]
    bi = pr.get("by_intel") or {}
    intel = (" Separately, by threat-intel status: " + "; ".join(f'{k} {v["precision"]:.0%} of {v["n"]}' for k, v in bi.items()) + ".") if bi else ""
    thr_html = ("<h4>Precision at each score threshold (manual review)</h4>"
                f"<p class='lmuted'>Raw Brand Impersonation Priority Score points only – listed finds are not pushed to the top.{intel} "
                f"Method: {html.escape(pr.get('design', ''))}; {html.escape(pr.get('blinding', ''))}.</p>"
                "<table class='by'><thead><tr><th>Score ≥</th><th>Reviewed</th>"
                "<th>Strict precision</th><th>95% CI</th></tr></thead><tbody>"
                + "".join(f"<tr><td>{'all' if t['min_points'] < 0 else t['min_points']}</td><td>{t['n']}</td><td>{t['precision']:.0%}</td>"
                          f"<td>{_ci(t['ci']).replace(' (95% CI ', '').rstrip(')')}</td></tr>" for t in thr)
                + "</tbody></table>") if thr else ""
    misses = cv.get("misses") or {}
    miss = ("<p class='sub'><b>Why listed brand copies were missed:</b> " + "; ".join(f"{html.escape(k)} ({v})" for k, v in misses.items()) + ".</p>") if misses else ""
    dots = ""
    for _, r in runs.tail(10).iterrows():
        st = _src_state(r)
        cell = lambda n: (f'<span class="dot2 {DOT.get(st[n], "bad")}" title="{st[n]}"></span>'
                          + (f'<span class="lmuted"> {st["_ct"]}</span>' if n == "certificate logs" else ""))
        when = (str(r.get("run_at", "") or r["date"])[5:16].replace("T", " ") + (" · light" if r.get("mode") == "light" else ""))
        dots += (f'<tr><td class="num">{html.escape(when)}</td>' + "".join(f'<td>{cell(n)}</td>' for n in SRC_NAMES)
                 + f'<td class="lmuted">{html.escape(r.get("notes", ""))}</td></tr>')
    health = (f'<div class="tablewrap"><table class="by health"><thead><tr><th>Run</th><th>Domains</th><th>Certs</th><th>OpenPhish</th>'
              f'<th>PhishDB</th><th>Google</th><th>Notes</th></tr></thead><tbody>{dots}</tbody></table></div>'
              '<p class="lmuted"><span class="dot2 ok"></span> full · <span class="dot2 part"></span> partial · <span class="dot2 bad"></span> unavailable · '
              '<span class="dot2 off"></span> not configured or nothing to check. Certificates: successful / planned searches (Latin + Arabic).</p>')
    method = ("<details class='method'><summary>How the Brand Impersonation Priority Score works</summary><table class='by'><tbody>"
              "<tr><td><b>Listed</b></td><td>threat intelligence (Google, OpenPhish, Phishing.Database, urlscan) lists it as malicious. "
              "That is a known threat, not proof that it impersonates the brand – only manual review establishes that.</td></tr>"
              "<tr><td>+2</td><td>resolves to its own server, or a site published on a hosting platform</td></tr>"
              "<tr><td>+1</td><td>resolves only via the registrar's default DNS (often a placeholder page)</td></tr>"
              "<tr><td>+1</td><td>MX configured (mail routing set up – not proof that mail is sent)</td></tr>"
              "<tr><td>+1</td><td>deceptive spelling: look-alike letters, other-alphabet letters or a typo</td></tr>"
              "<tr><td>+1</td><td>action word next to the brand (login, pay, track, parcel, verify …)</td></tr>"
              "<tr><td>+1</td><td>risky ending (≥90% phishing in our 22,256-link research dataset – a balanced, constructed "
              "dataset, so this is not the real-world share of phishing on that ending)</td></tr>"
              "<tr><td>+1</td><td>registered in the last 30 days</td></tr>"
              "<tr><td>−1</td><td>parked or for sale</td></tr>"
              "<tr><td colspan='2'>High ≥ 4 · Medium 2–3 · Low ≤ 1. The weights are expert-set, not a probability: their value is "
              "checked against blind review (table above). The URL model's score is shown but not used, because every find contains "
              "a brand name, which the model already treats as a phishing sign. Optional urlscan.io screenshots are submitted as "
              "'unlisted' scans of the suspected site only – never customer or confidential links.</td></tr></tbody></table></details>")
    return f'<div class="qgrid">{q}</div>{thr_html}{miss}{method}<h4>Data sources, last 10 runs</h4>{health}'

def bw_view(brand="All", sector="All", prio="All", status="All", period="Whole study"):
    f, runs, s, where = bw_load()
    if f is None or runs is None or len(runs) == 0:
        return ('<div class="result"><section class="block"><h3>Continuous Brand Monitoring is not connected yet</h3>'
                '<p class="sub">No results have been saved yet. Once the monitor has run, suspected copies of your '
                'brands appear here. (Set-up: BRANDWATCH_DATA_URL, see the setup guide, part E.)</p></section></div>'), None
    last = runs["date"].max()
    v = f
    if brand not in ("All", None):  v = v[v["brand"] == brand]
    if sector not in ("All", None): v = v[v["sector_group"] == sector]
    if prio not in ("All", None):   v = v[v["priority"] == prio]
    if status not in ("All", None):
        v = v[v["dns_status"].isin(STATUS_FILTER.get(status, [status]))]
    days = PERIODS.get(period)
    if days:
        v = v[v["first_seen"] >= (dt.date.fromisoformat(last) - dt.timedelta(days=days - 1)).isoformat()]
    pc = v["priority"].value_counts()
    act = int(pc.get("Listed", 0) + pc.get("High", 0))
    latest = runs.iloc[-1]
    srcs = _src_state(latest)
    down = [f"{n} {st}" + (f" ({srcs['_ct']})" if n == "certificate logs" and st == "partial" else "")
            for n, st in srcs.items() if not n.startswith("_") and st not in FINE]
    last_at = (s.get("last_run_at", "") or last)[:16]
    try:
        last_txt = dt.datetime.fromisoformat(last_at).strftime("%-d %b, %H:%M UTC")
    except ValueError:
        last_txt = last_at
    health = (f'<span class="health ok">Updated {html.escape(last_txt)}</span>' if not down
              else f'<span class="health warn" title="{html.escape("; ".join(down))}">Updated {html.escape(last_txt)} · '
                   f'some sources only partly answered</span>')
    tech_health = (f'<p class="lmuted">Last run: every source that was needed answered fully.</p>' if not down
                   else f'<p class="lmuted">Last run: {html.escape("; ".join(down))}.</p>')
    stale = ""
    fin = latest.get("finished_utc", "") if hasattr(latest, "get") else ""
    try:
        age_h = (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(fin)).total_seconds() / 3600 if fin else None
    except ValueError:
        age_h = None
    if age_h is not None and age_h > 14:                   # runs every 6 hours: two missed runs in a row
        span = f"{age_h / 24:.1f} days" if age_h >= 48 else f"{age_h:.0f} hours"
        stale = (f'<div class="stale">Not updated for {span} (last update: {html.escape(fin[:16].replace("T", " "))} UTC). '
                 f'These results may be out of date.</div>')
    strip = "".join(f'<span class="s-{PRIO_CLS[p]}" style="width:{pc.get(p, 0) / max(len(v), 1) * 100:.2f}%"></span>' for p in PRIOS)
    legend = "".join(f'<span class="lg"><i class="s-{PRIO_CLS[p]}"></i>{p} <b>{int(pc.get(p, 0))}</b></span>' for p in PRIOS)
    week_ago = (dt.date.fromisoformat(last) - dt.timedelta(days=6)).isoformat()
    lt, cv = (s.get("lead_time") or s.get("early_warning") or {}), s.get("coverage", {})
    med = lt.get("median_hours_ahead")
    kp = kpis_html([(act, "Need review", "Listed or High – check these first", True),
                    (int(v["dns_status"].isin(ACTIVE).sum()), "Live websites", "A real site is up", False),
                    (int((v["first_seen"] >= week_ago).sum()), "New this week", f"Found since {dt.date.fromisoformat(week_ago).strftime('%-d %b')}", False),
                    (int(pc.get("Listed", 0)), "On blocklists", "Google or public phishing lists", False)])
    scope = "" if (brand, sector, prio, status) == ("All",) * 4 else " (filtered)"
    feed = _feed_rows(v)
    table = (f'<div class="ltable">{LROW_HEAD}{feed}</div>' if feed else '<p class="sub">No finds match these filters.</p>')
    more = f'<p class="note">Showing the 120 most urgent of {len(v)}; all are in the download.</p>' if len(v) > 120 else ""
    order = {p: i for i, p in enumerate(PRIOS)}
    top = v.assign(_o=v["priority"].map(order), _p=pd.to_numeric(v["points"], errors="coerce").fillna(0)).sort_values(
        ["_o", "_p", "first_seen"], ascending=[True, False, False]).head(3)
    urgent = "".join(f'<div class="ucard"><div><code dir="auto">{defang(decode_idn(r["host"]))}</code><span class="m">{html.escape(r["brand"])} · '
                     f'{html.escape(STATUS_TXT.get(r["dns_status"], r["dns_status"]))} · found {r["first_seen"]}</span></div>'
                     f'{_pill(r["priority"])}</div>' for _, r in top.iterrows()) or '<p class="sub">Nothing in this selection.</p>'
    prow = "".join(f'<div class="prow"><span><i class="s-{PRIO_CLS[p]}"></i>{p}</span><b>{int(pc.get(p, 0))}</b></div>' for p in PRIOS)
    since = s.get("study_start", runs["date"].min())
    try:
        since = dt.date.fromisoformat(since).strftime("%-d %b %Y")
    except ValueError:
        pass
    page = (f'<div class="result bw">{stale}'
            f'<div class="reshead"><div><h2>{act} suspected brand cop{"ies" if act != 1 else "y"} need{"" if act != 1 else "s"} review{scope}</h2>'
            f'<p class="sub">Watching {len(BW_BRANDS)} brands since {html.escape(str(since))} · {len(v)} suspected '
            f'cop{"ies" if len(v) != 1 else "y"}{" in this selection" if scope or days else " found so far"} · each one is a suspect '
            f'until someone checks the evidence</p></div>{health}</div>{kp}'
            f'<section class="card"><h3>Results by sector</h3><p class="sub">Brands are grouped by the service customers trust them with, '
            f'because a fake website copies that service: logins and payments (banks, payment apps), bills and top-ups (telecom), '
            f'parcel and order fees (delivery and post), fines and official accounts (government). The number after a brand is its '
            f'suspected copies.</p>{_sector_html(v)}</section>'
            f'<div class="grid3"><section class="card"><h3>Priority</h3><p class="sub">All {len(v)} suspected cop{"ies" if len(v) != 1 else "y"}</p>'
            f'<div class="stack">{strip}</div>{prow}</section>'
            f'<section class="card"><h3>Most urgent</h3><p class="sub">Shown as text, so they can’t be opened by accident</p>{urgent}</section>'
            f'<section class="card"><h3>Copies by brand</h3><p class="sub">Coloured by priority</p>{_brand_bars(v)}</section></div>'
            f'<section class="card"><h3>All suspected copies</h3><p class="sub">Most urgent first · click a row to see why it was flagged, '
            f'the evidence and how to report it · nothing is sent automatically</p>{table}{more}</section>'
            f'<div class="grid2"><section class="card"><h3>New suspects per day</h3><p class="sub">One bar per day: how many new suspected copies were found that day, coloured by priority</p>'
            f'{_daily_svg(v, last, s.get("study_start") or runs["date"].min())}</section>'
            f'<section class="card"><h3>Linked groups</h3><p class="sub">Suspected copies that may come from the same source: they '
            f'run on the same server, or were registered with the same name servers and registrar within 14 days of each other. '
            f'A lead worth checking together, not proof of one attacker.</p>{_clusters_html(v)}</section></div>'
            f'<details class="block tech research"><summary>For researchers <span>study measures, scoring method and data sources</span></summary>'
            f'<p class="sub">Whole study, recomputed after every run. Unit: one unique suspected copy (name + brand). '
            f'{len(runs)} runs ({s.get("runs_full", len(runs))} full daily runs + 6-hourly checks) · data: {where} · '
            f'rules {html.escape(s.get("rules_version", "") or "–")}. Went live after first found: {int((v["became_live"] != "").sum())} · '
            f'typical head start on blocklists: {_hrs(med) if med is not None else "–"}.</p>{tech_health}'
            f'{_quality_html(s, runs)}</details></div>')
    out = Path("brand_watch_report.csv")
    cols = ["priority", "points", "reasons", "host", "brand", "sector_group", "sector", "first_seen", "channels", "ct_queries", "registered", "dns_status",
            "first_dns_status", "became_live", "went_inactive", "mx", "match_type", "intel_status", "google_first",
            "openphish_first", "phishdb_first", "urlscan_verdict", "model_score", "registrar", "abuse_email", "cluster",
            "cluster_reason", "rules_version"]
    cols = [c for c in cols if c in v]
    v[cols].to_csv(out, index=False, encoding="utf-8-sig")
    return page, str(out)

# Step B2 – 'Check a brand': the on-demand side of Brand Watch (brandwatch/brandcheck.py). A team types in its own
# brand; the look-alike names a scammer would register are generated and checked (DNS, registry, certificate logs,
# Google) – nothing is ever opened. The 17-brand monitor keeps running separately.
try:
    from brandwatch import brandcheck as BC
except Exception as _e:
    BC = None; print("Brand check unavailable:", _e)

BC_EMPTY = None   # set with the other empty states (steps) further down

def bc_view(name, site, extra="", arabic="", use_ct=True, progress=gr.Progress()):
    if BC is None:
        raise gr.Error("Brand check is not available on this server.")
    if not (name or "").strip() and not (site or "").strip():
        raise gr.Error("Enter your brand name and its official website.")
    try:
        rows, info = BC.scan(name, site, extra, arabic, use_ct=use_ct, live=L,
                             progress=lambda f, msg: progress(f, desc=msg))
    except ValueError as e:
        raise gr.Error(str(e))
    brand = html.escape(info["brand"])
    mine = [r for r in rows if r["same_ns_as_official"] == "yes"]
    rest = [r for r in rows if r["same_ns_as_official"] != "yes"]
    live_n = sum(r["dns_status"] in ACTIVE for r in rest)
    new_n = sum(isinstance(r.get("age_days"), int) and r["age_days"] <= 30 for r in rest)
    listed = sum(r["priority"] == "Listed" for r in rest)
    urgent = sum(r["priority"] in ("Listed", "High") for r in rest)
    def row_html(r):
        st = r["dns_status"]
        reg = f" · registered {r['registered']}" if r.get("registered") else ""
        gs = r.get("google_status", "")
        ev = (_chip("Google Safe Browsing: listed", "bad") if r["priority"] == "Listed"
              else '<span class="lmuted">Not on Google’s blocklist</span>' if gs == "not_listed"
              else '<span class="lmuted">Google check switched off</span>' if gs == "off"
              else '<span class="lmuted">Google didn’t answer</span>' if gs == "unavailable"
              else '<span class="lmuted">Blocklist not checked</span>')
        ev += (f'<div class="lmuted">Registrar: {html.escape(r.get("registrar", "") or "unknown")}{reg}</div>'
               + ('<div class="lmuted">Found in new security certificates (certificate logs)</div>' if r["source"] == "certificate log" else ""))
        act = _act_links({**r, "brand": info["brand"], "urlscan_uuid": "", "abuse_email": r.get("abuse_email", ""),
                          "registered": r.get("registered", "")})
        shown = decode_idn(r["host"])
        meta = (f'registered {r["registered"]}' if r.get("registered") else "registration date unknown") + \
               (" · set up for e-mail" if r.get("mx") == "yes" and st not in ("parked", "hosted") else "")
        return lrow_html(r["priority"], r["points"], f'<code dir="auto">{defang(shown)}</code>', meta, cap(str(r["how"] or "other")),
                         _status_html(st, r.get("platform", "")), plain_reasons(r["reasons"]), ev, act)
    shown_n = 150
    table = (f'<div class="ltable">{LROW_HEAD}{"".join(row_html(r) for r in rest[:shown_n])}</div>'
             + (f'<p class="note">Showing the {shown_n} most urgent of {len(rest)}; all are in the download.</p>' if len(rest) > shown_n else "")
             if rest else '<p class="sub">None of the look-alike names we tried exist right now. That’s good news – '
                          'but scammers can register one at any time, so check again from time to time.</p>')
    own = ""
    if mine:
        own = (f'<details class="block tech"><summary>Probably yours <span>{len(mine)} look-alike'
               f'{"s" if len(mine) != 1 else ""} with the same set-up as your official site – not counted above</span></summary>'
               f'<p class="sub">These use the same DNS set-up as {html.escape(", ".join(info["official"]))}, so they were most '
               f'likely registered by your own company to protect the brand. Check with your IT team.</p>'
               f'<div class="ltable">{LROW_HEAD}{"".join(row_html(r) for r in mine)}</div></details>')
    notes = ""
    if info["ct_notes"]:
        notes = (f'<p class="note warnnote">The certificate-log search did not fully answer this time '
                 f'({len(info["ct_notes"])} of the searches failed), so copies on free website builders may be missing. '
                 f'Try again in a few minutes.</p>')
    pc = {p: sum(r["priority"] == p for r in rest) for p in PRIOS}
    strip = "".join(f'<span class="s-{PRIO_CLS[p]}" style="width:{pc[p] / max(len(rest), 1) * 100:.2f}%" title="{p}: {pc[p]}"></span>'
                    for p in PRIOS if pc[p])
    prow = "".join(f'<div class="prow"><span><i class="s-{PRIO_CLS[p]}"></i>{p}</span><b>{pc[p]}</b></div>' for p in PRIOS)
    kinds, states = {}, {}
    for r in rest:
        k = cap(r["how"] or "other"); kinds[k] = kinds.get(k, 0) + 1
        stt = "Website is live" if r["dns_status"] in ACTIVE else STATUS_TXT.get(r["dns_status"], r["dns_status"])
        states[stt] = states.get(stt, 0) + 1
    charts = (f'<div class="grid3"><section class="card"><h3>Priority</h3><p class="sub">All {len(rest)} look-alike'
              f'{"s" if len(rest) != 1 else ""}</p><div class="stack">{strip}</div>{prow}</section>'
              f'<section class="card"><h3>How they copy the name</h3><p class="sub">The trick each look-alike uses</p>'
              f'{_count_bars(kinds, len(rest))}</section>'
              f'<section class="card"><h3>What’s on them today</h3><p class="sub">Live websites are the most urgent</p>'
              f'{_count_bars(states, len(rest), "s-low", hot="Website is live")}</section></div>') if rest else ""
    unk = (f' · {info["unknown"]} name{"s" if info["unknown"] != 1 else ""} could not be checked' if info["unknown"] else "")
    kp = kpis_html([(urgent, "Check first", f"{listed} on a blocklist + {urgent - listed} High", True),
                    (live_n, "Live websites", "A real site is up", False),
                    (new_n, "Brand-new", "Registered in the last 30 days", False),
                    (len(mine), "Probably yours", f"Same set-up as your site – not counted", False)])
    head = (f'<div class="reshead"><div><h2>{len(rest)} look-alike website{"s" if len(rest) != 1 else ""} of {brand} '
            f'exist{"s" if len(rest) == 1 else ""} right now</h2><p class="sub">Scanned {html.escape(info["date"])} · '
            f'{info["checked"]} names checked for “{html.escape(", ".join(info["keywords"]))}”'
            f'{" + new security certificates (last 90 days)" if use_ct else ""} · {info["seconds"]} s{unk} · '
            f'a look-alike existing doesn’t prove it’s a scam</p></div></div>')
    page = (f'{head}{HEAD_MARK}<div class="result bw">{kp if rest or mine else ""}{notes}{charts}'
            f'<section class="card"><h3>Look-alikes to review</h3><p class="sub">Most urgent first · shown as text so they can’t be '
            f'opened by accident · click a row for the evidence and how to report it · nothing is sent automatically</p>{table}</section>{own}'
            f'<details class="block tech research"><summary>How this scan works <span>and its limits</span></summary>'
            f'<p class="sub">We generate misspellings (a letter missing, doubled, swapped or changed), look-alike letters '
            f'(0 for o, 1 for l, rn for m), extra hyphens, and the brand next to common words (pay, login, track …) on '
            f'{len(BC.END_NAME)} endings, then ask DNS which names exist. Certificate logs add names that start with the brand, '
            f'including sites on free website builders. Existing names are checked for a live website and e-mail set-up '
            f'(DNS), their registration date (registry) and Google Safe Browsing, and ranked with the same priority points '
            f'as Continuous Brand Monitoring. Limits: it’s a snapshot of today, not a daily watch; names with the brand in the middle '
            f'(secure-brand-help.com) are only found if they appear in certificate logs; impersonation on social media, '
            f'WhatsApp or SMS isn’t covered. Scan {html.escape(info["version"])}, rules {html.escape(info["rules"])}.</p></details></div>')
    out = Path("brand_check_report.csv")
    cols = ["priority", "points", "reasons", "host", "domain", "how", "source", "dns_status", "mx", "registered", "age_days",
            "registrar", "abuse_email", "google_status", "same_ns_as_official", "nameservers", "ips"]
    pd.DataFrame(rows).reindex(columns=cols).to_csv(out, index=False, encoding="utf-8-sig")
    return page, str(out)

# Step E4 – The interface: 'Check one link' + 'Check a list' (dashboard) + 'About', then launch

CSS = """
:root{--ink:#14233A;--muted:#5A6B80;--line:#DCE3EA;--paper:#FFFFFF;--bg:#EEF2F5;
      --safe:#1D7A58;--safe-bg:#E6F3EC;--danger:#B8322A;--danger-bg:#FBEAE8;--unsure:#A86A12;--unsure-bg:#FBF1DF;--brand:#1F4E8C;
      --crit:#A3201B;--crit-bg:#FBE6E4;--high:#C2560E;--high-bg:#FDEDE1;--med:#A1700B;--med-bg:#FBF3DC;--low:#1D7A58;--low-bg:#E6F3EC;--cant:#5A6B80;--cant-bg:#EDF0F4}
html,body,gradio-app,.gradio-container,.main,.wrap,.contain{background:var(--bg)!important}
.plain,.plain>div,.plain .prose{background:transparent!important;border:none!important;box-shadow:none!important;padding:0!important;margin:0!important}
#examples,#examples>div{background:transparent!important;border:none!important;box-shadow:none!important;padding:6px 0 0!important}
.gradio-container{max-width:980px!important;margin:0 auto!important;padding:0 20px!important}
footer{display:none!important}
.app-head{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;padding:36px 0 22px;border-bottom:1px solid var(--line);margin-bottom:26px}
.app-head h1{font-size:30px;line-height:1.15;font-weight:700;color:var(--ink);margin:0;letter-spacing:-.01em}
.app-head .ar{font-size:19px;color:var(--brand);margin:6px 0 0 50px;font-weight:500;text-align:left}
.app-head .meta{font-size:13px;color:var(--muted);text-align:right;line-height:1.5;max-width:260px}
.mark{display:inline-flex;width:38px;height:38px;border-radius:10px;background:var(--brand);color:#fff;align-items:center;justify-content:center;margin-right:12px;vertical-align:-6px}
.lead{font-size:16px;color:var(--muted);margin:0 0 14px;max-width:62ch}
#checkbar{background:var(--paper);border:1px solid var(--line);border-radius:14px;padding:8px;gap:8px!important;box-shadow:0 1px 0 rgba(20,35,58,.04)}
#checkbar textarea, #checkbar input{font-family:'IBM Plex Mono',monospace!important;font-size:15px!important;border:none!important;box-shadow:none!important;background:transparent!important;color:var(--ink)!important}
#checkbar .block,#checkbar .form{border:none!important;box-shadow:none!important;background:transparent!important}
#checkbtn{background:var(--brand)!important;color:#fff!important;border:none!important;border-radius:10px!important;font-weight:600!important;font-size:16px!important;min-height:48px}
#checkbtn:hover{background:#173E72!important}
#examples{margin-top:4px}
#examples .label, #examples button{font-size:13px!important}
#examples button{background:var(--paper)!important;border:1px solid var(--line)!important;border-radius:999px!important;color:var(--ink)!important}
.empty{color:var(--muted);font-size:15px;padding:34px 0 10px;border-top:1px dashed var(--line);margin-top:18px}
.empty ol{margin:10px 0 0 18px;padding:0;line-height:1.9}
.result{margin-top:22px;color:var(--ink)}
.verdict{display:grid;grid-template-columns:1.25fr 1fr;gap:28px;padding:26px 28px;border-radius:16px;border-left:8px solid;background:var(--paper)}
.verdict.critical{border-color:var(--crit);background:var(--crit-bg)} .verdict.high{border-color:var(--high);background:var(--high-bg)}
.verdict.medium{border-color:var(--med);background:var(--med-bg)} .verdict.low{border-color:var(--low);background:var(--low-bg)} .verdict.unsure{border-color:var(--cant);background:var(--cant-bg)}
.verdict h2{font-size:34px;line-height:1.1;margin:0 0 10px;font-weight:700;letter-spacing:-.015em}
.verdict.critical h2{color:var(--crit)} .verdict.high h2{color:var(--high)} .verdict.medium h2{color:var(--med)} .verdict.low h2{color:var(--low)} .verdict.unsure h2{color:var(--cant)}
.verdict p{font-size:15.5px;line-height:1.55;margin:0;max-width:52ch}
.verdict .known{margin-top:12px;font-size:13.5px;color:var(--muted);border-top:1px solid rgba(20,35,58,.12);padding-top:10px}
.score{display:flex;align-items:center;gap:12px;margin-bottom:14px}
.score b{font-size:44px;line-height:1;font-weight:700}
.score span{font-size:13px;color:var(--muted);line-height:1.35}
.meter{position:relative;height:12px;border-radius:6px;background:rgba(20,35,58,.1)}
.meter .fill{position:absolute;left:0;top:0;bottom:0;border-radius:6px;background:var(--ink);opacity:.85}
.verdict.critical .fill{background:var(--crit)} .verdict.high .fill{background:var(--high)} .verdict.medium .fill{background:var(--med)} .verdict.low .fill{background:var(--low)}
.meter .q{position:absolute;top:0;bottom:0;border-left:2px solid #fff;z-index:1} .q1{left:25%} .q2{left:50%} .q3{left:75%}
.meter .tick{position:absolute;top:-5px;width:2px;height:22px;background:var(--ink);opacity:.55;transform:translateX(-1px)}
.meter .mid,.track .mid{position:absolute;left:50%;top:-4px;bottom:-4px;border-left:1px dashed var(--muted)}
.scale{display:flex;justify-content:space-between;font-size:12px;color:var(--muted);margin-top:10px}
.scale span:nth-child(2){color:var(--ink);font-weight:600}
.result .block{background:var(--paper);border:1px solid var(--line);border-radius:14px;padding:22px 24px;margin-top:18px}
.result .block h3{font-size:18px;margin:0 0 4px;font-weight:600}
.result .block .sub{font-size:13.5px;color:var(--muted);margin:0 0 16px;line-height:1.5}
.url-anatomy{display:flex;flex-wrap:wrap;row-gap:14px;font-family:'IBM Plex Mono',monospace;font-size:16px}
.seg{display:inline-flex;flex-direction:column;border-bottom:3px solid var(--line);padding-bottom:4px;margin-right:2px;word-break:break-all}
.seg .txt{padding:0 1px}
.seg .cap{font-family:'IBM Plex Sans Arabic',sans-serif;font-size:11.5px;color:var(--muted);margin-top:4px}
.seg.key{border-color:var(--brand)} .seg.key .txt{font-weight:600;color:var(--brand)}
.seg.risk{border-color:var(--danger)} .seg.risk .txt{color:var(--danger)}
.two{display:grid;grid-template-columns:1.15fr 1fr;gap:18px}
.two .block{margin-top:18px}
.k{font-weight:600} .k.up{color:var(--danger)} .k.down{color:var(--safe)}
.reasons .r{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr) 46px;align-items:center;gap:10px;padding:7px 0;border-bottom:1px solid #EEF1F4;font-size:14px}
.reasons .r:last-child{border-bottom:none}
.reasons em{font-style:normal;color:var(--muted);font-family:'IBM Plex Mono',monospace;font-size:12.5px;margin-left:4px}
.reasons .bar{position:relative;height:10px;background:linear-gradient(var(--muted),var(--muted)) center/1px 100% no-repeat}
.reasons .b{position:absolute;top:0;height:10px;border-radius:2px}
.reasons .b.up{left:50%;background:var(--danger)} .reasons .b.down{right:50%;background:var(--safe)}
.reasons .val{font-family:'IBM Plex Mono',monospace;font-size:12.5px;text-align:right}
.val.up{color:var(--danger)} .val.down{color:var(--safe)}
.models .m{display:grid;grid-template-columns:130px 1fr 40px;align-items:center;gap:12px;padding:9px 0;font-size:14px}
.track{position:relative;height:4px;background:#E3E8EE;border-radius:2px}
.dot{position:absolute;top:50%;width:14px;height:14px;border-radius:50%;transform:translate(-50%,-50%);border:2px solid #fff;box-shadow:0 0 0 1px rgba(20,35,58,.25)}
.dot.up{background:var(--danger)} .dot.down{background:var(--safe)}
.pct{font-family:'IBM Plex Mono',monospace;font-size:13px;text-align:right}
.feats summary{cursor:pointer;font-weight:600;font-size:15px}
.feats summary:focus-visible{outline:2px solid var(--brand);outline-offset:3px}
.fgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:8px 18px;margin-top:16px}
.fgrid .f{display:flex;justify-content:space-between;border-bottom:1px solid #EEF1F4;padding:6px 0;font-size:13.5px;color:var(--muted)}
.fgrid .f b{color:var(--ink);font-family:'IBM Plex Mono',monospace;font-weight:500}
.app-foot{font-size:12.5px;color:var(--muted);line-height:1.6;padding:28px 0 40px;border-top:1px solid var(--line);margin-top:30px}

/* tabs */
#tabs>.tab-wrapper, #tabs .tab-container{border-bottom:1px solid var(--line)!important}
#tabs button[role=tab]{font-size:15px!important;font-weight:600!important;color:var(--muted)!important;padding:10px 16px!important}
#tabs button[role=tab][aria-selected=true]{color:var(--brand)!important;border-bottom:3px solid var(--brand)!important}
#tabs .tabitem{background:transparent!important;border:none!important;padding:18px 0 0!important}
/* list input */
#listbox{background:var(--paper);border:1px solid var(--line);border-radius:14px;padding:14px;gap:14px!important}
#listbox .block{border:none!important;box-shadow:none!important}
#listbox textarea{font-family:'IBM Plex Mono',monospace!important;font-size:13.5px!important}
#listbtn{background:var(--brand)!important;color:#fff!important;border:none!important;border-radius:10px!important;font-weight:600!important;min-height:44px}
#demobtn{background:var(--paper)!important;color:var(--ink)!important;border:1px solid var(--line)!important;border-radius:10px!important;min-height:44px}
#report{background:transparent!important;border:none!important}
/* summary */
.summary{background:var(--paper);border:1px solid var(--line);border-radius:16px;padding:24px 26px}
.summary h2{font-size:28px;margin:0 0 6px;font-weight:700;letter-spacing:-.01em}
.stack{display:flex;height:14px;border-radius:7px;overflow:hidden;margin:18px 0 18px;background:#E3E8EE}
.stack span{display:block;height:100%}
.seg-critical{background:var(--crit)} .seg-high{background:var(--high)} .seg-medium{background:var(--med)} .seg-low{background:var(--low)} .seg-cant{background:#9AA6B5}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.tile{border-radius:12px;padding:14px 16px;border-top:5px solid;display:flex;flex-direction:column;gap:2px}
.tile b{font-size:34px;line-height:1.05;font-weight:700}
.tile .lvl{font-weight:600;font-size:15px} .tile .pct{font-size:12.5px;color:var(--muted)} .tile .hint{font-size:12.5px;margin-top:6px;line-height:1.4}
.tile.critical{background:var(--crit-bg);border-color:var(--crit)} .tile.critical b,.tile.critical .lvl{color:var(--crit)}
.tile.high{background:var(--high-bg);border-color:var(--high)} .tile.high b,.tile.high .lvl{color:var(--high)}
.tile.medium{background:var(--med-bg);border-color:var(--med)} .tile.medium b,.tile.medium .lvl{color:var(--med)}
.tile.low{background:var(--low-bg);border-color:var(--low)} .tile.low b,.tile.low .lvl{color:var(--low)}
.tile.cant{background:var(--cant-bg);border-color:var(--cant)} .tile.cant b,.tile.cant .lvl{color:var(--cant)}
/* tables */
table.by,table.alerts{width:100%;border-collapse:collapse;font-size:14px;border:none!important}
table.by th,table.by td,table.alerts th,table.alerts td{border-left:none!important;border-right:none!important;border-top:none!important;background:transparent!important}
table.by th,table.alerts th{text-align:left;font-size:12.5px;color:var(--muted);font-weight:600;padding:8px 10px;border-bottom:1px solid var(--line)}
table.by td,table.alerts td{padding:10px;border-bottom:1px solid #EEF1F4;vertical-align:top}
table.by td:not(:first-child),table.by th:not(:first-child){text-align:right;font-family:'IBM Plex Mono',monospace}
table.by td.hot{color:var(--crit);font-weight:600}
table.alerts code{font-family:'IBM Plex Mono',monospace;font-size:12.5px;word-break:break-all;background:none;padding:0;color:var(--ink)}
table.alerts .ctx{display:inline-block;margin-left:8px;font-size:12px;color:var(--muted)}
table.alerts .why{font-size:12.5px;color:var(--muted);margin-top:4px}
table.alerts .num{font-family:'IBM Plex Mono',monospace;white-space:nowrap}
table.alerts .act{font-size:13px;max-width:260px}
.pill{display:inline-block;font-size:12px;font-weight:600;padding:3px 9px;border-radius:999px;white-space:nowrap}
.pill.critical{background:var(--crit-bg);color:var(--crit)} .pill.high{background:var(--high-bg);color:var(--high)}
.pill.medium{background:var(--med-bg);color:var(--med)} .pill.cant{background:var(--cant-bg);color:var(--cant)}
@media (max-width:760px){ table.alerts .act{display:none} table.alerts th:last-child{display:none} .summary h2{font-size:23px} }
@media (max-width:760px){
  .app-head{flex-direction:column;align-items:flex-start;padding-top:24px}.app-head .meta{text-align:left}.app-head h1{font-size:25px}
  #checkbar{flex-direction:column!important} #checkbar>*{width:100%!important;min-width:0!important}
  .verdict{grid-template-columns:1fr;padding:20px}.verdict h2{font-size:28px}
  .two{grid-template-columns:1fr} .models .m{grid-template-columns:110px 1fr 36px}
  .reasons .r{grid-template-columns:1fr 90px 42px}
}
"""

CSS += """
/* live check */
.live h3 .tag{font-size:11.5px;font-weight:600;color:var(--muted);background:var(--bg);border:1px solid var(--line);border-radius:999px;padding:2px 8px;margin-left:8px;vertical-align:3px}
.lrow{display:grid;grid-template-columns:170px 1fr;gap:16px;padding:12px 0;border-top:1px solid #EEF1F4;font-size:14.5px}
.lrow .lname{font-weight:600;color:var(--ink)}
.lval p{margin:4px 0 0;color:var(--muted);font-size:13.5px;line-height:1.5}
.lval b.bad{color:var(--crit)} .lval b.warn{color:var(--med)} .lval b.ok{color:var(--safe)}
.lval a,.attr a{color:var(--brand)}
.lmuted{color:var(--muted);font-size:13.5px}
.attr{font-size:12.5px!important;color:var(--muted)!important;margin-top:6px!important}
.advice{margin-top:12px;padding:12px 14px;border-radius:10px;font-size:14.5px;line-height:1.5;background:var(--bg)}
.advice.bad{background:var(--crit-bg);color:var(--crit)} .advice.warn{background:var(--med-bg);color:#6E4C06}
.lb{display:inline-block;font-size:11.5px;font-weight:600;padding:2px 8px;border-radius:999px;margin-left:4px}
.lb.bad{background:var(--crit-bg);color:var(--crit)} .lb.warn{background:var(--med-bg);color:var(--med)}
.livesum{margin-top:-4px!important}
.livecheck,.livecheck .wrap,.livecheck label,.livecheck .block{background:transparent!important;border:none!important;box-shadow:none!important}
.livecheck{padding:6px 2px 0!important}
.form:has(.livecheck),.block:has(> .livecheck){background:transparent!important;border:none!important;box-shadow:none!important}
.livecheck label span{font-size:13.5px!important;color:var(--muted)!important;line-height:1.45!important}
/* about */
.about{background:var(--paper);border:1px solid var(--line);border-radius:14px;padding:24px 28px;color:var(--ink);font-size:15px;line-height:1.6}
.about h3{font-size:18px;margin:22px 0 6px} .about h3:first-child{margin-top:0}
.about ul{margin:6px 0 0 18px;padding:0} .about li{margin:3px 0} .about a{color:var(--brand)}
.about table{border-collapse:collapse;font-size:14px;margin-top:8px} .about td,.about th{padding:6px 14px 6px 0;border-bottom:1px solid #EEF1F4;text-align:left}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(118px,1fr));gap:12px;margin-top:16px}
.kpi{background:var(--bg);border:1px solid var(--line);border-radius:12px;padding:14px 16px;display:flex;flex-direction:column;gap:2px}
.kpi b{font-size:30px;line-height:1.05;font-weight:700;color:var(--ink)} .kpi .k{font-weight:600;font-size:14px} .kpi .h{font-size:12.5px;color:var(--muted);line-height:1.35}
.s-critical{background:#8E1B1B} .s-high{background:#C2410C} .s-medium{background:#B7791F} .s-low{background:#AEB8C4}
.bwhero .herotop{display:flex;justify-content:space-between;align-items:baseline;gap:16px;flex-wrap:wrap}
.health{font-size:13px;font-weight:600;white-space:nowrap} .health.ok{color:var(--safe)} .health.warn{color:#9A5B00}
.legend{display:flex;gap:18px;flex-wrap:wrap;margin:-8px 0 4px;font-size:13px;color:var(--muted)}
.legend .lg{display:inline-flex;align-items:center;gap:6px} .legend i{width:10px;height:10px;border-radius:3px;display:inline-block}
.legend b{color:var(--ink)}
.bwrow{display:grid;grid-template-columns:118px 1fr 112px;gap:12px;align-items:center;padding:5px 0;font-size:14px}
.bwrow .bt{display:flex;height:14px;background:#EEF1F4;border-radius:7px;overflow:hidden} .bwrow .bt span{display:block;height:100%}
.bwrow .bv{font-variant-numeric:tabular-nums} .bwrow em{font-style:normal;color:var(--muted);font-size:12.5px;margin-left:4px}
.two.bw2{grid-template-columns:1fr 1fr}
svg.daily{width:100%;height:auto;font-family:inherit} svg.daily text{font-size:10.5px;fill:#6B7A8C}
.tablewrap{overflow-x:auto}
table.feed td{font-size:13.5px} table.feed .reasons-cell{font-size:12.5px;color:#3C4A5C;max-width:230px;line-height:1.45}
table.feed .act div{margin-bottom:4px} table.feed .act a{color:var(--brand);font-weight:600;font-size:12.5px;text-decoration:none}
.pts{display:block;font-size:11.5px;color:var(--muted);margin-top:4px}
.chips{margin-top:6px;display:flex;flex-wrap:wrap;gap:4px}
.chip{display:inline-block;font-size:11.5px;font-weight:600;padding:2px 8px;border-radius:999px;background:#EEF1F4;color:#3C4A5C;margin:0 4px 4px 0}
.chip.bad{background:var(--crit-bg);color:var(--crit)} .chip.warn{background:var(--med-bg);color:#6E4C06} .chip.clu{background:#EAF1FA;color:var(--brand)}
.cgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:12px}
.ccard{border:1px solid var(--line);border-radius:12px;padding:14px 16px;background:var(--paper)}
.ccard .ctop{display:flex;justify-content:space-between;font-size:14px} .ccard .ctop span{color:var(--muted);font-size:12.5px}
.ccard .cwhy{font-size:12.5px;color:var(--brand);margin:6px 0} .ccard ul{margin:4px 0 0 16px;padding:0;font-size:12.5px} .ccard code{font-size:12px}
.qgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:6px 0 10px}
.qcard{border:1px solid var(--line);border-radius:12px;padding:14px 16px;display:flex;flex-direction:column;gap:4px;background:var(--bg)}
.qcard .k{font-weight:600;font-size:13.5px} .qcard b{font-size:26px;line-height:1.1} .qcard .h{font-size:12.5px;color:var(--muted);line-height:1.4}
.stale{background:var(--med-bg);color:#6E4C06;border:1px solid #E8C77A;border-radius:12px;padding:12px 16px;font-weight:600;margin-bottom:12px}
.dot2.part{background:#D08A1E!important} .dot2.off{background:#C5CBD3!important}
details.act-d summary{cursor:pointer;font-weight:600;color:var(--brand);font-size:12.5px} details.act-d p{font-size:11.5px!important;margin:4px 0}
details.method{margin:10px 0 14px;font-size:13.5px} details.method summary{cursor:pointer;font-weight:600;color:var(--brand)}
.bw h4{font-size:14px;margin:14px 0 6px}
table.health,table.health *{font-family:inherit!important} table.health td,table.health th{font-size:12.5px;padding:6px 8px;white-space:nowrap;text-align:left!important} table.health td:last-child{white-space:normal}
.idn{font-size:11.5px;margin-top:2px}
#bwbar2{margin-top:-14px!important} .dot2{display:inline-block;width:10px;height:10px;border-radius:50%}
.dot2.ok{background:var(--safe)} .dot2.bad{background:var(--crit)}
.warnline{color:#6E4C06!important}
#bwbar,#bwbar2{align-items:flex-end;gap:12px;background:transparent!important;border:none!important;box-shadow:none!important}
#bwbar .block,#bwbar .form,#bwbar2 .block,#bwbar2 .form{background:transparent!important;border:none!important;box-shadow:none!important}
#bwbar .wrap,#bwbar2 .wrap{background:var(--paper)!important;border:1px solid var(--line)!important;border-radius:10px!important}
.result table.alerts,.result table.by{border:none!important;box-shadow:none!important;outline:none!important}
.result table.alerts tr,.result table.by tr{border-left:none!important;border-right:none!important}
#bwrefresh{background:var(--brand)!important;color:#fff!important;border:none!important;border-radius:10px!important;font-weight:600!important;min-height:42px}
@media (max-width:760px){ .lrow{grid-template-columns:1fr;gap:4px} .bwrow{grid-template-columns:1fr} .two.bw2{grid-template-columns:1fr}
  .tab-container{flex-wrap:wrap!important;white-space:normal!important;row-gap:4px}
  .tab-container button{padding:6px 8px!important;font-size:13.5px!important}
  .gradio-container,.main,.wrap,.contain{min-width:0!important;max-width:100vw!important}
  #bwbar,#bwbar2{flex-wrap:wrap!important} #bwbar>*,#bwbar2>*{min-width:100%!important}
  #bwbar .form,#bwbar2 .form{flex-wrap:wrap!important;gap:6px 10px!important}
  #bwbar .form>*,#bwbar2 .form>*{min-width:calc(50% - 5px)!important;flex:1 1 calc(50% - 5px)!important;padding:4px 0!important}
  #bwbar,#bwbar2{gap:6px!important;margin-top:0!important} }
@media (max-width:480px){ #tabs .tab-wrapper .tab-container button{padding:8px 6px!important;font-size:12.5px!important} }
"""

CSS += """
/* ---- v4.3 interface refresh: calmer surfaces, tighter type, plain-language layout ---- */
:root{--ink:#111A2B;--muted:#5B6678;--line:#E1E5EB;--line2:#EEF1F4;--paper:#FFFFFF;--bg:#F5F6F8;--brand:#1E3F73;--brand-d:#152F58;
      --focus:#2F6FD6}
html,body,gradio-app,.gradio-container,.main,.wrap,.contain{background:var(--bg)!important}
.gradio-container{font-size:15px!important;color:var(--ink)}
/* app bar */
.app-head{align-items:center;padding:22px 0 18px;margin-bottom:6px;border-bottom:1px solid var(--line)}
.brandline{display:flex;align-items:center;gap:12px}
.mark{width:34px;height:34px;border-radius:8px;margin:0;vertical-align:0}
.app-head h1{font-size:20px;font-weight:650;letter-spacing:-.005em}
.app-head .ar{font-size:13.5px;color:var(--muted);margin:2px 0 0;font-weight:400}
.app-head .meta{font-size:13px;max-width:none;display:flex;align-items:center;gap:10px;text-align:right}
.badge{display:inline-block;font-size:11.5px;font-weight:600;color:var(--brand);border:1px solid #C9D5E8;background:#F1F5FB;
       border-radius:5px;padding:2px 7px;letter-spacing:.01em}
/* tabs */
#tabs button[role=tab]{font-size:14.5px!important;padding:12px 14px!important}
#tabs button[role=tab][aria-selected=true]{border-bottom:2px solid var(--brand)!important}
#tabs .tabitem{padding:22px 0 0!important}
.lead{font-size:15.5px;line-height:1.55;color:var(--muted);margin:0 0 16px;max-width:68ch}
/* check bar */
#checkbar{border-radius:10px;padding:6px;box-shadow:0 1px 2px rgba(17,26,43,.04)}
#checkbar:focus-within{border-color:#9DB4DA;box-shadow:0 0 0 3px rgba(47,111,214,.12)}
#checkbar textarea,#checkbar input{font-size:15px!important;padding:12px 10px!important;min-height:0!important}
#checkbtn,#listbtn,#bwrefresh,#fbbtn{border-radius:7px!important;font-size:15px!important;min-height:44px!important;
       box-shadow:none!important;transition:background .15s}
#checkbtn:hover,#listbtn:hover,#bwrefresh:hover,#fbbtn:hover{background:var(--brand-d)!important}
#checkbtn:focus-visible,#listbtn:focus-visible,#demobtn:focus-visible,#bwrefresh:focus-visible,#fbbtn:focus-visible{outline:2px solid var(--focus)!important;outline-offset:2px}
#demobtn{border-radius:7px!important;min-height:44px!important;font-weight:600!important;box-shadow:none!important}
#demobtn:hover{background:#F3F5F8!important}
#examples{margin-top:10px}
#examples .gallery{padding:0!important}
#checkbar .block{padding:0 6px!important}
#checkbar textarea::placeholder,#checkbar input::placeholder{font-family:'IBM Plex Sans Arabic',sans-serif!important;color:#8A94A3!important}
#examples .label{color:var(--muted)!important}
#examples button{border-radius:6px!important;padding:5px 10px!important;font-size:13px!important}
#examples button:hover{border-color:#B9C6D8!important;background:#FAFBFC!important}
.empty{font-size:14.5px;padding:22px 0 6px;border-top:1px solid var(--line);margin-top:20px;line-height:1.6}
.empty b{color:var(--ink);font-weight:600}
/* result card */
.result{margin-top:20px}
.verdict{display:block;background:var(--paper)!important;border:1px solid var(--line);border-left:4px solid;border-radius:10px;padding:22px 26px}
.v-head{display:flex;flex-direction:column;gap:2px;margin-bottom:14px}
.v-label{font-size:11.5px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
.verdict h2{font-size:27px;margin:0;letter-spacing:-.01em}
.ladder{list-style:none;display:grid;grid-template-columns:repeat(4,1fr);gap:4px;margin:0 0 20px;padding:0;max-width:520px}
.ladder li{border-top:4px solid var(--line2);padding-top:6px;font-size:12.5px;color:#677284}
.ladder li.on{font-weight:650}
.ladder li.on.critical{border-color:var(--crit);color:var(--crit)} .ladder li.on.high{border-color:var(--high);color:var(--high)}
.ladder li.on.medium{border-color:var(--med);color:var(--med)} .ladder li.on.low{border-color:var(--low);color:var(--low)}
.v-grid{display:grid;grid-template-columns:1fr 1.2fr;gap:28px}
.v-grid h4{font-size:12.5px;font-weight:600;color:var(--muted);margin:0 0 6px;letter-spacing:.01em}
.v-do p{font-size:15.5px;line-height:1.55;margin:0;font-weight:500}
.whylist{list-style:none;margin:0;padding:0}
.whylist li{position:relative;padding:3px 0 3px 18px;font-size:14.5px;line-height:1.5}
.whylist li:before{content:"";position:absolute;left:2px;top:.72em;width:7px;height:7px;border-radius:2px}
.whylist li.up:before{background:var(--danger)} .whylist li.down:before{background:var(--safe)}
.v-track{font-size:13px;color:var(--muted);margin:18px 0 0;padding-top:12px;border-top:1px solid var(--line2)}
.verdict .known{font-size:13px;margin-top:10px;padding-top:0;border-top:none;max-width:none}
.verdict .v-track,.v-do p{max-width:none}
.whylist li,.result li{margin:0!important}
.app-foot,.app-foot *{color:var(--muted)!important}
/* blocks */
.result .block{border-radius:10px;padding:20px 24px;margin-top:14px}
.result .block h3{font-size:16px;font-weight:600}
.result .block .sub{font-size:13.5px}
.result h4{font-size:14px;font-weight:600;margin:16px 0 6px}
details.tech,.result details.tech{padding:0}
details.tech>summary{list-style:none;cursor:pointer;padding:16px 24px;font-weight:600;font-size:14.5px;display:flex;align-items:center;gap:10px}
details.tech>summary::-webkit-details-marker{display:none}
details.tech>summary:before{content:"";width:7px;height:7px;border-right:2px solid var(--muted);border-bottom:2px solid var(--muted);
       transform:rotate(-45deg);transition:transform .15s;flex:none}
details.tech[open]>summary:before{transform:rotate(45deg)}
details.tech>summary span{font-weight:400;color:var(--muted);font-size:13px}
details.tech>summary:focus-visible{outline:2px solid var(--focus);outline-offset:-2px;border-radius:10px}
details.tech>*:not(summary){margin-left:24px;margin-right:24px}
details.tech[open]{padding-bottom:20px}
.result details.tech>p.sub{margin:0 24px 16px!important}
details.tech .two{grid-template-columns:1fr 1fr;gap:28px}
.url-anatomy{font-size:15px}
.seg{border-bottom-width:2px}
.models .m{grid-template-columns:150px 1fr 40px}
/* live check */
.lrow{grid-template-columns:180px 1fr;border-top:1px solid var(--line2)}
.advice{border-radius:8px}
/* list */
#listbox{border-radius:10px}
.summary{border-radius:10px;padding:22px 24px}
.summary h2{font-size:24px}
.stack{height:10px;border-radius:5px;margin:16px 0}
.tile{border-radius:8px;border-top-width:3px;padding:12px 14px}
.tile b{font-size:28px}
.pill{border-radius:5px;padding:2px 8px}
.pill.low{background:var(--low-bg);color:var(--low)}
table.alerts .act{font-size:13.5px;font-weight:500;max-width:220px}
table.alerts td{padding:12px 10px}
/* brand watch */
.kpi{background:var(--paper);border-radius:8px}
.kpi b{font-size:26px}
.chip{border-radius:5px}
.rlist{list-style:none;margin:0;padding:0}
.rlist li{display:flex;justify-content:space-between;gap:10px;padding:2px 0;font-size:13px;color:var(--ink);line-height:1.4}
.rlist .rp{color:var(--muted);font-variant-numeric:tabular-nums;white-space:nowrap}
table.feed .reasons-cell{max-width:240px}
.health{font-weight:500}
.health.ok{color:var(--muted)}
.health.warn{color:#8A5300}
#bwbar{gap:10px!important;flex-wrap:wrap!important}
#bwbar2{display:none!important}
#bwrefresh{align-self:flex-end;background:var(--paper)!important;color:var(--brand)!important;border:1px solid var(--line)!important}
#bwrefresh:hover{background:#F3F5F8!important}
.stale{border-radius:8px;font-weight:500}
.research .qgrid{margin-top:12px}
.qcard{background:#FAFBFC;border-radius:8px}
.ccard{border-radius:8px}
/* about */
.about{border-radius:10px;padding:26px 30px;font-size:15px}
.about h3{font-size:16.5px;margin:26px 0 8px}
.about table.levels{width:100%;border-collapse:collapse;font-size:14px;margin:4px 0 8px;border:none!important}
.about table.levels th,.about table.levels td,.about table.levels tr{border-left:none!important;border-right:none!important;border-top:none!important;background:transparent!important}
.about table.levels th{font-size:12.5px;color:var(--muted);font-weight:600;text-align:left;padding:8px 12px 8px 0;border-bottom:1px solid var(--line)!important}
.about table.levels td{padding:10px 12px 10px 0;border-bottom:1px solid var(--line2)!important;vertical-align:top}
.about table.levels td.num{white-space:nowrap;font-variant-numeric:tabular-nums}
.about details.tech{border:1px solid var(--line);border-radius:10px;margin-top:26px;background:#FAFBFC}
.about details.tech>*:not(summary){font-size:14px}
.about .credit{margin-top:22px}
#bcbar{align-items:flex-end;gap:10px!important} #bcbtn{background:var(--brand)!important;color:#fff!important;border:none!important;border-radius:7px!important;font-weight:600!important;min-height:44px!important;font-size:15px!important}
#bcbtn:hover{background:var(--brand-d)!important} #bcbtn:focus-visible{outline:2px solid var(--focus)!important;outline-offset:2px}
#bcmore{background:transparent!important;border:none!important;box-shadow:none!important;margin-top:4px}
@media (max-width:760px){#bcbar{flex-direction:column!important;align-items:stretch} #bcbar>*{min-width:100%!important}}
/* text on tinted backgrounds: darker shades so small labels reach 4.5:1 */
.pill.medium,.tile.medium .lvl,.chip.warn{color:#7A5506!important} .pill.high,.tile.high .lvl{color:#A3450A!important}
.ladder li.on.medium{color:#7A5506} .ladder li.on.high{color:#A3450A}
/* footer */
.app-foot{font-size:12.5px;line-height:1.6;padding:20px 0 36px;margin-top:34px}
@media (max-width:760px){
  .app-head{flex-direction:column;align-items:flex-start;gap:10px}.app-head .meta{text-align:left;flex-wrap:wrap}
  .v-grid,details.tech .two{grid-template-columns:1fr;gap:16px} .verdict{padding:18px} .verdict h2{font-size:24px}
  details.tech>summary{padding:14px 18px;flex-wrap:wrap} details.tech>*:not(summary){margin-left:18px;margin-right:18px}
  .lrow{grid-template-columns:1fr} .about{padding:20px}
  #bwbar>*{min-width:calc(50% - 5px)!important;flex:1 1 calc(50% - 5px)!important}
  .health{white-space:normal!important}
  table.feed thead{display:none} table.feed,table.feed tbody,table.feed tr,table.feed td{display:block;width:auto}
  table.feed tr{border-bottom:1px solid var(--line);padding:12px 0} table.feed tr:last-child{border-bottom:none}
  table.feed td{border:none!important;padding:3px 0!important;max-width:none!important}
  table.feed td.act{display:block!important} table.feed .reasons-cell{max-width:none!important}
}

/* ---- v4.4 final polish ---- */
.s-brand{background:var(--brand)}
.tile .pct{font-family:inherit!important;text-align:left;font-variant-numeric:tabular-nums}
.sharecell{white-space:nowrap} .minibar{display:inline-block;width:56px;height:8px;background:var(--line2);border-radius:4px;
  margin-right:8px;vertical-align:middle;overflow:hidden} .minibar i{display:block;height:100%;background:var(--brand)}
.sharecell.hot .minibar i{background:#A3450A}
#bcbar{align-items:flex-end!important} #bcbar #bcbtn{align-self:flex-end;margin-bottom:12px}
#bcmore .label-wrap{display:flex!important;align-items:center!important;justify-content:flex-start!important;gap:8px;width:auto!important;font-weight:600;color:var(--brand)}
#bcmore .label-wrap .icon{display:none!important}
#bcmore .label-wrap::before{content:"";width:7px;height:7px;border-right:2px solid currentColor;border-bottom:2px solid currentColor;
  transform:rotate(-45deg);margin-right:4px;transition:transform .15s} #bcmore .label-wrap.open::before{transform:rotate(45deg)}
table.by th,table.by td{font-family:inherit!important;font-variant-numeric:tabular-nums}
.bcbars .bwrow{grid-template-columns:170px 1fr 92px}
/* phones: every tab stays visible (two rows) instead of hiding some behind a "•••" menu */
@media (max-width:760px){
  #tabs .tab-container.visually-hidden button{font-size:1px!important;padding:0!important;min-width:0!important;letter-spacing:0!important}
  #tabs .overflow-menu{display:none!important}
  #tabs .tab-container[role=tablist]{flex-wrap:wrap!important;height:auto!important;row-gap:2px}
  #tabs button[role=tab]{flex:0 0 auto!important;padding:9px 10px!important;font-size:14px!important}
  #bcbar #bcbtn{margin-bottom:0;width:100%}
  #bwbar{display:grid!important;grid-template-columns:1fr!important;gap:10px!important}
  #bwbar>.form{display:grid!important;grid-template-columns:1fr 1fr;gap:10px!important;align-items:end}
  #bwbar>.form>*{min-width:0!important;width:auto!important} #bwbar label span{white-space:nowrap}
  .bcbars .bwrow{grid-template-columns:1fr auto;row-gap:6px} .bcbars .bwrow .bt{grid-column:1/-1;grid-row:2}
}

/* ================= v5 – layout (reference screens, 14 Dec 2026) ================= */
:root{--ink:#111A2B;--muted:#5B6678;--line:#E1E5EB;--line2:#EEF1F4;--paper:#fff;--bg:#F5F6F8;--brand:#1E3F73;--brand-d:#152F58;
  --high:#C2410C;--focus:#2F6FD6}
html,body{overflow-x:hidden}
body,gradio-app,.gradio-container,.main,.wrap,.contain{background:var(--bg)!important}
.gradio-container,.gradio-container *{font-family:Inter,"IBM Plex Sans Arabic",system-ui,-apple-system,"Segoe UI",sans-serif}
.gradio-container code,.gradio-container code *,.gradio-container .mono{font-family:"IBM Plex Mono",ui-monospace,monospace!important}
/* header band + pill tabs */
.app-head{display:flex!important;align-items:center;justify-content:space-between;height:64px;background:#fff;
  border-bottom:1px solid var(--line);margin:0 calc(50% - 50vw)!important;padding:0 calc(50vw - 50%)!important;box-sizing:content-box}
.app-head .brandline{display:flex;align-items:center;gap:10px;margin:0}
.app-head .mark{width:32px;height:32px;border-radius:8px;background:var(--brand);color:#fff;display:grid;place-items:center}
.app-head .mark svg{width:18px;height:18px}
.app-head .name{font-size:18px;font-weight:700;color:var(--ink);letter-spacing:-.2px}
.app-head .badge{font-size:12px;font-weight:600;color:var(--brand);background:#EAF0F8;border:1px solid #D5E0EE;border-radius:999px;padding:5px 11px}
#tabs{position:relative;background:transparent!important;border:none!important}
#tabs>.tab-wrapper{position:absolute!important;top:-60px;left:50%;transform:translateX(-50%);z-index:20;border:none!important;
  background:transparent!important;height:auto!important;padding:0!important}
#tabs .tab-container[role=tablist]{background:var(--bg)!important;border:1px solid var(--line)!important;border-radius:12px!important;
  padding:4px!important;gap:2px!important;height:auto!important}
#tabs .tab-container button{border:none!important;border-radius:8px!important;padding:7px 13px!important;font-size:13.5px!important;
  font-weight:500!important;color:var(--muted)!important;background:transparent!important;display:inline-flex!important;align-items:center;gap:7px;
  height:auto!important;white-space:nowrap}
#tabs .tab-container button::before{content:"";width:15px;height:15px;background:currentColor;-webkit-mask-size:contain;mask-size:contain;
  -webkit-mask-repeat:no-repeat;mask-repeat:no-repeat;flex:none}
#tabs .tab-container button[aria-selected=true],#tabs .tab-container button.selected{background:var(--brand)!important;color:#fff!important;border-bottom:none!important}
#tabs .tab-container button:not(.selected):hover{color:var(--ink)!important;background:#fff!important}
#tabs .tab-container button:focus-visible{outline:2px solid var(--focus)!important;outline-offset:2px}
#tabs .tab-container button::after,#tabs .tab-container button.selected::after{display:none!important}
#tabs .tabitem{padding:32px 0 0!important;background:transparent!important;border:none!important}
/* page title */
.pagehead h1{font-size:28px!important;font-weight:700!important;letter-spacing:-.4px;color:var(--ink)!important;margin:0!important;line-height:1.2}
.pagehead .lead{color:var(--muted);margin:6px 0 4px!important;font-size:14.5px;max-width:700px;line-height:1.55}
/* cards */
.card,section.card{background:var(--paper)!important;border:1px solid var(--line)!important;border-radius:14px!important;padding:20px 22px!important;box-shadow:none!important}
.card h3,section.card h3{font-size:15px!important;font-weight:600!important;margin:0!important;color:var(--ink)}
.card .sub,.reshead .sub{font-size:12.5px!important;color:var(--muted)!important;margin:3px 0 0!important}
.note{font-size:12.5px;color:var(--muted);margin:14px 0 0!important;line-height:1.5}
.inputcard{gap:12px!important}
.inputcard .block,.inputcard .form,.inputcard fieldset,.inputcard .row>.block{background:transparent!important;border:none!important;box-shadow:none!important}
.inputcard input[type=text],.inputcard textarea{background:#fff!important;border:1px solid var(--line)!important;border-radius:10px!important;
  font-size:14.5px!important;padding:11px 14px!important;color:var(--ink)!important;box-shadow:none!important}
.inputcard input[type=text]:focus,.inputcard textarea:focus{border-color:var(--brand)!important;box-shadow:0 0 0 3px #DCE6F4!important}
#checkbar input{font-family:"IBM Plex Mono",ui-monospace,monospace!important}
.inputcard label>span,.inputcard .block>label>span{font-size:12.5px!important;font-weight:600!important;color:var(--muted)!important}
#checkbtn,#listbtn,#bcbtn{background:var(--brand)!important;color:#fff!important;border:none!important;border-radius:10px!important;
  font-weight:600!important;font-size:14.5px!important;min-height:46px!important;box-shadow:none!important}
#checkbtn:hover,#listbtn:hover,#bcbtn:hover{background:var(--brand-d)!important}
#demobtn,#bwrefresh,.dlbtn,.dlbtn button,button.dlbtn{background:#fff!important;color:var(--brand)!important;border:1px solid var(--line)!important;
  border-radius:10px!important;font-weight:600!important;font-size:13.5px!important;min-height:42px!important;box-shadow:none!important}
#demobtn:hover,#bwrefresh:hover,.dlbtn:hover{border-color:#C5CFDC!important;background:#FAFBFC!important}
#bcbar{align-items:flex-end!important;gap:12px!important} #bcbar #bcbtn{align-self:flex-end!important;margin:0 0 1px!important}
.under{align-items:center!important;justify-content:space-between!important;gap:16px!important;flex-wrap:wrap!important}
.under>*{flex:0 1 auto!important;min-width:0!important}
/* toggle switch */
.toggle{background:transparent!important;border:none!important;padding:0!important}
.toggle label{display:flex!important;align-items:center!important;gap:9px!important;background:transparent!important;border:none!important;padding:0!important;box-shadow:none!important}
.toggle input[type=checkbox]{appearance:none!important;-webkit-appearance:none!important;width:32px!important;height:18px!important;
  border-radius:9px!important;border:none!important;flex:none!important;cursor:pointer;margin:0!important;
  background:radial-gradient(circle at 9px 50%,#fff 6px,transparent 6.5px),#C3CBD6!important;transition:background .15s}
.toggle input[type=checkbox]:checked{background:radial-gradient(circle at 23px 50%,#fff 6px,transparent 6.5px),var(--brand)!important}
.toggle input[type=checkbox]:focus-visible{outline:2px solid var(--focus)!important;outline-offset:2px}
.toggle label span{font-size:13px!important;color:var(--muted)!important;line-height:1.4!important}
/* example chips */
#examples{background:transparent!important;border:none!important;padding:0!important;margin:0!important}
#examples .label,#examples>div:first-child{font-size:12.5px!important;color:var(--muted)!important}
#examples button,#examples .gallery-item{border:1px solid var(--line)!important;border-radius:999px!important;background:#fff!important;
  padding:4px 11px!important;font-size:12.5px!important;color:var(--ink)!important;box-shadow:none!important}
#examples button:hover{border-color:#C5CFDC!important}
/* empty states */
.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-top:4px}
.step{background:#fff;border:1px solid var(--line);border-radius:14px;padding:18px 20px}
.step .n{width:26px;height:26px;border-radius:50%;background:#EAF0F8;color:var(--brand);font-weight:700;display:grid;place-items:center;font-size:13px}
.step h3{font-size:15px;font-weight:600;margin:12px 0 0!important;color:var(--ink)} .step p{font-size:13px;color:var(--muted);margin:4px 0 0!important;line-height:1.5}
/* result header + download */
.reshrow{align-items:flex-end!important;justify-content:space-between!important;gap:16px!important;margin-top:8px!important}
.reshrow>.block:first-child{flex:1 1 auto!important}
.reshead{display:flex;justify-content:space-between;align-items:flex-end;gap:16px}
.reshead h2{font-size:21px!important;font-weight:700!important;margin:0!important;color:var(--ink);letter-spacing:-.2px}
.result{display:flex;flex-direction:column;gap:16px}
.result>*{margin:0!important}
.result.bw>.reshead{margin-bottom:0!important}
/* headline numbers */
.kpis4{display:grid;grid-template-columns:repeat(4,1fr);gap:16px}
.kpis4 .kpi{background:#fff;border:1px solid var(--line);border-radius:14px;padding:18px 22px;display:flex;flex-direction:column}
.kpis4 .kpi.alert{border-left:4px solid var(--high)}
.kpis4 .k{font-size:13px;color:var(--muted);font-weight:500}
.kpis4 b{font-size:32px;font-weight:700;margin:6px 0 2px;letter-spacing:-.5px;color:var(--ink);font-variant-numeric:tabular-nums}
.kpis4 .h{font-size:12.5px;color:var(--muted);line-height:1.4}
.grid1,.grid2,.grid3{display:grid;gap:16px} .grid2{grid-template-columns:1fr 1fr} .grid3{grid-template-columns:.85fr 1.15fr 1fr}
.about .grid3{grid-template-columns:repeat(3,1fr)}
.grid2>*,.grid3>*{margin:0!important;min-width:0}
/* charts inside cards */
.card .stack,.result .stack{display:flex;height:12px;border-radius:6px;overflow:hidden;margin:16px 0 12px;gap:2px;background:transparent}
.card .stack span{display:block;height:100%}
.legend{display:flex;gap:16px;font-size:12.5px;color:var(--muted);flex-wrap:wrap}
.legend span{display:inline-flex;align-items:center}.legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:6px}
.legend b{color:var(--ink);margin-left:5px}
.livesum{margin:12px 0 0!important}
.prow{display:flex;align-items:center;justify-content:space-between;padding:8px 0;border-bottom:1px solid var(--line2);font-size:13.5px}
.prow:last-child{border-bottom:none}.prow span{display:flex;align-items:center;gap:9px}.prow i{width:10px;height:10px;border-radius:3px;display:inline-block}
.prow b{font-variant-numeric:tabular-nums}
.bars{margin-top:12px}
.brow,.bwrow{display:grid!important;grid-template-columns:140px 1fr 96px!important;gap:12px;align-items:center;padding:6px 0;font-size:13.5px}
.brow .bt,.bwrow .bt{display:flex;height:10px;background:var(--line2);border-radius:5px;overflow:hidden;gap:2px}
.brow .bt span,.bwrow .bt span{display:block;height:100%}
.brow .bv,.bwrow .bv{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.brow em,.bwrow em{font-style:normal;color:var(--muted);font-size:12px;margin-left:3px}
.card .bwrow:first-of-type{margin-top:12px}
.ucard{border:1px solid var(--line);border-radius:10px;padding:11px 14px;margin-top:10px;display:flex;justify-content:space-between;align-items:center;gap:10px}
.ucard code{font-size:13px;font-weight:500;color:var(--ink)}.ucard .m{display:block;font-size:12px;color:var(--muted);margin-top:3px}
/* one-line rows (brand tabs) */
.ltable{margin-top:14px;border-top:1px solid var(--line)}
.lhead,.lrow>summary{display:grid;grid-template-columns:96px minmax(0,1.7fr) minmax(0,1fr) minmax(0,1fr) 150px;gap:12px;align-items:center}
.lhead{font-size:12px;font-weight:600;color:var(--muted);padding:9px 10px;border-bottom:1px solid var(--line)}
.lrow{border-bottom:1px solid var(--line2)}
.lrow>summary{list-style:none;cursor:pointer;padding:12px 10px;font-size:13.5px}
.lrow>summary::-webkit-details-marker{display:none}
.lrow>summary:hover{background:#FAFBFC}
.lrow[open]>summary{background:#F7F9FB}
.lrow .c2 code{font-size:13px;color:var(--ink);font-weight:500;word-break:break-all}
.lrow .m{display:block;font-size:12px;color:var(--muted);margin-top:3px;line-height:1.45}
.lrow .c5{text-align:right}
.sbtn{display:inline-block;font-size:12.5px;font-weight:600;border-radius:7px;padding:6px 11px;white-space:nowrap}
.sbtn.p{background:var(--brand);color:#fff}
.lrow[open] .sbtn.p{background:#fff;color:var(--brand);border:1px solid var(--line);padding:5px 10px}
.lbody{display:grid;grid-template-columns:1.2fr 1fr 1fr;gap:24px;padding:4px 10px 18px;background:#F7F9FB;font-size:13px}
.lbody h4{font-size:12px!important;color:var(--muted)!important;font-weight:600!important;margin:8px 0 6px!important}
.lbody .rlist{padding:0;margin:0}
.lbody .act-d{margin:0}.lbody .act-d summary{font-weight:600;color:var(--brand);cursor:pointer}
.st{font-size:12.5px;font-weight:600;display:inline-flex;align-items:center;gap:6px}
.st:before{content:"";width:7px;height:7px;border-radius:50%;background:currentColor;flex:none}
.st.live{color:#B42318}.st.park{color:#7A5506}.st.none{color:var(--muted)}
.lrow .chips{display:flex;gap:4px;flex-wrap:wrap;margin-top:4px}
/* link result */
.result .verdict{background:#fff!important;border:1px solid var(--line)!important;border-left-width:5px!important;border-radius:14px!important;padding:22px 26px!important;margin:0!important}
.v-top{display:flex;justify-content:space-between;align-items:flex-start;gap:20px}
.v-head h2{font-size:28px!important;margin:2px 0 0!important}
.v-mean{font-size:14.5px;color:var(--ink);margin:2px 0 0!important}
.v-link{font-size:12.5px;color:var(--muted);background:var(--bg);border-radius:8px;padding:6px 10px;max-width:420px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.duo{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:16px}
.duo>*{margin:0!important}
.result .block{background:#fff!important;border:1px solid var(--line)!important;border-radius:14px!important;padding:20px 22px!important;margin:0!important}
.result details.block.tech,.about details.block.tech{padding:16px 22px!important}
.result table.alerts .ctxc{color:var(--muted);font-size:13px;white-space:nowrap}
.result table.alerts code{font-size:13px;word-break:break-all}
/* about */
.about{background:transparent!important;border:none!important;padding:0!important;display:flex;flex-direction:column;gap:16px;font-size:14px}
.about .pagehead{margin-bottom:4px}
.about .feat h3{display:flex;align-items:center;gap:8px}
.about .feat svg{width:17px;height:17px;stroke:var(--brand);fill:none;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round;flex:none}
.about .feat p{font-size:13px;color:var(--muted);margin:6px 0 0!important;line-height:1.55}
.about ul{padding-left:18px;margin:10px 0 0!important}.about li{font-size:13.5px;line-height:1.55;padding:2px 0}
.about table.levels{margin-top:12px}
.about table.levels th.num,.about table.levels td.num{text-align:right}
.app-foot{font-size:12px!important;color:var(--muted)!important;padding:8px 0 24px!important;border:none!important}
/* phones */
@media (max-width:760px){
  .app-head{height:56px}.app-head .badge{display:none}
  #tabs>.tab-wrapper{position:static!important;transform:none!important;margin:12px 0 0!important}
  #tabs .tab-container[role=tablist]{flex-wrap:wrap!important;width:100%}
  #tabs .tab-container button{padding:7px 9px!important;font-size:12.5px!important}
  #tabs .tabitem{padding-top:20px!important}
  .pagehead h1{font-size:23px!important}
  .steps,.grid2,.grid3,.about .grid3{grid-template-columns:1fr!important}
  .kpis4{grid-template-columns:1fr 1fr;gap:10px}.kpis4 .kpi{padding:14px 16px}.kpis4 b{font-size:26px}
  .card,section.card{padding:16px!important}
  .reshead{flex-direction:column;align-items:flex-start}.reshrow{flex-direction:column!important;align-items:flex-start!important}
  .v-top{flex-direction:column}.v-link{max-width:100%}.v-head h2{font-size:24px!important}
  .duo{grid-template-columns:1fr}
  .lhead{display:none}
  .lrow>summary{grid-template-columns:auto 1fr;grid-template-areas:"c1 c2" "c4 c5";row-gap:8px}
  .lrow .c1{grid-area:c1}.lrow .c2{grid-area:c2}.lrow .c3{display:none}.lrow .c4{grid-area:c4}.lrow .c5{grid-area:c5}
  .lbody{grid-template-columns:1fr;gap:6px}
  .brow,.bwrow{grid-template-columns:1fr auto!important;row-gap:6px}.brow .bt,.bwrow .bt{grid-column:1/-1;grid-row:2}
  .result table.alerts .ctxc{display:none}
}

/* v5 fixes */
.app-head{margin:0!important;padding:0!important;box-sizing:border-box;border-bottom:none;
  box-shadow:0 0 0 100vmax #fff,0 1px 0 100vmax var(--line);clip-path:inset(-100vmax -100vmax -1px -100vmax)}
.gradio-container .main>.wrap,.gradio-container .contain{padding-top:0!important}
.ltable .lrow>summary{display:grid!important;grid-template-columns:96px minmax(0,1.7fr) minmax(0,1fr) minmax(0,1fr) 150px!important}
.ltable .lrow>summary>*{min-width:0}
.ltable .lrow{display:block!important;width:100%!important}.ltable .lrow>summary{width:auto!important}
.reshrow{flex-wrap:nowrap!important}.reshrow>.block:first-child{min-width:0!important}
.reshrow .dlbtn{flex:none!important;width:auto!important}
.reshead>div{display:flex;flex-direction:column}
.toggle label span{font-weight:400!important}
#checkbar{border:none!important;box-shadow:none!important;background:transparent!important;padding:0!important;gap:10px!important}
#checkbar input{border:1px solid var(--line)!important;border-radius:10px!important;min-height:46px;padding:11px 14px!important;background:#fff!important}
#checkbar>*{border:none!important;box-shadow:none!important}
#listctrl{align-items:center!important;gap:12px!important}
@media (max-width:760px){.ltable .lrow>summary{grid-template-columns:auto 1fr!important}.reshrow{flex-wrap:wrap!important}}

/* header band drawn on the page background (full width, behind the centred content) */
html body{background:linear-gradient(#fff 0,#fff 80px,var(--line) 80px,var(--line) 81px,var(--bg) 81px) no-repeat,var(--bg)!important}
body gradio-app,body .gradio-container,body .gradio-container .main,body .gradio-container .contain,body .gradio-container .main>.wrap{background:transparent!important}
.app-head{box-shadow:none!important;clip-path:none!important;background:transparent!important}
#tabs>.tab-wrapper{top:-70px}
@media (max-width:760px){html body{background:linear-gradient(#fff 0,#fff 72px,var(--line) 72px,var(--line) 73px,var(--bg) 73px) no-repeat,var(--bg)!important}}

@media (max-width:760px){.app-head{justify-content:flex-start!important}
  .ltable .lrow>summary{grid-template-columns:84px minmax(0,1fr)!important}
  .lrow .c5{text-align:right}#tabs .tabitem{padding-top:24px!important}}

.v-top{margin-bottom:10px}
@media (max-width:760px){.app-head{flex-direction:row!important;align-items:center!important;justify-content:flex-start!important}}
"""

LIVE_LABEL = "Also check Google’s unsafe-site list and the website’s age"
LIVE_INFO = "Shares the link with Google and the website’s name with its registry. Turn off for links with private data."

MEANING = {"Critical": "Very likely a scam", "High": "Probably a scam", "Medium": "Some warning signs", "Low": "Looks normal"}

def about_html():
    rows = "".join(f'<tr><td><span class="pill {l.lower()}">{l}</span></td><td>{MEANING[l]}</td><td>{html.escape(ACTION[l])}</td>'
                   f'<td class="num">{int(SHARE[l][1].rstrip("%"))} in 100</td></tr>' for l in LEVELS)
    tech = "".join(f'<tr><td>{l}</td><td class="num">{SHARE[l][0]}</td><td class="num">{SHARE[l][1]}</td></tr>' for l in LEVELS)
    feat = "".join(f'<div class="card feat"><h3><svg viewBox="0 0 24 24" aria-hidden="true">{ICON[k]}</svg>{t}</h3><p>{d}</p></div>' for k, t, d in [
        ("Link Safety", "Branch 1 · Link Safety", "<b>Single Link Check</b> or <b>Bulk Link Check</b> of campaign links. Rates how risky "
         "a link looks from the address alone. The page is never opened, so checking is safe."),
        ("Brand Protection", "Branch 2 · Brand Protection", "<b>On-Demand Brand Scan</b> lists look-alike websites of any brand that exist today, using the same code as the monitoring. "
         f"<b>Continuous Brand Monitoring</b> watches newly registered websites for copies of {len(BW_BRANDS)} Egyptian and Gulf brands, every few hours."),
        ("About", "How results are used", "Every result is ranked so your team knows what to check first. Nothing is blocked or "
         "reported automatically – a person always makes the final call.")])
    return f"""<div class="about">{page_head("About this tool", "Marketing teams handle links they didn’t write, and scammers copy "
    "the brands those teams look after. This tool has one branch for each problem: Link Safety for links that come in, and "
    "Brand Protection for fake websites that use your brand’s name.")}
<div class="grid3">{feat}</div>
<section class="card"><h3>The four risk levels</h3><p class="sub">The last column is how many links at each level turned out
to be phishing in our tests with newer links the checker had never seen.</p>
<div class="tablewrap"><table class="levels"><thead><tr><th>Level</th><th>Means</th><th>What to do</th>
<th class="num">Phishing in our tests</th></tr></thead><tbody>{rows}</tbody></table></div>
<p class="note">In everyday use most links are safe, so more of the alerts will be false alarms – which is why Critical links come first.</p></section>
<div class="grid2"><section class="card"><h3>Privacy</h3>
<ul><li>Ad tracking tags (utm_…, fbclid, gclid …) are removed before anything else happens.</li>
<li>With the live check on, the link goes to Google Safe Browsing and the website’s name to its domain registry. Turn it
off if a link contains private information.</li>
<li>Links you check are not stored.</li></ul></section>
<section class="card"><h3>Limits</h3>
<ul><li>Shortened links (bit.ly …) and IP addresses can’t be rated – expand them first.</li>
<li>Only the address is read, so a scam on an ordinary-looking address can be missed.</li>
<li>It wasn’t built for gambling or adult websites, so results for them are less reliable.</li>
<li>Scams change quickly, so the checker needs regular updates.</li></ul></section></div>
<section class="card"><h3>Live check</h3>
<ul><li><b>Google Safe Browsing</b> – whether the link is on Google’s lists of unsafe pages right now. A link that isn’t
listed can still be a scam: new pages are often online before they are listed.</li>
<li><b>Website age</b> – when the website was registered. Brand-new websites are common in scams. For sites on hosting
platforms (such as free website builders), this is the platform’s age, so it isn’t shown as a warning.</li>
<li>Both are shown next to the risk level and never change it.</li></ul>
<p class="note">Google works to provide accurate and up-to-date information about unsafe web pages, but Google cannot
guarantee that its information is comprehensive and error-free: some risky sites may not be identified, and some safe sites
may be identified in error. Warnings based on Google data say "Advisory provided by Google" and link to the
<a href="https://developers.google.com/safe-browsing/v4/advisory" target="_blank" rel="noopener">Safe Browsing Advisory</a>.
The Safe Browsing API is used here for non-commercial research only; a commercial version would use Google’s Web Risk API.</p></section>

<details class="block tech"><summary>Technical details <span>for analysts and reviewers</span></summary>
<p>Each link is cleaned with the same rules as the training data, described by 47 URL features and by its character
patterns (n-grams), and scored by a stacked engine (LightGBM on the features + a character n-gram model, combined by logistic
regression), trained on {ENG.get("dev_links", 19031):,} links from two phishing feeds and Chrome’s popular-site lists. The
score (0–1) ranks risk; it is not a real-world probability, because the engine was trained on balanced data. Levels are score
bands: Low below 0.25, Medium 0.25–0.50, High 0.50–0.75, Critical 0.75 and above. On a time-based test (phishing first
reported from August 2026, websites not used in development) F1 was {ENG.get("test_f1", 0.903):.3f}. Reasons come from SHAP
explanations of the feature model. The live check is shown next to the score and never changes it. Channels in the sample
campaign are simulated. Method extends Dirchaoui et al. (2026).</p>
<table class="levels"><thead><tr><th>Level</th><th>Phishing share, development</th><th>Phishing share, time-based test</th></tr></thead>
<tbody>{tech}</tbody></table>
</details>
</div>"""

# Page margins on phones. Gradio prefixes everything in CSS with its own container classes, so rules about the outer
# page itself have to go into the page head instead.
MOBILE_HEAD = """<style>.gradio-container.gradio-container{max-width:min(1184px,100vw)!important;min-width:0!important}
@media (max-width:480px){
  .gradio-container.gradio-container{padding-left:8px!important;padding-right:8px!important}
  .gradio-container .main{padding-left:4px!important;padding-right:4px!important} }</style>"""

# keep the page in light mode, so the colours always look as designed
HEAD = """<script>
if (!location.search.includes('__theme=light')) {
  const u = new URL(location.href); u.searchParams.set('__theme','light'); location.replace(u.href);
}
</script>"""

THEME = gr.themes.Base(
    primary_hue="blue", neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), gr.themes.GoogleFont("IBM Plex Sans Arabic"), "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "monospace"],
)

SHIELD = ('<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" '
          'stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l8 3v6c0 4.5-3.4 8.3-8 9-4.6-.7-8-4.5-8-9V6z"/>'
          '<path d="M9 12l2 2 4-4"/></svg>')

HEAD_MARK = "<!--/HEAD-->"
def _split_head(page):
    if HEAD_MARK in page:
        head, body = page.split(HEAD_MARK, 1)
        return head, body
    return "", page

def check_list_ui(file, pasted, group_by=None, live=False):
    summary, alerts, path = check_list(file, pasted, group_by, live)
    head, body = _split_head(summary)
    return head, gr.update(value=path, visible=True), body, alerts

def bc_view_ui(name, site, extra="", arabic="", use_ct=True, progress=gr.Progress()):
    page, path = bc_view(name, site, extra, arabic, use_ct, progress)
    head, body = _split_head(page)
    return head, gr.update(value=path, visible=bool(path)), body

def bw_view_ui(*a):
    page, path = bw_view(*a)
    return page, gr.update(value=path, visible=bool(path))

def page_head(title, lead):
    return f'<div class="pagehead"><h1>{title}</h1><p class="lead">{lead}</p></div>'

def steps_html(steps):
    return '<div class="steps">' + "".join(f'<div class="step"><span class="n">{i}</span><h3>{t}</h3><p>{d}</p></div>'
                                           for i, (t, d) in enumerate(steps, 1)) + '</div>'

EMPTY = steps_html([("Paste the link", "From an ad, an influencer post, a comment, a DM or an email."),
                    ("Get a risk level", "Low, Medium, High or Critical – with the reasons behind it, in plain words."),
                    ("Know what to do", "A clear next step: use it, check it by hand, or send it to IT and report it.")])
BC_EMPTY = steps_html([("Enter your brand", "Its name and official website – add other spellings or the Arabic name if you like."),
                       ("We try what a scammer would", "Misspellings, 0 for o, extra hyphens, your brand plus words like “pay” or “login”."),
                       ("See what exists today", "Look-alikes that are registered right now, ranked – in about a minute.")])
LIST_EMPTY = steps_html([("Add your links", "Upload a CSV or Excel file with a url column, or paste one link per line."),
                         ("See where the risk is", "A summary by risk level and by channel, so you know where scams come from."),
                         ("Work through the list", "The most urgent links first, and a full report to download for Excel.")])

EXAMPLES = [
    ["http://secure-update.example.tn/wp-includes/login/verify.php?id=7f3a9c21b7e4d605&session=2"],
    ["https://vodafone.secure-login.xyz/pay"],
    ["https://www.uaeu.ac.ae/en/admissions"],
    ["https://portal.giu-uni.de/GIUb/EXTStudent/Home.aspx"],
    ["https://emiratespost.pkgq.top/ae"],
]
LABELS = ["Fake login page", "Fake brand page", "University website", "Student portal", "Known scam link"]

ICON = {"Link Safety": '<path d="M10 14a4 4 0 005.7 0l3-3a4 4 0 00-5.7-5.7l-1 1"/><path d="M14 10a4 4 0 00-5.7 0l-3 3a4 4 0 005.7 5.7l1-1"/>',
        "Brand Protection": '<path d="M12 3l8 3v6c0 4.5-3.4 8.3-8 9-4.6-.7-8-4.5-8-9V6z"/><path d="M9 12l2 2 4-4"/>',
        "Check a link": '<path d="M10 14a4 4 0 005.7 0l3-3a4 4 0 00-5.7-5.7l-1 1"/><path d="M14 10a4 4 0 00-5.7 0l-3 3a4 4 0 005.7 5.7l1-1"/>',
        "Check a list": '<path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01"/>',
        "Check a brand": '<circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/>',
        "Brand monitor": '<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
        "About": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>'}
TOP_TABS = ["Link Safety", "Brand Protection", "About"]          # the two branches + About; each branch has its own sub-tabs
def _icon_css():
    from urllib.parse import quote as _q
    out = ""
    for k, name in enumerate(TOP_TABS, 1):
        paths = ICON[name]
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="2" '
               f'stroke-linecap="round" stroke-linejoin="round">{paths}</svg>')
        out += (f'#tabs>.tab-wrapper .tab-container button:nth-of-type({k})::before{{-webkit-mask-image:url("data:image/svg+xml,{_q(svg)}");'
                f'mask-image:url("data:image/svg+xml,{_q(svg)}")}}\n')
    return out

CSS += '\n/* two branches: top pills = Link Safety / Brand Protection / About; each branch has underlined sub-tabs */\n#tabs .subtabs{background:transparent!important;border:none!important;position:static!important}\n#tabs .subtabs>.tab-wrapper{position:static!important;transform:none!important;left:auto!important;top:auto!important;margin:14px 0 0!important;\n  border-bottom:1px solid var(--line)!important;padding:0!important}\n#tabs .subtabs .tab-container[role=tablist]{background:transparent!important;border:none!important;border-radius:0!important;padding:0!important;gap:4px!important}\n#tabs .subtabs .tab-container button{border-radius:0!important;padding:9px 14px 10px!important;font-size:14px!important;font-weight:600!important;\n  color:var(--muted)!important;background:transparent!important;border-bottom:2px solid transparent!important;margin-bottom:-1px!important}\n#tabs .subtabs .tab-container button::before{display:none!important}\n#tabs .subtabs>.tab-wrapper{height:auto!important;display:block!important}#tabs .subtabs .tab-container{height:auto!important;border-bottom:none!important}\n#tabs .subtabs .tab-container button[aria-selected=true],#tabs .subtabs .tab-container button.selected{color:var(--brand)!important;\n  background:transparent!important;border-bottom:2px solid var(--brand)!important}\n#tabs .subtabs .tab-container button:not(.selected):hover{color:var(--ink)!important;background:transparent!important}\n#tabs .subtabs .tabitem{padding:26px 0 0!important}\n#tabs>.tabitem{padding-top:26px!important}\n.branch{font-size:12px!important;font-weight:600;letter-spacing:.04em;text-transform:uppercase;color:var(--muted)!important;margin:0!important}\n.app-head .name{font-size:17px;white-space:nowrap}\n#tabs>.tab-wrapper{left:auto!important;right:156px!important;transform:none!important}\n@media (max-width:1180px) and (min-width:761px){.app-head .badge{display:none}#tabs>.tab-wrapper{right:0!important}}\n@media (max-width:760px){#tabs>.tab-wrapper{right:auto!important}.app-head .name{font-size:15px;white-space:normal;line-height:1.2}}\n/* results by sector */\ntable.sectab{width:100%;border-collapse:collapse;margin-top:12px;font-size:13.5px}\ntable.sectab,table.sectab tr,table.sectab th,table.sectab td{border-left:0!important;border-right:0!important;border-top:0!important;background:transparent!important}table.sectab{border:0!important}\ntable.sectab th{font-size:12px;font-weight:600;color:var(--muted);text-align:left;padding:8px 10px;border-bottom:1px solid var(--line)}\ntable.sectab td{padding:12px 10px;border-bottom:1px solid var(--line2);vertical-align:middle}\ntable.sectab th.num,table.sectab td.num{text-align:right;font-variant-numeric:tabular-nums;width:92px}\ntable.sectab td.sn{font-weight:600;color:var(--ink);width:38%}\ntable.sectab td.sn span{display:block;font-weight:400;font-size:12.5px;color:var(--muted);margin-top:2px}\ntable.sectab td.sn span b{color:var(--ink)}\ntable.sectab td.sbar .bt{display:flex;height:10px;border-radius:5px;background:var(--line2);overflow:hidden;min-width:80px}\ntable.sectab td.sbar .bt span{height:100%}\n@media (max-width:760px){table.sectab th:nth-child(2),table.sectab td.sbar,table.sectab th:nth-child(6),table.sectab td:nth-child(6){display:none}\n  table.sectab td.sn{width:auto}table.sectab th.num,table.sectab td.num{width:auto}}\n'
CSS += _icon_css()

with gr.Blocks(title="Phishing and Brand Impersonation Checker") as demo:
    gr.HTML(elem_classes="plain", padding=False, value=f"""
    <header class="app-head">
      <div class="brandline"><span class="mark">{SHIELD}</span><span class="name">Phishing and Brand Impersonation Checker</span></div>
      <span class="badge">Research prototype</span>
    </header>""")

    with gr.Tabs(elem_id="tabs"):
        with gr.Tab("Link Safety", id="link-safety"):
            gr.HTML('<p class="branch">Branch 1 · Link Safety – is a link that someone sends your team safe to open, share or publish?</p>',
                    elem_classes="plain", padding=False)
            with gr.Tabs(elem_classes="subtabs", elem_id="sub-links"):
                with gr.Tab("Single Link Check"):
                    gr.HTML(page_head("Single Link Check", "Got a link from an ad, a comment, a DM or an email? See how risky it looks before "
                                      "you click, share or publish it. Only the address is read – the page is never opened."),
                            elem_classes="plain", padding=False)
                    with gr.Column(elem_classes="card inputcard"):
                        with gr.Row(elem_id="checkbar", equal_height=True):
                            url_input = gr.Textbox(show_label=False, placeholder="Paste a link, e.g. https://…", lines=1, max_lines=1,
                                                   container=False, scale=5, autofocus=True)
                            check_button = gr.Button("Check link", elem_id="checkbtn", scale=1, min_width=120)
                        with gr.Row(elem_classes="under"):
                            gr.Examples(EXAMPLES, inputs=url_input, example_labels=LABELS, label="Try", elem_id="examples")
                            live_one = gr.Checkbox(value=True, label=LIVE_LABEL, info=LIVE_INFO, elem_classes="livecheck toggle", elem_id="liveone")
                    result = gr.HTML(EMPTY, elem_classes="plain", padding=False)

                with gr.Tab("Bulk Link Check"):
                    gr.HTML(page_head("Bulk Link Check", "Check every link in a campaign at once – ad links, comment links, influencer "
                                      "links. Upload a CSV or Excel file with a <b>url</b> column (other columns, such as <b>channel</b>, "
                                      "are kept), or paste one link per line."), elem_classes="plain", padding=False)
                    with gr.Column(elem_classes="card inputcard"):
                        with gr.Row(elem_id="listbox"):
                            with gr.Column(scale=1):
                                file_in = gr.File(label="Upload a file (CSV or Excel)", file_types=[".csv", ".xlsx", ".xls"])
                            with gr.Column(scale=1):
                                paste_in = gr.Textbox(label="Or paste links, one per line", lines=6, max_lines=12,
                                                      placeholder="https://…\nhttps://…")
                        with gr.Row(elem_id="listctrl", equal_height=True):
                            group_in = gr.Dropdown(["(none)"], value="(none)", label="Break down results by", scale=2, min_width=160)
                            live_list = gr.Checkbox(value=True, label="Live check (Google + website age)", elem_classes="livecheck toggle",
                                                    scale=2, elem_id="livelist")
                            demo_button = gr.Button("Use a sample campaign", elem_id="demobtn", scale=1, min_width=170)
                            list_button = gr.Button("Check links", elem_id="listbtn", scale=1, min_width=130)
                    with gr.Row(elem_classes="reshrow", equal_height=False):
                        list_head = gr.HTML(elem_classes="plain", padding=False)
                        list_dl = gr.DownloadButton("Download report (Excel)", visible=False, elem_classes="dlbtn", scale=0, min_width=200)
                    summary_out = gr.HTML(LIST_EMPTY, elem_classes="plain", padding=False)
                    alerts_out = gr.HTML(elem_classes="plain", padding=False)

        with gr.Tab("Brand Protection", id="brand-protection"):
            gr.HTML('<p class="branch">Branch 2 · Brand Protection – is someone running fake websites in your brand’s name?</p>',
                    elem_classes="plain", padding=False)
            with gr.Tabs(elem_classes="subtabs", elem_id="sub-brands"):
                with gr.Tab("On-Demand Brand Scan"):
                    gr.HTML(page_head("On-Demand Brand Scan", "Is someone copying your brand? Enter your brand name and official website. We look "
                                      "for look-alike websites that exist right now – misspellings, 0 instead of o, your brand plus words "
                                      "like “pay” or “login” – without ever opening them."), elem_classes="plain", padding=False)
                    with gr.Column(elem_classes="card inputcard"):
                        with gr.Row(elem_id="bcbar", equal_height=False):
                            bc_name = gr.Textbox(label="Brand name", placeholder="e.g. Aramex", scale=2, max_lines=1)
                            bc_site = gr.Textbox(label="Official website", placeholder="e.g. aramex.com", scale=2, max_lines=1)
                            bc_btn = gr.Button("Check brand", elem_id="bcbtn", scale=1, min_width=130)
                        with gr.Accordion("More options", open=False, elem_id="bcmore"):
                            with gr.Row():
                                bc_extra = gr.Textbox(label="Other names or spellings (comma-separated, optional)", placeholder="e.g. myaramex", max_lines=1)
                                bc_ar = gr.Textbox(label="Arabic name (optional)", placeholder="e.g. أرامكس", max_lines=1)
                            bc_ct = gr.Checkbox(value=True, label="Also search new security certificates (finds copies on free website "
                                                "builders; adds up to a minute)", elem_classes="livecheck toggle")
                    with gr.Row(elem_classes="reshrow", equal_height=False):
                        bc_head = gr.HTML(elem_classes="plain", padding=False)
                        bc_dl = gr.DownloadButton("Download report (Excel)", visible=False, elem_classes="dlbtn", scale=0, min_width=200)
                    bc_out = gr.HTML(BC_EMPTY, elem_classes="plain", padding=False)

                with gr.Tab("Continuous Brand Monitoring"):
                    gr.HTML(page_head("Continuous Brand Monitoring", f"Fake websites copying {len(BW_BRANDS)} Egyptian and Gulf brands, checked every few "
                                      "hours without opening them – ranked so your team knows what to look at first. This monitoring is the "
                                      "field study of the research; any other brand can use the On-Demand Brand Scan."),
                            elem_classes="plain", padding=False)
                    with gr.Row(elem_id="bwbar"):
                        bw_brand = gr.Dropdown(bw_brands(), value="All", label="Brand", scale=3, min_width=120)
                        bw_sector = gr.Dropdown(bw_sectors(), value="All", label="Sector", scale=3, min_width=120)
                        bw_prio = gr.Dropdown(["All"] + PRIOS, value="All", label="Priority", scale=2, min_width=110)
                        bw_status = gr.Dropdown(["All"] + list(STATUS_FILTER), value="All", label="Website status", scale=3, min_width=140)
                        bw_period = gr.Dropdown(list(PERIODS), value="Whole study", label="Time period", scale=3, min_width=130)
                        bw_refresh = gr.Button("Refresh", elem_id="bwrefresh", scale=1, min_width=90)
                        bw_dl = gr.DownloadButton("Download (Excel)", visible=False, elem_classes="dlbtn", scale=1, min_width=150)
                    bw_out = gr.HTML(elem_classes="plain", padding=False)

        with gr.Tab("About"):
            gr.HTML(about_html(), elem_classes="plain", padding=False)

    gr.HTML(elem_classes="plain", padding=False, value="""<div class="app-foot">Research prototype · Bachelor thesis,
    Business Informatics, German International University (GIU), 2026 · Results support your team’s judgement – they don’t replace it.</div>""")

    check_button.click(check_one, [url_input, live_one], result)
    url_input.submit(check_one, [url_input, live_one], result)
    bw_in = [bw_brand, bw_sector, bw_prio, bw_status, bw_period]
    bw_outs = [bw_out, bw_dl]
    for ev in (bw_brand.change, bw_sector.change, bw_prio.change, bw_status.change, bw_period.change):
        ev(bw_view_ui, bw_in, bw_outs)
    bw_refresh.click(lambda *a: (bw_load(force=True), bw_view_ui(*a))[1], bw_in, bw_outs)
    demo.load(bw_view_ui, bw_in, bw_outs)
    file_in.change(group_choices, file_in, group_in)
    list_button.click(check_list_ui, [file_in, paste_in, group_in, live_list], [list_head, list_dl, summary_out, alerts_out])
    demo_button.click(lambda: "demo_campaign_links.csv", None, file_in)
    bc_in = [bc_name, bc_site, bc_extra, bc_ar, bc_ct]
    bc_btn.click(bc_view_ui, bc_in, [bc_head, bc_dl, bc_out])
    bc_site.submit(bc_view_ui, bc_in, [bc_head, bc_dl, bc_out])

if __name__ == "__main__":
    # Render gives the port in $PORT and needs 0.0.0.0; on your laptop it opens http://127.0.0.1:7860
    import os
    on_server = "PORT" in os.environ
    demo.queue(default_concurrency_limit=2).launch(theme=THEME, css=CSS, head=HEAD + MOBILE_HEAD, ssr_mode=False,
                server_name="0.0.0.0" if on_server else "127.0.0.1", server_port=int(os.environ.get("PORT", 7860)))
