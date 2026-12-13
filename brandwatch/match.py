# Brand Watch – does a website name copy one of our brands?
# Kinds of match, from strongest to weakest evidence of deliberate copying:
#   name       – the brand keyword appears as written                 (aramex-track.com)
#   arabic     – the brand's Arabic name appears in an Arabic domain  (ارامكس-شحن.com, stored as xn--...)
#   homograph  – letters from other alphabets that look Latin          (аramex.com with a Cyrillic "а")
#   lookalike  – digits or letter pairs that look like letters         (em1rates-p0st.com, vodafome -> rn/m)
#   typo       – one letter added, missing or changed                  (etisallat.com) – long, unusual keywords only,
#                and only touching the start or end of a word (bw-3.7)
import re, unicodedata
from pathlib import Path
import tldextract
from .brands import BRANDS

EXT = tldextract.TLDExtract(suffix_list_urls=())                                    # offline public-suffix list

HOMOGLYPHS = [("rn", "m"), ("vv", "w"), ("0", "o"), ("3", "e"), ("4", "a"), ("5", "s"), ("7", "t"), ("8", "b")]
# Non-Latin letters that look like Latin ones (Cyrillic and Greek), used in "IDN homograph" attacks
CONFUSABLE = str.maketrans({"а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j",
                            "ѕ": "s", "ԁ": "d", "һ": "h", "ӏ": "l", "к": "k", "м": "m", "т": "t", "в": "b", "н": "h",
                            "ο": "o", "α": "a", "ν": "v", "ρ": "p", "τ": "t", "κ": "k", "ι": "i", "ε": "e", "υ": "u"})
ARABIC_FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي", "ـ": None})
ARABIC_MARKS = re.compile("[ً-ْٰ]")                                 # short-vowel signs
RULES_VERSION = "bw-3.7 (2026-12-13)"
OFFICIAL = {d for b in BRANDS for d in b["official"]}
_allow = Path(__file__).parent / "allowlist.txt"
ALLOWLIST = {l.strip() for l in _allow.read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("#")} if _allow.exists() else set()
# words attackers put next to a brand name to make a link look like a task the customer must do
ACTION_WORDS = ("login", "signin", "verify", "verification", "secure", "security", "update", "account", "payment",
                "pay", "bill", "invoice", "refund", "track", "parcel", "package", "delivery", "shipment", "customs",
                "kyc", "otp", "wallet", "card", "support", "service", "gift", "reward", "prize", "offer", "bonus",
                "claim", "portal", "confirm", "unlock", "suspend", "redelivery", "fees")

def decode_idn(host):
    """xn--mgbaam7a8h.com -> the readable Unicode name (left as is if it cannot be decoded)."""
    out = []
    for label in host.split("."):
        if label.startswith("xn--"):
            try:
                label = label.encode("ascii").decode("idna")
            except (UnicodeError, ValueError):
                pass
        out.append(label)
    return ".".join(out)

EXT_PRIV = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)
# Free hosting / site-builder platforms that are NOT in the public-suffix list's private section:
# a site on them belongs to whoever made that site, not to the platform.
EXTRA_PLATFORMS = ("weebly.com", "000webhostapp.com", "easywp.com", "ewp.live", "godaddysites.com", "square.site",
                   "webflow.io", "framer.website", "framer.app", "notion.site", "wordpress.com", "blogspot.com",
                   "mystrikingly.com", "jimdosite.com", "yolasite.com", "site123.me", "carrd.co", "glitch.me", "repl.co",
                   "replit.app", "replit.dev", "workers.dev", "pages.dev", "netlify.app", "vercel.app", "firebaseapp.com",
                   "web.app", "github.io", "gitlab.io", "herokuapp.com", "azurewebsites.net", "r2.dev", "appspot.com",
                   "amplifyapp.com", "onrender.com", "surge.sh", "ngrok-free.app", "ngrok.io", "trycloudflare.com",
                   "gitbook.io", "wixsite.com", "umbler.net", "codeanyapp.com", "gtempurl.com", "duckdns.org",
                   "translate.goog", "ipfs.io", "dweb.link", "cloudfront.net", "s3.amazonaws.com")

def owner(host):
    """-> (owner, platform). owner = the unit someone controls: the registered domain (aramex-pay.com), or for a
    site on a hosting platform the full site name (myvodafone-eg.web.app). platform = '' or e.g. 'web.app'."""
    host = (host or "").strip().strip(".").lower()
    if host.startswith("www."):
        host = host[4:]
    for p in EXTRA_PLATFORMS:
        if host.endswith("." + p):
            return host, p
    pub, priv = EXT(host), EXT_PRIV(host)
    if priv.suffix != pub.suffix:
        plat = priv.suffix if priv.domain else ".".join(x for x in (pub.domain, pub.suffix) if x)
        return host, plat
    return ".".join(p for p in (pub.domain, pub.suffix) if p), ""

def scope_keys(host):
    """The names that can 'cover' a reference host: the host itself and each parent name down to its owner.
    login.aramex-track.com -> [login.aramex-track.com, aramex-track.com]. A find on a registered domain therefore
    covers every sub-name under it (the attacker controls the whole domain); a find on one sub-name never covers a
    sibling (a.evil.com does not cover b.evil.com); a hosting-platform site covers only itself.
    Used by coverage, lead time and the threat-intel status, so all three use ONE identity rule."""
    host = (host or "").strip().strip(".").lower()
    if host.startswith("www."):
        host = host[4:]
    own = owner(host)[0]
    if not own or not (host == own or host.endswith("." + own)):
        return [host]
    keys, h = [host], host
    while h != own:
        h = h.split(".", 1)[1]
        keys.append(h)
    return keys

def parts(host):
    """host -> (registrable domain, the words before the public suffix, suffix)."""
    host = (host or "").strip().strip(".").lower()
    if host.startswith("www."):
        host = host[4:]
    e = EXT(host)
    reg = ".".join(p for p in (e.domain, e.suffix) if p)
    words = ".".join(p for p in (e.subdomain, e.domain) if p)
    return reg, words, e.suffix

def _plain(s):
    return re.sub(r"[^a-z0-9]", "", s)

def _lookalike(s, one="l"):
    s = _plain(s).replace("1", one)              # "1" can stand for "l" (paypa1) or "i" (em1rates)
    for a, b in HOMOGLYPHS:
        s = s.replace(a, b)
    return s

def _arabic(s):
    s = unicodedata.normalize("NFKC", s).translate(ARABIC_FOLD)
    return re.sub(r"[^ء-ي]", "", ARABIC_MARKS.sub("", s))             # Arabic letters only, no spaces/hyphens

def _lev1(a, b):
    """True if a and b differ by at most one insertion, deletion or substitution."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la > lb:
        a, b, la, lb = b, a, lb, la
    i = 0
    while i < la and a[i] == b[i]:
        i += 1
    return a[i + 1:] == b[i + 1:] if la == lb else a[i:] == b[i + 1:]

def _typo_in(latin, kw):
    """Does a WORD of `latin` start or end with something within one edit of `kw`? (bw-3.7: a typo must touch a word
    edge – the first live run flagged 'streetisanattitude', which holds 'etisanat' in its middle, while real fakes
    put the brand at an edge: my-etisallat, splsaudiapost.) Words are split at hyphens and dots; '1' may stand for l
    or i. Cheap pre-check: they must share a 4-letter piece."""
    k = len(kw)
    for word in re.split(r"[^a-z0-9]+", latin):
        for one in ("l", "i"):
            w = _lookalike(word, one)
            if not any(kw[j:j + 4] in w for j in range(k - 3)):
                continue
            if any(len(w) >= size and (_lev1(w[:size], kw) or _lev1(w[-size:], kw)) for size in (k - 1, k, k + 1)):
                return True
    return False

ARABIC_KW = {b["brand"]: [_arabic(k) for k in b.get("arabic", [])] for b in BRANDS}

def action_word(words, keyword):
    """First action word that appears in the name once the brand keyword is taken out ('' if none)."""
    rest = _plain(words).replace(keyword, " ")
    return next((w for w in ACTION_WORDS if w in rest), "")

def match_host(host, use_allowlist=True):
    """List of {brand, keyword, match_type, action_word} for one host name (empty = no watched brand copied).
    The brands' own domains and established popular domains (allowlist.txt) are never matched."""
    host = decode_idn((host or "").strip().lower())
    reg, words, suffix = parts(host)
    known = OFFICIAL | (ALLOWLIST if use_allowlist else set())
    if not reg or reg in known or host in known or any(host.endswith("." + d) for d in known):
        return []
    latin = words.translate(CONFUSABLE)
    homograph = latin != words and re.search(r"[^\x00-\x7f]", words) is not None
    raw = _plain(words)
    lat = _plain(latin)
    looks = (_lookalike(latin, "l"), _lookalike(latin, "i"))
    ar = _arabic(words)
    found = []
    for b in BRANDS:
        best = None
        for kw in b["keywords"]:
            if len(kw) <= 5 and not re.search(r"(^|[^a-z])" + kw, latin):
                continue                         # short keywords only count at the start of a word (not "takipcibegeni")
            if kw in raw:
                best = ("name", kw); break
            if homograph and kw in lat:
                best = best or ("homograph", kw)
            elif any(kw in lk for lk in looks):
                best = best or ("lookalike", kw)
            elif kw in b["typo"] and _typo_in(latin, kw):
                best = best or ("typo", kw)
        if not best and ar:
            for akw in ARABIC_KW[b["brand"]]:
                if akw and akw in ar:
                    best = ("arabic", akw); break
        if best:
            kw = best[1]
            found.append({"brand": b["brand"], "keyword": kw, "match_type": best[0],
                          "action_word": action_word(latin, kw) if best[0] != "arabic" else ""})
    return found
