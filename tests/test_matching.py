import sys; sys.path.insert(0, sys.argv[1])
from brandwatch.match import match_host, owner, decode_idn
from brandwatch.priority import score  # noqa
R = []
def rec(t, ok, d=""): R.append((t, ok, d)); print(("PASS " if ok else "FAIL ") + t, "" if ok else d)
B = lambda h: {m["brand"] for m in match_host(h)}
# should match
for h, b in [("aramex-track-parcel.com", "Aramex"), ("vodafone-eg-bill.xyz", "Vodafone"), ("em1ratespost.top", "Emirates Post"),
             ("xn--mxa-vodafone.com", None), ("vodafcne-cash.com", "Vodafone"), ("banquemisr-login.net", "Banque Misr")]:
    if b: rec(f"match {h}", b in B(h), B(h))
# Arabic brand in IDN
AR = "ارامكس".encode("idna").decode()                                            # the real xn-- form of the Arabic name
rec("Arabic brand name in an IDN host", "Aramex" in B(AR + ".com") and decode_idn(AR + ".com") == "ارامكس.com", AR)
rec("Arabic everyday word is not a brand (طلبات = 'orders' is not matched)", not B("طلبات-اليوم.com".encode("idna").decode()), "")
# must NOT match: everyday words, official sites, allowlist, platforms
for h in ["egypthosts.com", "vodafone.ua", "etisalat.com.ng", "ooredoo.tn", "yodafone.cn", "vodafone.com.eg", "www.aramex.com",
          "cib.com.eg", "postmaster.com", "datalabs.net", "wesalik.com", "instagram.com", "github.io"]:
    rec(f"no match {h}", not match_host(h), B(h))
rec("keyword glued to an action word still caught (saliktopup)", "Salik" in B("saliktopup.com"), B("saliktopup.com"))
# short keywords only at a word start
rec("short keyword not inside a word ('cib' in 'ascibe')", not B("ascibe-tools.com") & {"CIB"}, B("ascibe-tools.com"))
# platform owner rule
# typo rule only at the start of a word (bw-3.7, after a false alarm in the first live run)
rec("typo not inside a word ('etisanat' inside 'streetisanattitude')", not B("streetisanattitude.store"), B("streetisanattitude.store"))
rec("typo touching a word edge still caught (my-etisallat, login.etisallat, myetisallat, vodafonne-eg, splsaudiapost)",
    all("Etisalat / e&" in B(h) for h in ("my-etisallat.com", "login.etisallat.net", "myetisallat.com"))
    and "Vodafone" in B("vodafonne-eg.com") and B("splsaudiapost.com"), B("splsaudiapost.com"))
o, p = owner("aramex-track.web.app"); rec("Platform site owner = full host", o == "aramex-track.web.app" and p == "web.app", (o, p))
o, p = owner("login.aramex-track.com"); rec("Normal site owner = registered domain", o == "aramex-track.com" and p == "", (o, p))
o, p = owner("aramex.netlify.app"); rec("Netlify counted as platform", p == "netlify.app", (o, p))
print("TOTAL", sum(1 for r in R if r[1]), "/", len(R))
