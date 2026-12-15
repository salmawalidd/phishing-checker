# Brand Watch – the brands we watch and how we recognise them in a website name.
# Chosen (Dec 2026) from Egyptian and Gulf brands that marketing teams in the region care about and that
# phishers already copy: a check of the public Phishing.Database list found live fakes for most of them.
#
# keywords  – what a fake website name may contain (written without dots or hyphens)
# typo      – keywords where one-letter typos are also caught. Only long, unusual words: a test on 437,000 real
#             phishing website names showed typos of words like "online", "insta" or "talabat" hit normal words.
# official  – the brand's real domains: never flagged
# arabic    – the brand's Arabic name, matched inside Arabic-script domains (spaces ignored). Left empty on purpose
#             where the Arabic name is an everyday word: فوري ("instant"), اتصالات ("communications"), طلبات ("orders"),
#             المشرق ("the east"), أبشر ("good news"), سالك ("passable") would match ordinary Arabic websites.
BRANDS = [
    # ---------------- Egypt ----------------
    {"brand": "Vodafone", "country": "Egypt + other markets", "sector": "Telecom",
     "keywords": ["vodafone"], "arabic": ["فودافون"], "typo": ["vodafone"],
     "official": ["vodafone.com.eg", "vodafone.com", "vodafone.co.uk", "vodafone.de", "vodafone.qa", "vodafone.it",
                  "vodafone.es", "vodafone.nl", "vodafone.pt", "vodafone.ie", "vodafone.com.tr", "vodafone.gr",
                  "vodafone.ro", "vodafone.cz", "vodafone.hu", "vodafone.al", "vodafone.co.nz", "vodafone.com.au",
                  "vodafone.in", "vodafone.cz"]},
    {"brand": "Etisalat / e&", "country": "Egypt + UAE", "sector": "Telecom",
     "keywords": ["etisalat"], "arabic": [], "typo": ["etisalat"],
     "official": ["etisalat.eg", "etisalat.ae", "etisalat.com", "etisalat.com.eg", "eand.com", "eand.com.eg"]},
    {"brand": "Fawry", "country": "Egypt", "sector": "Payments",
     "keywords": ["fawry"], "arabic": [], "typo": [],
     "official": ["fawry.com", "fawrypay.com", "fawry.com.eg", "myfawry.com"]},
    {"brand": "InstaPay", "country": "Egypt", "sector": "Payments",
     "keywords": ["instapay"], "arabic": ["انستاباي", "إنستاباي"], "typo": [],
     "official": ["instapay.eg", "ipn.eg"]},
    {"brand": "CIB", "country": "Egypt", "sector": "Bank",
     "keywords": ["cibeg", "cibegypt"], "arabic": ["البنك التجاري الدولي"], "typo": [],
     "official": ["cibeg.com", "cibegypt.com"]},
    {"brand": "Banque Misr", "country": "Egypt", "sector": "Bank",
     "keywords": ["banquemisr"], "arabic": ["بنك مصر"], "typo": ["banquemisr"],
     "official": ["banquemisr.com", "banquemisr.com.eg"]},
    {"brand": "Egypt Post", "country": "Egypt", "sector": "Post & delivery",
     "keywords": ["egyptpost"], "arabic": ["البريد المصري", "بريد مصر"], "typo": [],
     "official": ["egyptpost.gov.eg", "egyptpost.org"]},
    {"brand": "Talabat", "country": "Egypt + Gulf", "sector": "Delivery",
     "keywords": ["talabat"], "arabic": [], "typo": [],
     "official": ["talabat.com", "talabat.eg"]},
    # ---------------- Gulf ----------------
    {"brand": "Aramex", "country": "Gulf + Egypt", "sector": "Post & delivery",
     "keywords": ["aramex"], "arabic": ["أرامكس", "ارامكس"], "typo": [],
     "official": ["aramex.com", "aramex.ae", "aramex.net"]},
    {"brand": "Emirates Post", "country": "UAE", "sector": "Post & delivery",
     "keywords": ["emiratespost"], "arabic": ["بريد الإمارات"], "typo": ["emiratespost"],
     "official": ["emiratespost.ae", "emiratespost.com", "epg.gov.ae"]},
    {"brand": "Saudi Post (SPL)", "country": "Saudi Arabia", "sector": "Post & delivery",
     "keywords": ["splonline", "saudipost"], "arabic": ["البريد السعودي"], "typo": ["saudipost"],
     "official": ["splonline.com.sa", "spl.com.sa", "saudipost.com.sa"]},
    {"brand": "Emirates NBD", "country": "UAE", "sector": "Bank",
     "keywords": ["emiratesnbd"], "arabic": ["الإمارات دبي الوطني"], "typo": ["emiratesnbd"],
     "official": ["emiratesnbd.com", "emiratesnbd.ae", "emiratesnbd.com.eg", "emiratesnbd.com.sa"]},
    {"brand": "Al Rajhi Bank", "country": "Saudi Arabia", "sector": "Bank",
     "keywords": ["alrajhi"], "arabic": ["الراجحي"], "typo": [],
     "official": ["alrajhibank.com.sa", "alrajhibank.com", "alrajhi-capital.sa", "alrajhitakaful.com"]},
    {"brand": "Mashreq", "country": "UAE + Egypt", "sector": "Bank",
     "keywords": ["mashreq"], "arabic": [], "typo": [],
     "official": ["mashreq.com", "mashreqbank.com", "mashreqneo.com"]},
    {"brand": "Absher", "country": "Saudi Arabia", "sector": "Government",
     "keywords": ["absher"], "arabic": [], "typo": [],
     "official": ["absher.sa", "moi.gov.sa"]},
    {"brand": "Salik", "country": "UAE", "sector": "Government",
     "keywords": ["salik"], "arabic": [], "typo": [],
     "official": ["salik.ae", "salik.gov.ae"]},
    {"brand": "Ooredoo", "country": "Qatar + Gulf", "sector": "Telecom",
     "keywords": ["ooredoo"], "arabic": ["أوريدو"], "typo": [],
     "official": ["ooredoo.qa", "ooredoo.com", "ooredoo.om", "ooredoo.com.kw"]},
]

# Sector groups used to REPORT results (not used for matching). Brands are grouped by the service customers trust them
# with, because a fake website copies that service: logins and payments (banks, payment apps), bills and top-ups
# (telecom), parcel and order fees (delivery and post), fines and official accounts (government). Talabat
# ("Delivery") joins post and parcel brands: both are delivery services whose scams ask for a fee to release an order.
SECTOR_GROUP = {"Bank": "Banks", "Payments": "Payments", "Telecom": "Telecom", "Post & delivery": "Delivery & post",
                "Delivery": "Delivery & post", "Government": "Government services"}
SECTOR_ORDER = ["Banks", "Payments", "Telecom", "Delivery & post", "Government services"]

def sector_group(sector):
    return SECTOR_GROUP.get(sector, sector or "Other")

def slug(name):
    return "".join(c if c.isalnum() else "-" for c in name.lower()).strip("-").replace("--", "-")
