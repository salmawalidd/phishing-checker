# Brand Watch – facts about each find, collected WITHOUT opening the website:
#   dns_check()     is the name in use? own server / registrar default DNS / platform site / parked / no address;
#                   can it receive e-mail?
#   rdap_details()  registration date, registrar, registrar's abuse e-mail, name servers (public registry record)
#   urlscan_*()     OPTIONAL safe screenshot + verdict from urlscan.io (only if URLSCAN_API_KEY is set; this one does
#                   visit the page, from urlscan's servers, with visibility "unlisted")
import os, time, ipaddress
from concurrent.futures import ThreadPoolExecutor
import requests
import dns.resolver, dns.exception

UA = {"User-Agent": "brand-watch-thesis/1.0 (GIU bachelor research)"}

# Name servers of domain-parking / domain-sale services: a name pointed here is "parked", not an active website.
PARKING_NS = ("sedoparking.com", "parkingcrew.net", "bodis.com", "above.com", "dan.com", "afternic.com", "parklogic.com",
              "voodoo.com", "fabulous.com", "cashparking.com", "namefind.com", "uniregistrymarket.link", "parking.reg.ru",
              "dsredirection.com", "smartname.com", "huge-domains.com", "hugedomains.com",
              "domainmarket.com", "brandbucket.com", "atom.com")
# Registrars' own default DNS: new domains left on it often show the registrar's placeholder page, so an address
# there is weaker evidence of a real website than an address on the owner's own DNS/hosting.
REGISTRAR_DEFAULT_NS = ("registrar-servers.com", "domaincontrol.com", "dns-parking.com", "dyna-ns.net", "porkbun.com",
                        "dnsowl.com", "gname-dns.com", "spaceship.net", "name.com", "hichina.com", "share-dns.com",
                        "share-dns.net", "web4africa.net", "openprovider.nl", "namebrightdns.com")
# Shared default name servers of big registrars/hosts: millions of unrelated domains use them, so sharing them is NOT
# evidence of a common owner (used by the clustering step).
SHARED_NS = ("registrar-servers.com", "domaincontrol.com", "dns-parking.com", "hostinger.com", "dnsowl.com",
             "name.com", "dynadot.com", "porkbun.com", "googledomains.com", "nsone.net", "awsdns", "azure-dns",
             "hichina.com", "dnspod.net", "spaceship.net", "openprovider.nl", "ultradns", "gname-dns.com",
             "share-dns.com", "share-dns.net", "web4africa.net") + PARKING_NS
# Large CDN/proxy address ranges: thousands of unrelated sites share these IPs, so they are not used for clustering.
CDN_NETS = [ipaddress.ip_network(n) for n in ("104.16.0.0/12", "172.64.0.0/13", "188.114.96.0/20", "162.158.0.0/15",
                                                  "141.101.64.0/18", "108.162.192.0/18", "190.93.240.0/20",
                                                  "13.32.0.0/15", "13.224.0.0/14", "18.64.0.0/14", "151.101.0.0/16",
                                                  "199.232.0.0/16", "76.76.21.0/24", "75.2.0.0/17", "99.83.128.0/17")]

def ns_in(name, providers):
    """Is this name server run by one of the providers? (suffix match, plus a few providers with numbered names)"""
    return any(name == p or name.endswith("." + p) or (p in ("awsdns", "azure-dns", "ultradns") and p in name)
               for p in providers)

def is_cdn(ip):
    try:
        a = ipaddress.ip_address(ip)
        return any(a in n for n in CDN_NETS)
    except ValueError:
        return False

def _resolver():
    r = dns.resolver.Resolver()
    r.lifetime, r.timeout = 4.0, 2.0
    return r

def _q(r, name, rtype):
    """-> (answers, state). state: ok | nxdomain (the name does not exist – a definite answer) | noanswer (the name
    exists but has no record of this type – also definite) | error (timeout, SERVFAIL, no name server answered:
    INCONCLUSIVE). NoNameservers means the resolver could not get an answer, so it is an error, not 'no record'."""
    try:
        return [str(x).rstrip(".").lower() for x in r.resolve(name, rtype)], "ok"
    except dns.resolver.NXDOMAIN:
        return [], "nxdomain"
    except dns.resolver.NoAnswer:
        return [], "noanswer"
    except (dns.resolver.NoNameservers, dns.exception.Timeout, dns.exception.DNSException):
        return [], "error"

DEFINITE = ("ok", "nxdomain", "noanswer")

def _addresses(r, host):
    """IPv4 and IPv6 addresses of a host -> (ipv4, ipv6, state): state = has | none (both lookups answered: no address,
    or the name does not exist) | unknown (no address found and at least one lookup failed)."""
    v4, s4 = _q(r, host, "A")
    if s4 == "nxdomain":                                  # the name itself does not exist: no need to ask for AAAA
        return [], [], "none"
    v6, s6 = _q(r, host, "AAAA")
    if v4 or v6:
        return v4, v6, "has"
    return [], [], ("none" if s4 in DEFINITE and s6 in DEFINITE else "unknown")

def dns_check(host, domain, platform=""):
    """-> {dns_status, dns_check, ips, ipv6, mx, nameservers}. dns_status:
         live         resolves (IPv4 or IPv6), on the owner's own DNS
         default-dns  resolves, but only through the registrar's default DNS (may be a placeholder page)
         hosted       a site published on a hosting platform (web.app, github.io …)
         parked       pointed at a domain-parking / for-sale service
         no-dns       definitely no address: every lookup answered (no record, or the name does not exist)
         unknown      no address found and a lookup failed – inconclusive, never read as 'no-dns'
       dns_check: complete (every lookup answered) | partial (the status is known, but the name-server or mail lookup
       failed, so default-dns / parked / MX may be missed) | inconclusive (status unknown).
       ns_ok: yes | no (name-server lookup failed: 'live' then earns only +1 – own DNS not established) | n/a (platform).
       ips = IPv4 only (used for shared-server clusters, where the CDN ranges are IPv4); ipv6 kept separately."""
    r = _resolver()
    v4, v6, addr = _addresses(r, host)
    ips, ipv6 = ";".join(sorted(set(v4))), ";".join(sorted(set(v6)))
    if platform:                                    # the platform's DNS/mail say nothing about the person behind the site
        status = {"has": "hosted", "none": "no-dns", "unknown": "unknown"}[addr]
        return {"dns_status": status, "dns_check": "inconclusive" if addr == "unknown" else "complete",
                "ips": ips, "ipv6": ipv6, "mx": "no", "nameservers": "", "ns_ok": "n/a"}
    ns, st_ns = _q(r, domain, "NS")
    mx, st_mx = _q(r, domain, "MX")
    parked = any(ns_in(n, PARKING_NS) for n in ns)
    if parked:
        status = "parked"
    elif addr == "has":
        status = "default-dns" if ns and all(ns_in(n, REGISTRAR_DEFAULT_NS) for n in ns) else "live"
    elif addr == "none":
        status = "no-dns"
    else:
        status = "unknown"
    if status == "unknown":
        check = "inconclusive"
    elif st_ns in DEFINITE and st_mx in DEFINITE:
        check = "complete"
    else:
        check = "partial"
    mx_ok = any(len(m.split()) == 2 and m.split()[1] not in ("", ".") for m in mx)   # "0 ." = null MX: explicitly no e-mail
    return {"dns_status": status, "dns_check": check, "ips": ips, "ipv6": ipv6, "mx": "yes" if mx_ok else "no",
            "nameservers": ";".join(sorted(set(ns))),
            "ns_ok": "yes" if st_ns in DEFINITE else "no"}        # did the name-server lookup itself answer?

def dns_many(items, workers=16):
    """items: (host, owner, platform) tuples -> {(host, owner): result}"""
    items = list(dict.fromkeys(items))
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda p: dns_check(*p), items))
    return {(h, d): r for (h, d, _), r in zip(items, res)}

# ---------------- RDAP: the public registry record ----------------
def _vcard(entity, field):
    for item in (entity.get("vcardArray") or [None, []])[1]:
        if item and item[0] == field:
            return str(item[3])
    return ""

def rdap_details(domain, live_check):
    """Uses the platform's live_check module (IANA bootstrap + registry RDAP servers)."""
    out = {"registered": "", "registrar": "", "abuse_email": "", "rdap_status": ""}
    servers = live_check._bootstrap()
    if not servers:
        out["rdap_status"] = "directory unavailable"; return out
    try:
        ascii_dom = domain.encode("idna").decode("ascii")
    except UnicodeError:
        ascii_dom = domain
    base = servers.get(ascii_dom.rsplit(".", 1)[-1])
    if not base:
        out["rdap_status"] = "ending has no RDAP"; return out
    try:
        r = requests.get(base + "domain/" + ascii_dom, timeout=8,
                         headers={**UA, "Accept": "application/rdap+json, application/json"})
    except requests.RequestException:
        out["rdap_status"] = "no answer"; return out
    if r.status_code == 404:
        out["rdap_status"] = "not found"; return out
    if r.status_code != 200:
        out["rdap_status"] = f"error {r.status_code}"; return out
    try:
        d = r.json()
    except ValueError:
        out["rdap_status"] = "unreadable"; return out
    reg = live_check._registration_date(d)
    out["registered"] = reg.date().isoformat() if reg else ""
    for e in d.get("entities", []) or []:
        if "registrar" in (e.get("roles") or []):
            out["registrar"] = _vcard(e, "fn")
            for sub in e.get("entities", []) or []:
                if "abuse" in (sub.get("roles") or []):
                    out["abuse_email"] = _vcard(sub, "email")
    out["rdap_status"] = "ok"
    return out

def rdap_many(domains, live_check, workers=6, deadline=240):
    domains = list(dict.fromkeys(d for d in domains if d))
    out, end = {}, time.time() + deadline
    ex = ThreadPoolExecutor(workers)
    futs = {d: ex.submit(rdap_details, d, live_check) for d in domains}
    for d, f in futs.items():
        try:
            out[d] = f.result(timeout=max(0.0, end - time.time()))
        except Exception:
            out[d] = {"registered": "", "registrar": "", "abuse_email": "", "rdap_status": "not checked in time"}
    ex.shutdown(wait=False, cancel_futures=True)
    return out

# ---------------- urlscan.io (optional) ----------------
URLSCAN = "https://urlscan.io/api/v1/"

def urlscan_key():
    return os.environ.get("URLSCAN_API_KEY", "").strip()

def urlscan_submit(url):
    """-> uuid or '' (visibility 'unlisted': the result is not shown in urlscan's public feed)."""
    try:
        r = requests.post(URLSCAN + "scan/", timeout=20,
                          headers={**UA, "API-Key": urlscan_key(), "Content-Type": "application/json"},
                          json={"url": url, "visibility": "unlisted", "tags": ["brandwatch-thesis"]})
        return r.json().get("uuid", "") if r.status_code == 200 else ""
    except (requests.RequestException, ValueError):
        return ""

def urlscan_result(uuid):
    """-> {'verdict': malicious|no-verdict|pending|gone, 'score': n, 'brands': '...', 'title': '...'}"""
    try:
        r = requests.get(URLSCAN + f"result/{uuid}/", timeout=20, headers={**UA, "API-Key": urlscan_key()})
    except requests.RequestException:
        return {"verdict": "pending"}
    if r.status_code == 404:
        return {"verdict": "pending"}
    if r.status_code != 200:
        return {"verdict": "gone"}
    try:
        d = r.json()
    except ValueError:
        return {"verdict": "pending"}
    v = (d.get("verdicts") or {})
    ov = v.get("overall") or {}
    brands = [b.get("name", "") for b in ((v.get("urlscan") or {}).get("brands") or [])]
    return {"verdict": "malicious" if ov.get("malicious") else "no-verdict", "score": ov.get("score", ""),
            "brands": "; ".join(b for b in brands if b), "title": ((d.get("page") or {}).get("title") or "")[:120]}
