# Brand Watch – shared-infrastructure clusters. Sharing a server or a registration set-up is a LEAD, not proof of one
# attacker (one attacker can also use many providers). Clusters are checked by hand (cluster_labels.csv).
#   Link A  shared server:     both were active on the same IP address (big CDN ranges excluded)
#   Link B  same set-up:       identical name servers (not a big registrar's shared default) AND same registrar
#                              AND registered within 14 days of each other
# Linked finds are merged (union-find); only groups of 2+ DIFFERENT websites become clusters (a find = website +
# brand, so one website matching two brands is still one site). The id comes from the earliest member,
# so it stays the same when new members join later.
import hashlib, datetime as dt
from .enrich import is_cdn, ns_in, SHARED_NS

WINDOW = 14

def _d(s):
    try:
        return dt.date.fromisoformat(str(s)[:10])
    except ValueError:
        return None

def build(f):
    """f: DataFrame of finds. Returns (cluster_id list, cluster_reason list) aligned with f's rows."""
    n = len(f)
    parent = list(range(n))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    reason = {}
    def union(i, j, why):
        if str(rows.at[i, "host"]) == str(rows.at[j, "host"]):
            return                      # one website matching two brands is ONE site, never a cluster with itself
        a, b = find(i), find(j)
        if a != b:
            parent[b] = a
        reason.setdefault(i, set()).add(why); reason.setdefault(j, set()).add(why)
    rows = f.reset_index(drop=True)
    by_ip, by_setup = {}, {}
    for i, r in rows.iterrows():
        if r.get("platform"):
            continue                    # platform sites share the platform's servers and DNS: no evidence of one operator
        seen_ips = str(r.get("ips_seen", "") or (r.get("ips", "") if r.get("dns_status") == "live" else ""))
        if seen_ips:                    # addresses it used while active (kept even after it goes offline)
            for ip in seen_ips.split(";"):
                if ip and not is_cdn(ip):
                    by_ip.setdefault(ip, []).append(i)
        ns = [x for x in str(r.get("nameservers", "")).split(";") if x]
        if ns and not all(ns_in(x, SHARED_NS) for x in ns) and r.get("registrar"):
            by_setup.setdefault((";".join(sorted(ns)), r["registrar"]), []).append(i)
    for ip, idx in by_ip.items():
        for j in idx[1:]:
            union(idx[0], j, f"shared server {ip}")
    for (ns, reg), idx in by_setup.items():
        idx = sorted(idx, key=lambda k: str(rows.at[k, "registered"] or rows.at[k, "first_seen"]))
        for a, b in zip(idx, idx[1:]):
            da = _d(rows.at[a, "registered"] or rows.at[a, "first_seen"])
            db = _d(rows.at[b, "registered"] or rows.at[b, "first_seen"])
            if da and db and abs((db - da).days) <= WINDOW:
                union(a, b, f"shared registration set-up: name servers + registrar ({reg})")
    cid, cwhy = [""] * n, [""] * n
    # rows are (website, brand): rows of the same website always share its cluster; a cluster needs 2+ DIFFERENT sites
    by_host = {}
    for i in range(n):
        by_host.setdefault(str(rows.at[i, "host"]), []).append(i)
    for idx in by_host.values():
        for j in idx[1:]:
            a_, b_ = find(idx[0]), find(j)
            if a_ != b_:
                parent[b_] = a_
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    for members in groups.values():
        if len({str(rows.at[k, "host"]) for k in members}) < 2:
            continue
        first = min(members, key=lambda k: (str(rows.at[k, "first_seen"]), str(rows.at[k, "host"])))
        name = "C-" + hashlib.md5(str(rows.at[first, "host"]).encode()).hexdigest()[:5].upper()
        whys = sorted({w for k in members for w in reason.get(k, ())})
        for k in members:
            cid[k], cwhy[k] = name, "; ".join(whys)
    return cid, cwhy
