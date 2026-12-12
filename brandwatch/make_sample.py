# Brand Watch – sheets for the SCORE-BLIND manual review (precision and cluster quality).
#   python -m brandwatch.make_sample          -> data/labels_todo.csv and data/clusters_todo.csv
# Unit = one unique candidate (website name + brand). If there are 150 or fewer, ALL are reviewed; otherwise a random
# sample of 150 stratified by priority level, so low-priority finds are reviewed too (otherwise precision is biased up).
# The sheet is SCORE-BLIND: no priority, points, reasons, threat-intelligence status or model score; rows are shuffled.
# By default it carries standard evidence links (urlscan, VirusTotal, Google transparency report). Those can show that
# a site is already listed, so that review is NOT blind to external threat intelligence – the thesis states this.
# For an evidence-blind review run:  python -m brandwatch.make_sample 150 --evidence-blind   (screenshot link only).
# The design (stratum = priority when sampled, stratum size N_h) goes to sample_design.csv – NOT shown to reviewers –
# and measures.py weights every estimate by N_h / judged_h (stratified bootstrap intervals).
# Review WITHOUT opening the site – use the screenshot and check links. One label per row, with a short reason:
#   impersonation  evidence that the site pretends to be the brand (fake login, payment, parcel page …)
#   suspicious     strong signs (name copies the brand, no legitimate owner) but no page evidence
#   legitimate     the brand itself, a reseller/partner, or an unrelated business that shares the word
#   inactive       no page observed (no address, parked, empty) – NOT counted as impersonation
#   unknown        not enough information (left out of the precision calculation)
# Save as data/labels.csv. A second reviewer fills label2 for at least 30 rows, without seeing label.
# Clusters: for each cluster, label 'related' (the members look like one campaign) or 'unrelated' -> data/cluster_labels.csv
import sys
import pandas as pd
from .pipeline import DATA

def main(n=150, seed=42, evidence_blind=False):
    f = pd.read_csv(DATA / "flagged.csv", dtype=str, keep_default_na=False).drop_duplicates(["host", "brand"])
    Nh = f["priority"].value_counts()
    if len(f) <= n:
        s, design = f.copy(), "census"
    else:
        share = f["priority"].value_counts(normalize=True)
        s = pd.concat([g.sample(min(len(g), max(5, round(n * share[lv]))), random_state=seed)
                       for lv, g in f.groupby("priority")])
        design = "stratified"
    d = s[["host", "brand", "priority"]].rename(columns={"priority": "stratum"})
    d["N_h"] = d["stratum"].map(Nh).astype(int)
    d["n_h"] = d["stratum"].map(d["stratum"].value_counts()).astype(int)
    d["design"], d["evidence_links"], d["seed"] = design, "no" if evidence_blind else "yes", seed
    d.to_csv(DATA / "sample_design.csv", index=False)
    s = s.sample(frac=1, random_state=seed)[["host", "brand", "urlscan_uuid"]].copy()
    # the screenshot IMAGE only: urlscan's result page shows its own malicious/benign verdict, which would break blinding
    s["screenshot"] = s["urlscan_uuid"].map(lambda u: f"https://urlscan.io/screenshots/{u}.png" if u else "")
    if not evidence_blind:
        s["urlscan_search"] = "https://urlscan.io/search/#domain:" + s["host"]
        s["virustotal"] = "https://www.virustotal.com/gui/domain/" + s["host"]
        s["google_report"] = "https://transparencyreport.google.com/safe-browsing/search?url=" + s["host"]
    s = s.drop(columns="urlscan_uuid")
    s["label"], s["reason"], s["label2"] = "", "", ""
    s.to_csv(DATA / "labels_todo.csv", index=False)
    c = f[f["cluster"] != ""].groupby("cluster").agg(members=("host", lambda x: " | ".join(dict.fromkeys(x))),
                                                     brands=("brand", lambda x: ", ".join(sorted(set(x)))),
                                                     shared=("cluster_reason", "first")).reset_index()
    c["label"], c["reason"] = "", ""
    c.to_csv(DATA / "clusters_todo.csv", index=False)
    print(f"{len(s)} candidates ({design}) -> labels_todo.csv + sample_design.csv, {len(c)} clusters -> clusters_todo.csv")

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(int(args[0]) if args else 150, evidence_blind="--evidence-blind" in sys.argv)
