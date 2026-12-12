# Brand Watch – daily monitoring of websites that copy Egyptian and Gulf brands

Part of the bachelor thesis *Cybersecurity in Digital Marketing* (German International University, 2026).

**Every entry in `data/` is a _suspected_ brand copy found automatically, not a proven attack.** Some matches
belong to legitimate businesses (resellers, fan pages, the brand itself). Do not treat a listing here as an
accusation. Ask for a removal through the repository issues.

- `data/flagged.csv`  – one row per suspected copy, with the evidence and the reasons for its priority
- `data/reference.csv` – brand copies seen on public phishing lists. The lists are NOT used to collect or match
  candidates; they record threat-intelligence status (the "Listed" level) and serve to evaluate Brand Watch. Each
  feed's first successful download is its baseline (`baseline = yes`); an entry already in EITHER feed's baseline is
  excluded from the overall lead time and coverage (per-feed figures exclude only that feed's own baseline);
  `prev_ok_at` is the feed's previous successful download, `uncertain_reason` / `poll_gap_hours` say why a listing
  time is uncertain (see Schedule)
- `data/runs.csv`     – one row per run (full or light; actual time `run_at` and scheduled occurrence `scheduled_at`),
  including which sources were unavailable
- `data/summary.json` – the measures shown in the dashboard
- `data/observations.csv` – append-only daily history of every check during a find's 30-day monitoring window
  (status, addresses, intel status); a failed check is recorded as `obs_status = check_error`, never as "offline"
- `data/labels.csv`   – score-blind hand labels for the precision measure (added at the end of the study)

**Schedule (two speeds).** A full run once a day at 04:17 UTC (new-domain list, 30-day re-checks, urlscan) and a light
run every 6 hours in between, at 10:17, 16:17 and 22:17 UTC. Light runs collect certificate-log candidates and
reference-feed updates, enrich newly discovered candidates with DNS and registry information, run Google checks, and
refresh prioritisation; full runs additionally collect the daily new-domain list, recheck existing finds, and run the
daily urlscan step. Times are in UTC on purpose (exact 6-hour spacing all year, same dates as the UTC new-domain files);
04:17 UTC is 06:17 in Cairo in winter. Each
source is checked about as often as it changes: the new-domain list is published daily, the feeds change every few
hours, and the average phishing campaign lasts about 21 hours (Oest et al., USENIX Security 2020). Every new find and
feed entry carries the UTC time at which THAT source's answer returned (certificate search, new-domain download, feed
snapshot, Google check), not the run start; runs.csv records each source's time too. Lead time is the difference between
two such observation times, in hours (resolution: the 6 hours between runs). These are times when Brand Watch observed
something, not when a source published it.
Each schedule line passes its occurrence (e.g. `light 10:17`) and GitHub's creation time of the run, so a delayed run
still belongs to its own occurrence and date (`scheduled_at`, `queued_at`, `start_delay_min` in runs.csv). The workflow
queues up to 100 pending runs (`queue: max`); GitHub may still delay or drop scheduled events and does not strictly
guarantee their order, so the real gaps between successful feed downloads are recorded. A listing time counts as
uncertain when the feed went unobserved longer than one normal interval: a run tried it and failed (`failed_poll`), no
successful download for more than 9 hours, e.g. a dropped run (`missed_poll`), or the last good download has no
recorded time (`unknown_poll_time`, data from before v3.4). Uncertain entries are reported apart, and coverage is
covered ÷ (covered + missed). Records with a date but no time (data from before v3.4) are never given an invented time:
they are left out of the hourly measures and counted. The dashboard shows each feed's real download gaps.

**One identity rule.** A find is one website name + brand. A find covers a reference entry (coverage, lead time) only
for the same brand, when the find's name is the entry's host or a parent name of it (a find on `aramex-pay.com`
covers `login.aramex-pay.com`; a find on `a.evil.com` never covers `b.evil.com`). Exact-host coverage is reported
alongside. Pre-existing uses the same rule in lead time and coverage: a name + brand is pre-existing when a baseline
entry of that brand is that name or a name under it. The "Listed" status is site-level threat intelligence by design: the free feeds give only URLs, no brand,
so a find is "Listed" when a feed lists its website name (or a name under it), whatever brand the feed had in mind.
- `data/cluster_labels.csv` – hand review of the shared-infrastructure clusters

## Review at the end of the study
1. `python -m brandwatch.make_sample` writes `data/labels_todo.csv` (score-blind: no priority, points, reasons, intel
   status or model score), `data/sample_design.csv` (strata and sizes – not for reviewers) and `data/clusters_todo.csv`.
   The sheet carries external evidence links, so the review is not blind to external threat intelligence; add
   `--evidence-blind` for a sheet without them. Above 150 finds a stratified sample is drawn and every estimate is
   design-weighted (stratified bootstrap intervals).
2. Label each find as impersonation / suspicious / legitimate / inactive / unknown (`label2` = second reviewer) and each
   cluster as related / unrelated; save as `data/labels.csv` and `data/cluster_labels.csv`.
3. `python -m brandwatch.measures` refreshes `data/summary.json` straight away.

`allowlist.txt` holds the popular domains that match a brand rule (55 of one million; matching popular domains, not
confirmed false positives); they are never reported. `allowlist_provenance.json` records the source list, download
date, input SHA-256, counts and rules version, so the exclusion set can be rebuilt exactly. Every find records the
rules version that produced it.

**Repository visibility.** The daily workflow commits these files to the repository. If the repository is public,
anyone can read the suspected sites, their history and the registrars' public abuse contacts. The dashboard reads the
data from the repository's public raw files, so it needs a public repository; that was chosen deliberately, and only
public information (DNS, registry records, public feeds) is stored – never customer links or personal data.

**Tests** (`tests/`): the simulated 5-day study, the dashboard tab, the matching rules and the earlier platform suite,
with the outputs of the run that produced this version (`tests/results/`).

Sources: WhoisDS free newly-registered-domain list, crt.sh certificate logs, OpenPhish community feed,
Phishing.Database, Google Safe Browsing (non-commercial use), optional urlscan.io. Suspected sites are never opened
by Brand Watch itself.
