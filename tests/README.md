# Brand Watch tests (rules bw-3.7)

Scenario-based functional tests: they check that the code does what it was designed to do. They do NOT measure how
accurate Brand Watch is – that comes from the real study and the manual review.

**They need the FULL repository, not only the update zip.** The tab and platform tests import `app.py`, which loads
`engine_v4.joblib`, `dataset_v4.csv`, `common.py`, `features_v4.py`, `live_check.py` and `feedback.py` from the
repository root, and every test needs the packages in `requirements.txt` (e.g. `tldextract`, `dnspython`). The update
zip is a code update for that repository, not a stand-alone reproduction package.

Run from a COPY of the repository with no `brandwatch/data` folder (the tests write simulated data there):

    python tests/test_measurement_rules.py <copy> tests/results/rules.csv   # audit regressions (coverage identity,
                                                                            #   per-feed baselines, DNS, CT parser, kappa,
                                                                            #   AUC), the two-speed schedule, and the
                                                                            #   V3.4-audit checks (delayed/dropped runs,
                                                                            #   missed polls, coverage denominator,
                                                                            #   cross-feed baseline, date-only records),
                                                                            #   and the V3.5-audit checks (per-source
                                                                            #   observation times, runs delayed > 1 day,
                                                                            #   legacy runs without a time, one
                                                                            #   pre-existing rule)
    python tests/test_brandwatch_study.py  <copy> tests/results/study.csv   # simulated 5-day study, network replaced
    python -m brandwatch.measures                                           # (inside <copy>) refresh the summary
    python tests/test_brandwatch_tab.py    <copy>                           # Brand Watch tab on that simulated data
    python tests/test_matching.py          <copy>                           # matching rules, allowlist, platforms
    python tests/test_platform.py          <copy> tests/results/platform.csv  # link checker, list dashboard, live check
    python tests/test_brandcheck.py        <copy> tests/results/brandcheck.csv # on-demand brand check (Check a brand tab, 17-brand job)

What the tests replace: network sources (WhoisDS, crt.sh, the feeds, Google, urlscan) are replaced by controlled
answers. `test_measurement_rules.py` runs the REAL crt.sh parser (`sources.fetch_ct`) on recorded-style responses and
the REAL DNS classifier (`enrich.dns_check`) on a fake resolver; the study test replaces both with fixed answers.

`results/` holds the outputs of the run that produced this version, plus two build checks with full provenance
(input SHA-256, counts, rules version): `known_phishing_check.json` (brand matches on a phishing list) and, in the
`brandwatch/` folder, `allowlist_provenance.json` (the one-million-domain negative test).
