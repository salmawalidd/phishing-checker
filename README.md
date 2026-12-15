# Phishing and Brand Impersonation Checker

Protects a brand and its audience from fake links and look-alike websites.

Bachelor thesis prototype, "Cybersecurity in Digital Marketing", Business Informatics, German International University (GIU), 2026.

Rates the phishing risk of links for digital marketing teams (Arab region focuTwo branches:

**Branch 1 – Link Safety**
- **Single Link Check:** risk level (Low / Medium / High / Critical) from a stacked engine (LightGBM on 47 URL features + a character n-gram model) with SHAP reasons.
- **Bulk Link Check:** CSV/Excel upload or pasted links; summary per channel, alert list, downloadable report.
- **Live check (outside the model):** Google Safe Browsing and domain age (RDAP), shown next to the score; never changes it.

**Branch 2 – Brand Protection**
- **On-Demand Brand Scan:** enter a brand name and website; lists look-alike websites that exist today (DNS, certificate logs, registry date, Google Safe Browsing).
- **Continuous Brand Monitoring:** the field-study monitor; daily scan of newly registered websites that copy 17 Egyptian and Gulf brands (`brandwatch/`, GitHub Actions). Results are also shown by sector group: Banks, Payments, Telecom, Delivery & post, Government services.

andwatch/`, GitHub Actions).

Time-based test (newer phishing, unseen websites): F1 0.903, ROC-AUC 0.969.

Run locally: `pip install -r requirements.txt` then `python app.py` (Python 3.12).
Optional environment variables: `GSB_API_KEY`. Google Safe Browsing is used for non-commercial research only.
