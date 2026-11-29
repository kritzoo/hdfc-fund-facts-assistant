# Disclaimer

## Exact text shown in the application

The UI displays this short disclaimer on every answer, refusal and error card:

> **Facts-only. No investment advice.**

This string is defined once in `src/answer.py` as `DISCLAIMER` and is returned by
the FastAPI backend and rendered by the React UI. It is not a decorative banner;
it describes the actual scope of the tool.

## What the assistant does and does not do

- It uses a **limited public-source knowledge base**: five approved Groww pages
  covering one AMC overview and four HDFC fund pages. Groww is a public
  information platform, **not the primary HDFC AMC disclosure source**.
- It **does not recommend** buying, selling or holding any investment, and it
  does not tell you which fund is suitable for you.
- It **does not predict or compare investment returns**. Return, performance,
  ranking and prediction questions are stopped by the safety gate before any
  model call.
- It **does not collect personal financial information**. Questions containing
  personal or account-like data are stopped and are not echoed or stored.
- Its facts can be **dated**. Each sourced answer shows the saved source
  timestamp from the scrape manifest. The information may no longer match the
  current scheme document or the issuer's primary disclosures.
- It **does not replace current primary disclosures** such as the latest HDFC
  AMC scheme information document, key information memorandum, fact sheet or
  official website. Verify any decision-relevant fact there first.
- It is an **independent educational project**. It is **not affiliated with,
  endorsed by, or operated by Groww or HDFC AMC**. The reference link shown on
  refusals (`https://investor.sebi.gov.in/`) is a public investor-education site
  and is not evidence for a fund fact.

## Practical consequence

Use this assistant only to locate and quote saved factual scheme terms with a
source link and timestamp. Do not use it as an investment recommendation, a
current official disclosure, or a substitute for professional financial advice.
