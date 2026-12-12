# Practitioner Scout Agent

A zero-server, zero-dependency automated scouting repository powered by **Python 3 (standard library only)** and **GitHub Actions**.

Every **Monday at 08:00 UTC** (and on manual `workflow_dispatch`), the workflow queries **OpenAlex** and **GitHub** to discover hands-on practitioners—data engineers, bioinformaticians, health architects, applied epidemiologists, and surveillance leads—building or operating a sovereign, multi-domain epidemic intelligence data harmonization and early-warning architecture:

1. **Sovereign/Federated Health Data Architectures** (Compute-to-Data, OMOP federation, EHDS, IPSN)
2. **Spatio-Temporal Indexing for Health/Environment** (Uber H3, S2, DGGS, mobility + climate + disease joins)
3. **Probabilistic or Privacy-Preserving Record Linkage** (Splink, Bloom filters, Anonlink, clinical-lab-genomic linkage)
4. **One Health or Multi-Domain Knowledge Graphs & Ontologies** (SNOMED/LOINC/ENVO alignment, dynamic graphs)
5. **Open Lakehouse & Distributed Query in Healthcare** (Apache Iceberg, Trino, Parquet, bitemporal surveillance)
6. **Applied Epidemic Intelligence & Surveillance Operations** (EIOS, multi-source early warning signal triage, delay-adjusted nowcasting, operational outbreak investigation)

Each discovered artifact is evaluated by an OpenAI-compatible Chat Completions endpoint (filtering out purely theoretical regressions on pre-cleaned CSVs), deduplicated against prior runs, paired with a tailored peer-to-peer outreach draft, and automatically committed back to `output/`.

---

## Repository Structure

```text
.
├── .github/
│   └── workflows/
│       └── practitioner_scout.yml   # Weekly Monday 08:00 UTC + manual workflow
├── output/
│   ├── .gitkeep
│   ├── index.html                   # Auto-generated interactive HTML dashboard
│   ├── scouted_practitioners.json   # Auto-generated cumulative JSON ledger
│   └── scouted_practitioners.csv    # Auto-generated spreadsheet-ready CSV
├── practitioner_scout.py            # Zero-dependency Python 3 scout agent
└── README.md
```

---

## 5-Minute Setup Guide

### 1. Push this repository to GitHub
Create a new GitHub repository (public or private) and push these files to the default branch.

### 2. Add your `GEMINI_API_KEY` secret
1. Generate a Gemini API key in **Google AI Studio** at [aistudio.google.com](https://aistudio.google.com).
2. Open your repository on GitHub and go to **Settings → Secrets and variables → Actions**.
3. Click **New repository secret**.
4. Set:
   - **Name**: `GEMINI_API_KEY`
   - **Secret**: your Google AI Studio Gemini API key.

### 3. (Optional) Customize the model or OpenAlex key
By default, `.github/workflows/practitioner_scout.yml` calls Google Gemini's OpenAI-compatible endpoint (`https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`) using `gemini-3.5-flash-lite` with batched scoring and automatic retry/backoff to fit comfortably inside Gemini free-tier rate limits. You can switch `LLM_MODEL` (e.g., to `gemini-3.8-flash` on paid tiers) in `.github/workflows/practitioner_scout.yml`.

| Name | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `GEMINI_API_KEY` | **Yes** | — | Google AI Studio API key (mapped to `OPENAI_API_KEY` in the workflow for OpenAI-compatible Bearer auth) |
| `LLM_URL` | No | `https://generativelanguage.googleapis.com/v1beta/openai/chat/completions` | Google Gemini OpenAI-compatible `/chat/completions` URL (or any OpenAI-compatible endpoint) |
| `LLM_MODEL` | No | `gemini-3.5-flash-lite` | Gemini model identifier (e.g., `gemini-3.5-flash-lite` for free-tier/high-volume runs, or `gemini-3.8-flash`) |
| `OPENALEX_API_KEY` | No | — | Free OpenAlex API key to avoid shared-IP daily quota limits on GitHub Actions runners ([OpenAlex Auth Docs](https://help.openalex.org/api/authentication/)) |
| `OPENALEX_MAILTO` | No | — | Contact email included in OpenAlex requests |

> **Note:** `GITHUB_TOKEN` is injected automatically by GitHub Actions—no manual setup required.

### 4. Trigger your first manual workflow run
1. Navigate to the **Actions** tab in your repository.
2. Select **Practitioner Scout** in the left sidebar.
3. Click **Run workflow → Run workflow**.
4. Once the run completes, inspect the newly committed `output/scouted_practitioners.json`, `output/scouted_practitioners.csv`, and `output/index.html`.

Thereafter, the workflow runs automatically every **Monday at 08:00 UTC** and commits updates with `chore(scout): update practitioner list [skip ci]` whenever new or updated candidates are found.

---

## Viewing the Interactive Dashboard

On every run, `practitioner_scout.py` generates a self-contained, single-file interactive dashboard at `output/index.html` featuring KPI summaries, real-time search, pillar filters, a **Verified Email Only** filter, sort toggles, one-click **Copy Email** / **Copy All Verified Emails** buttons (only displaying public emails that pass syntax and live DNS MX validation), **Compose** `mailto:` links, and cordial peer-to-peer outreach drafts.

- **Via GitHub Pages (recommended):**
  1. Go to **Settings → Pages** in your repository.
  2. Under **Build and deployment**, set **Source** to **GitHub Actions**.
  3. On the next workflow run (manual or scheduled), the optional `deploy-pages` job publishes `output/index.html` automatically. If Pages is not enabled yet, the workflow still succeeds cleanly (`continue-on-error: true`).
- **Locally in any browser:**
  - Pull or download the repository and double-click `output/index.html` (or open it directly via `file://...`)—all CSS and JavaScript are inlined with zero external assets or server required.

---

## Local Usage & Dry-Run Testing

No `pip install` or virtual environment is required—only Python 3.

### Dry run (verify live OpenAlex & GitHub fetching without LLM calls)
```bash
python3 practitioner_scout.py --dry-run
```

### Refresh emails, cordial drafts, and dashboard from existing JSON (no LLM calls)
```bash
python3 practitioner_scout.py --refresh-outputs
```

### Full local run
```bash
export GEMINI_API_KEY="AIza..."
# (Alternatively, export OPENAI_API_KEY="AIza...")
# Optional overrides:
# export LLM_URL="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
# export LLM_MODEL="gemini-3.5-flash-lite"
# export GITHUB_TOKEN="ghp_..."
# export OPENALEX_API_KEY="..."

python3 practitioner_scout.py
```

---

## Output Schema

Candidates scoring **`relevance_score >= 7`** are deduplicated case-insensitively by `candidate_name::affiliation`, sorted descending by `relevance_score`, enriched with DNS-verified public contact emails (from PubMed correspondence, GitHub public profiles, and ORCID public profiles), and written to `output/scouted_practitioners.json`, `output/scouted_practitioners.csv`, and `output/index.html` with the following fields:

- `candidate_name`: Practitioner's name or GitHub handle
- `affiliation`: Organization / institution (or `"Independent / Unknown"`)
- `role_type`: Practitioner archetype (`Data Engineer`, `Bioinformatician`, `Health Architect`, `Applied Epidemiologist`, or `Surveillance Lead`)
- `email`: Verified public contact email address (empty unless syntax + live DNS MX/A validation passes)
- `email_status`: Validation status (`verified_mx`, `verified_dns`, or `not_found`)
- `email_source`: Public source (`pubmed`, `github_profile`, `orcid`, or empty)
- `matched_pillars`: List of matched pillar IDs (`1`–`6`)
- `relevance_score`: Integer score (`7`–`10` in persisted output)
- `evidence_summary`: Concise technical summary of hands-on work
- `public_links`: Verified public URLs (DOI, OpenAlex, ORCID, GitHub repo/issue/profile)
- `custom_outreach_hook`: Specific technical or operational detail from their work
- `outreach_message_draft`: Cordial peer-to-peer message referencing `custom_outreach_hook`
- `source`: Origin (`openalex`, `github_issue`, or `github_repository`)
- `scouted_at` / `first_seen_utc` / `last_seen_utc`: UTC ISO-8601 tracking timestamps
