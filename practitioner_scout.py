#!/usr/bin/env python3
"""Zero-server Practitioner Scout Agent.

Queries OpenAlex and GitHub for hands-on practitioners building components of a
sovereign, multi-domain epidemic intelligence data harmonization architecture,
scores each artifact via an OpenAI-compatible Chat Completions endpoint,
deduplicates and merges qualified candidates (relevance_score >= 7), and writes
results to output/scouted_practitioners.json and output/scouted_practitioners.csv.

Uses only the Python 3 standard library (zero external pip dependencies).
"""

import csv
from datetime import datetime, timezone
import html
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
OPENALEX_FROM_DATE = "2022-01-01"
OPENALEX_PER_PAGE = 15
OPENALEX_MAX_ABSTRACT_CHARS = 2500

SEARCH_CONFIGS = {
    "openalex": [
        {
            "url": OPENALEX_WORKS_URL,
            "from_publication_date": OPENALEX_FROM_DATE,
            "per_page": OPENALEX_PER_PAGE,
            "sort": "relevance_score:desc",
            "query": '("federated" AND ("OMOP" OR "Apache Iceberg" OR "Trino") AND ("surveillance" OR "genomic" OR "public health"))',
        },
        {
            "url": OPENALEX_WORKS_URL,
            "from_publication_date": OPENALEX_FROM_DATE,
            "per_page": OPENALEX_PER_PAGE,
            "sort": "relevance_score:desc",
            "query": '("probabilistic record linkage" OR "privacy-preserving record linkage") AND ("laboratory" OR "infectious disease" OR "Splink")',
        },
        {
            "url": OPENALEX_WORKS_URL,
            "from_publication_date": OPENALEX_FROM_DATE,
            "per_page": OPENALEX_PER_PAGE,
            "sort": "relevance_score:desc",
            "query": '(("knowledge graph" OR "ontology") AND ("One Health" OR "epidemic intelligence" OR "zoonotic")) OR ("H3" AND "epidemiology")',
        },
        {
            "url": OPENALEX_WORKS_URL,
            "from_publication_date": OPENALEX_FROM_DATE,
            "per_page": OPENALEX_PER_PAGE,
            "sort": "relevance_score:desc",
            "query": '(("epidemic intelligence" OR "event-based surveillance" OR "participatory surveillance" OR "wastewater-based epidemiology") AND ("early warning" OR "data integration" OR "decision support" OR "nowcasting"))',
        },
    ],
    "github": [
        {
            "kind": "issues",
            "url": "https://api.github.com/search/issues",
            "per_page": 15,
            "query": "repo:moj-analytical-services/splink (health OR clinical OR laboratory OR surveillance)",
        },
        {
            "kind": "repositories",
            "url": "https://api.github.com/search/repositories",
            "per_page": 15,
            "query": 'h3 (epidemiology OR surveillance OR "public health" OR "one health")',
        },
        {
            "kind": "repositories",
            "url": "https://api.github.com/search/repositories",
            "per_page": 15,
            "query": '("epidemic intelligence" OR "disease surveillance" OR "nowcasting") (pipeline OR dashboard OR "early warning")',
        },
    ],
}

OPENALEX_QUERIES = [cfg["query"] for cfg in SEARCH_CONFIGS["openalex"]]

GITHUB_ISSUES_URL = "https://api.github.com/search/issues"
GITHUB_REPOS_URL = "https://api.github.com/search/repositories"
GITHUB_PER_PAGE = 15
GITHUB_MAX_BODY_CHARS = 2500

GITHUB_QUERIES = [
    (cfg["kind"], cfg["url"], cfg["query"]) for cfg in SEARCH_CONFIGS["github"]
]

DEFAULT_LLM_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
DEFAULT_LLM_MODEL = "gemini-3.5-flash-lite"
DEFAULT_LLM_BATCH_SIZE = 8
DEFAULT_LLM_REQUEST_DELAY_SECONDS = 4.5
LLM_MAX_RETRIES = 4
LLM_BATCH_MAX_TEXT_CHARS = 1500

MIN_RELEVANCE_SCORE = 7
OUTPUT_DIR = "output"
OUTPUT_JSON_PATH = os.path.join(OUTPUT_DIR, "scouted_practitioners.json")
OUTPUT_CSV_PATH = os.path.join(OUTPUT_DIR, "scouted_practitioners.csv")
OUTPUT_HTML_PATH = os.path.join(OUTPUT_DIR, "index.html")

HTTP_TIMEOUT_SECONDS = 30
USER_AGENT = "PractitionerScoutAgent/1.0 (https://github.com)"

PILLARS = {
    1: "Sovereign/Federated Health Data Architectures (Compute-to-Data, OMOP federation, EHDS, IPSN)",
    2: "Spatio-Temporal Indexing for Health/Environment (Uber H3, S2, DGGS, mobility + climate + disease joins)",
    3: "Probabilistic or Privacy-Preserving Record Linkage (Splink, Bloom filters, Anonlink, clinical-lab-genomic linkage)",
    4: "One Health or Multi-Domain Knowledge Graphs & Ontologies (SNOMED/LOINC/ENVO alignment, dynamic graphs)",
    5: "Open Lakehouse & Distributed Query in Healthcare (Apache Iceberg, Trino, Parquet, bitemporal surveillance)",
    6: "Applied Epidemic Intelligence & Surveillance Operations (EIOS, multi-source early warning signal triage, delay-adjusted nowcasting, operational outbreak investigation)",
}

PILLAR_SHORT_LABELS = {
    1: "Sovereign Federation",
    2: "H3 Spatio-Temporal Spine",
    3: "Splink / PPRL Linkage",
    4: "One Health Knowledge Graphs",
    5: "Open Lakehouse (Iceberg/Trino)",
    6: "Applied Surveillance & PHI",
}

SYSTEM_PROMPT = """You are a senior public health data architecture and epidemic intelligence scout identifying hands-on practitioners (data engineers, bioinformaticians, health architects, applied epidemiologists, and surveillance leads) who build or operate components of a sovereign, multi-domain epidemic intelligence data harmonization and early-warning architecture.

Evaluate the provided technical artifact against these 6 pillars:
1. Sovereign/Federated Health Data Architectures (Compute-to-Data, OMOP federation, EHDS, IPSN)
2. Spatio-Temporal Indexing for Health/Environment (Uber H3, S2, DGGS, mobility + climate + disease joins)
3. Probabilistic or Privacy-Preserving Record Linkage (Splink, Bloom filters, Anonlink, clinical-lab-genomic linkage)
4. One Health or Multi-Domain Knowledge Graphs & Ontologies (SNOMED/LOINC/ENVO alignment, dynamic graphs)
5. Open Lakehouse & Distributed Query in Healthcare (Apache Iceberg, Trino, Parquet, bitemporal surveillance)
6. Applied Epidemic Intelligence & Surveillance Operations (EIOS, multi-source early warning signal triage, delay-adjusted nowcasting, operational outbreak investigation)

CRITICAL FILTERING RULES:
- For Pillars 1-5, prioritize concrete, hands-on engineering, systems integration, ETL/harmonization pipelines, federated query implementations, record linkage configurations, spatial indexing workflows, ontology alignment systems, and distributed lakehouse engineering.
- STRICTLY IGNORE purely theoretical regressions on pre-cleaned CSVs, standard biostatistical or clinical observational studies without data architecture/engineering substance, or generic software repositories unrelated to health/epidemiology/One Health. Assign those a relevance_score between 1 and 3.
- For Pillar 6, ONLY include applied surveillance practitioners, epidemiological informaticians, or public health intelligence leads who design or operate real-world surveillance workflows and multi-source signal triage—strictly exclude purely academic disease-burden studies or retrospective statistical papers.
- When an artifact has multiple authors, select the primary hands-on technical or operational practitioner (typically the first author or lead systems/surveillance practitioner) and include their affiliation and public links.
- Never fabricate URLs; only include public links present in the artifact payload.

Return ONLY a valid JSON object with the exact following keys:
- "candidate_name": string (full name or GitHub handle if real name is unavailable)
- "affiliation": string (institution, organization, or "Independent / Unknown")
- "role_type": string (MUST be one of: "Data Engineer" | "Bioinformatician" | "Health Architect" | "Applied Epidemiologist" | "Surveillance Lead")
- "matched_pillars": list of integers from 1 to 6 (empty list if none apply)
- "relevance_score": integer from 1 to 10 (7+ only for strong, concrete, hands-on practitioners matching at least one pillar)
- "evidence_summary": string (2-3 concise sentences describing what they actually built or operated)
- "public_links": list of strings (relevant URLs from the artifact: DOI, OpenAlex, ORCID, GitHub issue/repo/profile)
- "custom_outreach_hook": string (1 specific technical or operational detail from their work to reference in a peer-to-peer outreach message)
"""

CSV_FIELDNAMES = [
    "candidate_name",
    "affiliation",
    "role_type",
    "matched_pillars",
    "relevance_score",
    "evidence_summary",
    "public_links",
    "custom_outreach_hook",
    "outreach_message_draft",
    "source",
    "scouted_at",
    "first_seen_utc",
    "last_seen_utc",
]


# ---------------------------------------------------------------------------
# HTTP & Parsing Helpers
# ---------------------------------------------------------------------------


def http_json_request(url, headers=None, payload=None, timeout=HTTP_TIMEOUT_SECONDS):
    """Perform an HTTP GET or POST request and decode the JSON response."""
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)

    data = None
    method = "GET"
    if payload is not None:
        method = "POST"
        data = json.dumps(payload).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")

    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw)


def reconstruct_abstract(abstract_inverted_index, max_chars=OPENALEX_MAX_ABSTRACT_CHARS):
    """Reconstruct plain-text abstract from OpenAlex abstract_inverted_index."""
    if not isinstance(abstract_inverted_index, dict) or not abstract_inverted_index:
        return ""

    positioned_words = []
    for word, positions in abstract_inverted_index.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int):
                positioned_words.append((pos, word))

    if not positioned_words:
        return ""

    positioned_words.sort(key=lambda pair: pair[0])
    text = " ".join(word for _, word in positioned_words).strip()
    if len(text) > max_chars:
        return text[:max_chars].rstrip() + "..."
    return text


def dedupe_strings(values):
    """Return unique non-empty strings while preserving original order."""
    seen = set()
    result = []
    for val in values or []:
        if not isinstance(val, str):
            continue
        cleaned = val.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


# ---------------------------------------------------------------------------
# Source Fetchers
# ---------------------------------------------------------------------------


def fetch_openalex_artifacts():
    """Query OpenAlex works across configured queries and normalize artifacts."""
    api_key = os.environ.get("OPENALEX_API_KEY", "").strip()
    mailto = os.environ.get("OPENALEX_MAILTO", "").strip()

    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if mailto:
        headers["User-Agent"] = f"{USER_AGENT} (mailto:{mailto})"

    artifacts = []
    seen_work_ids = set()

    for idx, query in enumerate(OPENALEX_QUERIES, start=1):
        if idx > 1:
            # OpenAlex limits queries with >5 boolean operators to 1 req/sec.
            time.sleep(1.2)
        params = {
            "search": query,
            "filter": f"from_publication_date:{OPENALEX_FROM_DATE}",
            "per_page": OPENALEX_PER_PAGE,
            "sort": "relevance_score:desc",
        }
        if mailto:
            params["mailto"] = mailto

        url = f"{OPENALEX_WORKS_URL}?{urllib.parse.urlencode(params)}"
        try:
            data = http_json_request(url, headers=headers)
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
            hint = (
                " (Tip: set optional OPENALEX_API_KEY for a free dedicated quota)"
                if exc.code == 429
                else ""
            )
            print(
                f"[WARN] OpenAlex query #{idx} failed with HTTP {exc.code}{hint}: {err_body}",
                file=sys.stderr,
            )
            continue
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            print(f"[WARN] OpenAlex query #{idx} error: {exc}", file=sys.stderr)
            continue

        results = data.get("results") or []
        print(f"[INFO] OpenAlex query #{idx}: fetched {len(results)} works")

        for work in results:
            work_id = work.get("id") or ""
            if work_id and work_id in seen_work_ids:
                continue
            if work_id:
                seen_work_ids.add(work_id)

            authors = []
            author_links = []
            for authorship in (work.get("authorships") or [])[:3]:
                author_info = authorship.get("author") or {}
                institutions = [
                    inst.get("display_name")
                    for inst in (authorship.get("institutions") or [])
                    if isinstance(inst, dict) and inst.get("display_name")
                ]
                orcid = author_info.get("orcid") or ""
                if orcid:
                    author_links.append(orcid)
                authors.append(
                    {
                        "display_name": author_info.get("display_name") or "",
                        "orcid": orcid,
                        "institutions": dedupe_strings(institutions),
                    }
                )

            primary_loc = work.get("primary_location") or {}
            landing_page_url = primary_loc.get("landing_page_url") or ""
            doi = work.get("doi") or ""
            public_links = dedupe_strings([doi, landing_page_url, work_id] + author_links)

            abstract = reconstruct_abstract(
                work.get("abstract_inverted_index"),
                max_chars=OPENALEX_MAX_ABSTRACT_CHARS,
            )

            artifacts.append(
                {
                    "source": "openalex",
                    "artifact_id": work_id or doi or (work.get("title") or ""),
                    "query": query,
                    "title": work.get("title") or "",
                    "publication_date": work.get("publication_date") or "",
                    "doi": doi,
                    "abstract": abstract,
                    "top_authors": authors,
                    "public_links": public_links,
                }
            )

    return artifacts


def _github_search_request(endpoint_url, query, headers):
    """Execute a single GitHub Search API request."""
    params = urllib.parse.urlencode({"q": query, "per_page": GITHUB_PER_PAGE})
    url = f"{endpoint_url}?{params}"
    return http_json_request(url, headers=headers)


def fetch_github_artifacts():
    """Query GitHub issues and repositories across configured queries."""
    github_token = os.environ.get("GITHUB_TOKEN", "").strip()
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"

    artifacts = []
    seen_urls = set()

    for idx, (kind, endpoint_url, query) in enumerate(GITHUB_QUERIES, start=1):
        try:
            data = _github_search_request(endpoint_url, query, headers)
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
            print(
                f"[WARN] GitHub {kind} query #{idx} failed with HTTP {exc.code}: {err_body}",
                file=sys.stderr,
            )
            continue
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            print(f"[WARN] GitHub {kind} query #{idx} error: {exc}", file=sys.stderr)
            continue

        items = data.get("items") or []

        # GitHub's /search/repositories endpoint treats parentheses literally in
        # boolean expressions. If a parenthesized repository query returns zero
        # items, retry once with parentheses removed so matching repos are found.
        if kind == "repositories" and not items and ("(" in query or ")" in query):
            fallback_query = query.replace("(", "").replace(")", "")
            try:
                fallback_data = _github_search_request(endpoint_url, fallback_query, headers)
                items = fallback_data.get("items") or []
                print(
                    f"[INFO] GitHub {kind} query #{idx}: parenthesized query returned 0 items; "
                    f"fallback query fetched {len(items)} items"
                )
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                print(
                    f"[WARN] GitHub {kind} query #{idx} fallback error: {exc}",
                    file=sys.stderr,
                )
        else:
            print(f"[INFO] GitHub {kind} query #{idx}: fetched {len(items)} items")

        for item in items:
            html_url = item.get("html_url") or ""
            if html_url and html_url in seen_urls:
                continue
            if html_url:
                seen_urls.add(html_url)

            if kind == "issues":
                user = item.get("user") or {}
                body = (item.get("body") or "").strip()
                if len(body) > GITHUB_MAX_BODY_CHARS:
                    body = body[:GITHUB_MAX_BODY_CHARS].rstrip() + "..."
                labels = [
                    lbl.get("name")
                    for lbl in (item.get("labels") or [])
                    if isinstance(lbl, dict) and lbl.get("name")
                ]
                public_links = dedupe_strings([html_url, user.get("html_url") or ""])
                artifacts.append(
                    {
                        "source": "github_issue",
                        "artifact_id": html_url,
                        "query": query,
                        "title": item.get("title") or "",
                        "body": body,
                        "labels": labels,
                        "created_at": item.get("created_at") or "",
                        "updated_at": item.get("updated_at") or "",
                        "author": {
                            "login": user.get("login") or "",
                            "profile_url": user.get("html_url") or "",
                        },
                        "public_links": public_links,
                    }
                )
            else:
                owner = item.get("owner") or {}
                public_links = dedupe_strings(
                    [html_url, owner.get("html_url") or "", item.get("homepage") or ""]
                )
                artifacts.append(
                    {
                        "source": "github_repository",
                        "artifact_id": html_url,
                        "query": query,
                        "full_name": item.get("full_name") or "",
                        "description": item.get("description") or "",
                        "language": item.get("language") or "",
                        "topics": item.get("topics") or [],
                        "stargazers_count": item.get("stargazers_count") or 0,
                        "updated_at": item.get("updated_at") or "",
                        "owner": {
                            "login": owner.get("login") or "",
                            "type": owner.get("type") or "",
                            "profile_url": owner.get("html_url") or "",
                        },
                        "public_links": public_links,
                    }
                )

    return artifacts


# ---------------------------------------------------------------------------
# LLM Scoring & Outreach Drafting
# ---------------------------------------------------------------------------


def normalize_llm_result(raw_result, artifact):
    """Validate and normalize the JSON dictionary returned by the LLM."""
    if not isinstance(raw_result, dict):
        return None

    candidate_name = str(raw_result.get("candidate_name") or "").strip()
    affiliation = str(raw_result.get("affiliation") or "Independent / Unknown").strip()
    role_type = str(raw_result.get("role_type") or "Practitioner").strip()
    evidence_summary = str(raw_result.get("evidence_summary") or "").strip()
    custom_outreach_hook = str(raw_result.get("custom_outreach_hook") or "").strip()

    try:
        relevance_score = int(round(float(raw_result.get("relevance_score", 0))))
    except (TypeError, ValueError):
        relevance_score = 0
    relevance_score = max(0, min(10, relevance_score))

    raw_pillars = raw_result.get("matched_pillars") or []
    matched_pillars = []
    if isinstance(raw_pillars, list):
        for pillar in raw_pillars:
            try:
                p_int = int(pillar)
                if 1 <= p_int <= 6 and p_int not in matched_pillars:
                    matched_pillars.append(p_int)
            except (TypeError, ValueError):
                continue
    matched_pillars.sort()

    llm_links = raw_result.get("public_links")
    if not isinstance(llm_links, list):
        llm_links = []
    public_links = dedupe_strings(llm_links + (artifact.get("public_links") or []))

    return {
        "candidate_name": candidate_name,
        "affiliation": affiliation or "Independent / Unknown",
        "role_type": role_type or "Practitioner",
        "matched_pillars": matched_pillars,
        "relevance_score": relevance_score,
        "evidence_summary": evidence_summary,
        "public_links": public_links,
        "custom_outreach_hook": custom_outreach_hook,
        "source": artifact.get("source") or "",
    }


def _parse_retry_delay_seconds(exc, err_body, attempt):
    """Determine retry wait seconds from Retry-After header, error body, or exponential backoff."""
    if isinstance(exc, urllib.error.HTTPError) and exc.headers:
        retry_after = exc.headers.get("Retry-After")
        if retry_after:
            try:
                return max(2.0, min(65.0, float(retry_after)))
            except ValueError:
                pass

    marker = "retry in "
    lower_body = (err_body or "").lower()
    pos = lower_body.find(marker)
    if pos != -1:
        tail = lower_body[pos + len(marker) :].split("s", 1)[0].strip()
        try:
            return max(2.0, min(65.0, float(tail) + 1.0))
        except ValueError:
            pass

    return float(min(60, 8 * (2**attempt)))


def _post_llm_with_retry(llm_url, headers, payload, label, max_retries=LLM_MAX_RETRIES):
    """POST to an OpenAI-compatible endpoint with retry/backoff on 429, 5xx, and timeouts."""
    retryable_codes = {429, 500, 502, 503, 504}
    for attempt in range(max_retries + 1):
        try:
            return http_json_request(llm_url, headers=headers, payload=payload, timeout=90)
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
            if exc.code in retryable_codes and attempt < max_retries:
                wait_sec = _parse_retry_delay_seconds(exc, err_body, attempt)
                print(
                    f"[WARN] LLM HTTP {exc.code} for {label} "
                    f"(attempt {attempt + 1}/{max_retries + 1}); retrying in {wait_sec:.1f}s...",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(wait_sec)
                continue
            print(
                f"[WARN] LLM scoring failed for {label} (HTTP {exc.code}): {err_body}",
                file=sys.stderr,
                flush=True,
            )
            return None
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < max_retries:
                wait_sec = float(min(60, 8 * (2**attempt)))
                print(
                    f"[WARN] LLM network/timeout error for {label} ({exc}); "
                    f"retrying in {wait_sec:.1f}s...",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(wait_sec)
                continue
            print(f"[WARN] LLM scoring error for {label}: {exc}", file=sys.stderr, flush=True)
            return None
        except json.JSONDecodeError as exc:
            print(f"[WARN] LLM JSON decode error for {label}: {exc}", file=sys.stderr, flush=True)
            return None
    return None


def _parse_llm_json_content(content):
    """Parse JSON content returned by an LLM, stripping optional markdown code fences."""
    cleaned = (content or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            cleaned = "\n".join(lines[1:-1]).strip()
    return json.loads(cleaned)


def _compact_artifact_for_batch(artifact, batch_index):
    """Create a compact copy of an artifact with a batch_index for batched LLM evaluation."""
    item = dict(artifact)
    item["batch_index"] = batch_index
    for field in ("abstract", "body"):
        val = item.get(field)
        if isinstance(val, str) and len(val) > LLM_BATCH_MAX_TEXT_CHARS:
            item[field] = val[:LLM_BATCH_MAX_TEXT_CHARS].rstrip() + "..."
    return item


def score_artifact(artifact, api_key, llm_url, llm_model):
    """Score a single artifact using an OpenAI-compatible Chat Completions endpoint."""
    payload = {
        "model": llm_model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Evaluate this artifact and return the required JSON schema:\n\n"
                    + json.dumps(artifact, ensure_ascii=False)
                ),
            },
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    response = _post_llm_with_retry(
        llm_url,
        headers=headers,
        payload=payload,
        label=artifact.get("artifact_id") or "artifact",
    )
    if not response:
        return None
    try:
        choices = response.get("choices") or []
        if not choices:
            return None
        content = (choices[0].get("message") or {}).get("content") or ""
        parsed = _parse_llm_json_content(content)
        return normalize_llm_result(parsed, artifact)
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        print(
            f"[WARN] LLM parse error for {artifact.get('artifact_id')}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return None


def score_artifact_batch(artifacts, api_key, llm_url, llm_model, batch_label="batch"):
    """Score a batch of artifacts in a single Chat Completions call."""
    if not artifacts:
        return []
    if len(artifacts) == 1:
        single = score_artifact(artifacts[0], api_key=api_key, llm_url=llm_url, llm_model=llm_model)
        return [single] if single is not None else []

    batch_payload_items = [
        _compact_artifact_for_batch(art, idx) for idx, art in enumerate(artifacts)
    ]
    user_prompt = (
        f"Evaluate ALL {len(batch_payload_items)} artifacts below independently using the rules "
        f"and required JSON keys from the system prompt. Return a single JSON object with a "
        f'"results" array containing exactly {len(batch_payload_items)} objects, where each '
        f'object includes its integer "batch_index" (0 to {len(batch_payload_items) - 1}) plus '
        f'all required keys ("candidate_name", "affiliation", "role_type", "matched_pillars", '
        f'"relevance_score", "evidence_summary", "public_links", "custom_outreach_hook").\n\n'
        + json.dumps(batch_payload_items, ensure_ascii=False)
    )
    payload = {
        "model": llm_model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    response = _post_llm_with_retry(llm_url, headers=headers, payload=payload, label=batch_label)
    if not response:
        return []

    try:
        choices = response.get("choices") or []
        if not choices:
            return []
        content = (choices[0].get("message") or {}).get("content") or ""
        parsed = _parse_llm_json_content(content)
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        print(f"[WARN] LLM batch parse error for {batch_label}: {exc}", file=sys.stderr, flush=True)
        return []

    if isinstance(parsed, dict):
        raw_items = parsed.get("results") or parsed.get("candidates") or []
    elif isinstance(parsed, list):
        raw_items = parsed
    else:
        raw_items = []

    scored_results = []
    for pos, entry in enumerate(raw_items):
        if not isinstance(entry, dict):
            continue
        raw_idx = entry.get("batch_index", pos)
        try:
            art_idx = int(raw_idx)
        except (TypeError, ValueError):
            art_idx = pos
        if not (0 <= art_idx < len(artifacts)):
            continue
        normalized = normalize_llm_result(entry, artifacts[art_idx])
        if normalized is not None:
            scored_results.append(normalized)
    return scored_results


def build_outreach_message_draft(record):
    """Generate a tailored peer-to-peer outreach draft referencing custom_outreach_hook."""
    full_name = record.get("candidate_name", "").strip()
    name_parts = [p for p in full_name.split() if p]
    if len(name_parts) > 1 and name_parts[0].rstrip(".").lower() in {"dr", "prof", "mr", "ms", "mrs"}:
        first_name = name_parts[1]
    elif name_parts:
        first_name = name_parts[0]
    else:
        first_name = "there"

    raw_hook = record.get("custom_outreach_hook", "").strip()
    matched_pillars = [int(p) for p in (record.get("matched_pillars") or []) if str(p).isdigit()]

    if 6 in matched_pillars:
        hook_phrase = raw_hook.rstrip(".!?") or "operational epidemic intelligence and multi-source early warning"
        return (
            f"Hi {first_name}, I came across your work on {hook_phrase}. "
            f"I'm leading an initiative to build a sovereign-first epidemic intelligence platform "
            f"that fuses clinical, lab, genomic, wastewater, and environmental signals. "
            f"As someone who has worked on the operational surveillance side, would you be open "
            f"to a 20-minute peer chat on what context or uncertainty indicators make multi-source "
            f"early alerts actually trustworthy in practice?"
        )

    hook = raw_hook
    if hook and not hook.endswith((".", "!", "?")):
        hook += "."

    pillar_labels = [
        PILLARS[p].split(" (")[0]
        for p in matched_pillars
        if p in PILLARS
    ]
    focus_phrase = (
        ", ".join(pillar_labels)
        if pillar_labels
        else "multi-domain epidemic intelligence data harmonization"
    )

    lines = [
        f"Hi {first_name},",
        "",
        (
            f"I came across your recent work and was especially interested in this detail: {hook}"
            if hook
            else f"I came across your recent engineering work on {focus_phrase} and wanted to connect."
        ),
        "",
        (
            f"I'm currently collaborating with peers working on sovereign, multi-domain epidemic "
            f"intelligence data harmonization—particularly around {focus_phrase}. "
            f"Since hands-on implementation experience in this space is rare, I'd love to compare "
            f"notes on architectural trade-offs and lessons learned if you're open to a brief "
            f"20-minute peer exchange."
        ),
        "",
        "Best regards,",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Deduplication & Persistence
# ---------------------------------------------------------------------------


def make_dedup_key(candidate_name, affiliation):
    """Build case-insensitive deduplication key: candidate_name::affiliation."""
    return f"{(candidate_name or '').strip().lower()}::{(affiliation or '').strip().lower()}"


def load_existing_practitioners(json_path=OUTPUT_JSON_PATH):
    """Load previously scouted practitioners from JSON if present."""
    if not os.path.exists(json_path):
        return []
    try:
        with open(json_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            return data
        print(f"[WARN] Expected list in {json_path}; starting fresh.", file=sys.stderr)
        return []
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[WARN] Could not read existing {json_path}: {exc}", file=sys.stderr)
        return []


def merge_and_deduplicate(existing_records, new_records, run_timestamp):
    """Filter for relevance_score >= 7, deduplicate by candidate_name::affiliation, and sort."""
    merged = {}

    for rec in existing_records:
        if not isinstance(rec, dict):
            continue
        name = str(rec.get("candidate_name") or "").strip()
        affiliation = str(rec.get("affiliation") or "Independent / Unknown").strip()
        try:
            score = int(rec.get("relevance_score", 0))
        except (TypeError, ValueError):
            score = 0
        if not name or score < MIN_RELEVANCE_SCORE:
            continue

        key = make_dedup_key(name, affiliation)
        record_copy = dict(rec)
        record_copy["relevance_score"] = score
        record_copy.setdefault("outreach_message_draft", build_outreach_message_draft(record_copy))
        record_copy.setdefault("first_seen_utc", run_timestamp)
        record_copy.setdefault("last_seen_utc", run_timestamp)
        record_copy.setdefault(
            "scouted_at",
            record_copy.get("last_seen_utc") or record_copy.get("first_seen_utc") or run_timestamp,
        )
        merged[key] = record_copy

    for rec in new_records:
        if not isinstance(rec, dict):
            continue
        name = str(rec.get("candidate_name") or "").strip()
        affiliation = str(rec.get("affiliation") or "Independent / Unknown").strip()
        score = int(rec.get("relevance_score", 0))
        if not name or score < MIN_RELEVANCE_SCORE:
            continue

        key = make_dedup_key(name, affiliation)
        outreach_draft = build_outreach_message_draft(rec)

        if key in merged:
            prev = merged[key]
            combined_links = dedupe_strings(
                (prev.get("public_links") or []) + (rec.get("public_links") or [])
            )
            combined_pillars = sorted(
                set(prev.get("matched_pillars") or []) | set(rec.get("matched_pillars") or [])
            )
            if score >= int(prev.get("relevance_score", 0)):
                updated = dict(rec)
                updated["matched_pillars"] = combined_pillars
                updated["public_links"] = combined_links
                updated["outreach_message_draft"] = outreach_draft
                updated["first_seen_utc"] = prev.get("first_seen_utc", run_timestamp)
                updated["last_seen_utc"] = run_timestamp
                updated["scouted_at"] = run_timestamp
                merged[key] = updated
            else:
                prev["matched_pillars"] = combined_pillars
                prev["public_links"] = combined_links
                prev["last_seen_utc"] = run_timestamp
                prev["scouted_at"] = run_timestamp
        else:
            entry = dict(rec)
            entry["outreach_message_draft"] = outreach_draft
            entry["first_seen_utc"] = run_timestamp
            entry["last_seen_utc"] = run_timestamp
            entry["scouted_at"] = run_timestamp
            merged[key] = entry

    results = list(merged.values())
    results.sort(
        key=lambda item: (
            -int(item.get("relevance_score", 0)),
            str(item.get("candidate_name", "")).lower(),
            str(item.get("affiliation", "")).lower(),
        )
    )
    return results


def _safe_json_for_script(obj):
    """Serialize an object to JSON safe for direct embedding inside an HTML <script> tag."""
    return (
        json.dumps(obj, ensure_ascii=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def generate_html_dashboard(records, html_path=OUTPUT_HTML_PATH, updated_at_utc=None):
    """Generate a self-contained, single-file interactive HTML dashboard."""
    if not updated_at_utc:
        updated_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    os.makedirs(os.path.dirname(html_path) or ".", exist_ok=True)

    normalized_records = []
    pillar_counts = {p: 0 for p in range(1, 7)}

    for rec in records or []:
        if not isinstance(rec, dict):
            continue
        raw_pillars = rec.get("matched_pillars") or []
        if isinstance(raw_pillars, str):
            raw_pillars = [part.strip() for part in raw_pillars.split(",") if part.strip()]
        pillars = []
        for p in raw_pillars:
            try:
                p_int = int(p)
                if 1 <= p_int <= 6 and p_int not in pillars:
                    pillars.append(p_int)
            except (TypeError, ValueError):
                continue
        pillars.sort()
        for p_int in pillars:
            pillar_counts[p_int] += 1

        raw_links = rec.get("public_links")
        if isinstance(raw_links, list):
            public_links_str = " | ".join(
                str(link).strip() for link in raw_links if str(link).strip()
            )
        elif isinstance(raw_links, str):
            public_links_str = raw_links.strip()
        else:
            public_links_str = ""

        try:
            score = int(rec.get("relevance_score", 0))
        except (TypeError, ValueError):
            score = 0

        scouted_at = str(
            rec.get("scouted_at")
            or rec.get("last_seen_utc")
            or rec.get("first_seen_utc")
            or updated_at_utc
        ).strip()

        normalized_records.append(
            {
                "candidate_name": str(rec.get("candidate_name") or "").strip(),
                "affiliation": str(rec.get("affiliation") or "Independent / Unknown").strip(),
                "role_type": str(rec.get("role_type") or "Practitioner").strip(),
                "matched_pillars": pillars,
                "relevance_score": score,
                "evidence_summary": str(rec.get("evidence_summary") or "").strip(),
                "public_links": public_links_str,
                "custom_outreach_hook": str(rec.get("custom_outreach_hook") or "").strip(),
                "outreach_message_draft": str(rec.get("outreach_message_draft") or "").strip(),
                "source": str(rec.get("source") or "").strip(),
                "scouted_at": scouted_at,
            }
        )

    total_candidates = len(normalized_records)
    safe_updated_at = html.escape(updated_at_utc)
    embedded_candidates_json = _safe_json_for_script(normalized_records)
    embedded_pillars_json = _safe_json_for_script(
        {str(k): v for k, v in PILLAR_SHORT_LABELS.items()}
    )

    kpi_pillar_cards = "\n".join(
        f"""          <button type="button" class="kpi-card kpi-pillar" data-pillar="{p}" title="{html.escape(PILLARS[p])}">
            <span class="kpi-label">Pillar {p}</span>
            <span class="kpi-value">{pillar_counts[p]}</span>
            <span class="kpi-sub">{html.escape(PILLAR_SHORT_LABELS[p])}</span>
          </button>"""
        for p in range(1, 7)
    )

    filter_pills_html = "\n".join(
        f"""          <button type="button" class="filter-pill" data-pillar="{p}">
            <span class="pill-idx">{p}</span>
            <span>{html.escape(PILLAR_SHORT_LABELS[p])}</span>
            <span class="pill-count">{pillar_counts[p]}</span>
          </button>"""
        for p in range(1, 7)
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Practitioner Scout Dashboard</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --surface: #ffffff;
      --surface-subtle: #f1f5f9;
      --border: #e2e8f0;
      --border-strong: #cbd5e1;
      --text: #0f172a;
      --text-secondary: #475569;
      --text-muted: #64748b;
      --accent: #0f766e;
      --accent-soft: #ccfbf1;
      --emerald-bg: #d1fae5;
      --emerald-text: #065f46;
      --emerald-border: #6ee7b7;
      --teal-bg: #ccfbf1;
      --teal-text: #115e59;
      --teal-border: #5eead4;
      --slate-bg: #e2e8f0;
      --slate-text: #334155;
      --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.05);
      --shadow-md: 0 4px 12px rgba(15, 23, 42, 0.06);
      --radius: 12px;
      --radius-sm: 8px;
    }}

    * {{
      box-sizing: border-box;
    }}

    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
    }}

    .container {{
      max-width: 1220px;
      margin: 0 auto;
      padding: 28px 20px 64px;
    }}

    /* Header */
    .page-header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
      margin-bottom: 24px;
    }}

    .title-block h1 {{
      margin: 0 0 6px;
      font-size: 1.75rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      color: var(--text);
    }}

    .title-block p {{
      margin: 0;
      color: var(--text-secondary);
      font-size: 0.95rem;
      max-width: 680px;
    }}

    .header-meta {{
      display: flex;
      flex-direction: column;
      align-items: flex-end;
      gap: 8px;
    }}

    .timestamp-badge {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 6px 12px;
      font-size: 0.8rem;
      color: var(--text-secondary);
      box-shadow: var(--shadow-sm);
    }}

    .timestamp-dot {{
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: #10b981;
      display: inline-block;
    }}

    .export-links {{
      display: flex;
      gap: 8px;
    }}

    .export-link {{
      font-size: 0.78rem;
      font-weight: 600;
      color: var(--accent);
      text-decoration: none;
      background: var(--surface);
      border: 1px solid var(--border);
      padding: 4px 10px;
      border-radius: 6px;
      transition: background 0.15s ease, border-color 0.15s ease;
    }}

    .export-link:hover {{
      background: var(--surface-subtle);
      border-color: var(--border-strong);
    }}

    /* KPI Summary Bar */
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(7, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 24px;
    }}

    .kpi-card {{
      appearance: none;
      text-align: left;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 14px 16px;
      box-shadow: var(--shadow-sm);
      display: flex;
      flex-direction: column;
      gap: 4px;
      cursor: pointer;
      transition: transform 0.12s ease, border-color 0.15s ease, box-shadow 0.15s ease;
      font: inherit;
      color: inherit;
    }}

    .kpi-card:hover {{
      border-color: var(--accent);
      box-shadow: var(--shadow-md);
      transform: translateY(-1px);
    }}

    .kpi-card.active {{
      border-color: var(--accent);
      background: #f0fdfa;
      box-shadow: 0 0 0 2px rgba(15, 118, 110, 0.14);
    }}

    .kpi-total {{
      background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
      color: #f8fafc;
      border-color: #0f172a;
    }}

    .kpi-total .kpi-label,
    .kpi-total .kpi-sub {{
      color: #cbd5e1;
    }}

    .kpi-total:hover {{
      border-color: #0f766e;
    }}

    .kpi-total.active {{
      background: linear-gradient(135deg, #0f172a 0%, #115e59 100%);
      color: #ffffff;
      border-color: #0f766e;
    }}

    .kpi-label {{
      font-size: 0.72rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
    }}

    .kpi-value {{
      font-size: 1.65rem;
      font-weight: 800;
      line-height: 1.1;
      letter-spacing: -0.02em;
    }}

    .kpi-sub {{
      font-size: 0.76rem;
      color: var(--text-secondary);
      line-height: 1.3;
    }}

    /* Controls Bar */
    .controls-panel {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 16px;
      margin-bottom: 20px;
      box-shadow: var(--shadow-sm);
      display: flex;
      flex-direction: column;
      gap: 14px;
    }}

    .controls-top {{
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
      justify-content: space-between;
    }}

    .search-wrap {{
      position: relative;
      flex: 1 1 320px;
      min-width: 220px;
    }}

    .search-icon {{
      position: absolute;
      left: 12px;
      top: 50%;
      transform: translateY(-50%);
      color: var(--text-muted);
      pointer-events: none;
      font-size: 0.9rem;
    }}

    .search-input {{
      width: 100%;
      padding: 10px 14px 10px 36px;
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-sm);
      font-size: 0.92rem;
      color: var(--text);
      background: var(--bg);
      transition: border-color 0.15s ease, box-shadow 0.15s ease, background 0.15s ease;
    }}

    .search-input:focus {{
      outline: none;
      background: var(--surface);
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.14);
    }}

    .sort-group {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background: var(--surface-subtle);
      padding: 4px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border);
    }}

    .sort-label {{
      font-size: 0.78rem;
      font-weight: 600;
      color: var(--text-muted);
      padding: 0 6px;
    }}

    .sort-btn {{
      appearance: none;
      border: 1px solid transparent;
      background: transparent;
      color: var(--text-secondary);
      font-size: 0.82rem;
      font-weight: 600;
      padding: 6px 11px;
      border-radius: 6px;
      cursor: pointer;
      transition: background 0.15s ease, color 0.15s ease, box-shadow 0.15s ease;
    }}

    .sort-btn.active {{
      background: var(--surface);
      color: var(--text);
      border-color: var(--border);
      box-shadow: var(--shadow-sm);
    }}

    .filter-pills {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }}

    .filter-pill {{
      appearance: none;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      border: 1px solid var(--border-strong);
      background: var(--surface);
      color: var(--text-secondary);
      border-radius: 999px;
      padding: 6px 12px;
      font-size: 0.82rem;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
    }}

    .filter-pill:hover {{
      border-color: var(--accent);
      color: var(--text);
    }}

    .filter-pill.active {{
      background: var(--accent);
      border-color: var(--accent);
      color: #ffffff;
    }}

    .pill-idx {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 18px;
      height: 18px;
      border-radius: 50%;
      background: var(--surface-subtle);
      color: var(--text);
      font-size: 0.72rem;
      font-weight: 700;
    }}

    .filter-pill.active .pill-idx {{
      background: rgba(255, 255, 255, 0.22);
      color: #ffffff;
    }}

    .pill-count {{
      font-size: 0.74rem;
      opacity: 0.8;
    }}

    .results-bar {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 14px;
      font-size: 0.86rem;
      color: var(--text-secondary);
    }}

    .reset-btn {{
      appearance: none;
      background: transparent;
      border: none;
      color: var(--accent);
      font-weight: 600;
      font-size: 0.84rem;
      cursor: pointer;
      padding: 4px 8px;
      border-radius: 6px;
      display: none;
    }}

    .reset-btn:hover {{
      background: var(--accent-soft);
    }}

    /* Candidate Cards */
    .cards-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(480px, 1fr));
      gap: 16px;
    }}

    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 20px;
      box-shadow: var(--shadow-sm);
      display: flex;
      flex-direction: column;
      gap: 14px;
      transition: box-shadow 0.15s ease, border-color 0.15s ease;
    }}

    .card:hover {{
      box-shadow: var(--shadow-md);
      border-color: var(--border-strong);
    }}

    .card-header {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 12px;
    }}

    .card-identity {{
      min-width: 0;
    }}

    .card-name-row {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      margin-bottom: 4px;
    }}

    .card-name {{
      margin: 0;
      font-size: 1.12rem;
      font-weight: 700;
      color: var(--text);
      line-height: 1.3;
    }}

    .role-badge {{
      display: inline-block;
      font-size: 0.74rem;
      font-weight: 600;
      color: #1e40af;
      background: #eff6ff;
      border: 1px solid #bfdbfe;
      padding: 2px 8px;
      border-radius: 999px;
      white-space: nowrap;
    }}

    .affiliation {{
      margin: 0;
      font-size: 0.88rem;
      color: var(--text-secondary);
      font-weight: 500;
    }}

    .score-pill {{
      flex-shrink: 0;
      display: inline-flex;
      align-items: center;
      gap: 4px;
      font-size: 0.84rem;
      font-weight: 800;
      padding: 5px 11px;
      border-radius: 999px;
      border: 1px solid transparent;
      white-space: nowrap;
    }}

    .score-emerald {{
      background: var(--emerald-bg);
      color: var(--emerald-text);
      border-color: var(--emerald-border);
    }}

    .score-teal {{
      background: var(--teal-bg);
      color: var(--teal-text);
      border-color: var(--teal-border);
    }}

    .score-slate {{
      background: var(--slate-bg);
      color: var(--slate-text);
      border-color: var(--border-strong);
    }}

    .pillar-tags {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }}

    .pillar-tag {{
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-size: 0.75rem;
      font-weight: 600;
      color: #0f766e;
      background: #f0fdfa;
      border: 1px solid #99f6e4;
      padding: 3px 9px;
      border-radius: 6px;
    }}

    .evidence {{
      margin: 0;
      font-size: 0.91rem;
      color: #1e293b;
      line-height: 1.55;
    }}

    .links-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }}

    .public-link {{
      display: inline-flex;
      align-items: center;
      gap: 4px;
      font-size: 0.78rem;
      font-weight: 500;
      color: #0369a1;
      background: #f0f9ff;
      border: 1px solid #bae6fd;
      padding: 4px 9px;
      border-radius: 6px;
      text-decoration: none;
      max-width: 100%;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      transition: background 0.15s ease, border-color 0.15s ease;
    }}

    .public-link:hover {{
      background: #e0f2fe;
      border-color: #7dd3fc;
      text-decoration: underline;
    }}

    /* Outreach Box */
    .outreach-box {{
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      background: var(--bg);
      overflow: hidden;
    }}

    .outreach-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      padding: 8px 12px;
      background: var(--surface-subtle);
      border-bottom: 1px solid transparent;
    }}

    .outreach-box[open] .outreach-header {{
      border-bottom-color: var(--border);
    }}

    .outreach-summary {{
      list-style: none;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      width: 100%;
      user-select: none;
    }}

    .outreach-summary::-webkit-details-marker {{
      display: none;
    }}

    .outreach-title {{
      font-size: 0.8rem;
      font-weight: 700;
      color: var(--text-secondary);
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }}

    .outreach-caret {{
      display: inline-block;
      transition: transform 0.15s ease;
      font-size: 0.7rem;
    }}

    .outreach-box[open] .outreach-caret {{
      transform: rotate(90deg);
    }}

    .copy-btn {{
      appearance: none;
      border: 1px solid var(--border-strong);
      background: var(--surface);
      color: var(--text);
      font-size: 0.76rem;
      font-weight: 600;
      padding: 5px 10px;
      border-radius: 6px;
      cursor: pointer;
      white-space: nowrap;
      transition: all 0.15s ease;
    }}

    .copy-btn:hover {{
      border-color: var(--accent);
      color: var(--accent);
    }}

    .copy-btn.copied {{
      background: var(--emerald-bg);
      color: var(--emerald-text);
      border-color: var(--emerald-border);
    }}

    .outreach-body {{
      margin: 0;
      padding: 12px 14px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 0.81rem;
      line-height: 1.55;
      white-space: pre-wrap;
      word-break: break-word;
      color: #1e293b;
      background: var(--surface);
    }}

    .card-footer {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      font-size: 0.75rem;
      color: var(--text-muted);
      padding-top: 4px;
      border-top: 1px solid var(--surface-subtle);
    }}

    .empty-state {{
      grid-column: 1 / -1;
      text-align: center;
      padding: 56px 24px;
      background: var(--surface);
      border: 1px dashed var(--border-strong);
      border-radius: var(--radius);
      color: var(--text-secondary);
    }}

    .empty-state h2 {{
      margin: 0 0 8px;
      font-size: 1.15rem;
      color: var(--text);
    }}

    .empty-state p {{
      margin: 0;
      font-size: 0.9rem;
    }}

    @media (max-width: 1120px) {{
      .kpi-grid {{
        grid-template-columns: repeat(4, minmax(0, 1fr));
      }}
    }}

    @media (max-width: 640px) {{
      .kpi-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}
      .cards-grid {{
        grid-template-columns: 1fr;
      }}
      .header-meta {{
        align-items: flex-start;
      }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <header class="page-header">
      <div class="title-block">
        <h1>Practitioner Scout Dashboard</h1>
        <p>Hands-on data engineers, bioinformaticians, health architects, applied epidemiologists, and surveillance leads building or operating sovereign, multi-domain epidemic intelligence systems.</p>
      </div>
      <div class="header-meta">
        <div class="timestamp-badge">
          <span class="timestamp-dot" aria-hidden="true"></span>
          <span>Last updated: <strong>{safe_updated_at}</strong></span>
        </div>
        <div class="export-links">
          <a class="export-link" href="scouted_practitioners.json">JSON</a>
          <a class="export-link" href="scouted_practitioners.csv">CSV</a>
        </div>
      </div>
    </header>

    <section class="kpi-grid" aria-label="Candidate KPI Summary">
      <button type="button" class="kpi-card kpi-total active" data-pillar="all">
        <span class="kpi-label">Total Qualified</span>
        <span class="kpi-value">{total_candidates}</span>
        <span class="kpi-sub">Score &ge; {MIN_RELEVANCE_SCORE} candidates</span>
      </button>
{kpi_pillar_cards}
    </section>

    <section class="controls-panel" aria-label="Search and filter controls">
      <div class="controls-top">
        <div class="search-wrap">
          <span class="search-icon" aria-hidden="true">&#128269;</span>
          <input
            id="searchInput"
            class="search-input"
            type="search"
            placeholder="Search by name, affiliation, role, or technical evidence..."
            aria-label="Search practitioners"
          />
        </div>
        <div class="sort-group" role="group" aria-label="Sort candidates">
          <span class="sort-label">Sort:</span>
          <button type="button" class="sort-btn active" data-sort="score">Relevance Score</button>
          <button type="button" class="sort-btn" data-sort="newest">Scouted Date</button>
        </div>
      </div>

      <div class="filter-pills" role="group" aria-label="Filter by architectural pillar">
        <button type="button" class="filter-pill active" data-pillar="all">
          <span>All Pillars</span>
          <span class="pill-count">{total_candidates}</span>
        </button>
{filter_pills_html}
      </div>
    </section>

    <div class="results-bar">
      <span id="resultsCount">Showing {total_candidates} of {total_candidates} practitioners</span>
      <button type="button" id="resetFiltersBtn" class="reset-btn">Reset filters</button>
    </div>

    <main id="cardsGrid" class="cards-grid" aria-live="polite"></main>
  </div>

  <script>
    (function () {{
      "use strict";

      const CANDIDATES = {embedded_candidates_json};
      const PILLAR_LABELS = {embedded_pillars_json};

      const state = {{
        search: "",
        pillar: "all",
        sort: "score"
      }};

      const searchInput = document.getElementById("searchInput");
      const cardsGrid = document.getElementById("cardsGrid");
      const resultsCount = document.getElementById("resultsCount");
      const resetFiltersBtn = document.getElementById("resetFiltersBtn");
      const filterPills = Array.from(document.querySelectorAll(".filter-pill"));
      const kpiCards = Array.from(document.querySelectorAll(".kpi-card"));
      const sortButtons = Array.from(document.querySelectorAll(".sort-btn"));

      function escapeHtml(value) {{
        return String(value == null ? "" : value)
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;")
          .replace(/'/g, "&#39;");
      }}

      function parsePublicLinks(rawLinks) {{
        const list = Array.isArray(rawLinks)
          ? rawLinks.flatMap((entry) => String(entry || "").split(" | "))
          : String(rawLinks || "").split(" | ");
        const seen = new Set();
        const links = [];
        for (const item of list) {{
          const trimmed = item.trim();
          if (!trimmed || !/^https?:\\/\\//i.test(trimmed) || seen.has(trimmed)) {{
            continue;
          }}
          seen.add(trimmed);
          links.push(trimmed);
        }}
        return links;
      }}

      function formatLinkLabel(url) {{
        try {{
          const parsed = new URL(url);
          const host = parsed.hostname.replace(/^www\\./, "");
          const path = parsed.pathname && parsed.pathname !== "/" ? parsed.pathname : "";
          const label = host + path;
          return label.length > 48 ? label.slice(0, 45) + "..." : label;
        }} catch (_) {{
          return url.length > 48 ? url.slice(0, 45) + "..." : url;
        }}
      }}

      function formatSource(source) {{
        if (source === "openalex") return "OpenAlex";
        if (source === "github_issue") return "GitHub Issue";
        if (source === "github_repository") return "GitHub Repository";
        return source || "Scouted";
      }}

      function formatDate(isoStr) {{
        if (!isoStr) return "Unknown date";
        const parsed = Date.parse(isoStr);
        if (Number.isNaN(parsed)) return isoStr;
        return new Date(parsed).toISOString().slice(0, 10) + " UTC";
      }}

      function scoreClass(score) {{
        if (score >= 9) return "score-emerald";
        if (score >= 7) return "score-teal";
        return "score-slate";
      }}

      function copyToClipboard(text, buttonEl) {{
        const finish = () => {{
          const original = buttonEl.getAttribute("data-original-label") || "Copy Outreach Draft";
          buttonEl.textContent = "Copied!";
          buttonEl.classList.add("copied");
          window.setTimeout(() => {{
            buttonEl.textContent = original;
            buttonEl.classList.remove("copied");
          }}, 1800);
        }};

        if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {{
          navigator.clipboard.writeText(text).then(finish).catch(() => {{
            fallbackCopy(text, finish);
          }});
        }} else {{
          fallbackCopy(text, finish);
        }}
      }}

      function fallbackCopy(text, onSuccess) {{
        const area = document.createElement("textarea");
        area.value = text;
        area.setAttribute("readonly", "");
        area.style.position = "fixed";
        area.style.opacity = "0";
        document.body.appendChild(area);
        area.select();
        try {{
          document.execCommand("copy");
          onSuccess();
        }} finally {{
          document.body.removeChild(area);
        }}
      }}

      function syncActiveControls() {{
        filterPills.forEach((pill) => {{
          pill.classList.toggle("active", pill.getAttribute("data-pillar") === state.pillar);
        }});
        kpiCards.forEach((card) => {{
          card.classList.toggle("active", card.getAttribute("data-pillar") === state.pillar);
        }});
        sortButtons.forEach((btn) => {{
          btn.classList.toggle("active", btn.getAttribute("data-sort") === state.sort);
        }});
        const isFiltered = state.search.trim().length > 0 || state.pillar !== "all";
        resetFiltersBtn.style.display = isFiltered ? "inline-block" : "none";
      }}

      function getFilteredCandidates() {{
        const query = state.search.trim().toLowerCase();
        const pillarFilter = state.pillar === "all" ? null : Number(state.pillar);

        const indexed = CANDIDATES.map((candidate, idx) => ({{ candidate, idx }}));
        const filtered = indexed.filter(({{ candidate }}) => {{
          if (pillarFilter !== null) {{
            const pillars = Array.isArray(candidate.matched_pillars) ? candidate.matched_pillars : [];
            if (!pillars.includes(pillarFilter)) return false;
          }}
          if (query) {{
            const haystack = [
              candidate.candidate_name,
              candidate.affiliation,
              candidate.role_type,
              candidate.evidence_summary
            ]
              .map((v) => String(v || "").toLowerCase())
              .join(" ");
            if (!haystack.includes(query)) return false;
          }}
          return true;
        }});

        filtered.sort((a, b) => {{
          if (state.sort === "newest") {{
            const timeA = Date.parse(a.candidate.scouted_at || "") || 0;
            const timeB = Date.parse(b.candidate.scouted_at || "") || 0;
            if (timeB !== timeA) return timeB - timeA;
          }}
          const scoreDiff = Number(b.candidate.relevance_score || 0) - Number(a.candidate.relevance_score || 0);
          if (scoreDiff !== 0) return scoreDiff;
          return String(a.candidate.candidate_name || "").localeCompare(String(b.candidate.candidate_name || ""));
        }});

        return filtered;
      }}

      function renderCard(candidate, idx) {{
        const score = Number(candidate.relevance_score || 0);
        const pillars = Array.isArray(candidate.matched_pillars) ? candidate.matched_pillars : [];
        const links = parsePublicLinks(candidate.public_links);

        const pillarTagsHtml = pillars
          .map((p) => {{
            const label = PILLAR_LABELS[String(p)] || ("Pillar " + p);
            return '<span class="pillar-tag"><strong>' + escapeHtml(p) + '</strong> ' + escapeHtml(label) + '</span>';
          }})
          .join("");

        const linksHtml = links
          .map((url) => {{
            return (
              '<a class="public-link" href="' +
              escapeHtml(url) +
              '" target="_blank" rel="noopener noreferrer" title="' +
              escapeHtml(url) +
              '">' +
              escapeHtml(formatLinkLabel(url)) +
              ' &#8599;</a>'
            );
          }})
          .join("");

        const draft = String(candidate.outreach_message_draft || "").trim();
        const outreachHtml = draft
          ? '<details class="outreach-box">' +
              '<summary class="outreach-header outreach-summary">' +
                '<span class="outreach-title"><span class="outreach-caret">&#9654;</span> Outreach Message Draft</span>' +
                '<button type="button" class="copy-btn" data-copy-idx="' + idx + '" data-original-label="Copy Outreach Draft">Copy Outreach Draft</button>' +
              '</summary>' +
              '<pre class="outreach-body">' + escapeHtml(draft) + '</pre>' +
            '</details>'
          : "";

        return (
          '<article class="card">' +
            '<div class="card-header">' +
              '<div class="card-identity">' +
                '<div class="card-name-row">' +
                  '<h2 class="card-name">' + escapeHtml(candidate.candidate_name || "Unknown Practitioner") + '</h2>' +
                  '<span class="role-badge">' + escapeHtml(candidate.role_type || "Practitioner") + '</span>' +
                '</div>' +
                '<p class="affiliation">' + escapeHtml(candidate.affiliation || "Independent / Unknown") + '</p>' +
              '</div>' +
              '<span class="score-pill ' + scoreClass(score) + '" title="Relevance Score">' + escapeHtml(score) + ' / 10</span>' +
            '</div>' +
            (pillarTagsHtml ? '<div class="pillar-tags">' + pillarTagsHtml + '</div>' : "") +
            '<p class="evidence">' + escapeHtml(candidate.evidence_summary || "No evidence summary available.") + '</p>' +
            (linksHtml ? '<div class="links-row">' + linksHtml + '</div>' : "") +
            outreachHtml +
            '<div class="card-footer">' +
              '<span>Source: ' + escapeHtml(formatSource(candidate.source)) + '</span>' +
              '<span>Scouted: ' + escapeHtml(formatDate(candidate.scouted_at)) + '</span>' +
            '</div>' +
          '</article>'
        );
      }}

      function render() {{
        syncActiveControls();
        const items = getFilteredCandidates();
        const total = CANDIDATES.length;
        resultsCount.textContent = "Showing " + items.length + " of " + total + " practitioner" + (total === 1 ? "" : "s");

        if (total === 0) {{
          cardsGrid.innerHTML =
            '<div class="empty-state">' +
              '<h2>No qualified practitioners scouted yet</h2>' +
              '<p>Run the Practitioner Scout workflow to populate this dashboard with candidates scoring &ge; {MIN_RELEVANCE_SCORE}.</p>' +
            '</div>';
          return;
        }}

        if (items.length === 0) {{
          cardsGrid.innerHTML =
            '<div class="empty-state">' +
              '<h2>No practitioners match your current filters</h2>' +
              '<p>Try clearing your search query or selecting a different architectural pillar.</p>' +
            '</div>';
          return;
        }}

        cardsGrid.innerHTML = items.map(({{ candidate, idx }}) => renderCard(candidate, idx)).join("");
      }}

      searchInput.addEventListener("input", (event) => {{
        state.search = event.target.value || "";
        render();
      }});

      function handlePillarSelect(pillarValue) {{
        state.pillar = state.pillar === pillarValue && pillarValue !== "all" ? "all" : pillarValue;
        render();
      }}

      filterPills.forEach((pill) => {{
        pill.addEventListener("click", () => handlePillarSelect(pill.getAttribute("data-pillar")));
      }});

      kpiCards.forEach((card) => {{
        card.addEventListener("click", () => handlePillarSelect(card.getAttribute("data-pillar")));
      }});

      sortButtons.forEach((btn) => {{
        btn.addEventListener("click", () => {{
          state.sort = btn.getAttribute("data-sort") || "score";
          render();
        }});
      }});

      resetFiltersBtn.addEventListener("click", () => {{
        state.search = "";
        state.pillar = "all";
        searchInput.value = "";
        render();
      }});

      cardsGrid.addEventListener("click", (event) => {{
        const copyBtn = event.target.closest("[data-copy-idx]");
        if (!copyBtn) return;
        event.preventDefault();
        event.stopPropagation();
        const idx = Number(copyBtn.getAttribute("data-copy-idx"));
        const candidate = CANDIDATES[idx];
        if (candidate && candidate.outreach_message_draft) {{
          copyToClipboard(candidate.outreach_message_draft, copyBtn);
        }}
      }});

      render();
    }})();
  </script>
</body>
</html>
"""

    with open(html_path, "w", encoding="utf-8") as fh:
        fh.write(html_doc)


def save_outputs(
    records,
    json_path=OUTPUT_JSON_PATH,
    csv_path=OUTPUT_CSV_PATH,
    html_path=OUTPUT_HTML_PATH,
    updated_at_utc=None,
):
    """Write scouted practitioners to JSON, CSV, and interactive HTML dashboard."""
    os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            row = dict(rec)
            raw_pillars = rec.get("matched_pillars") or []
            row["matched_pillars"] = (
                ",".join(str(p) for p in raw_pillars)
                if isinstance(raw_pillars, list)
                else str(raw_pillars)
            )
            raw_links = rec.get("public_links") or []
            row["public_links"] = (
                " | ".join(str(link) for link in raw_links)
                if isinstance(raw_links, list)
                else str(raw_links)
            )
            writer.writerow(row)

    generate_html_dashboard(records, html_path=html_path, updated_at_utc=updated_at_utc)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main():
    dry_run = "--dry-run" in sys.argv[1:]
    run_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[INFO] Starting Practitioner Scout run at {run_timestamp} (dry_run={dry_run})")

    openalex_artifacts = fetch_openalex_artifacts()
    github_artifacts = fetch_github_artifacts()
    all_artifacts = openalex_artifacts + github_artifacts

    print(
        f"[INFO] Total artifacts collected: {len(all_artifacts)} "
        f"(OpenAlex={len(openalex_artifacts)}, GitHub={len(github_artifacts)})"
    )

    if dry_run:
        sample = {
            "openalex_count": len(openalex_artifacts),
            "github_count": len(github_artifacts),
            "sample_openalex": openalex_artifacts[:2],
            "sample_github": github_artifacts[:2],
        }
        print(json.dumps(sample, indent=2, ensure_ascii=False))
        return 0

    api_key = (
        os.environ.get("OPENAI_API_KEY", "").strip()
        or os.environ.get("GEMINI_API_KEY", "").strip()
    )
    if not api_key:
        print(
            "[ERROR] GEMINI_API_KEY (or OPENAI_API_KEY) environment variable is required to score artifacts. "
            "Pass --dry-run to test OpenAlex and GitHub fetching without calling an LLM.",
            file=sys.stderr,
        )
        return 1

    llm_url = os.environ.get("LLM_URL", "").strip() or DEFAULT_LLM_URL
    llm_model = os.environ.get("LLM_MODEL", "").strip() or DEFAULT_LLM_MODEL
    try:
        batch_size = max(1, int(os.environ.get("LLM_BATCH_SIZE", str(DEFAULT_LLM_BATCH_SIZE))))
    except ValueError:
        batch_size = DEFAULT_LLM_BATCH_SIZE
    try:
        request_delay = max(
            0.0,
            float(
                os.environ.get(
                    "LLM_REQUEST_DELAY_SECONDS", str(DEFAULT_LLM_REQUEST_DELAY_SECONDS)
                )
            ),
        )
    except ValueError:
        request_delay = DEFAULT_LLM_REQUEST_DELAY_SECONDS

    batches = [
        all_artifacts[i : i + batch_size] for i in range(0, len(all_artifacts), batch_size)
    ]
    print(
        f"[INFO] Scoring {len(all_artifacts)} artifacts in {len(batches)} batches "
        f"(batch_size={batch_size}, delay={request_delay}s) via {llm_url} (model={llm_model})",
        flush=True,
    )

    scored = []
    processed = 0
    for batch_idx, batch in enumerate(batches, start=1):
        if batch_idx > 1 and request_delay > 0:
            time.sleep(request_delay)
        batch_label = f"batch {batch_idx}/{len(batches)}"
        batch_results = score_artifact_batch(
            batch,
            api_key=api_key,
            llm_url=llm_url,
            llm_model=llm_model,
            batch_label=batch_label,
        )
        for result in batch_results:
            processed += 1
            score = result.get("relevance_score", 0)
            name = result.get("candidate_name", "<unnamed>")
            pillars = result.get("matched_pillars", [])
            print(
                f"[INFO] [{batch_label} | #{processed}] {name} -> score={score}, pillars={pillars}",
                flush=True,
            )
            if score >= MIN_RELEVANCE_SCORE:
                scored.append(result)

    existing = load_existing_practitioners(OUTPUT_JSON_PATH)
    final_records = merge_and_deduplicate(existing, scored, run_timestamp=run_timestamp)
    save_outputs(
        final_records,
        json_path=OUTPUT_JSON_PATH,
        csv_path=OUTPUT_CSV_PATH,
        html_path=OUTPUT_HTML_PATH,
        updated_at_utc=run_timestamp,
    )

    print(
        f"[INFO] Saved {len(final_records)} qualified practitioners "
        f"(newly qualified this run: {len(scored)}) to {OUTPUT_JSON_PATH}, "
        f"{OUTPUT_CSV_PATH}, and {OUTPUT_HTML_PATH}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
