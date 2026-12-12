#!/usr/bin/env python3
"""Zero-server Practitioner Scout Agent.

Queries OpenAlex and GitHub for hands-on practitioners building components of a
sovereign, multi-domain epidemic intelligence data harmonization architecture,
scores each artifact via an OpenAI-compatible Chat Completions endpoint,
deduplicates and merges qualified candidates (relevance_score >= 7), and writes
results to output/scouted_practitioners.json and output/scouted_practitioners.csv.

Uses only the Python 3 standard library (zero external pip dependencies).
"""

import concurrent.futures
import csv
from datetime import datetime, timezone
import html
import json
import os
import re
import socket
import struct
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET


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
- "custom_outreach_hook": string (1 concise, concrete topic phrase describing their technical or operational contribution—not a question—e.g. "translating Splink into DuckDB-backed R pipelines" or "operating delay-adjusted wastewater early-warning triage")
"""

CSV_FIELDNAMES = [
    "candidate_name",
    "affiliation",
    "role_type",
    "email",
    "email_status",
    "email_source",
    "matched_pillars",
    "relevance_score",
    "evidence_summary",
    "public_links",
    "artifact_title",
    "artifact_url",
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

    artifact_title = str(
        artifact.get("title") or artifact.get("full_name") or ""
    ).strip()
    artifact_url = str(
        artifact.get("doi") or artifact.get("artifact_id") or (public_links[0] if public_links else "")
    ).strip()

    return {
        "candidate_name": candidate_name,
        "affiliation": affiliation or "Independent / Unknown",
        "role_type": role_type or "Practitioner",
        "matched_pillars": matched_pillars,
        "relevance_score": relevance_score,
        "evidence_summary": evidence_summary,
        "public_links": public_links,
        "artifact_title": artifact_title,
        "artifact_url": artifact_url,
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


# ---------------------------------------------------------------------------
# Public Email Discovery & DNS MX Verification
# ---------------------------------------------------------------------------

EMAIL_STRICT_RE = re.compile(
    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]{1,64}@"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+$"
)
EMAIL_EXTRACT_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

BLOCKED_EMAIL_DOMAINS = {
    "example.com",
    "example.org",
    "example.net",
    "localhost",
    "invalid",
    "test.com",
    "users.noreply.github.com",
    "noreply.github.com",
}
BLOCKED_LOCAL_SUBSTRINGS = ("noreply", "no-reply", "donotreply", "do-not-reply", "mailer-daemon")

_DNS_MX_CACHE = {}


def _strip_accents(text):
    """Fold Unicode accents to ASCII for reliable author name comparison."""
    normalized = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def _author_name_matches(candidate_name, other_name):
    """Return True if two author names plausibly refer to the same person."""
    titles = {"dr", "prof", "mr", "ms", "mrs"}
    c_tokens = [
        t
        for t in re.split(r"[\s\-.,]+", _strip_accents(candidate_name).lower())
        if t and t not in titles
    ]
    o_tokens = [
        t
        for t in re.split(r"[\s\-.,]+", _strip_accents(other_name).lower())
        if t and t not in titles
    ]
    if len(c_tokens) < 2 or len(o_tokens) < 2:
        return False
    if c_tokens[-1] != o_tokens[-1]:
        return False
    c_given = c_tokens[:-1]
    o_given = o_tokens[:-1]
    if c_given[0][0] == o_given[0][0]:
        return True
    # Handle middle-name-first variants (e.g. "C. Jason McKnight" vs "Jason McKnight")
    return any(g1[0] == g2[0] for g1 in c_given for g2 in o_given)


def _get_dns_nameservers():
    """Collect IPv4 DNS resolver addresses from /etc/resolv.conf with public fallbacks."""
    servers = []
    try:
        with open("/etc/resolv.conf", "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line.startswith("nameserver "):
                    ip = line.split()[1].strip()
                    if re.match(r"^\d+\.\d+\.\d+\.\d+$", ip) and ip not in servers:
                        servers.append(ip)
    except OSError:
        pass
    for fallback in ("1.1.1.1", "8.8.8.8"):
        if fallback not in servers:
            servers.append(fallback)
    return servers


def _decode_dns_name(data, offset, depth=0):
    """Decode an RFC 1035 domain name (supporting compression pointers) from a DNS packet."""
    if depth > 10:
        return "", offset
    labels = []
    jumped = False
    original_offset = offset
    length = len(data)
    while offset < length:
        byte = data[offset]
        if byte == 0:
            offset += 1
            break
        if (byte & 0xC0) == 0xC0:
            if offset + 1 >= length:
                break
            pointer = ((byte & 0x3F) << 8) | data[offset + 1]
            if not jumped:
                original_offset = offset + 2
                jumped = True
            sub_name, _ = _decode_dns_name(data, pointer, depth + 1)
            if sub_name:
                labels.append(sub_name)
            break
        offset += 1
        end = offset + byte
        if end > length:
            break
        labels.append(data[offset:end].decode("ascii", errors="ignore"))
        offset = end
    return ".".join(lbl for lbl in labels if lbl), (original_offset if jumped else offset)


def _query_dns_mx(domain, timeout=4.0):
    """Query DNS MX records via pure-Python stdlib UDP socket.

    Returns:
      - list[str]: non-empty list of MX hostnames when valid MX records exist
      - []: when no MX records exist (caller may check RFC 5321 A/AAAA fallback)
      - None: when the domain explicitly advertises RFC 7505 Null MX (0 .) or NXDOMAIN
    """
    try:
        labels = [part.encode("idna") for part in domain.strip(".").split(".") if part]
    except UnicodeError:
        return None
    if not labels:
        return None

    txid = os.getpid() & 0xFFFF
    header = struct.pack("!HHHHHH", txid, 0x0100, 1, 0, 0, 0)
    qname = b"".join(bytes([len(lbl)]) + lbl for lbl in labels) + b"\x00"
    packet = header + qname + struct.pack("!HH", 15, 1)  # QTYPE=MX (15), QCLASS=IN (1)

    for nameserver in _get_dns_nameservers():
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(timeout)
        try:
            sock.sendto(packet, (nameserver, 53))
            data, _ = sock.recvfrom(4096)
        except OSError:
            continue
        finally:
            sock.close()

        if len(data) < 12:
            continue
        _, flags, qdcount, ancount, _, _ = struct.unpack("!HHHHHH", data[:12])
        rcode = flags & 0x000F
        if rcode == 3:  # NXDOMAIN
            return None
        if rcode != 0:
            continue

        offset = 12
        for _ in range(qdcount):
            _, offset = _decode_dns_name(data, offset)
            offset += 4  # QTYPE + QCLASS

        mx_hosts = []
        null_mx = False
        for _ in range(ancount):
            if offset >= len(data):
                break
            _, offset = _decode_dns_name(data, offset)
            if offset + 10 > len(data):
                break
            rtype, _, _, rdlength = struct.unpack("!HHIH", data[offset : offset + 10])
            offset += 10
            rdata_end = offset + rdlength
            if rtype == 15 and rdlength >= 3 and rdata_end <= len(data):
                exchange, _ = _decode_dns_name(data, offset + 2)
                exchange = exchange.strip(".").lower()
                if not exchange:
                    null_mx = True
                else:
                    mx_hosts.append(exchange)
            offset = rdata_end

        if mx_hosts:
            return mx_hosts
        if null_mx:
            return None
        return []
    return []


def _check_domain_mail_capability(domain):
    """Verify domain can receive email via DNS MX (with RFC 5321 A/AAAA fallback)."""
    domain = domain.lower().strip(".")
    if domain in _DNS_MX_CACHE:
        return _DNS_MX_CACHE[domain]

    mx_hosts = _query_dns_mx(domain)
    if mx_hosts is None:
        _DNS_MX_CACHE[domain] = "invalid_dns"
        return "invalid_dns"

    if mx_hosts:
        for host in mx_hosts:
            try:
                if socket.getaddrinfo(host, None):
                    _DNS_MX_CACHE[domain] = "verified_mx"
                    return "verified_mx"
            except OSError:
                continue
        _DNS_MX_CACHE[domain] = "invalid_mx"
        return "invalid_mx"

    # RFC 5321 section 5.1 implicit MX fallback: domain A/AAAA record
    try:
        if socket.getaddrinfo(domain, None):
            _DNS_MX_CACHE[domain] = "verified_dns"
            return "verified_dns"
    except OSError:
        pass

    _DNS_MX_CACHE[domain] = "invalid_dns"
    return "invalid_dns"


def validate_email_address(raw_email):
    """Validate syntax, hygiene, and live DNS MX reachability before sharing an email.

    Returns (cleaned_email, status) where status starts with "verified_" only if valid.
    """
    if not isinstance(raw_email, str):
        return "", "invalid_syntax"

    cleaned = raw_email.strip().strip("<>()[]\"',;:.").lower()
    if not cleaned or len(cleaned) > 254 or ".." in cleaned:
        return "", "invalid_syntax"
    if not EMAIL_STRICT_RE.match(cleaned):
        return "", "invalid_syntax"

    local_part, domain = cleaned.rsplit("@", 1)
    if local_part.startswith(".") or local_part.endswith("."):
        return "", "invalid_syntax"
    if any(bad in local_part for bad in BLOCKED_LOCAL_SUBSTRINGS):
        return "", "blocked_noreply"
    if domain in BLOCKED_EMAIL_DOMAINS or domain.endswith(".invalid") or domain.endswith(".local"):
        return "", "blocked_domain"
    tld = domain.rsplit(".", 1)[-1]
    if len(tld) < 2 or not tld.isalpha():
        return "", "invalid_tld"

    dns_status = _check_domain_mail_capability(domain)
    if dns_status.startswith("verified_"):
        return cleaned, dns_status
    return "", dns_status


def _lookup_pubmed_emails(records):
    """Batch-query PubMed E-utilities for DOIs and extract name-matched author emails."""
    doi_to_indices = {}
    for idx, rec in enumerate(records):
        if rec.get("email"):
            continue
        links = rec.get("public_links") or []
        if isinstance(links, str):
            links = [part.strip() for part in links.split(" | ") if part.strip()]
        for link in links:
            if "doi.org/" in link:
                doi = link.split("doi.org/", 1)[-1].strip().lower()
                if doi:
                    doi_to_indices.setdefault(doi, []).append(idx)

    if not doi_to_indices:
        return {}

    dois = list(doi_to_indices.keys())
    pmids = []
    for i in range(0, len(dois), 20):
        if i > 0:
            time.sleep(0.45)
        term = " OR ".join(f'"{d}"[DOI]' for d in dois[i : i + 20])
        params = urllib.parse.urlencode(
            {"db": "pubmed", "term": term, "retmode": "json", "retmax": 50}
        )
        url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{params}"
        try:
            data = http_json_request(url, timeout=12)
            pmids.extend((data.get("esearchresult") or {}).get("idlist") or [])
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            print(f"[WARN] PubMed esearch error: {exc}", file=sys.stderr, flush=True)

    if not pmids:
        return {}

    found = {}
    unique_pmids = list(dict.fromkeys(pmids))
    for i in range(0, len(unique_pmids), 50):
        time.sleep(0.45)
        params = urllib.parse.urlencode(
            {"db": "pubmed", "id": ",".join(unique_pmids[i : i + 50]), "retmode": "xml"}
        )
        url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                root = ET.fromstring(resp.read())
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ET.ParseError) as exc:
            print(f"[WARN] PubMed efetch error: {exc}", file=sys.stderr, flush=True)
            continue

        for art in root.findall(".//PubmedArticle"):
            doi_el = art.find('.//ArticleId[@IdType="doi"]')
            doi = (doi_el.text or "").strip().lower() if doi_el is not None else ""
            cand_indices = doi_to_indices.get(doi) or []
            if not cand_indices:
                continue
            for au in art.findall(".//Author"):
                full_name = (
                    f"{(au.findtext('ForeName') or '').strip()} "
                    f"{(au.findtext('LastName') or '').strip()}"
                ).strip()
                aff_emails = []
                for aff in au.findall(".//Affiliation"):
                    aff_emails.extend(EMAIL_EXTRACT_RE.findall(aff.text or ""))
                if not aff_emails:
                    continue
                for idx in cand_indices:
                    if idx in found:
                        continue
                    cand_name = records[idx].get("candidate_name") or ""
                    if _author_name_matches(cand_name, full_name):
                        found[idx] = (aff_emails[0], "pubmed")
    return found


def _lookup_github_profile_email(record, github_token):
    """Fetch opt-in public email from a candidate's GitHub user profile if present."""
    links = record.get("public_links") or []
    if isinstance(links, str):
        links = [part.strip() for part in links.split(" | ") if part.strip()]

    login = ""
    for link in links:
        match = re.match(r"^https?://github\.com/([A-Za-z0-9-]+)/?$", link.strip())
        if match:
            login = match.group(1)
            break
    if not login:
        return None

    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"
    try:
        user = http_json_request(f"https://api.github.com/users/{login}", headers=headers, timeout=8)
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None

    if user.get("type") == "Organization":
        return None
    public_email = (user.get("email") or "").strip()
    if public_email:
        return (public_email, "github_profile")
    return None


def _fetch_orcid_person_email(orcid_id):
    """Fetch public name and email list from ORCID public API."""
    url = f"https://pub.orcid.org/v3.0/{orcid_id}/person"
    try:
        person = http_json_request(url, headers={"Accept": "application/json"}, timeout=5)
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return (orcid_id, "", [])
    emails = [
        e.get("email").strip()
        for e in ((person.get("emails") or {}).get("email") or [])
        if isinstance(e, dict) and e.get("email")
    ]
    if not emails:
        return (orcid_id, "", [])
    name_obj = person.get("name") or {}
    given = ((name_obj.get("given-names") or {}).get("value") or "").strip()
    family = ((name_obj.get("family-name") or {}).get("value") or "").strip()
    return (orcid_id, f"{given} {family}".strip(), emails)


def _lookup_orcid_emails(records, already_found_indices):
    """Query ORCID public profiles in parallel for candidates still missing a verified email."""
    orcid_to_indices = {}
    for idx, rec in enumerate(records):
        if rec.get("email") or idx in already_found_indices:
            continue
        links = rec.get("public_links") or []
        if isinstance(links, str):
            links = [part.strip() for part in links.split(" | ") if part.strip()]
        cand_orcids = []
        for link in links:
            if "orcid.org/" in link:
                oid = link.rstrip("/").split("/")[-1].strip()
                if re.match(r"^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$", oid) and oid not in cand_orcids:
                    cand_orcids.append(oid)
        for oid in cand_orcids[:2]:
            orcid_to_indices.setdefault(oid, []).append(idx)

    if not orcid_to_indices:
        return {}

    found = {}
    unique_orcids = list(orcid_to_indices.keys())
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        for oid, full_name, emails in executor.map(_fetch_orcid_person_email, unique_orcids):
            if not emails or not full_name:
                continue
            for idx in orcid_to_indices.get(oid, []):
                if idx in found:
                    continue
                cand_name = records[idx].get("candidate_name") or ""
                if _author_name_matches(cand_name, full_name):
                    found[idx] = (emails[0], "orcid")
    return found


def enrich_and_verify_emails(records):
    """Discover public contact emails and verify syntax + live DNS MX before sharing."""
    if not records:
        return records

    github_token = os.environ.get("GITHUB_TOKEN", "").strip()

    # Re-validate any existing stored emails so invalid addresses are never shared.
    for rec in records:
        existing_email = (rec.get("email") or "").strip()
        if existing_email:
            valid_email, status = validate_email_address(existing_email)
            if valid_email:
                rec["email"] = valid_email
                rec["email_status"] = status
                rec.setdefault("email_source", "verified_existing")
            else:
                rec["email"] = ""
                rec["email_status"] = "not_found"
                rec["email_source"] = ""
        else:
            rec["email"] = ""
            rec["email_status"] = "not_found"
            rec["email_source"] = ""

    # 1. Batched PubMed corresponding-author lookup
    pubmed_hits = _lookup_pubmed_emails(records)

    # 2. GitHub public profile lookup for GitHub candidates
    github_hits = {}
    for idx, rec in enumerate(records):
        if rec.get("email") or idx in pubmed_hits:
            continue
        gh_hit = _lookup_github_profile_email(rec, github_token=github_token)
        if gh_hit:
            github_hits[idx] = gh_hit

    # 3. ORCID public email lookup for remaining candidates
    already = set(pubmed_hits.keys()) | set(github_hits.keys())
    orcid_hits = _lookup_orcid_emails(records, already_found_indices=already)

    verified_count = sum(1 for r in records if r.get("email"))
    for idx, rec in enumerate(records):
        if rec.get("email"):
            continue
        candidate_hit = pubmed_hits.get(idx) or github_hits.get(idx) or orcid_hits.get(idx)
        if not candidate_hit:
            continue
        raw_email, source_name = candidate_hit
        valid_email, status = validate_email_address(raw_email)
        if valid_email:
            rec["email"] = valid_email
            rec["email_status"] = status
            rec["email_source"] = source_name
            verified_count += 1
        else:
            print(
                f"[INFO] Discarded unverified email for {rec.get('candidate_name')} ({status})",
                flush=True,
            )

    print(
        f"[INFO] Verified public contact emails: {verified_count}/{len(records)} candidates",
        flush=True,
    )
    return records


def _clean_title_text(raw_title):
    """Strip HTML tags and normalize whitespace in publication/artifact titles."""
    cleaned = re.sub(r"<[^>]+>", "", str(raw_title or ""))
    cleaned = re.sub(r"\s+", " ", cleaned).strip().rstrip(".")
    return cleaned


def enrich_artifact_titles(records):
    """Resolve exact paper, repository, or issue titles for records missing artifact_title."""
    if not records:
        return records

    github_token = os.environ.get("GITHUB_TOKEN", "").strip()
    openalex_api_key = os.environ.get("OPENALEX_API_KEY", "").strip()
    openalex_mailto = os.environ.get("OPENALEX_MAILTO", "").strip()

    missing_indices = [
        idx for idx, rec in enumerate(records) if not str(rec.get("artifact_title") or "").strip()
    ]
    if not missing_indices:
        return records

    # 1. Resolve GitHub issues & repositories first
    doi_to_indices = {}
    openalex_to_indices = {}
    for idx in missing_indices:
        rec = records[idx]
        links = rec.get("public_links") or []
        if isinstance(links, str):
            links = [part.strip() for part in links.split(" | ") if part.strip()]

        gh_issue = next(
            (l for l in links if re.match(r"^https?://github\.com/[^/]+/[^/]+/issues/\d+", l)),
            "",
        )
        gh_repo = next(
            (l for l in links if re.match(r"^https?://github\.com/[^/]+/[^/]+/?$", l)),
            "",
        )
        if gh_issue:
            match = re.match(r"^https?://github\.com/([^/]+/[^/]+)/issues/(\d+)", gh_issue)
            if match:
                headers = {
                    "Accept": "application/vnd.github+json",
                    "X-GitHub-Api-Version": "2022-11-28",
                }
                if github_token:
                    headers["Authorization"] = f"Bearer {github_token}"
                try:
                    issue_data = http_json_request(
                        f"https://api.github.com/repos/{match.group(1)}/issues/{match.group(2)}",
                        headers=headers,
                        timeout=8,
                    )
                    title = _clean_title_text(issue_data.get("title") or "")
                    if title:
                        rec["artifact_title"] = f"{match.group(1)}: {title}"
                        rec["artifact_url"] = gh_issue
                        continue
                except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                    pass
        if gh_repo:
            match = re.match(r"^https?://github\.com/([^/]+/[^/]+)/?$", gh_repo)
            if match:
                rec["artifact_title"] = match.group(1)
                rec["artifact_url"] = gh_repo
                continue

        doi = next((l.split("doi.org/", 1)[-1].strip() for l in links if "doi.org/" in l), "")
        if doi:
            doi_to_indices.setdefault(doi.lower(), []).append((idx, doi))

        oa_id = next(
            (l.rstrip("/").split("/")[-1].strip() for l in links if "openalex.org/W" in l),
            "",
        )
        if oa_id:
            openalex_to_indices.setdefault(oa_id.upper(), []).append(idx)

    # 2. Batched PubMed <ArticleTitle> lookup
    if doi_to_indices:
        dois = list(doi_to_indices.keys())
        pmids = []
        for i in range(0, len(dois), 20):
            if i > 0:
                time.sleep(0.45)
            term = " OR ".join(f'"{d}"[DOI]' for d in dois[i : i + 20])
            params = urllib.parse.urlencode(
                {"db": "pubmed", "term": term, "retmode": "json", "retmax": 50}
            )
            url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{params}"
            try:
                data = http_json_request(url, timeout=12)
                pmids.extend((data.get("esearchresult") or {}).get("idlist") or [])
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                pass

        unique_pmids = list(dict.fromkeys(pmids))
        for i in range(0, len(unique_pmids), 50):
            time.sleep(0.45)
            params = urllib.parse.urlencode(
                {"db": "pubmed", "id": ",".join(unique_pmids[i : i + 50]), "retmode": "xml"}
            )
            url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?{params}"
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    root = ET.fromstring(resp.read())
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ET.ParseError):
                continue

            for art in root.findall(".//PubmedArticle"):
                doi_el = art.find('.//ArticleId[@IdType="doi"]')
                title_el = art.find(".//ArticleTitle")
                if doi_el is None or title_el is None:
                    continue
                doi_lower = (doi_el.text or "").strip().lower()
                title = _clean_title_text("".join(title_el.itertext()))
                if not title or doi_lower not in doi_to_indices:
                    continue
                for idx, orig_doi in doi_to_indices[doi_lower]:
                    if not records[idx].get("artifact_title"):
                        records[idx]["artifact_title"] = title
                        records[idx]["artifact_url"] = f"https://doi.org/{orig_doi}"

    # 3. Gentle Crossref + DataCite lookup for remaining DOIs
    for doi_lower, entries in doi_to_indices.items():
        pending = [(idx, orig_doi) for idx, orig_doi in entries if not records[idx].get("artifact_title")]
        if not pending:
            continue
        orig_doi = pending[0][1]
        time.sleep(0.15)
        resolved_title = ""
        for api_url, extractor in (
            (
                f"https://api.crossref.org/works/{urllib.parse.quote(orig_doi, safe='/')}",
                lambda d: ((d.get("message") or {}).get("title") or [""])[0],
            ),
            (
                f"https://api.datacite.org/dois/{urllib.parse.quote(orig_doi, safe='/')}",
                lambda d: ((((d.get("data") or {}).get("attributes") or {}).get("titles") or [{}])[0].get("title") or ""),
            ),
        ):
            try:
                payload = http_json_request(api_url, timeout=8)
                candidate_title = _clean_title_text(extractor(payload))
                if candidate_title:
                    resolved_title = candidate_title
                    break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                continue
        if resolved_title:
            for idx, _ in pending:
                records[idx]["artifact_title"] = resolved_title
                records[idx]["artifact_url"] = f"https://doi.org/{orig_doi}"

    # 4. Batched OpenAlex lookup for any remaining non-DOI works (e.g. HAL, CIRAD, CEUR-WS)
    remaining_oa = [
        oa_id
        for oa_id, idx_list in openalex_to_indices.items()
        if any(not records[i].get("artifact_title") for i in idx_list)
    ]
    if remaining_oa:
        oa_headers = {}
        if openalex_api_key:
            oa_headers["Authorization"] = f"Bearer {openalex_api_key}"
        for i in range(0, len(remaining_oa), 25):
            chunk = remaining_oa[i : i + 25]
            params = {
                "filter": "openalex:" + "|".join(chunk),
                "per_page": 25,
                "select": "id,title,doi,primary_location",
            }
            if openalex_mailto:
                params["mailto"] = openalex_mailto
            url = f"{OPENALEX_WORKS_URL}?{urllib.parse.urlencode(params)}"
            try:
                data = http_json_request(url, headers=oa_headers, timeout=12)
                for work in data.get("results") or []:
                    wid = (work.get("id") or "").rstrip("/").split("/")[-1].upper()
                    title = _clean_title_text(work.get("title") or "")
                    if not title or wid not in openalex_to_indices:
                        continue
                    primary_url = (
                        work.get("doi")
                        or ((work.get("primary_location") or {}).get("landing_page_url"))
                        or work.get("id")
                        or ""
                    )
                    for idx in openalex_to_indices[wid]:
                        if not records[idx].get("artifact_title"):
                            records[idx]["artifact_title"] = title
                            records[idx]["artifact_url"] = primary_url
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                break

    # Ensure artifact_title and artifact_url keys exist on every record
    resolved_total = 0
    for rec in records:
        rec["artifact_title"] = str(rec.get("artifact_title") or "").strip()
        if not rec.get("artifact_url"):
            links = rec.get("public_links") or []
            if isinstance(links, str):
                links = [part.strip() for part in links.split(" | ") if part.strip()]
            rec["artifact_url"] = links[0] if links else ""
        if rec["artifact_title"]:
            resolved_total += 1

    print(
        f"[INFO] Resolved exact artifact titles: {resolved_total}/{len(records)} candidates",
        flush=True,
    )
    return records


# ---------------------------------------------------------------------------
# Cordial Outreach Message Drafting
# ---------------------------------------------------------------------------


def _build_work_reference(record):
    """Build a natural reference to the expert's exact paper, repository, or issue."""
    title = str(record.get("artifact_title") or "").strip()
    url = str(record.get("artifact_url") or "").strip()
    source = str(record.get("source") or "").strip()

    if not title:
        return ""

    url_part = f" ({url})" if url and url.startswith(("http://", "https://")) else ""
    if source == "github_repository":
        return f'your repository "{title}"{url_part}'
    if source == "github_issue":
        return f'your GitHub contribution "{title}"{url_part}'
    return f'your paper, "{title}"{url_part}'


def _format_cordial_hook_sentence(raw_hook, fallback_topic, work_ref="", evidence_summary=""):
    """Weave the expert's exact work and custom_outreach_hook into a cordial opening."""
    hook = (raw_hook or "").strip().strip('"').strip("'")
    summary = (evidence_summary or "").strip()

    if work_ref:
        intro_read = f"I recently had the pleasure of reading {work_ref}"
    else:
        intro_read = "I recently had the pleasure of reading your work"

    if not hook:
        if work_ref and summary:
            summary_clean = summary if summary.endswith((".", "!")) else summary + "."
            return f"{intro_read}, and was genuinely impressed. {summary_clean}"
        if work_ref:
            return f"{intro_read}, and found your practical approach deeply impressive."
        return (
            f"I recently had the pleasure of reviewing your work on {fallback_topic} "
            f"and found your practical approach deeply impressive."
        )

    lower = hook.lower()
    question_starts = ("what ", "how ", "why ", "could ", "would ", "did ", "do ", "does ", "have ", "has ", "is ", "are ")
    if lower.startswith(question_starts):
        question = hook if hook.endswith("?") else hook.rstrip(".!") + "?"
        return (
            f"{intro_read} and found your approach genuinely insightful. "
            f"One question that came to mind while reviewing it was: {question}"
        )
    if hook.endswith("?"):
        sentence = hook[0].upper() + hook[1:]
        return f"{intro_read} and found your approach genuinely insightful. {sentence}"

    sentence_starts = (
        "your ",
        "you ",
        "we ",
        "we'",
        "this ",
        "the ",
        "transforming ",
        "building ",
        "developing ",
        "implementing ",
        "designing ",
        "creating ",
        "linking ",
        "integrating ",
        "harmonizing ",
        "combining ",
        "addressing ",
        "leveraging ",
    )
    has_clause_verb = any(
        verb in f" {lower} "
        for verb in (
            " is ",
            " are ",
            " was ",
            " were ",
            " offers ",
            " provides ",
            " demonstrates ",
            " shows ",
            " enables ",
            " bridges ",
            " translates ",
            " represents ",
            " tackles ",
            " solves ",
            " scale ",
            " scales ",
        )
    )
    if lower.startswith(sentence_starts) or has_clause_verb:
        sentence = hook if hook.endswith((".", "!")) else hook + "."
        sentence = sentence[0].upper() + sentence[1:]
        return f"{intro_read} and was genuinely impressed. {sentence}"

    phrase = hook.rstrip(".!?")
    if work_ref:
        return (
            f"{intro_read}, and was genuinely impressed by your practical work on {phrase}."
        )
    return (
        f"I recently had the pleasure of reading your work on {phrase}, "
        f"and found your practical approach genuinely impressive."
    )


def build_outreach_message_draft(record):
    """Generate a cordial, peer-to-peer outreach draft citing the expert's exact work."""
    full_name = record.get("candidate_name", "").strip()
    name_parts = [p for p in full_name.split() if p]
    if len(name_parts) > 1 and name_parts[0].rstrip(".").lower() in {"dr", "prof", "mr", "ms", "mrs"}:
        first_name = name_parts[1]
    elif name_parts:
        first_name = name_parts[0]
    else:
        first_name = "Colleague"

    raw_hook = record.get("custom_outreach_hook", "").strip()
    evidence_summary = record.get("evidence_summary", "").strip()
    work_ref = _build_work_reference(record)
    matched_pillars = [int(p) for p in (record.get("matched_pillars") or []) if str(p).isdigit()]

    if 6 in matched_pillars:
        hook_sentence = _format_cordial_hook_sentence(
            raw_hook,
            "operational epidemic intelligence and multi-source early warning",
            work_ref=work_ref,
            evidence_summary=evidence_summary,
        )
        lines = [
            f"Dear {first_name},",
            "",
            f"I hope this message finds you well. {hook_sentence}",
            "",
            (
                "I am currently helping lead an initiative to build a sovereign-first epidemic "
                "intelligence platform that brings together clinical, laboratory, genomic, "
                "wastewater, and environmental signals. Given your hands-on perspective on the "
                "operational surveillance side, I would greatly value your thoughts."
            ),
            "",
            (
                "If your schedule permits, would you be open to a brief 20-minute peer "
                "conversation on what context or uncertainty indicators make multi-source "
                "early-warning alerts genuinely trustworthy in practice? I would be very happy "
                "to work around a time convenient for you."
            ),
            "",
            "Thank you kindly for your time and for the important work you are doing.",
            "",
            "Warm regards,",
        ]
        return "\n".join(lines)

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
    hook_sentence = _format_cordial_hook_sentence(
        raw_hook,
        focus_phrase,
        work_ref=work_ref,
        evidence_summary=evidence_summary,
    )

    lines = [
        f"Dear {first_name},",
        "",
        f"I hope this message finds you well. {hook_sentence}",
        "",
        (
            f"I am currently collaborating with a group of peers building a sovereign, "
            f"multi-domain epidemic intelligence data harmonization architecture—with particular "
            f"focus on {focus_phrase}. Because hands-on implementation experience in this space "
            f"is rare, I would greatly appreciate the opportunity to learn from your experience."
        ),
        "",
        (
            "If your schedule allows, would you be open to a brief 20-minute peer exchange to "
            "compare notes on architectural trade-offs and lessons learned? I would be glad to "
            "work around your availability."
        ),
        "",
        "Thank you very much for your time and consideration.",
        "",
        "Warm regards,",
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
                if not updated.get("artifact_title") and prev.get("artifact_title"):
                    updated["artifact_title"] = prev.get("artifact_title", "")
                    updated["artifact_url"] = prev.get("artifact_url", "")
                updated["outreach_message_draft"] = build_outreach_message_draft(updated)
                if not updated.get("email") and prev.get("email"):
                    updated["email"] = prev.get("email", "")
                    updated["email_status"] = prev.get("email_status", "")
                    updated["email_source"] = prev.get("email_source", "")
                updated["first_seen_utc"] = prev.get("first_seen_utc", run_timestamp)
                updated["last_seen_utc"] = run_timestamp
                updated["scouted_at"] = run_timestamp
                merged[key] = updated
            else:
                prev["matched_pillars"] = combined_pillars
                prev["public_links"] = combined_links
                if not prev.get("artifact_title") and rec.get("artifact_title"):
                    prev["artifact_title"] = rec.get("artifact_title", "")
                    prev["artifact_url"] = rec.get("artifact_url", "")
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
    verified_email_count = 0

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

        email_status = str(rec.get("email_status") or "").strip()
        email_addr = (
            str(rec.get("email") or "").strip()
            if email_status.startswith("verified_")
            else ""
        )
        email_source = str(rec.get("email_source") or "").strip() if email_addr else ""
        if email_addr:
            verified_email_count += 1

        normalized_records.append(
            {
                "candidate_name": str(rec.get("candidate_name") or "").strip(),
                "affiliation": str(rec.get("affiliation") or "Independent / Unknown").strip(),
                "role_type": str(rec.get("role_type") or "Practitioner").strip(),
                "email": email_addr,
                "email_status": email_status if email_addr else "not_found",
                "email_source": email_source,
                "artifact_title": str(rec.get("artifact_title") or "").strip(),
                "artifact_url": str(rec.get("artifact_url") or "").strip(),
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

    /* Verified Email Bar */
    .email-bar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 8px 12px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--emerald-border);
      background: #ecfdf5;
    }}

    .email-bar-empty {{
      border: 1px dashed var(--border-strong);
      background: var(--bg);
      color: var(--text-muted);
      font-size: 0.78rem;
      padding: 7px 12px;
    }}

    .email-left {{
      display: inline-flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      min-width: 0;
    }}

    .verified-badge {{
      display: inline-flex;
      align-items: center;
      gap: 4px;
      font-size: 0.72rem;
      font-weight: 700;
      color: var(--emerald-text);
      background: var(--emerald-bg);
      border: 1px solid var(--emerald-border);
      padding: 2px 7px;
      border-radius: 999px;
      white-space: nowrap;
    }}

    .email-address {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 0.82rem;
      font-weight: 600;
      color: var(--text);
      word-break: break-all;
    }}

    .email-actions {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      flex-shrink: 0;
    }}

    .compose-link {{
      display: inline-flex;
      align-items: center;
      font-size: 0.76rem;
      font-weight: 600;
      color: var(--accent);
      background: var(--surface);
      border: 1px solid var(--border-strong);
      padding: 5px 9px;
      border-radius: 6px;
      text-decoration: none;
      white-space: nowrap;
      transition: all 0.15s ease;
    }}

    .compose-link:hover {{
      border-color: var(--accent);
      background: #f0fdfa;
    }}

    .results-actions {{
      display: inline-flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }}

    .email-filter-btn {{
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

    .email-filter-btn:hover {{
      border-color: #059669;
      color: var(--text);
    }}

    .email-filter-btn.active {{
      background: #059669;
      border-color: #059669;
      color: #ffffff;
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
        <span class="kpi-sub">{verified_email_count} verified email{"s" if verified_email_count != 1 else ""}</span>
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
            placeholder="Search by name, affiliation, role, email, or technical evidence..."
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
        <button type="button" id="verifiedEmailToggle" class="email-filter-btn" title="Show only practitioners with DNS-verified public email addresses">
          <span>&#10003; Verified Email Only</span>
          <span class="pill-count">{verified_email_count}</span>
        </button>
      </div>
    </section>

    <div class="results-bar">
      <span id="resultsCount">Showing {total_candidates} of {total_candidates} practitioners</span>
      <div class="results-actions">
        <button type="button" id="copyAllEmailsBtn" class="copy-btn" data-original-label="Copy All Verified Emails">Copy All Verified Emails ({verified_email_count})</button>
        <button type="button" id="resetFiltersBtn" class="reset-btn">Reset filters</button>
      </div>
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
        sort: "score",
        verifiedEmailOnly: false
      }};

      const searchInput = document.getElementById("searchInput");
      const cardsGrid = document.getElementById("cardsGrid");
      const resultsCount = document.getElementById("resultsCount");
      const resetFiltersBtn = document.getElementById("resetFiltersBtn");
      const verifiedEmailToggle = document.getElementById("verifiedEmailToggle");
      const copyAllEmailsBtn = document.getElementById("copyAllEmailsBtn");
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

      function formatEmailMeta(status, source) {{
        const method = status === "verified_mx" ? "DNS MX verified" : "DNS verified";
        const srcMap = {{
          pubmed: "PubMed correspondence",
          orcid: "ORCID public profile",
          github_profile: "GitHub public profile",
          verified_existing: "Verified public record"
        }};
        return method + " • " + (srcMap[source] || "Public record");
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

      function copyToClipboard(text, buttonEl, copiedText) {{
        const finish = () => {{
          const original = buttonEl.getAttribute("data-original-label") || buttonEl.textContent;
          buttonEl.textContent = copiedText || "Copied!";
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
        verifiedEmailToggle.classList.toggle("active", state.verifiedEmailOnly);
        const isFiltered = state.search.trim().length > 0 || state.pillar !== "all" || state.verifiedEmailOnly;
        resetFiltersBtn.style.display = isFiltered ? "inline-block" : "none";
      }}

      function getFilteredCandidates() {{
        const query = state.search.trim().toLowerCase();
        const pillarFilter = state.pillar === "all" ? null : Number(state.pillar);

        const indexed = CANDIDATES.map((candidate, idx) => ({{ candidate, idx }}));
        const filtered = indexed.filter(({{ candidate }}) => {{
          if (state.verifiedEmailOnly && !candidate.email) {{
            return false;
          }}
          if (pillarFilter !== null) {{
            const pillars = Array.isArray(candidate.matched_pillars) ? candidate.matched_pillars : [];
            if (!pillars.includes(pillarFilter)) return false;
          }}
          if (query) {{
            const haystack = [
              candidate.candidate_name,
              candidate.affiliation,
              candidate.role_type,
              candidate.email,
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
        const email = String(candidate.email || "").trim();
        const draft = String(candidate.outreach_message_draft || "").trim();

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

        let emailHtml = "";
        if (email) {{
          const metaTitle = formatEmailMeta(candidate.email_status, candidate.email_source);
          const subject = encodeURIComponent("Peer exchange on epidemic intelligence & surveillance architecture");
          const body = encodeURIComponent(draft);
          const mailtoHref = "mailto:" + encodeURIComponent(email) + "?subject=" + subject + (draft ? "&body=" + body : "");
          emailHtml =
            '<div class="email-bar">' +
              '<div class="email-left">' +
                '<span class="verified-badge" title="' + escapeHtml(metaTitle) + '">&#10003; Verified</span>' +
                '<span class="email-address">' + escapeHtml(email) + '</span>' +
              '</div>' +
              '<div class="email-actions">' +
                '<button type="button" class="copy-btn" data-copy-email-idx="' + idx + '" data-original-label="Copy Email">Copy Email</button>' +
                '<a class="compose-link" href="' + escapeHtml(mailtoHref) + '" title="Open in email client with cordial draft">Compose &#8599;</a>' +
              '</div>' +
            '</div>';
        }} else {{
          emailHtml =
            '<div class="email-bar email-bar-empty">' +
              '<span>No verified public email on file (only DNS-checked public emails are shared)</span>' +
            '</div>';
        }}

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
            emailHtml +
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
        const visibleEmails = items.map(({{ candidate }}) => candidate.email).filter(Boolean);
        resultsCount.textContent = "Showing " + items.length + " of " + total + " practitioner" + (total === 1 ? "" : "s");

        const bulkLabel = "Copy All Verified Emails (" + visibleEmails.length + ")";
        copyAllEmailsBtn.textContent = bulkLabel;
        copyAllEmailsBtn.setAttribute("data-original-label", bulkLabel);
        copyAllEmailsBtn.disabled = visibleEmails.length === 0;
        copyAllEmailsBtn.style.opacity = visibleEmails.length === 0 ? "0.5" : "1";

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

      verifiedEmailToggle.addEventListener("click", () => {{
        state.verifiedEmailOnly = !state.verifiedEmailOnly;
        render();
      }});

      copyAllEmailsBtn.addEventListener("click", () => {{
        const items = getFilteredCandidates();
        const emails = Array.from(new Set(items.map(({{ candidate }}) => candidate.email).filter(Boolean)));
        if (emails.length > 0) {{
          copyToClipboard(emails.join(", "), copyAllEmailsBtn, "Copied " + emails.length + " email" + (emails.length === 1 ? "" : "s") + "!");
        }}
      }});

      resetFiltersBtn.addEventListener("click", () => {{
        state.search = "";
        state.pillar = "all";
        state.verifiedEmailOnly = false;
        searchInput.value = "";
        render();
      }});

      cardsGrid.addEventListener("click", (event) => {{
        const copyEmailBtn = event.target.closest("[data-copy-email-idx]");
        if (copyEmailBtn) {{
          event.preventDefault();
          event.stopPropagation();
          const idx = Number(copyEmailBtn.getAttribute("data-copy-email-idx"));
          const candidate = CANDIDATES[idx];
          if (candidate && candidate.email) {{
            copyToClipboard(candidate.email, copyEmailBtn, "Copied!");
          }}
          return;
        }}

        const copyBtn = event.target.closest("[data-copy-idx]");
        if (!copyBtn) return;
        event.preventDefault();
        event.stopPropagation();
        const idx = Number(copyBtn.getAttribute("data-copy-idx"));
        const candidate = CANDIDATES[idx];
        if (candidate && candidate.outreach_message_draft) {{
          copyToClipboard(candidate.outreach_message_draft, copyBtn, "Copied!");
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
    refresh_outputs = "--refresh-outputs" in sys.argv[1:]
    run_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(
        f"[INFO] Starting Practitioner Scout run at {run_timestamp} "
        f"(dry_run={dry_run}, refresh_outputs={refresh_outputs})",
        flush=True,
    )

    if refresh_outputs:
        existing = load_existing_practitioners(OUTPUT_JSON_PATH)
        final_records = merge_and_deduplicate(existing, [], run_timestamp=run_timestamp)
        enrich_artifact_titles(final_records)
        for rec in final_records:
            rec["outreach_message_draft"] = build_outreach_message_draft(rec)
        enrich_and_verify_emails(final_records)
        save_outputs(
            final_records,
            json_path=OUTPUT_JSON_PATH,
            csv_path=OUTPUT_CSV_PATH,
            html_path=OUTPUT_HTML_PATH,
            updated_at_utc=run_timestamp,
        )
        print(
            f"[INFO] Refreshed {len(final_records)} practitioners (exact work titles + verified emails + cordial drafts) "
            f"to {OUTPUT_JSON_PATH}, {OUTPUT_CSV_PATH}, and {OUTPUT_HTML_PATH}",
            flush=True,
        )
        return 0

    openalex_artifacts = fetch_openalex_artifacts()
    github_artifacts = fetch_github_artifacts()
    all_artifacts = openalex_artifacts + github_artifacts

    print(
        f"[INFO] Total artifacts collected: {len(all_artifacts)} "
        f"(OpenAlex={len(openalex_artifacts)}, GitHub={len(github_artifacts)})",
        flush=True,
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
    enrich_artifact_titles(final_records)
    for rec in final_records:
        rec["outreach_message_draft"] = build_outreach_message_draft(rec)
    enrich_and_verify_emails(final_records)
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
