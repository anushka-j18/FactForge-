"""Shared pure-Python text normalization, claim equivalence, and quote quality utilities."""

from __future__ import annotations

from datetime import date
import json
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


_MONTH_MAP: Dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_MONTH_NAMES_RE = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))
_ISO_DATE_RE = re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b")
_MDY_DATE_RE = re.compile(
    rf"\b({_MONTH_NAMES_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,|\s)+(\d{{4}})\b",
    flags=re.IGNORECASE,
)
_DMY_DATE_RE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_NAMES_RE})\.?(?:,|\s)+(\d{{4}})\b",
    flags=re.IGNORECASE,
)

_NAVIGATION_BOILERPLATE_EXACT: Set[str] = {
    "on this page",
    "in this article",
    "in this guide",
    "table of contents",
    "contents",
    "jump to content",
    "jump to navigation",
    "skip to content",
    "skip to main content",
    "read more",
    "learn more",
    "click here",
    "see also",
    "references",
    "external links",
    "navigation",
    "menu",
    "main menu",
    "home",
    "search",
    "sign in",
    "log in",
    "subscribe",
    "cookie policy",
    "privacy policy",
    "terms of use",
    "all rights reserved",
    "frequently asked questions",
    "related articles",
    "related posts",
    "previous",
    "next",
    "back to top",
    "share this",
}

_NAVIGATION_LINE_PREFIXES: Tuple[str, ...] = (
    "on this page",
    "table of contents",
    "jump to ",
    "skip to ",
    "back to top",
    "share this",
    "read more",
    "sign in",
    "log in",
)

_STOPWORDS: Set[str] = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "am", "in", "on", "at", "to", "for", "of", "with", "by", "from", "and",
    "or", "as", "that", "this", "these", "those", "it", "its", "their", "them",
    "they", "we", "you", "our", "your", "has", "have", "had", "do", "does",
    "did", "can", "could", "will", "would", "shall", "should", "may", "might",
    "into", "also", "while", "about", "page", "article", "section", "contents",
}

_GENERIC_HEADER_WORDS: Set[str] = {
    "new", "latest", "stable", "major", "minor", "version", "overview",
    "introduction", "guide", "documentation", "article", "section", "page",
    "index", "what", "whats", "changes", "features", "programming", "language",
}

_NEGATION_WORDS: Set[str] = {
    "not", "no", "never", "without", "neither", "nor", "cannot", "cant",
    "dont", "doesnt", "didnt", "isnt", "arent", "wasnt", "werent", "wont",
    "wouldnt", "shouldnt", "couldnt", "none", "nothing", "nowhere",
}

_QUALIFIER_WORDS: Set[str] = {
    "only", "except", "unless", "however", "although", "though", "whereas",
    "deprecated", "unsupported", "requires", "required", "require", "if",
    "minimum", "maximum", "least", "most", "more", "less", "faster", "slower",
    "better", "worse", "older", "newer", "before", "after", "until", "since",
    "beta", "alpha", "preview", "experimental", "rc", "sharded", "enterprise",
    "community", "cloud", "managed", "selfhosted", "approx", "approximately",
    "partially", "mostly", "primarily", "typically",
}

_CANONICAL_LEMMA_MAP: Dict[str, str] = {
    "released": "release",
    "releases": "release",
    "releasing": "release",
    "supports": "support",
    "supported": "support",
    "supporting": "support",
    "improves": "improve",
    "improved": "improve",
    "improving": "improve",
    "reduces": "reduce",
    "reduced": "reduce",
    "reducing": "reduce",
    "scales": "scale",
    "scaled": "scale",
    "scaling": "scale",
    "uses": "use",
    "used": "use",
    "using": "use",
    "provides": "provide",
    "provided": "provide",
    "providing": "provide",
    "enforces": "enforce",
    "enforced": "enforce",
    "transactions": "transaction",
    "dates": "date",
    "versions": "version",
}


def _format_valid_date(year_s: str, month: int, day_s: str) -> Optional[str]:
    try:
        y = int(year_s)
        d = int(day_s)
        return date(y, month, d).isoformat()
    except ValueError:
        return None


def canonicalize_dates(text: str) -> str:
    """Convert unambiguous calendar dates into ISO YYYY-MM-DD strings."""
    if not text:
        return ""

    def _iso_repl(match: re.Match[str]) -> str:
        formatted = _format_valid_date(match.group(1), int(match.group(2)), match.group(3))
        return formatted if formatted is not None else match.group(0)

    def _mdy_repl(match: re.Match[str]) -> str:
        month = _MONTH_MAP.get(match.group(1).lower())
        if month is None:
            return match.group(0)
        formatted = _format_valid_date(match.group(3), month, match.group(2))
        return formatted if formatted is not None else match.group(0)

    def _dmy_repl(match: re.Match[str]) -> str:
        month = _MONTH_MAP.get(match.group(2).lower())
        if month is None:
            return match.group(0)
        formatted = _format_valid_date(match.group(3), month, match.group(1))
        return formatted if formatted is not None else match.group(0)

    out = _ISO_DATE_RE.sub(_iso_repl, text)
    out = _MDY_DATE_RE.sub(_mdy_repl, out)
    out = _DMY_DATE_RE.sub(_dmy_repl, out)
    return out


def _stem_token(token: str) -> str:
    low = token.lower()
    return _CANONICAL_LEMMA_MAP.get(low, low)


def extract_numbers_and_dates(text: str) -> Tuple[str, ...]:
    """Extract canonical dates (YYYY-MM-DD) and numeric/version identifiers."""
    canonical = canonicalize_dates(text or "")
    dates: List[str] = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", canonical)
    stripped_dates = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", canonical)
    nums: List[str] = re.findall(r"\b\d+(?:\.\d+)*%?\b", stripped_dates)
    return tuple(sorted(set(dates + nums)))


def _canonicalize_predicate_phrases(text: str) -> str:
    canonical = canonicalize_dates((text or "").lower())
    # Align "the release date of X is YYYY-MM-DD" with "X released on YYYY-MM-DD"
    canonical = re.sub(
        r"\b(?:the\s+)?release\s+date\s+(?:of|for)\b",
        " release ",
        canonical,
    )
    canonical = re.sub(r"\binitial\s+release\b", " release ", canonical)
    return canonical


def extract_meaningful_tokens(text: str) -> Set[str]:
    """Extract stemmed content, numeric, and canonical date tokens from text."""
    canonical = _canonicalize_predicate_phrases(text)
    dates = set(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", canonical))
    without_dates = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", canonical)
    raw_tokens = re.findall(r"\b[a-z0-9]+(?:\.[0-9]+)*\b", without_dates)
    tokens: Set[str] = set(dates)
    for tok in raw_tokens:
        if tok in _STOPWORDS:
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        tokens.add(_stem_token(tok))
    return tokens


def canonicalize_claim_signature(text: str) -> str:
    """Build a canonical normalized signature preserving sorted dates/versions cleanly."""
    canonical = _canonicalize_predicate_phrases(text)
    dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", canonical)
    body = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", canonical)
    body = re.sub(r"[^\w\s]", " ", body)
    parts = [_stem_token(w) for w in body.split() if w]
    filtered = [w for w in parts if w not in {"a", "an", "the", "is", "are", "was", "were", "on", "of", "for", "by"}]
    return " ".join(filtered + sorted(dates)).strip()


def _extract_flags(text: str, flag_words: Set[str]) -> Tuple[str, ...]:
    raw = re.findall(r"\b[a-z0-9']+\b", (text or "").lower())
    cleaned = {w.replace("'", "") for w in raw}
    return tuple(sorted(cleaned & flag_words))


def are_claims_semantically_equivalent(
    claim_a: str,
    claim_b: str,
    *,
    similarity_score: Optional[float] = None,
) -> bool:
    """
    Determine whether two claims within the same sub-question express the same fact.

    Strict safety guards prevent merging distinct facts, versions, dates, negations,
    or qualified conditions.
    """
    norm_a = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", (claim_a or "").lower())).strip()
    norm_b = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", (claim_b or "").lower())).strip()
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True

    # 1. Exact numeric, version, and canonical date parity
    if extract_numbers_and_dates(claim_a) != extract_numbers_and_dates(claim_b):
        return False

    # 2. Negation & qualification parity
    if _extract_flags(claim_a, _NEGATION_WORDS) != _extract_flags(claim_b, _NEGATION_WORDS):
        return False
    if _extract_flags(claim_a, _QUALIFIER_WORDS) != _extract_flags(claim_b, _QUALIFIER_WORDS):
        return False

    # 3. Canonical signature check
    sig_a = canonicalize_claim_signature(claim_a)
    sig_b = canonicalize_claim_signature(claim_b)
    if sig_a and sig_a == sig_b:
        return True

    # 4. Content token overlap + optional semantic similarity
    tokens_a = extract_meaningful_tokens(claim_a)
    tokens_b = extract_meaningful_tokens(claim_b)
    if not tokens_a or not tokens_b:
        return False
    if tokens_a == tokens_b:
        return True

    union_size = len(tokens_a | tokens_b)
    jaccard = len(tokens_a & tokens_b) / union_size if union_size else 0.0
    if similarity_score is not None:
        return similarity_score >= 0.88 and jaccard >= 0.72
    return jaccard >= 0.85


def strip_leading_navigation_lines(quote: str) -> str:
    """Trim pure navigation/TOC header lines from the start of a multi-line quote."""
    lines = (quote or "").splitlines()
    while len(lines) > 1:
        first_norm = re.sub(r"\s+", " ", lines[0]).strip().lower().rstrip(":")
        if (
            not first_norm
            or first_norm in _NAVIGATION_BOILERPLATE_EXACT
            or any(first_norm.startswith(prefix) for prefix in _NAVIGATION_LINE_PREFIXES)
        ):
            lines.pop(0)
        else:
            break
    return "\n".join(lines).strip()


def is_substantive_quote(quote: str) -> bool:
    """Reject navigation text, headings, labels, and trivial fragments."""
    cleaned = (quote or "").strip()
    if not cleaned:
        return False

    norm_plain = re.sub(r"\s+", " ", cleaned).strip().casefold()
    norm_no_punct = re.sub(r"[^\w\s]", "", norm_plain).strip()

    if norm_plain in _NAVIGATION_BOILERPLATE_EXACT or norm_no_punct in _NAVIGATION_BOILERPLATE_EXACT:
        return False
    if len(cleaned.splitlines()) == 1 and cleaned.endswith(":"):
        return False

    # Pure markdown heading without factual detail
    if cleaned.startswith("#") and len(norm_no_punct.split()) < 6 and not extract_numbers_and_dates(cleaned):
        return False

    words = [w for w in norm_no_punct.split() if w]
    if len(words) < 3 and not extract_numbers_and_dates(cleaned):
        return False

    meaningful = extract_meaningful_tokens(cleaned)
    if len(meaningful) < 2:
        return False

    return True


def is_quote_relevant_to_claim(
    claim_text: str,
    quote: str,
    *,
    similarity_score: Optional[float] = None,
    source_title: Optional[str] = None,
    source_context: Optional[str] = None,
) -> bool:
    """
    Require supporting/contradicting quotes to provide distinctive claim evidence
    rather than generic title/header matches, while enforcing date/metric/version grounding.
    """
    if not is_substantive_quote(quote):
        return False

    # If the claim asserts calendar dates, standalone years, versions, or percentages,
    # the quoted evidence (and source scope when quote omits versions) must match cleanly.
    if not are_claim_dates_and_numbers_grounded_in_quote(
        claim_text,
        quote,
        source_title=source_title,
        source_context=source_context,
    ):
        return False

    def _norm_header_cmp(val: Optional[str]) -> str:
        clean_val = (val or "").replace("\u2019", "'").replace("\u2018", "'")
        clean_val = re.sub(r"[^\w\s.]", " ", clean_val.casefold())
        return re.sub(r"\s+", " ", clean_val).strip()

    norm_quote_plain = _norm_header_cmp(quote)
    norm_title_plain = _norm_header_cmp(source_title)
    quote_word_count = len((quote or "").split())

    claim_tokens = extract_meaningful_tokens(claim_text)
    quote_tokens = extract_meaningful_tokens(quote)
    claim_distinctive = claim_tokens - _GENERIC_HEADER_WORDS
    quote_distinctive = quote_tokens - _GENERIC_HEADER_WORDS

    canon_claim_dates = set(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", canonicalize_dates(claim_text)))
    canon_quote_dates = set(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", canonicalize_dates(quote)))
    shared_dates = canon_claim_dates & canon_quote_dates

    # Reject short bare page-title or section-header echoes when they lack distinctive claim predicates
    if not shared_dates and quote_word_count <= 7 and re.match(
        r"^(?:what['’]?s\s+new|what\s+is\s+new|overview\s+of|introduction\s+to|changelog|release\s+notes|documentation)\b",
        (quote or "").strip(),
        flags=re.IGNORECASE,
    ):
        return False

    if norm_title_plain and (
        norm_quote_plain == norm_title_plain
        or (quote_word_count <= 8 and norm_quote_plain and norm_quote_plain in norm_title_plain)
    ):
        overlap_dist = claim_distinctive & quote_distinctive
        if not shared_dates and len(overlap_dist) < len(claim_distinctive):
            return False

    shared_distinctive = claim_distinctive & quote_distinctive
    denom = max(1, len(claim_distinctive))
    distinctive_ratio = len(shared_distinctive) / denom

    if shared_dates and (claim_tokens & quote_tokens):
        return True

    if len(claim_distinctive) >= 5:
        if len(shared_distinctive) >= 2 and distinctive_ratio >= 0.20:
            return True
    elif len(shared_distinctive) >= 1 and distinctive_ratio >= 0.25:
        return True

    if similarity_score is not None and similarity_score >= 0.38 and (claim_tokens & quote_tokens):
        return True

    return False


_CLAIM_NUMERIC_METRIC_RE = re.compile(r"\b\d+(?:\.\d+)?%|\b(?:19|20)\d{2}\b")
_CURRENCY_DECIMAL_RE = re.compile(r"[$€£¥₹]\s*\d+(?:\.\d+)+")
_YYYY_DOT_DATE_RE = re.compile(r"\b(?:19|20)\d{2}\.\d{1,2}\.\d{1,2}\b")
_VERSION_TOKEN_RE = re.compile(
    r"(?<![.\d])\bv?(\d+\.\d+(?:\.\d+)*)\b(?!(?:\.\d|%|[a-z]*\s*%|[xmskgbt]{1,3}\b))",
    re.IGNORECASE,
)


def extract_version_identifiers(text: str) -> Tuple[str, ...]:
    """
    Extract exact dotted software/product version identifiers (e.g. '3.14', '3.14.4', '16.2'),
    excluding currency amounts, percentages, measurement units, and YYYY.MM.DD dates.
    """
    if not text:
        return ()
    cleaned = _CURRENCY_DECIMAL_RE.sub(" ", text)
    cleaned = _YYYY_DOT_DATE_RE.sub(" ", cleaned)
    found: List[str] = []
    for match in _VERSION_TOKEN_RE.finditer(cleaned):
        ver = match.group(1)
        if ver not in found:
            found.append(ver)
    return tuple(found)


def _parse_version_tuple(ver: str) -> Tuple[int, ...]:
    return tuple(int(p) for p in ver.split("."))


def _strip_version_tokens(text: str) -> str:
    cleaned = _CURRENCY_DECIMAL_RE.sub(" ", text or "")
    cleaned = _YYYY_DOT_DATE_RE.sub(" ", cleaned)
    return _VERSION_TOKEN_RE.sub(" ", cleaned)


def _are_claim_versions_grounded(
    claim_text: str,
    exact_quote: str,
    *,
    source_title: Optional[str] = None,
    source_context: Optional[str] = None,
) -> bool:
    """
    Enforce exact version grounding across generic software/product releases:
    - Prevent patch-version truncation or mutation (e.g. '3.14.4' vs '3.14' or '3.14.2').
    - Allow major.minor ('X.Y') to match initial GA 'X.Y.0' only when evidence is not scoped
      to a non-zero patch release ('X.Y.Z', Z > 0).
    - Check source_title / source_context when exact_quote omits version identifiers
      (e.g. 'Release date: April 7, 2026' on a 'Product 3.14.4' release page).
    """
    claim_vers = [_parse_version_tuple(v) for v in extract_version_identifiers(claim_text)]
    quote_vers = [_parse_version_tuple(v) for v in extract_version_identifiers(exact_quote)]

    title_vers = [_parse_version_tuple(v) for v in extract_version_identifiers(source_title or "")]
    if title_vers:
        scope_vers = title_vers
    elif source_context:
        scope_vers = [_parse_version_tuple(v) for v in extract_version_identifiers(source_context)]
    else:
        scope_vers = []

    def _matches_pool(c_ver: Tuple[int, ...], pool: List[Tuple[int, ...]]) -> bool:
        if not pool:
            return False
        if c_ver in pool:
            return True
        # Initial GA 'X.Y' <-> 'X.Y.0' only when pool does NOT contain a conflicting patch X.Y.Z (Z > 0)
        if len(c_ver) == 2:
            ga_tuple = (c_ver[0], c_ver[1], 0)
            has_patch_conflict = any(
                len(pv) >= 3 and pv[:2] == c_ver and pv[2] > 0 for pv in pool
            )
            if ga_tuple in pool and not has_patch_conflict:
                return True
        return False

    if claim_vers:
        if quote_vers:
            for cv in claim_vers:
                if not _matches_pool(cv, quote_vers):
                    return False
                # Even if quote casually mentions X.Y, reject if a different patch X.Y.Z (Z>0)
                # dominates quote_vers without X.Y.0 when X.Y itself was omitted cleanly.
                if len(cv) == 2 and cv not in quote_vers:
                    if any(len(qv) >= 3 and qv[:2] == cv and qv[2] > 0 for qv in quote_vers):
                        return False
            return True

        # Quote omitted dotted version identifiers (e.g. bare dateline "Release date: ...")
        if scope_vers:
            return all(_matches_pool(cv, scope_vers) for cv in claim_vers)
        return True

    # Claim has no dotted version: check if claim uses a bare major integer version (e.g. "Postgres 16")
    # while quote or source scope specifically refers to a non-zero minor/patch (e.g. "16.4").
    pool_to_check = quote_vers if quote_vers else scope_vers
    if not pool_to_check:
        return True

    claim_rem = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", canonicalize_dates(claim_text))
    bare_ints = {
        int(m)
        for m in re.findall(r"\b\d+\b", claim_rem)
        if not (1900 <= int(m) <= 2099)
    }
    if not bare_ints:
        return True

    quote_bare_ints = {
        int(m)
        for m in re.findall(r"\b\d+\b", _strip_version_tokens(canonicalize_dates(exact_quote)))
    }
    for pv in pool_to_check:
        if len(pv) >= 2 and pv[0] in bare_ints and pv[1] > 0:
            # Allow only if standalone major (or major.0) is also present in the quote itself
            if pv[0] not in quote_bare_ints and (pv[0], 0) not in pool_to_check:
                return False
    return True


def are_claim_dates_and_numbers_grounded_in_quote(
    claim_text: str,
    exact_quote: str,
    *,
    source_title: Optional[str] = None,
    source_context: Optional[str] = None,
) -> bool:
    """
    Verify that calendar dates, years, version identifiers, and percentage metrics
    asserted in claim_text match exact_quote (and source_title/context when quote omits versions).
    """
    if not claim_text or not exact_quote:
        return False

    canon_claim = canonicalize_dates(claim_text)
    canon_quote = canonicalize_dates(exact_quote)

    claim_dates = set(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", canon_claim))
    quote_dates = set(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", canon_quote))
    if claim_dates and not claim_dates.issubset(quote_dates):
        return False

    claim_rem = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", canon_claim)
    quote_rem = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", canon_quote)
    # Years inside quote_dates still satisfy standalone year references in claim_text
    quote_years_from_dates = {d[:4] for d in quote_dates}

    claim_metrics = set(_CLAIM_NUMERIC_METRIC_RE.findall(claim_rem))
    quote_metrics = set(_CLAIM_NUMERIC_METRIC_RE.findall(quote_rem)) | quote_years_from_dates
    if claim_metrics and not claim_metrics.issubset(quote_metrics):
        return False

    return _are_claim_versions_grounded(
        claim_text,
        exact_quote,
        source_title=source_title,
        source_context=source_context,
    )


def strip_markdown_fences(response: str) -> str:
    """Extract content from a markdown code fence even after brief preamble prose."""
    text = (response or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        return text.rsplit("```", 1)[0].strip()

    start_brace = text.find("{")
    start_bracket = text.find("[")
    if start_bracket != -1 and (start_brace == -1 or start_bracket < start_brace):
        return text
    fence_start = text.find("```")
    if fence_start != -1 and (start_brace == -1 or fence_start < start_brace):
        fenced_body = text[fence_start + 3 :]
        if "\n" in fenced_body:
            fenced_body = fenced_body.split("\n", 1)[1]
        return fenced_body.rsplit("```", 1)[0].strip()
    return text


def sanitize_complete_json_text(text: str) -> str:
    """
    Repair benign JSON formatting quirks (literal control chars inside strings
    and trailing commas before '}' or ']') without closing truncated objects.
    """
    out: List[str] = []
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                out.append(ch)
                escaped = False
            elif ch == "\\":
                out.append(ch)
                escaped = True
            elif ch == '"':
                out.append(ch)
                in_string = False
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
        else:
            out.append(ch)
            if ch == '"':
                in_string = True

    cleaned = "".join(out)
    out2: List[str] = []
    in_str2 = False
    esc2 = False
    n = len(cleaned)
    i = 0
    while i < n:
        ch = cleaned[i]
        if in_str2:
            out2.append(ch)
            if esc2:
                esc2 = False
            elif ch == "\\":
                esc2 = True
            elif ch == '"':
                in_str2 = False
            i += 1
            continue

        if ch == '"':
            in_str2 = True
            out2.append(ch)
            i += 1
            continue

        if ch == ",":
            j = i + 1
            while j < n and cleaned[j] in " \t\r\n":
                j += 1
            if j < n and cleaned[j] in "}]":
                i += 1
                continue
        out2.append(ch)
        i += 1

    return "".join(out2)


def parse_llm_json_object(raw_text: str, *, source_name: str = "Qwen") -> Dict[str, Any]:
    """
    Parse a root JSON object from LLM text output, stripping fences/preamble and
    sanitizing benign control chars/trailing commas without masking truncated JSON.
    """
    response = strip_markdown_fences(raw_text or "")
    if not response:
        raise ValueError(f"{source_name} did not return valid JSON: {raw_text}")

    try:
        result = json.loads(response)
    except json.JSONDecodeError:
        stripped = response.lstrip()
        if stripped.startswith("["):
            raise ValueError(f"{source_name} response must be a JSON object.")

        start_index = response.find("{")
        if start_index == -1:
            raise ValueError(f"{source_name} did not return valid JSON: {response}")

        candidate = response[start_index:]
        decoder = json.JSONDecoder()
        try:
            result, _ = decoder.raw_decode(candidate)
        except json.JSONDecodeError as exc:
            sanitized = sanitize_complete_json_text(candidate)
            try:
                result, _ = decoder.raw_decode(sanitized)
            except json.JSONDecodeError as exc2:
                raise ValueError(
                    f"{source_name} did not return valid JSON (incomplete or malformed root object): {response}"
                ) from (exc2 or exc)

    if not isinstance(result, dict):
        raise ValueError(f"{source_name} response must be a JSON object.")

    return result
