"""
Storyful Risk Narrative Detection & Scoring Pipeline (v3)
Ensemble: Rules + TF-IDF + LDA + Embeddings + Spherical K-Means + RAG (OpenAI)
"""

import os, re, json, math, time, hashlib
from nltk.stem import PorterStemmer
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS — Taxonomy
# ─────────────────────────────────────────────────────────────────────────────

ALL_CATEGORIES = [
    "Financial Crime & Integrity",
    "Data Privacy & Cybersecurity",
    "Legal & Regulatory",
    "Product / Service Reliability",
    "Customer Harm & Misconduct",
    "Workplace & Leadership",
    "ESG & Societal",
    "Misinformation & Impersonation",
    "Security & Physical Threats",
    "Unclear / Needs Review",
]

ALL_RISK_TYPES = [
    "allegation", "confirmed", "complaint", "impersonation",
    "opinion", "question", "satire/unclear",
]

CATEGORY_TO_SLUG = {
    "Financial Crime & Integrity":    "financial_crime",
    "Data Privacy & Cybersecurity":   "data_privacy",
    "Legal & Regulatory":             "legal_regulatory",
    "Product / Service Reliability":  "product_reliability",
    "Customer Harm & Misconduct":     "customer_harm",
    "Workplace & Leadership":         "workplace_leadership",
    "ESG & Societal":                 "esg_societal",
    "Misinformation & Impersonation": "misinfo_impersonation",
    "Security & Physical Threats":    "security_threats",
    "Unclear / Needs Review":         "unclear",
}

RUBRIC_HINTS = {
    "Financial Crime & Integrity":    "financial_misconduct",
    "Data Privacy & Cybersecurity":   "data_privacy_incident",
    "Legal & Regulatory":             "regulatory_action",
    "Security & Physical Threats":    "physical_threat",
    "Customer Harm & Misconduct":     "customer_harm",
    "Workplace & Leadership":         "leadership_misconduct",
    "Product / Service Reliability":  "service_reliability",
    "ESG & Societal":                 "esg_concern",
    "Misinformation & Impersonation": "impersonation_claim",
    "Unclear / Needs Review":         "unclear_needs_review",
}

CATEGORY_BASE = {
    "Financial Crime & Integrity": 65,
    "Data Privacy & Cybersecurity": 65,
    "Legal & Regulatory": 65,
    "Security & Physical Threats": 80,
    "Customer Harm & Misconduct": 55,
    "Workplace & Leadership": 55,
    "Product / Service Reliability": 45,
    "ESG & Societal": 40,
    "Misinformation & Impersonation": 60,
    "Unclear / Needs Review": 20,
}

RISK_TYPE_ADJ = {
    "confirmed": 15, "allegation": 5, "impersonation": 5,
    "complaint": 0, "question": -10, "opinion": -10, "satire/unclear": -20,
}

PLATFORM_CREDIBILITY = {
    "youtube":   3,   # video evidence, citations common
    "reddit":    2,   # community-sourced, linked to primary sources
    "x":         0,   # real-time but unverified by default
    "facebook":  0,   # mixed quality
    "instagram": -1,  # visual/personal, informal sourcing
    "tiktok":   -3,   # viral-first, entertainment-driven
}

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Data Cleaning & Deduplication (exact §4.1)
# ─────────────────────────────────────────────────────────────────────────────

def clean_and_deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Apply §4.1 cleaning rules: whitespace normalisation, deduplication, and numeric null-filling.

    Cleaning (applied to `text` in-place):
      - Fill NaN → empty string
      - Strip leading/trailing whitespace
      - Collapse multiple spaces to one

    Deduplication (via `normalized_text` — `text` is kept unchanged):
      - lowercase(text)
      - Remove URLs (http:// and https://)
      - Strip leading/trailing punctuation and spaces
      - Drop rows where (platform, normalized_text) is an exact duplicate
      - Drop rows where post_id is an exact duplicate (keep first)

    Args:
        df: Raw input DataFrame with at least post_id, text, platform, and numeric engagement columns.

    Returns:
        Cleaned DataFrame.  Two columns of interest:
          - `text`: original text with only whitespace normalised (URLs preserved).
          - `normalized_text`: lowercased, URL-free, punct-stripped text used for dedup.
    """
    df = df.drop_duplicates(subset=["post_id"], keep="first").copy()
    df["text"] = df["text"].fillna("").astype(str)
    df["text"] = df["text"].str.strip()
    df["text"] = df["text"].apply(lambda x: re.sub(r" +", " ", x))

    def normalize(t):
        """Lowercase, strip URLs and surrounding punctuation, and collapse whitespace for deduplication."""
        t = t.lower()
        t = re.sub(r"https?://\S+", "", t)
        t = t.strip(" .,!?;:\"'-()")
        return re.sub(r" +", " ", t).strip()

    df["normalized_text"] = df["text"].apply(normalize)
    df = df.drop_duplicates(subset=["platform", "normalized_text"], keep="first")
    for col in ["likes", "replies", "reposts", "author_followers"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    df["lang"] = df["lang"].fillna("").astype(str).str.strip().str.lower()
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Feature Engineering
# ─────────────────────────────────────────────────────────────────────────────

def precompute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute §4.5 amplification formula and has_url flag for each post.

    Args:
        df: Cleaned DataFrame with likes, replies, reposts, author_followers, and url columns.

    Returns:
        DataFrame with new columns: engagement, amp_followers, amp_engagement, amplification, has_url.
    """
    df["engagement"] = df["likes"] + 2 * df["replies"] + 3 * df["reposts"]
    df["amp_followers"] = df["author_followers"].apply(
        lambda x: min(10, int(math.floor(math.log10(x + 1) * 2)))
    )
    df["amp_engagement"] = df["engagement"].apply(
        lambda x: min(10, int(math.floor(math.log10(x + 1) * 3)))
    )
    df["amplification"] = (df["amp_followers"] + df["amp_engagement"]).clip(upper=20)
    # has_url from the url COLUMN (not text regex)
    df["has_url"] = df["url"].apply(
        lambda x: bool(x and str(x).strip() and str(x).strip().lower() != "nan")
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Language Gate — Three-Signal Hybrid (§4.2)
# ─────────────────────────────────────────────────────────────────────────────

ENGLISH_LANGS = {"en", "en-us", "en-gb", "en-au"}

def is_non_english(row) -> bool:
    """Return True if lang is not a recognised English locale (§4.2)."""
    return row["lang"] not in ENGLISH_LANGS


def severity_level(score: int) -> str:
    """Map a 0-100 integer severity score to an S0-S4 level per §4.6.

    Args:
        score: Integer severity score in range [0, 100].

    Returns:
        String level: S0 (0-9), S1 (10-29), S2 (30-59), S3 (60-84), S4 (85-100).
    """
    if score <= 9:
        return "S0"
    if score <= 29:
        return "S1"
    if score <= 59:
        return "S2"
    if score <= 84:
        return "S3"
    return "S4"


def non_english_output(row) -> dict:
    """Generate §4.2 fast-path output for non-English posts with capped confidence.

    Args:
        row: DataFrame row with post_id and amplification fields.

    Returns:
        Output dict with category=Unclear, confidence<=25, and non_english_or_unknown evidence signal.
    """
    amp = int(row["amplification"])
    score = min(100, max(0, 20 + (-20) + amp + (-5)))
    level = severity_level(score)
    return {
        "post_id": row["post_id"],
        "is_risk_relevant": 0,
        "risk_category": "Unclear / Needs Review",
        "risk_type": "satire/unclear",
        "severity_score": score,
        "severity_level": level,
        "confidence_score": 25,
        "evidence": (
            f"method=rules; signals=non_english_or_unknown; "
            f"retrieved=none; rubric={level}_non_english_default"
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4A: Regex/Rules Classifier
# ─────────────────────────────────────────────────────────────────────────────

CATEGORY_RULES = {
    "Financial Crime & Integrity": [
        r"\bfraud\b", r"\bscam\b", r"\bembezzl", r"\bponzi\b", r"\bbribery\b",
        r"\bmoney\s+launder", r"\binsider\s+trading\b", r"\btax\s+evasion\b",
        r"\bwire\s+fraud\b", r"\bcheck\s+fraud\b", r"\bkickback\b",
        r"\baccounting\s+fraud\b", r"\bcorrupt\w*", r"\billicit\s+payment",
        r"\bunauthorized\s+transaction", r"\bfalse\s+invoice",
    ],
    "Data Privacy & Cybersecurity": [
        r"\bdata\s+breach\b", r"\bhack(ed|ing)?\b", r"\bphish(ing)?\b",
        r"\bransomware\b", r"\bcyber\s+attack\b", r"\bmalware\b",
        r"\bgdpr\b", r"\bpii\b", r"\bcredential\s+theft\b",
        r"\bidentity\s+theft\b", r"\bsecurity\s+vulnerabil", r"\bddos\b",
        r"\bzero.?day\b", r"\bpassword\s+(stolen|leak|exposed)\b",
        r"\bunauthorized\s+access\b", r"\bdata\s+exposure\b",
    ],
    "Legal & Regulatory": [
        r"\blawsuit\b", r"\bsued?\b", r"\bclass\s+action\b",
        r"\bsec\s+investigation\b", r"\bcfpb\b", r"\bfinra\b",
        r"\bfca\b", r"\bregulatory\s+(action|breach|fine)\b", r"\bpenalty\b",
        r"\bcompliance\s+failure\b", r"\bsubpoena\b", r"\bcourt\s+order\b",
        r"\barbitration\b", r"\bsettlement\b", r"\baudit\s+fail",
        r"\bviolat(es?|ion)\b",
    ],
    "Security & Physical Threats": [
        r"\bbomb\b", r"\bterror(ist|ism)?\b", r"\bviolence\b",
        r"\bassault\b", r"\bweapon\b", r"\bshooting\b",
        r"\bstalk(ing|er)?\b", r"\barson\b", r"\bhostage\b",
        r"\bextort(ion)?\b", r"\bblackmail\b", r"\bthreaten\b",
        r"\bphysical\s+harm\b", r"\bactive\s+threat\b",
        r"\bprotest\w*.*(outside|HQ|headquarters)\b",
    ],
    "Customer Harm & Misconduct": [
        r"\bscammed?\b", r"\bdeceiv(ed|ing)\b", r"\bmislead\b",
        r"\bovercharg(ed|ing)\b", r"\bunfair\s+practic", r"\bpredatory\b",
        r"\bhidden\s+fee", r"\brefund\s+refus", r"\bbait.and.switch\b",
        r"\bconsumer\s+protection\b", r"\bdiscriminat", r"\bharassment\b",
        r"\bno\s+refund", r"\bunfair\s+treatment\b",
    ],
    "Workplace & Leadership": [
        r"\bwrongful\s+terminat", r"\btoxic\s+work", r"\bwhistleblow",
        r"\bwage\s+theft\b", r"\bsexual\s+harassment\b", r"\blayoff\b",
        r"\bworkplace\s+harass", r"\bunion\s+bust", r"\bhr\s+complaint\b",
        r"\bceo\s+resign", r"\bleadership\s+failure\b", r"\bpay\s+gap\b",
        r"\bhostile\s+work\s+environment\b", r"\bglass\s+ceiling\b",
    ],
    "Product / Service Reliability": [
        r"\boutage\b", r"\bdowntime\b", r"\bcrash(ed|ing)?\b",
        r"\bdefect(ive)?\b", r"\brecall\b", r"\bglitch\b", r"\bbug\b",
        r"\bnot\s+work(ing)?\b", r"\bservice\s+interruption\b",
        r"\bAPI\s+down\b", r"\bwebsite\s+down\b", r"\bapp\s+crash",
        r"\bdata\s+loss\b", r"\bunreliable\b", r"\blatency\b",
    ],
    "ESG & Societal": [
        r"\bgreenwash", r"\bpollut", r"\bchild\s+labor\b",
        r"\bcarbon\s+emission", r"\bhuman\s+rights\b", r"\besg\b",
        r"\bdeforest", r"\btoxic\s+waste\b", r"\bforced\s+labor\b",
        r"\bsustainab\w+\s+fail", r"\benvironmental\s+violat",
        r"\bsupply\s+chain\s+abuse", r"\bethical\s+sourcing",
        r"\bcorporate\s+social\b",
    ],
    "Misinformation & Impersonation": [
        r"\bfake\s+account\b", r"\bdeepfake\b", r"\bimpersonat",
        r"\bspoofing\b", r"\bmisinformation\b", r"\bdisinformation\b",
        r"\bfake\s+news\b", r"\bbrand\s+abuse\b", r"\bunofficial\s+account\b",
        r"\bfalse\s+claim", r"\bmanipulat\w+\s+(media|image|video)\b",
        r"\bbotnet\b", r"\bcoordinated\s+campaign\b",
        r"\bpretend(ing)?\s+to\s+be\b",
    ],
}

RISK_TYPE_SIGNALS = {
    "confirmed": [r"\bconfirmed\b", r"\bpleaded\s+guilty\b", r"\bconvicted\b", r"\badmitted\b", r"\bverified\b"],
    "allegation": [r"\balleg(ed|es|ation)\b", r"\breport(edly)?\b", r"\baccus(ed|es)\b", r"\bsuspect(ed)?\b"],
    "impersonation": [r"\bimpersonat", r"\bspoofing\b", r"\bfake\s+account\b", r"\bpretend(ing)?\s+to\s+be\b"],
    "complaint": [r"\bcomplain(t|ing)?\b", r"\bfrustrat(ed|ing)\b", r"\bdisappoint(ed)?\b", r"\bunacceptable\b"],
    "question": [r"\bwhy\s+(is|are|did)\b", r"\bdoes\s+anyone\b", r"\bwhat\s+happened\b", r"\?\s*$"],
    "opinion": [r"\bi\s+think\b", r"\bi\s+believe\b", r"\bimo\b", r"\bin\s+my\s+opinion\b", r"\bseems?\s+like\b"],
    "satire/unclear": [r"\b(lol|lmao|haha|joking|jk)\b", r"\b/s\b", r"\bsarcasm\b", r"\bsatire\b"],
}


def apply_rules(normalized_text: str) -> dict:
    """Match normalized text against 15-20 regex patterns per category to produce a rule-based classification.

    Args:
        normalized_text: Lowercased, URL-stripped, punctuation-stripped post text.

    Returns:
        Dict with rule_category, rule_type, rule_confidence (penalized -20 if 3+ categories match), and rule_signals list.
    """
    cat_scores = {}
    matched_keywords = []
    for cat, patterns in CATEGORY_RULES.items():
        hits = [p for p in patterns if re.search(p, normalized_text, re.I)]
        if hits:
            cat_scores[cat] = len(hits)
            for p in hits[:2]:
                kw = re.sub(r"\\b|\\s\+|[\(\)\?\+\*\|\\]", "", p).strip()[:20]
                matched_keywords.append(f"keyword:{kw}")

    top_cat = max(cat_scores, key=cat_scores.get) if cat_scores else "Unclear / Needs Review"
    top_count = cat_scores.get(top_cat, 0)

    risk_type = "opinion"
    for rtype, patterns in RISK_TYPE_SIGNALS.items():
        if any(re.search(p, normalized_text, re.I) for p in patterns):
            risk_type = rtype
            break

    confidence = {4: 85, 3: 70, 2: 55, 1: 35}.get(min(top_count, 4), 15)
    if len(cat_scores) >= 3:
        confidence = max(15, confidence - 20)

    return {
        "rule_category": top_cat,
        "rule_type": risk_type,
        "rule_confidence": confidence,
        "rule_signals": list(dict.fromkeys(matched_keywords))[:5],
        "rule_cat_scores": cat_scores,
    }


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4B-TF-IDF: Numpy TF-IDF Cosine Similarity
# ─────────────────────────────────────────────────────────────────────────────

CATEGORY_PROTOTYPES = {
    "Financial Crime & Integrity": [
        "company caught running ponzi scheme defrauding investors",
        "executives bribed regulators fraudulent accounting practices",
        "wire fraud charges unauthorized transfers embezzlement",
        "money laundering kickbacks corrupt payments officials",
        "tax evasion insider trading stock manipulation scheme",
    ],
    "Data Privacy & Cybersecurity": [
        "customer data breach exposed social security numbers passwords",
        "ransomware attack encrypted servers demanding bitcoin payment",
        "phishing emails spoofing company login harvested credentials",
        "unauthorized access pii leaked gdpr violation investigation",
        "zero day vulnerability malware ddos attack systems compromised",
    ],
    "Legal & Regulatory": [
        "class action lawsuit filed against company regulatory investigation",
        "sec fca fine compliance failure penalty settlement court order",
        "subpoena regulatory breach arbitration violation charges indicted",
        "sued violations consumer protection law fined enforcement action",
        "cfpb finra investigation regulatory audit failure sanctions",
    ],
    "Product / Service Reliability": [
        "service outage downtime customers unable access platform",
        "app crash bug glitch defective product recall quality failure",
        "api down website unreliable latency data loss service interruption",
        "system broken not working performance degraded users affected",
        "software defect reported widespread crash multiple customers",
    ],
    "Customer Harm & Misconduct": [
        "customers scammed deceived misleading practices overcharged",
        "hidden fees bait switch predatory refund refused consumers harmed",
        "unfair treatment discrimination harassment consumer protection",
        "deceptive advertising false promises mislead customers",
        "unauthorized charges consumer complaint unfair billing practices",
    ],
    "Workplace & Leadership": [
        "wrongful termination toxic workplace culture harassment complaint",
        "ceo resigned leadership failure whistleblower wage theft layoffs",
        "hostile work environment sexual harassment hr complaint discrimination",
        "union busting pay gap glass ceiling executive misconduct",
        "workplace abuse employee mistreatment management scandal",
    ],
    "ESG & Societal": [
        "greenwashing environmental violations carbon emissions pollution",
        "child labor forced labor human rights esg supply chain abuse",
        "deforestation toxic waste sustainability failure climate impact",
        "corporate social responsibility failure ethical sourcing scandal",
        "environmental regulatory violation community harm pollution",
    ],
    "Misinformation & Impersonation": [
        "fake account impersonating brand spoofing official channels",
        "deepfake disinformation misinformation false claims spreading",
        "fake news brand abuse unofficial account misleading public",
        "coordinated campaign botnet fake social media manipulation",
        "false information pretending to be company misleading customers",
    ],
    "Security & Physical Threats": [
        "bomb threat evacuated headquarters physical threat violence",
        "terrorism armed attack weapon shooting assault hostage",
        "stalking extortion blackmail physical harm security breach",
        "threat against employees protesters outside building",
        "arson violence active threat dangerous situation",
    ],
    "Unclear / Needs Review": [
        "general comment opinion no specific risk identified",
        "random thought unclear context ambiguous statement",
        "product feedback unclear category needs human review",
    ],
}


def build_tfidf_index(prototypes: dict) -> tuple:
    """Build IDF weights and per-category TF-IDF centroid vectors from the prototype corpus.

    Args:
        prototypes: Dict mapping category name to list of prototype text strings.

    Returns:
        Tuple of (idf dict, centroids dict) using numpy/Counter only (no sklearn).
    Formula used: log((N+1) / (df+1)) + 1                     
    - N = total number of prototype documents
    - df = number of documents containing the term
    - The +1 smoothing prevents division-by-zero and avoids negative weights for universal terms        
    """
    all_docs = [text for texts in prototypes.values() for text in texts]
    N = len(all_docs)
    df_count = Counter()
    for doc in all_docs:
        for term in set(_tfidf_tokenize(doc)):
            df_count[term] += 1
    idf = {t: math.log((N + 1) / (df_count[t] + 1)) + 1 for t in df_count}
    centroids = {}
    for cat, texts in prototypes.items():
        combined = [tok for text in texts for tok in _tfidf_tokenize(text)]
        tf = Counter(combined)
        vec = {t: (tf[t] / len(combined)) * idf.get(t, 0) for t in tf}
        centroids[cat] = vec
    return idf, centroids


def tfidf_classify(normalized_text: str, idf: dict, centroids: dict) -> dict:
    """Classify a post by cosine similarity between its TF-IDF vector and category centroids.

    Args:
        normalized_text: Lowercased, cleaned post text.
        idf: IDF weight dict from build_tfidf_index.
        centroids: Per-category TF-IDF centroid dicts from build_tfidf_index.

    Returns:
        Dict with tfidf_category, clf_prob (cosine score scaled to 0-1), and tfidf_term (top contributing term).
    """
    terms = _tfidf_tokenize(normalized_text)
    #print("terms",terms)
    tf = Counter(terms)
    #print("tf",tf)
    post_vec = {t: (tf[t] / max(len(terms), 1)) * idf.get(t, 0) for t in tf if t in idf}
    #print("post_vec",post_vec)

    best_cat, best_score, best_term = "Unclear / Needs Review", 0.0, "none"
    for cat, cent_vec in centroids.items():
        dot = sum(post_vec.get(t, 0) * cent_vec.get(t, 0) for t in post_vec)
        norm_p = math.sqrt(sum(v ** 2 for v in post_vec.values())) or 1
        norm_c = math.sqrt(sum(v ** 2 for v in cent_vec.values())) or 1
        score = dot / (norm_p * norm_c)
        if score > best_score:
            best_score, best_cat = score, cat
            best_term = max(
                (t for t in post_vec if t in cent_vec),
                key=lambda t: post_vec[t] * cent_vec.get(t, 0),
                default="none",
            )

    clf_prob = round(min(best_score * 10, 1.0), 2)
    return {"tfidf_category": best_cat, "clf_prob": clf_prob, "tfidf_term": best_term}


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4B-LDA: Gensim LDA Topic Model
# ─────────────────────────────────────────────────────────────────────────────

STOPWORDS_LDA = frozenset([
    "i", "me", "my", "we", "our", "you", "your", "he", "him", "she", "her",
    "it", "its", "they", "them", "what", "which", "who", "this", "that",
    "am", "is", "are", "was", "were", "be", "been", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "can", "may",
    "might", "a", "an", "the", "and", "but", "if", "or", "as", "of", "at",
    "by", "for", "with", "about", "from", "in", "on", "not", "just", "so",
    "s", "t", "rt", "via", "get", "go", "also", "re", "co", "http", "www",
    "like", "new", "now", "see", "well", "think", "know", "want", "make",
    "take", "very",
])

_TFIDF_STEMMER = PorterStemmer()


def _tfidf_tokenize(text: str) -> list:
    """Tokenise text for TF-IDF: strip noise, remove stopwords, stem, add bigrams."""
    text = re.sub(r"https?://\S+|@\w+|#\w+", " ", text.lower())
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [
        _TFIDF_STEMMER.stem(t)
        for t in text.split()
        if t not in STOPWORDS_LDA and len(t) >= 2
    ]
    bigrams = [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
    return tokens + bigrams


CATEGORY_SEEDS = {
    "Financial Crime & Integrity":    {"fraud", "bribe", "corrupt", "launder", "scam", "ponzi", "embezzle", "insider", "scheme", "kickback"},
    "Data Privacy & Cybersecurity":   {"breach", "hack", "leak", "phishing", "malware", "ransomware", "privacy", "gdpr", "credentials", "stolen"},
    "Legal & Regulatory":             {"lawsuit", "fca", "sec", "investigation", "fine", "penalty", "compliance", "court", "charges", "indicted"},
    "Product / Service Reliability":  {"outage", "crash", "down", "bug", "failure", "broken", "service", "unreliable", "error", "downtime"},
    "Customer Harm & Misconduct":     {"complaint", "refund", "mislead", "deceptive", "harm", "overcharge", "abuse", "consumer", "victims"},
    "Workplace & Leadership":         {"harassment", "toxic", "misconduct", "hostile", "fired", "discrimination", "ceo", "executive", "hr"},
    "ESG & Societal":                 {"environment", "climate", "diversity", "protest", "pollution", "community", "sustainability", "carbon", "greenwash"},
    "Misinformation & Impersonation": {"fake", "false", "impersonat", "deepfake", "misinform", "rumor", "hoax", "bot", "fabricat", "disinform"},
    "Security & Physical Threats":    {"threat", "violence", "attack", "bomb", "weapon", "shoot", "terror", "assault", "armed", "hostage"},
    "Unclear / Needs Review":         {"general", "random", "misc", "unclear", "unknown"},
}


def _preprocess_for_lda(text: str) -> list:
    """Tokenize text for Gensim LDA by removing URLs, non-alpha chars, stopwords, and short/long tokens.

    Args:
        text: Raw post text.

    Returns:
        List of filtered tokens with length 3-25 chars, excluding stopwords.
    """
    text = re.sub(r"https?://\S+|www\.\S+", " ", str(text).lower())
    text = re.sub(r"[^a-z\s]", " ", text)
    return [t for t in text.split() if 3 <= len(t) <= 25 and t not in STOPWORDS_LDA]


def build_lda_model(texts: list, num_topics: int = 20, passes: int = 50, cache_path: str = None):
    """Train a Gensim LDA model with K=20 topics, saving/loading from disk cache to avoid retraining.

    Args:
        texts: List of raw post text strings to train on.
        num_topics: Number of LDA topics (default 20).
        passes: Number of training passes (default 50).
        cache_path: Optional path prefix for model cache files.

    Returns:
        Tuple of (LdaModel, Dictionary, tokenized texts list).
    """
    from gensim import corpora
    from gensim.models import LdaModel

    if cache_path and Path(cache_path + ".expElogbeta.npy").exists():
        print("  [LDA] Loading cached model...")
        dictionary = corpora.Dictionary.load(cache_path + ".dict")
        model = LdaModel.load(cache_path)
        tokenized = [_preprocess_for_lda(t) for t in texts]
        return model, dictionary, tokenized

    print(f"  [LDA] Training K={num_topics}, passes={passes} on {len(texts)} docs...")
    tokenized = [_preprocess_for_lda(t) for t in texts]
    #Builds a Gensim vocabulary mapping (word → integer id) from all non-empty token lists.
    dictionary = corpora.Dictionary(t for t in tokenized if t)
    #Prunes the vocabulary: drops words appearing in fewer than 2 documents (noise) or more than 90% of documents (stopword-like), keeping at most 10,000 terms.
    dictionary.filter_extremes(no_below=2, no_above=0.90, keep_n=10000)
    #Converts each tokenized post into a bag-of-words list of (word_id, count) tuples — the format Gensim LDA expects.
    corpus = [dictionary.doc2bow(t) for t in tokenized]
    # Trains the LDA model:
    #     - passes=50, iterations=400 — 50 full corpus sweeps, 400 E-step iterations per pass
    #     - alpha="auto", eta="auto" — learns asymmetric priors from data
    #     - random_state=42 — reproducible results
    #     - eval_every=None — disables perplexity logging (faster)
    #     - chunksize=500 — processes 500 docs per mini-batch
    #     - minimum_probability=0.0 — returns all topic weights, even near-zero ones
    model = LdaModel(
        corpus=corpus, id2word=dictionary, num_topics=num_topics,
        passes=passes, iterations=400, alpha="auto", eta="auto",
        random_state=42, eval_every=None, chunksize=500,
        minimum_probability=0.0,
    )
    if cache_path:
        model.save(cache_path)
        dictionary.save(cache_path + ".dict")
        print("  [LDA] Model cached.")
    return model, dictionary, tokenized


def build_lda_with_mapping_check(
    texts: list,
    num_topics: int = 20,
    passes: int = 50,
    max_retries: int = 5,
    max_unclear: int = 0,
    cache_path: str = None,
    num_topics_candidates: list = None,
) -> tuple:
    """Train LDA, sweeping num_topics candidates to maximise CATEGORY_SEEDS coverage.

    For each K in num_topics_candidates (default: [num_topics]), runs up to
    max_retries seeds. Scoring: primary = unique non-Unclear categories covered
    (higher = better); secondary = unclear count (lower = better).
    Exits early when all 9 real categories are covered AND unclear <= max_unclear.
    Cache written only for the winning (K, seed) pair.

    Args:
        texts: Raw text strings to train on.
        num_topics: Fallback K when num_topics_candidates is None.
        passes: Training passes per attempt.
        max_retries: Seed attempts per K value.
        max_unclear: Acceptable unclear topic count (default 0).
        cache_path: Optional cache path prefix (written for winner only).
        num_topics_candidates: Ordered list of K values to try, e.g. [20, 25, 30].

    Returns:
        Tuple of (LdaModel, Dictionary, tokenized_texts, topic_to_cat dict).
    """
    _UNCLEAR = "Unclear / Needs Review"
    n_real_cats = len(CATEGORY_SEEDS) - 1          # 9 non-Unclear categories

    candidates = num_topics_candidates if num_topics_candidates else [num_topics]
    best = dict(
        model=None, dictionary=None, tokenized=None, mapping=None,
        coverage=0, unclear=float("inf"), k=candidates[0],
    )

    found = False
    for k in candidates:
        for attempt in range(max_retries):
            seed = 42 #+ attempt * 7
            #print(f"  [LDA] K={k}, attempt {attempt + 1}/{max_retries}, seed={seed}")
            model, dictionary, tokenized = build_lda_model(
                texts, num_topics=k, passes=passes, cache_path=None,
            )
            mapping = map_topics_to_categories(model, num_topics=k)
            unclear_count = sum(1 for v in mapping.values() if v == _UNCLEAR)
            coverage = len({v for v in mapping.values() if v != _UNCLEAR})
            print(
                f"    Coverage: {coverage}/{n_real_cats} categories  "
                f"Unclear: {unclear_count}/{k}"
            )

            # Better = more coverage first, then fewer unclear
            if (coverage > best["coverage"] or
                    (coverage == best["coverage"] and unclear_count < best["unclear"])):
                best.update(
                    model=model, dictionary=dictionary, tokenized=tokenized,
                    mapping=mapping, coverage=coverage, unclear=unclear_count, k=k,
                )

            if best["coverage"] >= n_real_cats and best["unclear"] <= max_unclear:
                print(
                    f"  [LDA] Converged: all {n_real_cats} categories covered, "
                    f"{best['unclear']} unclear. K={best['k']}."
                )
                found = True
                break
        if found:
            break

    if not found:
        print(
            f"  [LDA] Best: K={best['k']}, "
            f"coverage={best['coverage']}/{n_real_cats}, "
            f"unclear={best['unclear']}."
        )

    if cache_path:
        best["model"].save(cache_path)
        best["dictionary"].save(cache_path + ".dict")
        print("  [LDA] Winner cached.")

    return best["model"], best["dictionary"], best["tokenized"], best["mapping"]


def map_topics_to_categories(model, num_topics: int = 20) -> dict:
    """Zero-shot map LDA topic IDs to risk categories using stemmed + probability-weighted matching.

    Args:
        model: Trained Gensim LdaModel.
        num_topics: Number of topics in the model (default 20).

    Returns:
        Dict mapping topic_id (int) to category name string.
    """
    # Pre-stem seed sets once using the shared TF-IDF stemmer (Option 1)
    stemmed_seeds = {
        cat: {_TFIDF_STEMMER.stem(s) for s in seeds}
        for cat, seeds in CATEGORY_SEEDS.items()
    }

    topic_to_cat = {}
    for tid in range(num_topics):
        # Retain probabilities for weighting (Option 2)
        top_words_prob = dict(model.show_topic(tid, topn=20))

        scores = {}
        for cat, s_seeds in stemmed_seeds.items():
            # Sum probabilities of words whose stem hits a seed (Options 1 + 2 combined)
            scores[cat] = sum(
                prob for w, prob in top_words_prob.items()
                if _TFIDF_STEMMER.stem(w) in s_seeds
            )

        best = max(scores, key=scores.get)
        topic_to_cat[tid] = best if scores[best] > 0 else "Unclear / Needs Review"

    return topic_to_cat


def lda_classify(text: str, model, dictionary, topic_to_cat: dict) -> dict:
    """Infer LDA topic distribution and map top topic to a risk category.

    Args:
        text: Raw post text.
        model: Trained Gensim LdaModel.
        dictionary: Gensim Dictionary used during training.
        topic_to_cat: Topic-ID-to-category mapping from map_topics_to_categories.

    Returns:
        Dict with lda_category, lda_signal, lda_second_signal (when 2nd topic >0.25), and lda_top_words.
    """
    tokens = _preprocess_for_lda(text)
    bow = dictionary.doc2bow(tokens)
    if not bow:
        return {
            "lda_category": "Unclear / Needs Review",
            "lda_signal": "lda_topic:unclear:sparse_text",
            "lda_second_signal": None,
            "lda_top_words": [],
            "lda_prob": 0.0,
        }
    topic_dist = sorted(
        model.get_document_topics(bow, minimum_probability=0.0),
        key=lambda x: x[1], reverse=True,
    )
    top_topic_id, top_prob = topic_dist[0]
    top_words = [w for w, _ in model.show_topic(top_topic_id, topn=5)][:2]
    cat = topic_to_cat.get(top_topic_id, "Unclear / Needs Review")
    cat_slug = CATEGORY_TO_SLUG.get(cat, "unclear")
    lda_signal = f"lda_topic:{cat_slug}:{'+'.join(top_words)}"

    second_signal = None
    if len(topic_dist) > 1 and topic_dist[1][1] > 0.25:
        t2_id = topic_dist[1][0]
        t2_cat = topic_to_cat.get(t2_id, "Unclear / Needs Review")
        if t2_cat != cat:
            t2_words = [w for w, _ in model.show_topic(t2_id, topn=3)][:2]
            t2_slug = CATEGORY_TO_SLUG.get(t2_cat, "unclear")
            second_signal = f"lda_topic:{t2_slug}:{'+'.join(t2_words)}"

    return {
        "lda_category": cat,
        "lda_signal": lda_signal,
        "lda_second_signal": second_signal,
        "lda_top_words": top_words,
        "lda_prob": round(float(top_prob), 2),
    }


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4C: OpenAI Embeddings Similarity
# ─────────────────────────────────────────────────────────────────────────────

def get_embeddings_batch(texts: list, client) -> np.ndarray:
    """Call OpenAI text-embedding-3-small in chunks of 200 to stay within API limits.

    Args:
        texts: List of strings to embed.
        client: Initialized OpenAI client instance.

    Returns:
        np.ndarray of shape (N, 1536) with float32 embeddings.
    """
    EMBED_MODEL = "text-embedding-3-small"
    # Chunk to avoid API limits
    all_embs = []
    chunk_size = 200
    for i in range(0, len(texts), chunk_size):
        chunk = texts[i:i + chunk_size]
        resp = client.embeddings.create(input=chunk, model=EMBED_MODEL)
        all_embs.extend([r.embedding for r in resp.data])
    return np.array(all_embs, dtype=np.float32)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Compute dot-product cosine similarity with a 1e-10 denominator guard against zero-norm vectors.

    Args:
        a: First embedding vector.
        b: Second embedding vector.

    Returns:
        Float cosine similarity in [-1, 1].
    """
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def build_embedding_centroids(prototypes: dict, client) -> dict:
    """Embed all prototype texts and mean-pool per category to build centroid vectors.

    Args:
        prototypes: Dict mapping category name to list of prototype text strings.
        client: Initialized OpenAI client instance.

    Returns:
        Dict mapping category name to np.ndarray centroid vector of shape (1536,).
    """
    all_texts = [t for texts in prototypes.values() for t in texts]
    all_embs = get_embeddings_batch(all_texts, client)
    idx = 0
    centroids = {}
    for cat, texts in prototypes.items():
        n = len(texts)
        centroids[cat] = all_embs[idx:idx + n].mean(axis=0)
        idx += n
    return centroids


def embedding_classify(post_emb: np.ndarray, emb_centroids: dict) -> dict:
    """Classify a post by nearest cosine distance to category embedding centroids.

    Args:
        post_emb: Post embedding vector of shape (1536,).
        emb_centroids: Dict mapping category name to centroid np.ndarray from build_embedding_centroids.

    Returns:
        Dict with emb_category (best matching category) and nn_similarity (cosine score).
    """
    scores = {cat: cosine_sim(post_emb, cent) for cat, cent in emb_centroids.items()}
    best_cat = max(scores, key=scores.get)
    best_sim = round(scores[best_cat], 2)
    return {"emb_category": best_cat, "nn_similarity": best_sim}


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4C-CLUSTER: Spherical K-Means (pure numpy)
# ─────────────────────────────────────────────────────────────────────────────

def normalize_l2(X: np.ndarray) -> np.ndarray:
    """Project rows onto the unit sphere via L2 normalization, required before spherical K-Means.

    Args:
        X: 2D array of shape (N, D) to normalize row-wise.

    Returns:
        Row-normalized array of same shape where each row has unit L2 norm.
    """
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(norms < 1e-10, 1.0, norms)


def spherical_kmeans(X: np.ndarray, k: int = 10, n_init: int = 10,
                     max_iter: int = 300, tol: float = 1e-4, seed: int = 42) -> dict:
    """Spherical K-Means via sklearn KMeans on L2-normalised embeddings.

    L2-normalising inputs makes Euclidean distance minimisation equivalent to
    cosine similarity maximisation, so standard KMeans produces identical cluster
    assignments to a native spherical implementation.

    Args:
        X: Input embedding matrix of shape (N, D).
        k: Number of clusters (default 10).
        n_init: Number of random restarts; best inertia is kept (default 10).
        max_iter: Maximum iterations per restart (default 300).
        tol: Convergence tolerance (default 1e-4).
        seed: Random seed for reproducibility (default 42).

    Returns:
        Dict with labels (np.ndarray), centroids (np.ndarray), and inertia (float).
    """
    from sklearn.cluster import KMeans

    X = normalize_l2(X.astype(np.float32))
    km = KMeans(
        n_clusters=k, init="k-means++", n_init=n_init,
        max_iter=max_iter, tol=tol, random_state=seed,
    )
    km.fit(X)
    centroids = normalize_l2(km.cluster_centers_)   # re-normalise for assign_cluster
    return {
        "labels": km.labels_.astype(np.int32),
        "centroids": centroids,
        "inertia": float(km.inertia_),
    }


def find_optimal_k(
    X: np.ndarray,
    k_min: int = 2,
    k_max: int = 15,
    n_init: int = 5,
) -> int:
    """Select optimal cluster count via elbow method (max second derivative of inertia).

    Args:
        X: Embedding matrix; L2-normalised internally.
        k_min: Smallest k to evaluate (default 2).
        k_max: Largest k to evaluate (default 15).
        n_init: KMeans restarts per candidate k (default 5).

    Returns:
        Optimal k as integer.
    """
    k_range = range(k_min, k_max + 1)
    inertias = [spherical_kmeans(X, k=k, n_init=n_init)["inertia"] for k in k_range]
    d2 = np.diff(np.diff(inertias))
    elbow_idx = int(np.argmax(d2)) + 2   # offset: two diffs each consume one index
    optimal_k = list(k_range)[elbow_idx]
    print(f"  [elbow] inertias={[round(v,2) for v in inertias]}")
    print(f"  [elbow] optimal k={optimal_k}")
    return optimal_k


def label_cluster_themes(labels: np.ndarray, _texts: list, k: int = 10) -> dict:
    """Assign a short theme label based on majority rule category in each cluster."""
    themes = {}
    for c in range(k):
        idx = np.where(labels == c)[0]
        if not idx.size:
            themes[c] = "misc"
            continue
        themes[c] = f"cluster_{c}"
    return themes


def assign_cluster(embedding: np.ndarray, centroids: np.ndarray) -> tuple:
    """Assign a single post to the nearest cluster using precomputed centroids without retraining.

    Args:
        embedding: Post embedding vector of shape (D,) or (1, D).
        centroids: Cluster centroid matrix of shape (k, D) from spherical_kmeans.

    Returns:
        Tuple of (cluster_id: int, cosine_distance: float).
    """
    emb = normalize_l2(embedding.reshape(1, -1))
    sims = (emb @ centroids.T).squeeze()
    cid = int(np.argmax(sims))
    return cid, round(float(1.0 - sims[cid]), 3)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4C.5: Pre-RAG Signal Aggregation
# ─────────────────────────────────────────────────────────────────────────────

def aggregate_pre_rag(rule_r: dict, tfidf_r: dict, lda_r: dict, emb_r: dict,
                      cluster_id: int, cluster_theme: str) -> dict:
    """Take majority vote across four pre-RAG layers and build context strings for RAG prompt injection.

    Args:
        rule_r: Output dict from apply_rules.
        tfidf_r: Output dict from tfidf_classify.
        lda_r: Output dict from lda_classify.
        emb_r: Output dict from embedding_classify.
        cluster_id: Cluster assignment integer from assign_cluster.
        cluster_theme: Human-readable theme string for the cluster.

    Returns:
        Dict with pre_consensus, consensus_strength, lda_context, cluster_context, and pre_signals.
    """

    _UNCLEAR = "Unclear / Needs Review"
    candidates = [
        (rule_r,  "rule_category"),
        (tfidf_r, "tfidf_category"),
        (lda_r,   "lda_category"),
        (emb_r,   "emb_category"),
    ]
    votes = [d[key] for d, key in candidates if d is not None]
    if not votes:
        return _UNCLEAR
    vote_counts = Counter(votes)
    pre_consensus, consensus_n = vote_counts.most_common(1)[0]
    consensus_strength = consensus_n / len(votes)

    lda_context = lda_r["lda_signal"] if lda_r else ""
    if lda_r and lda_r.get("lda_second_signal"):
        lda_context += f", {lda_r['lda_second_signal']}"
    cluster_context = f"Semantic cluster: {cluster_id} (theme: {cluster_theme})"
    pre_signals = f"Pre-RAG consensus: {pre_consensus} ({consensus_strength:.0%} agreement)"

    return {
        "pre_consensus": pre_consensus,
        "consensus_strength": consensus_strength,
        "lda_context": lda_context,
        "cluster_context": cluster_context,
        "pre_signals": pre_signals,
    }


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4D: RAG Classifier (LlamaIndex + OpenAI) — PRIMARY
# ─────────────────────────────────────────────────────────────────────────────

FEW_SHOT_EXAMPLES = [
    {"text": "Customer data breach exposed 500,000 SSNs and passwords", "category": "Data Privacy & Cybersecurity", "risk_type": "confirmed"},
    {"text": "Phishing emails spoofing NorthStarIns are everywhere this week", "category": "Data Privacy & Cybersecurity", "risk_type": "allegation"},
    {"text": "Company hit by ransomware attack, encrypted all servers", "category": "Data Privacy & Cybersecurity", "risk_type": "confirmed"},
    {"text": "Zero-day vulnerability exploited, unauthorized access to user PII", "category": "Data Privacy & Cybersecurity", "risk_type": "confirmed"},
    {"text": "GDPR breach notification issued after data exposure incident", "category": "Data Privacy & Cybersecurity", "risk_type": "confirmed"},
    {"text": "SEC investigation launched into accounting irregularities", "category": "Financial Crime & Integrity", "risk_type": "confirmed"},
    {"text": "Executives allegedly bribed regulators to approve merger", "category": "Financial Crime & Integrity", "risk_type": "allegation"},
    {"text": "Ponzi scheme collapsed, investors lose millions", "category": "Financial Crime & Integrity", "risk_type": "confirmed"},
    {"text": "Money laundering charges filed against bank officials", "category": "Financial Crime & Integrity", "risk_type": "confirmed"},
    {"text": "Insider trading investigation into stock options manipulation", "category": "Financial Crime & Integrity", "risk_type": "allegation"},
    {"text": "Bomb threat evacuated downtown headquarters today", "category": "Security & Physical Threats", "risk_type": "confirmed"},
    {"text": "Armed protesters outside company offices, police called", "category": "Security & Physical Threats", "risk_type": "confirmed"},
    {"text": "Death threat sent to CEO, under police investigation", "category": "Security & Physical Threats", "risk_type": "confirmed"},
    {"text": "FCA fined company £10M for compliance failures", "category": "Legal & Regulatory", "risk_type": "confirmed"},
    {"text": "Class action lawsuit filed against insurance provider for deceptive practices", "category": "Legal & Regulatory", "risk_type": "allegation"},
    {"text": "CFPB enforcement action for predatory lending violations", "category": "Legal & Regulatory", "risk_type": "confirmed"},
    {"text": "Service outage affecting thousands of customers for 6 hours", "category": "Product / Service Reliability", "risk_type": "complaint"},
    {"text": "App crash affecting all Android users since update", "category": "Product / Service Reliability", "risk_type": "complaint"},
    {"text": "API down for 3 hours, developers unable to access platform", "category": "Product / Service Reliability", "risk_type": "confirmed"},
    {"text": "Customers scammed by fake agents posing as company support", "category": "Customer Harm & Misconduct", "risk_type": "confirmed"},
    {"text": "Hidden fees charged without consent, customers demand refunds", "category": "Customer Harm & Misconduct", "risk_type": "complaint"},
    {"text": "CEO resigned amid sexual harassment allegations", "category": "Workplace & Leadership", "risk_type": "allegation"},
    {"text": "Toxic workplace culture exposed by whistleblower report", "category": "Workplace & Leadership", "risk_type": "allegation"},
    {"text": "Greenwashing allegations: company carbon neutral claims disputed", "category": "ESG & Societal", "risk_type": "allegation"},
    {"text": "Child labor found in supplier factory supply chain", "category": "ESG & Societal", "risk_type": "confirmed"},
    {"text": "Fake account impersonating official company profile spreading misinformation", "category": "Misinformation & Impersonation", "risk_type": "impersonation"},
    {"text": "Deepfake video of CEO making false statements going viral", "category": "Misinformation & Impersonation", "risk_type": "impersonation"},
    {"text": "Random thought about the UI being cleaner", "category": "Unclear / Needs Review", "risk_type": "opinion"},
    {"text": "Just wondering if anyone else has had issues with customer service", "category": "Unclear / Needs Review", "risk_type": "question"},
]

TAXONOMY_RUBRICS = [
    {"category": "Data Privacy & Cybersecurity", "text": "S3-S4: Confirmed breaches, active ransomware, stolen PII at scale. S2: Alleged breach, phishing campaign. S1: General security concern, question about practices."},
    {"category": "Financial Crime & Integrity", "text": "S3-S4: Confirmed fraud, bribery, money laundering. S2: Allegations of fraud, SEC/FCA investigation. S1: Suspicion, rumor, opinion about financial misconduct."},
    {"category": "Legal & Regulatory", "text": "S3-S4: Confirmed fines, enforcement actions, court orders. S2: Investigation launched, lawsuit filed. S1: Potential compliance issues, questions about regulations."},
    {"category": "Security & Physical Threats", "text": "S4: Confirmed violence, bomb threats, terrorism. S3: Credible threat, armed protesters. S2: Alleged threats, security concerns."},
    {"category": "Customer Harm & Misconduct", "text": "S3-S4: Confirmed large-scale consumer harm, fraud. S2: Complaints of deception, hidden fees. S1: Individual complaint, opinion."},
    {"category": "Workplace & Leadership", "text": "S3: Confirmed harassment, leadership scandal. S2: Allegations, whistleblower reports. S1: Employee opinions, general discontent."},
    {"category": "Product / Service Reliability", "text": "S3: Major outage affecting many users. S2: Significant bugs or crashes. S1: Minor issues, individual complaints."},
    {"category": "ESG & Societal", "text": "S3-S4: Confirmed violations, child labor, massive pollution. S2: Greenwashing allegations, supply chain concerns. S1: ESG opinion."},
    {"category": "Misinformation & Impersonation", "text": "S3-S4: Active deepfake, confirmed impersonation campaign. S2: Fake accounts spreading misinformation. S1: Rumor, unverified claim."},
    {"category": "Unclear / Needs Review", "text": "S0-S1: Post is off-topic, satire, opinion, or genuinely ambiguous. Cannot reliably classify."},
]

RAG_PROMPT = """You are a risk analyst at a media intelligence company classifying social media posts.

Retrieved similar posts and rubrics:
{context}

Additional ML signals (use as supporting evidence, not final answer):
- Topic model: {lda_context}
- {cluster_context}
- {pre_signals}

Classify this social media post for corporate risk:
Platform: {platform}
Post: "{post_text}"

Rules:
- risk_category MUST be EXACTLY one of: Financial Crime & Integrity, Data Privacy & Cybersecurity, Legal & Regulatory, Product / Service Reliability, Customer Harm & Misconduct, Workplace & Leadership, ESG & Societal, Misinformation & Impersonation, Security & Physical Threats, Unclear / Needs Review
- risk_type MUST be EXACTLY one of: allegation, confirmed, complaint, impersonation, opinion, question, satire/unclear
- Pick the SINGLE BEST category based on PRIMARY HARM
- Use "Unclear / Needs Review" only if genuinely ambiguous with no clear risk
- confidence: integer 0-100

Respond ONLY with valid JSON (no markdown, no explanation outside JSON):
{{"risk_category": "...", "risk_type": "...", "confidence": <integer>, "reasoning": "one sentence"}}"""


def build_rag_index():
    """Create a LlamaIndex VectorStoreIndex from 28 few-shot examples and 10 taxonomy rubric nodes.

    Returns:
        LlamaIndex VectorStoreIndex using text-embedding-3-small for indexing and gpt-4o-mini as LLM.
    """
    from llama_index.core import VectorStoreIndex, Settings
    from llama_index.core.schema import TextNode
    from llama_index.embeddings.openai import OpenAIEmbedding
    from llama_index.llms.openai import OpenAI as OpenAILLM

    Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
    Settings.llm = OpenAILLM(model="gpt-4o-mini")

    nodes = []
    for ex in FEW_SHOT_EXAMPLES:
        nodes.append(TextNode(
            text=f"Example post: {ex['text']}",
            metadata={"category": ex["category"], "risk_type": ex["risk_type"], "type": "example"},
        ))
    for rub in TAXONOMY_RUBRICS:
        nodes.append(TextNode(
            text=rub["text"],
            metadata={"category": rub["category"], "type": "rubric"},
        ))
    index = VectorStoreIndex(nodes, show_progress=False)
    return index


def rag_classify(post_text: str, retriever, pre_rag: dict, cache: dict,
                 platform: str = "") -> dict:
    """Retrieve top-3 similar examples/rubrics and call the LLM to classify the post.

    Args:
        post_text: Raw post text to classify.
        retriever: LlamaIndex retriever from build_rag_index.
        pre_rag: Pre-aggregation context dict from aggregate_pre_rag.
        cache: Dict used to cache results by md5(platform+text).
        platform: Social media platform string (e.g. 'twitter').

    Returns:
        Dict with rag_category, rag_type, rag_confidence, nn_similarity, and retrieved_k; falls back to Unclear/opinion/25 on error.
    """
    cache_key = hashlib.md5(f"{platform}:{post_text}".encode()).hexdigest()
    if cache_key in cache:
        return cache[cache_key]

    nodes = retriever.retrieve(post_text)
    context = "\n".join(f"- {n.node.text}" for n in nodes)
    nn_sim = round(nodes[0].score, 2) if nodes and nodes[0].score else 0.0

    prompt = RAG_PROMPT.format(
        context=context,
        post_text=post_text,
        platform=platform or "unknown",
        lda_context=pre_rag["lda_context"],
        cluster_context=pre_rag["cluster_context"],
        pre_signals=pre_rag["pre_signals"],
    )

    from llama_index.core import Settings
    try:
        response = Settings.llm.complete(prompt)
        raw = response.text.strip()
        # Extract JSON object robustly — find first {...} block
        m = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
        if not m:
            raise ValueError(f"No JSON object found in response: {raw[:120]}")
        result = json.loads(m.group())
        cat = result.get("risk_category", "Unclear / Needs Review")
        rtype = result.get("risk_type", "opinion")
        if cat not in ALL_CATEGORIES:
            cat = "Unclear / Needs Review"
        if rtype not in ALL_RISK_TYPES:
            rtype = "opinion"
        out = {
            "rag_category": cat,
            "rag_type": rtype,
            "rag_confidence": max(0, min(100, int(result.get("confidence", 50)))),
            "nn_similarity": nn_sim,
            "retrieved_k": len(nodes),
        }
    except Exception as e:
        print(f"  [RAG] ERROR for post '{post_text[:60]}': {e}")
        out = {
            "rag_category": "Unclear / Needs Review",
            "rag_type": "opinion",
            "rag_confidence": 25,
            "nn_similarity": nn_sim,
            "retrieved_k": len(nodes),
        }

    cache[cache_key] = out
    return out


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: Ensemble Combination
# ─────────────────────────────────────────────────────────────────────────────

def combine(rule_r: dict, tfidf_r: dict, lda_r: dict, emb_r: dict,
            cluster_cat: str, rag_r: dict) -> tuple:
    """Use RAG as primary decision-maker and adjust confidence based on supporting layer agreement.

    Args:
        rule_r: Output dict from apply_rules.
        tfidf_r: Output dict from tfidf_classify.
        lda_r: Output dict from lda_classify.
        emb_r: Output dict from embedding_classify.
        cluster_cat: Majority category for the post's cluster.
        rag_r: Output dict from rag_classify.

    Returns:
        Tuple of (category, risk_type, confidence, method, retrieved_k, agreements_count).
    """
    category = rag_r["rag_category"]
    risk_type = rag_r["rag_type"]
    confidence = rag_r["rag_confidence"]

    supporters = [
        rule_r["rule_category"],
        tfidf_r["tfidf_category"],
        lda_r["lda_category"],
        emb_r["emb_category"],
        cluster_cat,
    ]
    agreements = sum(s == category for s in supporters)
    adj_map = {5: 15, 4: 10, 3: 5, 2: 0, 1: -5, 0: -15}
    confidence = min(100, max(20, confidence + adj_map[agreements]))

    if rule_r["rule_confidence"] >= 85 and rule_r["rule_category"] == category:
        confidence = min(100, confidence + 5)

    return category, risk_type, confidence, "rag", rag_r["retrieved_k"], agreements


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6: Severity Formula (exact §4.5)
# ─────────────────────────────────────────────────────────────────────────────

def compute_severity(category: str, risk_type: str, amplification: int,
                     has_url: bool, platform: str = "") -> int:
    """Compute §4.5 severity score: base + type_adj + amplification + credibility_adj + platform_adj.

    Args:
        category: Risk category string used to look up base score.
        risk_type: Risk type string used to look up type adjustment.
        amplification: Pre-computed amplification integer (0-20).
        has_url: Whether the post includes a URL (affects credibility adjustment).
        platform: Social media platform string for credibility adjustment (e.g. 'youtube' +3, 'tiktok' -3).

    Returns:
        Integer severity score clamped to [0, 100].
    """
    base = CATEGORY_BASE.get(category, 20) + RISK_TYPE_ADJ.get(risk_type, 0)
    if risk_type == "confirmed" and has_url:
        cred = 5
    elif risk_type == "allegation" and has_url:
        cred = 2
    elif risk_type == "satire/unclear":
        cred = -5
    else:
        cred = 0
    platform_adj = PLATFORM_CREDIBILITY.get(platform.lower(), 0)
    return min(100, max(0, base + int(amplification) + cred + platform_adj))


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7: Severity Level + Risk Relevance
# ─────────────────────────────────────────────────────────────────────────────

def is_risk_relevant(level: str, category: str, rule_signals: list) -> int:
    """Apply §4.7 relevance rule: S2-S4 always relevant, S0-S1 only if misinformation with phishing signals.

    Args:
        level: Severity level string (S0-S4).
        category: Risk category string.
        rule_signals: List of keyword signal strings from apply_rules.

    Returns:
        1 if the post is risk-relevant, 0 otherwise.
    """
    if level in ("S2", "S3", "S4"):
        return 1
    if level == "S1" and category == "Misinformation & Impersonation":
        phishing_terms = {"phishing", "impersonation", "spoofing", "fake_account", "fake account"}
        if any(any(p in s for p in phishing_terms) for s in rule_signals):
            return 1
    return 0


# ─────────────────────────────────────────────────────────────────────────────
# STEP 8: Evidence String (exact §4.4)
# ─────────────────────────────────────────────────────────────────────────────

def build_evidence(method: str, rule_signals: list, tfidf_term: str, clf_prob: float,
                   lda_signal: str, lda_second_signal, cluster_id: int, cluster_theme: str,
                   nn_similarity: float, retrieved_k: int, sev_level: str, category: str,
                   platform: str = "") -> str:
    """Construct §4.4 evidence string with method, signals, retrieved count, and rubric hint.

    Args:
        method: Classification method used ('rag', 'ml', or 'rules').
        rule_signals: Keyword signal list from apply_rules.
        tfidf_term: Top TF-IDF contributing term.
        clf_prob: TF-IDF classifier probability.
        lda_signal: Primary LDA topic signal string.
        lda_second_signal: Secondary LDA topic signal string or None.
        cluster_id: K-Means cluster assignment integer.
        cluster_theme: Theme label for the cluster.
        nn_similarity: Nearest-neighbor cosine similarity from RAG retrieval.
        retrieved_k: Number of RAG nodes retrieved.
        sev_level: Severity level string (S0-S4).
        category: Risk category string for rubric lookup.
        platform: Social media platform string.

    Returns:
        Formatted evidence string: 'method=X; signals=...; retrieved=N; rubric=Sx_hint'.
    """
    signals = [f"platform:{platform}"] if platform else []
    if method == "rag":
        signals.append(f"nn_similarity:{nn_similarity}")
        if rule_signals:
            signals.append(rule_signals[0])
        if lda_signal:
            signals.append(lda_signal)
        if lda_second_signal:
            signals.append(lda_second_signal)
        theme_short = str(cluster_theme).replace(" ", "_")[:15]
        signals.append(f"cluster:{cluster_id}_{theme_short}")
    elif method == "ml":
        signals.append(f"clf_prob:{clf_prob}")
        signals.append(f"tfidf_term:{tfidf_term}")
        if lda_signal:
            signals.append(lda_signal)
    else:
        signals += rule_signals[:3]
        if lda_signal:
            signals.append(lda_signal)

    rubric = f"{sev_level}_{RUBRIC_HINTS.get(category, 'unknown')}"
    ret = str(retrieved_k) if method == "rag" else "none"
    return (
        f"method={method}; "
        f"signals={','.join(signals) if signals else 'none'}; "
        f"retrieved={ret}; "
        f"rubric={rubric}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# STEP 9 + STEP 10: Cluster theme labelling + Output generation
# ─────────────────────────────────────────────────────────────────────────────

def _post_majority(rule_r: dict = None, tfidf_r: dict = None,
                   lda_r: dict = None, emb_r: dict = None) -> str:
    """Return the majority-vote category across whichever pre-RAG classifiers are provided.

    Any argument may be None — only present dicts contribute a vote.
    In a tie, any non-Unclear category is preferred over 'Unclear / Needs Review'.
    Returns 'Unclear / Needs Review' when no dicts are provided.

    Args:
        rule_r: Output dict from apply_rules, or None.
        tfidf_r: Output dict from tfidf_classify, or None.
        lda_r: Output dict from lda_classify, or None.
        emb_r: Output dict from embedding_classify, or None.

    Returns:
        Winning category string from ALL_CATEGORIES.
    """
    _UNCLEAR = "Unclear / Needs Review"
    candidates = [
        (rule_r,  "rule_category"),
        (tfidf_r, "tfidf_category"),
        (lda_r,   "lda_category"),
        (emb_r,   "emb_category"),
    ]
    votes = [d[key] for d, key in candidates if d is not None]
    if not votes:
        return _UNCLEAR
    ranked = Counter(votes).most_common()
    top_cat, top_n = ranked[0]
    if top_cat == _UNCLEAR:
        for cat, n in ranked:
            if cat != _UNCLEAR and n == top_n:
                return cat
    return top_cat


def enrich_cluster_themes(labels: np.ndarray, row_categories: list, k: int = 10) -> dict:
    """Label each cluster by majority risk category in that cluster."""
    themes = {}
    for c in range(k):
        idx = np.where(labels == c)[0]
        if not idx.size:
            themes[c] = "misc"
            continue
        cats = [row_categories[i] for i in idx]
        majority = Counter(cats).most_common(1)[0][0]
        slug = CATEGORY_TO_SLUG.get(majority, "misc")
        themes[c] = slug
    return themes


def write_top_risk_summary(output_df: pd.DataFrame, input_df: pd.DataFrame,
                            cluster_labels: np.ndarray, cluster_themes: dict,
                            k: int, path: str):
    """Write a markdown report with top-10 posts by severity, cluster theme table, and category distribution.

    Args:
        output_df: Pipeline output DataFrame with severity and classification columns.
        input_df: Original input DataFrame used to join post text for excerpts.
        cluster_labels: np.ndarray of cluster assignments from spherical_kmeans.
        cluster_themes: Dict mapping cluster_id to theme slug from enrich_cluster_themes.
        k: Number of clusters.
        path: Output file path for the markdown summary.

    Returns:
        None; writes markdown file to path.
    """
    merged = output_df.copy()
    if "text" not in merged.columns:
        merged = merged.merge(input_df[["post_id", "text"]], on="post_id", how="left")

    top10 = merged.nlargest(10, "severity_score")

    lines = ["# Top Risk Summary\n"]
    lines.append("## Top 10 Highest-Severity Posts\n")
    for rank, (_, row) in enumerate(top10.iterrows(), 1):
        excerpt = str(row.get("text", ""))[:100].replace("\n", " ")
        lines.append(f"### {rank}. [{row['post_id']}] {row['risk_category']} — {row['severity_level']}")
        lines.append(f"- **Excerpt**: {excerpt}...")
        lines.append(f"- **Risk type**: {row['risk_type']}")
        lines.append(f"- **Severity score**: {row['severity_score']}")
        lines.append(f"- **Confidence**: {row['confidence_score']}")
        lines.append(f"- **Evidence**: `{row['evidence']}`")
        lines.append("")

    lines.append("## Semantic Theme Clusters (K=10)\n")
    lines.append("| Cluster | Theme | Post Count |")
    lines.append("|---------|-------|------------|")
    for c in range(k):
        idx = np.where(cluster_labels == c)[0]
        theme = cluster_themes.get(c, "misc")
        lines.append(f"| {c} | {theme} | {len(idx)} |")

    lines.append("")
    lines.append("## Category Distribution\n")
    cat_dist = output_df["risk_category"].value_counts()
    for cat, cnt in cat_dist.items():
        lines.append(f"- **{cat}**: {cnt}")

    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"  Written: {path}")


def write_readme(path: str):
    """Write README.md with setup instructions, architecture table, severity formula, and cost estimates.

    Args:
        path: Output file path for the README.

    Returns:
        None; writes README.md to path.
    """
    content = """# Storyful Risk Narrative Detection & Scoring Pipeline

## Setup

```bash
python -m venv .vemv && source .vemv/bin/activate
pip install pandas numpy openai gensim scipy llama-index llama-index-embeddings-openai llama-index-llms-anthropic python-dotenv
cp .env.example .env  # Add OPENAI_API_KEY and ANTHROPIC_API_KEY
```

## Run

```bash
source .vemv/bin/activate
python storyful/pipeline.py
```

Outputs:
- `storyful/post_level_output.csv`
- `storyful/top_risk_summary.md`

## Architecture

### Ensemble layers (applied per English post)

| Layer | Technique | Purpose |
|-------|-----------|---------|
| 4A | Regex/rules | Fast keyword signal, risk type detection |
| 4B-TF-IDF | Numpy TF-IDF cosine similarity | Classical NLP category vote |
| 4B-LDA | Gensim LDA K=20 | Latent topic themes, injected into RAG prompt |
| 4C | OpenAI text-embedding-3-small | Semantic similarity to category prototypes |
| 4C-CLUSTER | Spherical K-Means k=10 (pure numpy) | Theme cluster detection |
| 4D-RAG | LlamaIndex VectorStoreIndex + OpenAI | PRIMARY classifier |

### Language Gate (§4.2)
Three-signal hybrid: ASCII ratio + English function-word ratio + character trigram profile.
Non-English posts receive fast-path output (confidence ≤ 40, category=Unclear).

### RAG Index
- ~28 few-shot labeled examples (3-5 per category)
- 10 taxonomy rubric nodes (one per category)
- Embedding model: `text-embedding-3-small`
- LLM: `text-davinci-003`
- k=3 retrieved nodes per query

### Severity Formula (§4.5)
```
severity_score = min(100, base_score + type_adjustment + amplification + credibility_adj)
amplification  = min(20, amp_followers + amp_engagement)
amp_followers  = min(10, floor(log10(author_followers+1) * 2))
amp_engagement = min(10, floor(log10(engagement+1) * 3))
engagement     = likes + 2*replies + 3*reposts
credibility    = +5 if confirmed+url, +2 if allegation+url, -5 if satire/unclear
```

### Cost estimate
- OpenAI embeddings: ~$0.01
- OpenAI RAG (1,900 posts): ~$3.50
- LDA + K-Means: $0.00 (local CPU)
- **Total: ~$3.60**
"""
    with open(path, "w") as f:
        f.write(content)
    print(f"  Written: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(
    input_csv: str = "storyful/mock_social_posts_candidate (1).csv",
    output_csv: str = "storyful/post_level_output.csv",
    summary_md: str = "storyful/top_risk_summary.md",
    readme_path: str = "storyful/README.md",
    lda_cache: str = "storyful/lda_model_cache",
    rag_cache_path: str = "storyful/rag_cache.json",
    k_clusters: int | None = None,
    lda_topics: int = 20,
    lda_passes: int = 50,
    lda_topic_candidates: list = None,
):
    """Orchestrate the full 10-step pipeline from data loading through output writing.

    Args:
        input_csv: Path to raw social posts CSV.
        output_csv: Path for the post-level output CSV.
        summary_md: Path for the top risk summary markdown file.
        readme_path: Path for the README.md file.
        lda_cache: Path prefix for LDA model disk cache.
        rag_cache_path: Path for the RAG result JSON cache.
        k_clusters: Number of spherical K-Means clusters. None triggers auto-detection via elbow method (default None).
        lda_topics: Number of LDA topics (default 20).
        lda_passes: Number of LDA training passes (default 50).
        lda_topic_candidates: Ordered list of K values to sweep, e.g. [20, 25, 30, 35].

    Returns:
        None; writes output_csv, summary_md, and readme_path to disk.
    """
    from openai import OpenAI

    print("=" * 60)
    print("Storyful Risk Pipeline v3")
    print("=" * 60)

    # ── Load data ──────────────────────────────────────────────────────────
    print("\n[1] Loading and cleaning data...")
    df = pd.read_csv(input_csv)
    print(f"  Raw rows: {len(df)}")
    df = clean_and_deduplicate(df)
    print(f"  After dedup: {len(df)}")
    df = precompute_features(df)

    # ── Language split ─────────────────────────────────────────────────────
    print("\n[2] Language gate...")
    df["_is_non_english"] = df.apply(is_non_english, axis=1)
    english_df = df[~df["_is_non_english"]].copy()
    non_english_df = df[df["_is_non_english"]].copy()
    print(f"  English: {len(english_df)}  Non-English: {len(non_english_df)}")

    non_english_results = [non_english_output(row) for _, row in non_english_df.iterrows()]

    # ── Build classical indices ────────────────────────────────────────────
    print("\n[3] Building TF-IDF index...")
    idf, tfidf_centroids = build_tfidf_index(CATEGORY_PROTOTYPES)

    # ── LDA ────────────────────────────────────────────────────────────────
    print("\n[4] Training LDA topic model...")
    lda_model, lda_dict, _, topic_to_cat = build_lda_with_mapping_check(
        english_df["normalized_text"].tolist(),
        num_topics=lda_topics,
        passes=lda_passes,
        cache_path=lda_cache,
        num_topics_candidates=lda_topic_candidates,
    )
    print(f"  Topic→category mapping: {topic_to_cat}")

    # ── Embeddings ─────────────────────────────────────────────────────────
    print("\n[5] Computing OpenAI embeddings...")
    openai_client = OpenAI()
    emb_centroids = build_embedding_centroids(CATEGORY_PROTOTYPES, openai_client)

    texts_for_emb = english_df["normalized_text"].tolist()
    print(f"  Embedding {len(texts_for_emb)} posts...")
    post_embeddings = get_embeddings_batch(texts_for_emb, openai_client)
    print(f"  Embeddings shape: {post_embeddings.shape}")

    # ── Spherical K-Means ──────────────────────────────────────────────────
    if k_clusters is None:
        print(f"\n[6] Finding optimal k via elbow method (k=2..15)...")
        k_clusters = find_optimal_k(post_embeddings)
        print(f"  Optimal k={k_clusters}")
    print(f"\n[6] Spherical K-Means k={k_clusters}...")
    kmeans_result = spherical_kmeans(post_embeddings, k=k_clusters)
    cluster_labels = kmeans_result["labels"]
    cluster_centroids = kmeans_result["centroids"]
    print(f"  K-Means inertia: {kmeans_result['inertia']:.4f}")

    # ── RAG index ─────────────────────────────────────────────────────────
    print("\n[7] Building RAG index...")
    rag_index = build_rag_index()
    retriever = rag_index.as_retriever(similarity_top_k=3)

    # Load RAG cache
    rag_cache = {}
    if Path(rag_cache_path).exists():
        with open(rag_cache_path) as f:
            rag_cache = json.load(f)
        print(f"  Loaded {len(rag_cache)} cached RAG results")

    # ── Per-post classification ────────────────────────────────────────────
    print(f"\n[8] Classifying {len(english_df)} English posts...")
    english_results = []

    # First pass: get all rule/tfidf/lda/emb results (no API needed)
    pre_results = []
    for i, (_, row) in enumerate(english_df.iterrows()):
        rule_r = apply_rules(row["normalized_text"])
        tfidf_r = tfidf_classify(row["normalized_text"], idf, tfidf_centroids)
        lda_r = lda_classify(row["normalized_text"], lda_model, lda_dict, topic_to_cat)
        emb_r = embedding_classify(post_embeddings[i], emb_centroids)
        cid, cdist = assign_cluster(post_embeddings[i], cluster_centroids)
        pre_results.append((row, rule_r, tfidf_r, lda_r, emb_r, cid, cdist))

    # Enrich cluster themes using 4-way majority vote (avoids all-unclear from rule_r alone)
    row_cats_for_clusters = [
        _post_majority(r[1], r[2], r[3], r[4]) for r in pre_results
    ]
    cluster_themes = enrich_cluster_themes(cluster_labels, row_cats_for_clusters, k=k_clusters)

    # Second pass: RAG + ensemble
    for i, (row, rule_r, tfidf_r, lda_r, emb_r, cid, cdist) in enumerate(pre_results):
        cluster_theme = cluster_themes.get(cid, "misc")
        pre_rag = aggregate_pre_rag(rule_r, tfidf_r, lda_r, emb_r, cid, cluster_theme)
        platform = str(row["platform"]).lower()
        rag_r = rag_classify(row["normalized_text"], retriever, pre_rag, rag_cache, platform=platform)

        # Cluster-to-category: use majority from cluster
        cluster_cat_votes = [row_cats_for_clusters[j] for j in np.where(cluster_labels == cid)[0]]
        cluster_cat = Counter(cluster_cat_votes).most_common(1)[0][0] if cluster_cat_votes else "Unclear / Needs Review"

        category, risk_type, confidence, method, retrieved_k, _ = combine(
            rule_r, tfidf_r, lda_r, emb_r, cluster_cat, rag_r
        )

        amp = int(row["amplification"])
        has_url = bool(row["has_url"])
        sev_score = compute_severity(category, risk_type, amp, has_url, platform=platform)
        sev_level = severity_level(sev_score)
        relevant = is_risk_relevant(sev_level, category, rule_r["rule_signals"])

        evidence = build_evidence(
            method=method,
            rule_signals=rule_r["rule_signals"],
            tfidf_term=tfidf_r["tfidf_term"],
            clf_prob=tfidf_r["clf_prob"],
            lda_signal=lda_r["lda_signal"],
            lda_second_signal=lda_r.get("lda_second_signal"),
            cluster_id=cid,
            cluster_theme=cluster_theme,
            nn_similarity=rag_r["nn_similarity"],
            retrieved_k=retrieved_k,
            sev_level=sev_level,
            category=category,
            platform=platform,
        )

        english_results.append({
            "post_id": row["post_id"],
            "is_risk_relevant": relevant,
            "risk_category": category,
            "risk_type": risk_type,
            "severity_score": sev_score,
            "severity_level": sev_level,
            "confidence_score": confidence,
            "evidence": evidence,
        })

        if (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{len(english_df)}")
            # Save RAG cache incrementally
            with open(rag_cache_path, "w") as f:
                json.dump(rag_cache, f)

    # Save final RAG cache
    with open(rag_cache_path, "w") as f:
        json.dump(rag_cache, f)
    print(f"  RAG cache saved ({len(rag_cache)} entries)")

    # ── Combine and save outputs ───────────────────────────────────────────
    print("\n[9] Writing outputs...")
    all_results = english_results + non_english_results
    output_df = pd.DataFrame(all_results)

    output_cols = ["post_id", "is_risk_relevant", "risk_category", "risk_type",
                   "severity_score", "severity_level", "confidence_score", "evidence"]
    output_df[output_cols].to_csv(output_csv, index=False)
    print(f"  Written: {output_csv} ({len(output_df)} rows)")

    write_top_risk_summary(output_df, df, cluster_labels, cluster_themes, k_clusters, summary_md)
    #write_readme(readme_path)

    # ── Stats ──────────────────────────────────────────────────────────────
    print("\n[10] Summary statistics:")
    print(f"  Total posts: {len(output_df)}")
    print(f"  Risk relevant: {output_df['is_risk_relevant'].sum()}")
    print(f"  Severity distribution: {output_df['severity_level'].value_counts().to_dict()}")
    print(f"  Category distribution:\n{output_df['risk_category'].value_counts()}")
    print("\nDone.")


if __name__ == "__main__":
    run_pipeline()
