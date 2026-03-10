# Storyful Risk Narrative Detection & Scoring Pipeline

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # Add OPENAI_API_KEY and ANTHROPIC_API_KEY
```

Or run the first cell of `pipeline_notebook.ipynb` to install automatically.

## Run

```bash
source .venv/bin/activate
python storyful/pipeline.py
```
OR 
you can simply run each cell in storyful/pipeline_notebook.ipynb

Outputs:
- `storyful/post_level_output.csv`
- `storyful/top_risk_summary.md`

---

## Pipeline Steps

### Step 1 — Data Loading & Cleaning

**What:** Load CSV → normalize text (lowercase, strip URLs/punctuation, collapse whitespace) → deduplicate by `post_id` then `(platform, normalized_text)` → fill missing numerics with 0.

**Why:** Downstream TF-IDF, LDA, and embedding models are sensitive to surface-level variation. Without normalization, `"Phishing!"` and `"phishing"` produce different tokens and embeddings, fragmenting signal. Deduplication prevents identical posts from inflating cluster sizes and biasing severity aggregation. Filling missing engagement counts with 0 rather than dropping rows preserves dataset size for the severity formula.

**Impact:** Text normalization is the single highest-leverage preprocessing step — it directly determines TF-IDF vocabulary overlap with prototype sentences, LDA token frequency, and cosine similarity between posts and category centroids.

---

### Step 2 — Feature Engineering

**What:** Compute `amplification` (log-scaled sum of follower reach and engagement, capped at 20) and `has_url` binary flag from the `url` column.

**Why:** Raw follower/engagement counts span many orders of magnitude (10 to 10M+). A log scale compresses this range into a [0, 20] integer that feeds linearly into the severity formula without letting a single viral post dominate all outputs. `has_url` captures a credibility signal: posts with a source link for a confirmed incident are treated as more credible than unlinked allegations.

**Impact:** `amplification` is the primary driver of severity score variance within a category. A high-risk post with low amplification scores lower than a medium-risk post that goes viral — intentional by design to reflect real-world triage priority.

**Key parameter:** `amplification = min(20, amp_followers + amp_engagement)`

---

### Step 3 — Language Gate

**What:** Route posts where `lang` ∉ `{en, en-us, en-gb, en-au}` to a fast path returning `confidence=25`, `category=Unclear / Needs Review`.

**Why:** All downstream classifiers (TF-IDF IDF weights, LDA vocabulary, embedding category prototypes, RAG few-shot examples) are English-only. Running non-English posts through them produces noise — not signal. A hard gate at language avoids polluting ensemble votes with random outputs. Confidence 25 is chosen as a "soft uncertain" rather than 0 to avoid downstream zero-division issues in severity aggregation while signalling low trustworthiness.

**Impact:** ~29% of input posts (450/1538) are non-English. Without this gate, those posts would generate arbitrary category assignments and corrupt cluster centroids.

---

### Step 4A — Regex / Rules Classifier

**What:** ~135 regex patterns across 9 risk categories. Most-hit category wins. Seven risk-type buckets evaluated in priority order. Confidence is hit-count-based (1 hit → 35, 4+ → 85); −20 penalty when ≥3 categories fire simultaneously.

**Why:** Regex is O(n·patterns) and zero-cost at inference. It handles high-precision vocabulary (`"ransomware"`, `"money launder"`, `"OTP codes"`) with accuracy when the term is present. The ambiguity penalty acknowledges that posts firing many categories simultaneously are genuinely ambiguous — lowering their confidence is statistically honest. Risk-type signals (confirmed vs allegation vs satire) are rule-based because tense, modality, and hedging language (`"allegedly"`, `"breaking"`, `"lol"`) are well captured by explicit patterns .

**Impact:** Regex is the primary source of `risk_type` (which drives the `type_adjustment` term in the severity formula). It also provides the `rule_signals` list that populates the evidence string — the human-readable audit trail.

**Key parameter:** Ambiguity penalty: −20 confidence when ≥3 categories fire.

---

### Step 4B — TF-IDF Cosine Classifier

**What:** Numpy-only TF-IDF (Porter stemming, bigrams, stop-word removal, smoothed IDF) over 48 category prototype sentences. Classify by cosine similarity to per-category centroids. `clf_prob = similarity × 10`, capped at 1.

**Why:** TF-IDF captures exact terminology overlap between a post and the risk category vocabulary. Good on domain-specific terms (`"whistleblower"`, `"GDPR"`, `"chargeback"`) that appear verbatim in prototypes. Smoothed IDF prevents zero-weighting of rare but important terms. Bigrams capture compound risk signals (`"data breach"`, `"sexual harassment"`) that unigrams miss.

**Impact:** `clf_prob` is used as a weight in the ensemble — when TF-IDF fires with high similarity, its vote carries more weight. A `clf_prob` near 1.0 indicates strong lexical overlap and boosts category confidence in `combine()`.

---

### Step 4B-LDA — LDA Topic Model

**What:** Gensim LDA with K sweep over [20, 25, 30, 35]; winner = maximum category coverage (9/9 categories mapped) with minimum unclear topics. Topics mapped to categories via seed-word overlap. Model cached to disk.

**Why:** LDA discovers latent co-occurrence patterns invisible to TF-IDF and regex. Posts about the same risk domain often share vocabulary that no single keyword captures. K-sweep with coverage maximisation is principled model selection: a K that leaves categories unmapped produces a weaker classifier than one with full coverage. Caching avoids retraining on every run (LDA on 1,088 docs at 50 passes takes ~30s).

**Impact:** LDA uses document-level context rather than keyword presence. It catches posts where risk vocabulary is absent but topic context is clear — e.g., a post discussing `"account locked, funds moved"` without the word `"fraud"`. LDA probability (`lda_prob`) feeds into pre-RAG consensus strength.

**Key parameter:** K selected by maximum 9/9 category coverage across sweep [20, 25, 30, 35].

---

### Step 4C — OpenAI Embedding Classifier

**What:** `text-embedding-3-small` (1536-dim). Category centroids = mean of 3–5 prototype embeddings. Classify by nearest centroid (cosine similarity).

**Why:** Dense embeddings capture semantic meaning beyond surface tokens. They handle paraphrasing, synonyms, and domain-shift that TF-IDF misses. `text-embedding-3-small` provides  semantic representation at low cost vs `text-embedding-3-large`. Centroid-based classification scales to any number of categories without retraining — adding a new category requires only new prototype sentences.

**Impact:** The `nn_similarity` score is surfaced in the evidence string and injected into the RAG prompt as a prior. High embedding similarity to a category strongly steers the RAG LLM toward confirming that category, reducing hallucination risk.

---

### Step 4C-CLUSTER — Spherical K-Means (Elbow Method)

**What:** Elbow method scans k=2..55, selects `BEST_K` via maximum second derivative of inertia. sklearn KMeans on L2-normalised embeddings (= spherical K-Means). Cluster themes labelled by majority vote of post categories within each cluster.

**Why:** Clustering groups semantically similar posts without a predefined taxonomy, capturing emergent risk themes that the fixed 9-category schema misses. L2 normalisation makes Euclidean inertia equivalent to cosine inertia (spherical K-Means) — correct for high-dimensional embedding spaces where raw Euclidean distance is dominated by vector magnitude. DBSCAN was rejected because the curse of dimensionality at 1536 dims causes all points to appear equidistant; GMM was rejected because covariance matrix inversion at 1536 dims is numerically unstable. The elbow method replaces hardcoded k because optimal cluster count is data-dependent — the same model run on a different month's posts may warrant more or fewer clusters.

**Impact:** The cluster assignment and theme label are injected into the RAG prompt as context. A post's cluster helps the LLM distinguish between, e.g., a `financial_crime` cluster post and an `unclear` cluster post when surface text is ambiguous. Cluster theme also appears in the evidence string.

**Key parameter:** `BEST_K` = argmax of second derivative of inertia curve over k=2..55.

**Observation:** The current cluster signal is weak — the cluster label is a majority vote of upstream classifier outputs and is injected into the RAG prompt as a soft prior, but RAG still runs per-post regardless. A stronger design would run RAG on a small sample of representatives per cluster (3–5 centroids or random draws), majority-vote their RAG outputs to get a cluster-level label, then assign that label to the remaining posts in tight clusters (silhouette ≥ 0.4, size ≥ 10) without further RAG calls. Posts near cluster boundaries or in small/loose clusters would fall back to per-post RAG. This would reduce RAG API calls  while grounding cluster labels in actual LLM reasoning rather than upstream keyword votes.

---

### Step 4D — RAG Primary Classifier

**What:** LlamaIndex `VectorStoreIndex` with 28 few-shot labeled examples + 10 taxonomy rubric nodes co-indexed. `gpt-4o-mini` LLM. k=3 retrieval. Results cached to `rag_cache.json`.

**Why:** RAG is the final and highest-weight classifier because it combines LLM reasoning with retrieval of authoritative examples. Few-shot examples teach the LLM what each risk category looks like in practice; rubric nodes provide severity and confidence guidance. Co-indexing both in one store means a single top-3 retrieval typically surfaces category evidence and severity rubric together — avoiding a second lookup. `gpt-4o-mini` is chosen over larger models for speed and cost (~$3.50 for 1,900 posts). The cache avoids redundant API calls on re-runs.

**Why few-shot examples and taxonomy rubrics share the same index:** Few-shot examples answer *"what does a post in this category look like?"*; rubrics answer *"what severity/confidence should this category get?"*. Co-indexing means a single top-3 retrieval typically surfaces both together. The `type` metadata field (`"example"` vs `"rubric"`) is stored on each node for traceability but not used for filtering at query time.

**Impact:** RAG is the primary decision-maker in `combine()`. When RAG disagrees with upstream classifiers, its output takes precedence, but its confidence is adjusted downward if upstream consensus was strong for a different category — preventing the LLM from overriding highly confident local signals.

---

### Step 5 — Pre-RAG Aggregation (First Pass)

**What:** For every English post: run 4A + 4B + 4B-LDA + 4C + cluster assignment. `aggregate_pre_rag()` computes majority-vote consensus and consensus strength. `enrich_cluster_themes()` labels each cluster by majority-rule category of its members.

**Why:** The pre-RAG pass is separated from the RAG pass to: (a) populate the RAG prompt with upstream signals before the LLM call, and (b) avoid redundant LLM calls for posts where local classifiers agree unanimously (future optimisation). Consensus strength is a calibrated confidence estimate — 4/4 agreement justifies higher confidence than 2/4.

**Impact:** Consensus strength modulates the confidence score output. A post where all 4 local classifiers agree on the same category enters RAG with a high prior, and the ensemble returns higher confidence regardless of RAG output.

---

### Step 6 — Ensemble + Severity (Second Pass)

**What:** Call RAG; run `combine()` (RAG primary + upstream adjustment); `compute_severity()` (base + type_adj + amplification + credibility); `severity_level()` (S1–S4 thresholds); `is_risk_relevant()`; `build_evidence()`.

**Why:** A single-model classifier introduces single-point-of-failure risk. The ensemble treats each layer as a noisy vote and uses RAG as an arbitrator with access to full upstream context. Severity is computed separately from category to decouple classification accuracy from triage priority — a low-confidence category assignment can still produce a high severity score if amplification is extreme.

**Impact:** The severity formula is the primary output metric used for triage. Category determines `base_score` and `type_adjustment`; amplification and credibility signals modulate the final score. `is_risk_relevant()` filters out S1 posts that are unlikely to need human review.

---

### Steps 7–8 — Outputs

**What:** Write `post_level_output.csv` (one row per post, all fields) and `top_risk_summary.md` (human-readable summary of highest-severity posts).

**Why:** Separate structured CSV from human-readable summary because downstream consumers differ: automated systems consume the CSV; analysts review the markdown. Evidence strings in the CSV provide a full audit trail for every classification decision.

---

## Output Fields

Each row in `post_level_output.csv` contains the following computed fields.

### Decision sources at a glance

| Field | Who decides |
|---|---|
| `risk_category` | RAG (upstream 5 classifiers inform the prompt) |
| `risk_type` | Regex → RAG override |
| `confidence_score` | RAG base ± upstream agreement adjustment |
| `severity_score` | Deterministic formula using category + type + engagement data |
| `severity_level` | Threshold lookup on severity_score |
| `is_risk_relevant` | Threshold rule on severity_level |

Note: all 5 upstream classifiers (TF-IDF, regex, embeddings, LDA, clustering) vote only on `risk_category`. Risk type and severity are handled by separate, simpler mechanisms — no upstream ensemble involved.

### post_id
**Source:** input passthrough (pipeline.py:1675)

Copied directly from the input CSV. No computation.

---

### is_risk_relevant
**Source:** `is_risk_relevant()` (pipeline.py:1251–1268)

- `1` if `severity_level` ∈ {S2, S3, S4}
- `1` if `severity_level == S1` AND `category == "Misinformation & Impersonation"` AND any `rule_signal` contains a phishing term (`phishing`, `impersonation`, `spoofing`, `fake_account`)
- `0` otherwise (S0, or S1 without phishing signals)

---

### risk_category
**Source:** `combine()` → `rag_classify()` (pipeline.py:1180–1213)

Primary source is the RAG LLM output. Before the LLM call, the prompt is enriched with the majority-vote result from 4 upstream classifiers (rules, TF-IDF, LDA, embeddings). Must be one of the 10 values in `ALL_CATEGORIES`.

---

### risk_type
**Source:** `apply_rules()`, optionally overridden by `rag_classify()`

Default value: `"opinion"`. Rules evaluate signals in priority order — first match wins:

```
allegation → confirmed → complaint → impersonation → opinion → question → satire/unclear
```

The RAG LLM may override; the final value comes from `rag_r["rag_type"]`. Drives `type_adjustment` in the severity formula: confirmed +15, allegation +5, satire/unclear −20.

---

### severity_score
**Source:** `compute_severity()` (pipeline.py:1220–1244)

```
base           = CATEGORY_BASE[category]           # 20–80 by category
type_adj       = RISK_TYPE_ADJ[risk_type]          # confirmed +15 … satire/unclear −20
engagement     = likes + 2×replies + 3×reposts
amp_followers  = min(10, floor(log₁₀(author_followers+1) × 2))
amp_engagement = min(10, floor(log₁₀(engagement+1) × 3))
amplification  = min(20, amp_followers + amp_engagement)
credibility    = +5 if confirmed+url, +2 if allegation+url, −5 if satire/unclear, else 0
platform_adj   = PLATFORM_CREDIBILITY[platform]    # youtube +3 … tiktok −3
severity_score = min(100, max(0, base + type_adj + amplification + credibility + platform_adj))
```

Notable category base scores: Security & Physical Threats 80, Financial Crime 75, Operational Risk 65, Unclear 20.

---

### severity_level
**Source:** `severity_level()` (pipeline.py:178–195)

| Score range | Level |
|-------------|-------|
| ≤ 9         | S0    |
| ≤ 29        | S1    |
| ≤ 59        | S2    |
| ≤ 84        | S3    |
| ≤ 100       | S4    |

---

### confidence_score
**Source:** `combine()` (pipeline.py:1197–1211)

```
base        = RAG LLM confidence (0–100)
agreements  = count of {rules, TF-IDF, LDA, embeddings, cluster} matching final category
adj_map     = {5: +15, 4: +10, 3: +5, 2: 0, 1: −5, 0: −15}
confidence  = clamp(base + adj_map[agreements], 20, 100)
```

Bonus: if `rule_confidence ≥ 85` AND `rule_category == final_category`, then `confidence = min(100, confidence + 5)`.

---

### evidence
**Source:** `build_evidence()` (pipeline.py:1275–1327)

Format:
```
method=rag; signals=platform:X,nn_similarity:Y,<rule_signal>,<lda_signal>,cluster:N_theme; retrieved=3; rubric=Sx_hint
```

| Field       | Value                                                              |
|-------------|--------------------------------------------------------------------|
| `method`    | Always `"rag"` in current pipeline                                 |
| `signals`   | Platform tag + nearest-neighbour similarity + top regex match + LDA topic + cluster id/theme |
| `retrieved` | Number of RAG nodes fetched (always 3)                             |
| `rubric`    | Severity level + short category hint from `RUBRIC_HINTS`           |

---

## Architecture

### Ensemble layers (applied per English post)

| Layer | Technique | Purpose |
|-------|-----------|---------|
| 4A | Regex/rules | Fast keyword signal, risk type detection |
| 4B-TF-IDF | Numpy TF-IDF cosine similarity (Porter stemming, bigrams, stop-word removal, smoothed IDF) | Classical NLP category vote |
| 4B-LDA | Gensim LDA — K sweep [20, 25, 30, 35] (maximises category coverage) | Latent topic themes, injected into RAG prompt |
| 4C | OpenAI text-embedding-3-small | Semantic similarity to category prototypes |
| 4C-CLUSTER | sklearn KMeans on L2-normalised embeddings (elbow method, k=2..55, max second-derivative of inertia) | Theme cluster detection |
| 4D-RAG | LlamaIndex VectorStoreIndex + gpt-4o-mini | PRIMARY classifier |

### Language Gate (§3)
Posts where `lang` is not a recognised English locale (`en`, `en-us`, `en-gb`, `en-au`) are
routed to the non-English fast path: `confidence = 25`, `category = Unclear / Needs Review`,
`signals = non_english_or_unknown`. After deduplication the `lang` column is fully populated.

### RAG Index
- ~28 few-shot labeled examples (3-5 per category)
- 10 taxonomy rubric nodes (one per category)
- Embedding model: `text-embedding-3-small`
- LLM: `gpt-4o-mini`
- k=3 retrieved nodes per query

### Severity Formula (§6)
```
severity_score = min(100, base_score + type_adjustment + amplification + credibility_adj)
amplification  = min(20, amp_followers + amp_engagement)
amp_followers  = min(10, floor(log10(author_followers+1) * 2))
amp_engagement = min(10, floor(log10(engagement+1) * 3))
engagement     = likes + 2*replies + 3*reposts
credibility    = +5 if confirmed+url, +2 if allegation+url, -5 if satire/unclear
```

### Problem with RAG as primary decision-maker                                                                                                                                               

1. Single point of failure — one LLM call decides category, type, and anchors confidence. If it hallucinates or retrieves a bad example, everything downstream is wrong.                 
2. Poorly calibrated confidence — LLMs self-report confidence but are systematically overconfident. The current score is hardly statistically meaningful.
3. Price is a consideration — ~$3.50 / 1,900 posts.                                 
4. Upstream classifiers are currently less contributive — they enrich the prompt but can never override RAG, even when all 4 agree.

### Approaches to consider

    Replace RAG's category decision:
    - Stacking meta-classifier — train a simple LR/XGBoost on the 4 existing classifier outputs as features. Learns optimal weights from data instead of deferring to an LLM.
    - SetFit — contrastive fine-tuning of a small sentence transformer on your labeled examples. Avoids API calls.

    Fix confidence_score:
    - Entropy over classifier probabilities — H = −Σ pᵢ log pᵢ across the 4 classifiers. Directly measures disagreement rather than counting binary votes.
    - Temperature scaling — fit one scalar on held-out data to calibrate LLM confidence. Cheap, effective.
