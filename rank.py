"""
Redrob Hackathon — Intelligent Candidate Ranking System
Architecture: Hybrid scoring (semantic + career signals + behavioral readiness)
Constraints: CPU only, no network, <5 min runtime, <16GB RAM
"""

import gzip
import json
import math
import argparse
import os
from datetime import datetime, date
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ─── CONFIG ───────────────────────────────────────────────────────────────────

WEIGHTS = {
    "semantic":   0.40,   # embedding similarity of profile text vs JD
    "career":     0.35,   # title relevance, company type, experience years
    "behavioral": 0.25,   # availability, activity, response signals
}

# JD hard disqualifiers — these dramatically down-weight a candidate
DISQUALIFYING_TITLES = [
    "marketing manager", "operations manager", "customer support",
    "sales manager", "brand manager", "content writer", "hr manager",
    "mechanical engineer", "civil engineer", "business analyst",
    "graphic designer", "financial analyst", "accountant",
]

DISQUALIFYING_COMPANIES = [
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl", "tech mahindra",
]

# JD-relevant signals for this specific role
RELEVANT_SKILLS = [
    "embeddings", "vector search", "retrieval", "ranking", "nlp",
    "sentence-transformers", "faiss", "pinecone", "weaviate", "qdrant",
    "milvus", "elasticsearch", "opensearch", "fine-tuning", "lora", "qlora",
    "llm", "rag", "transformer", "bert", "pytorch", "tensorflow",
    "python", "recommendation system", "search", "information retrieval",
    "a/b testing", "ndcg", "mrr", "xgboost", "learning to rank",
]

PREFERRED_INDUSTRIES = [
    "saas", "product", "startup", "ai", "ml", "tech", "software",
    "fintech", "edtech", "healthtech",
]

# ─── JD TEXT (pre-loaded to avoid file dependency at rank time) ───────────────

JD_TEXT = """
Senior AI Engineer Founding Team. Build ranking retrieval and matching systems.
Production experience with embeddings-based retrieval systems sentence-transformers
OpenAI embeddings BGE E5 deployed to real users. Vector databases hybrid search
infrastructure Pinecone Weaviate Qdrant Milvus OpenSearch Elasticsearch FAISS.
Strong Python production code quality. Evaluation frameworks for ranking systems
NDCG MRR MAP A/B testing. LLM fine-tuning LoRA QLoRA PEFT. Learning-to-rank
XGBoost neural. Applied ML AI roles at product companies not pure research.
Shipped end-to-end ranking search recommendation system real users at scale.
5-9 years experience. Startup attitude ship fast learn from users.
NLP information retrieval recommendation systems. Series A company Pune Noida India.
NOT: pure research academic, consulting only TCS Infosys Wipro Accenture,
computer vision speech robotics without NLP IR, marketing manager operations.
"""

# ─── HELPERS ──────────────────────────────────────────────────────────────────

def days_since(date_str: str) -> int:
    """Days since a date string like '2026-05-20'"""
    try:
        d = datetime.strptime(date_str[:10], "%Y-%m-%d").date()
        return (date.today() - d).days
    except Exception:
        return 999

def safe_float(val, default=0.0):
    try:
        f = float(val)
        return f if not math.isnan(f) else default
    except Exception:
        return default

def build_profile_text(c: dict) -> str:
    """Flatten candidate into a single text string for embedding."""
    parts = []
    p = c.get("profile", {})
    parts.append(p.get("headline", ""))
    parts.append(p.get("summary", ""))

    for job in c.get("career_history", []):
        parts.append(job.get("title", ""))
        parts.append(job.get("description", ""))

    for skill in c.get("skills", []):
        parts.append(skill.get("name", ""))

    for edu in c.get("education", []):
        parts.append(edu.get("field_of_study", ""))

    return " ".join(filter(None, parts))

# ─── SCORING COMPONENTS ───────────────────────────────────────────────────────

def score_behavioral(signals: dict) -> float:
    """
    Score 0-1 based on hiring readiness signals.
    Weights availability, activity, responsiveness, engagement.
    """
    score = 0.0

    # Availability (hard gates)
    if not signals.get("open_to_work_flag", False):
        score -= 0.20  # strong penalty — not looking

    # Recency of activity
    days_inactive = days_since(signals.get("last_active_date", "2020-01-01"))
    if days_inactive <= 7:
        score += 0.20
    elif days_inactive <= 30:
        score += 0.15
    elif days_inactive <= 90:
        score += 0.08
    elif days_inactive > 180:
        score -= 0.15  # effectively unavailable

    # Recruiter responsiveness
    rr = safe_float(signals.get("recruiter_response_rate", 0))
    score += rr * 0.15

    # Interview completion (will they show up?)
    icr = safe_float(signals.get("interview_completion_rate", 0))
    score += icr * 0.15

    # Profile completeness
    pc = safe_float(signals.get("profile_completeness_score", 0)) / 100
    score += pc * 0.10

    # GitHub activity (relevant for technical role)
    gh = safe_float(signals.get("github_activity_score", -1))
    if gh >= 0:
        score += (gh / 100) * 0.10
    # -1 means no GitHub linked — mild negative for a senior tech role
    else:
        score -= 0.05

    # Notice period (JD prefers <30 days, can buy out 30)
    notice = safe_float(signals.get("notice_period_days", 90))
    if notice <= 30:
        score += 0.10
    elif notice <= 60:
        score += 0.05
    elif notice > 90:
        score -= 0.05

    # Salary sanity check (role is senior, likely 25-60 LPA range)
    sal_min = safe_float(signals.get("expected_salary_range_inr_lpa", {}).get("min", 0))
    sal_max = safe_float(signals.get("expected_salary_range_inr_lpa", {}).get("max", 0))
    if sal_max > 0 and sal_min < 10:
        score -= 0.05  # very low expectation suggests junior

    # Location preference (Pune/Noida preferred)
    willing_relocate = signals.get("willing_to_relocate", False)
    if willing_relocate:
        score += 0.05

    return max(0.0, min(1.0, score + 0.5))  # normalize around 0.5 baseline


def score_career(c: dict) -> float:
    """
    Score 0-1 based on career signals:
    - Years of experience in right range
    - Job titles relevance
    - Company type (product vs services)
    - Industry relevance
    - Disqualifiers
    """
    score = 0.5
    p = c.get("profile", {})

    # Experience years (target: 5-9 years)
    yoe = safe_float(p.get("years_of_experience", 0))
    if 5 <= yoe <= 9:
        score += 0.20
    elif 4 <= yoe < 5 or 9 < yoe <= 12:
        score += 0.10
    elif yoe < 3:
        score -= 0.25
    elif yoe > 15:
        score -= 0.05

    # Current title relevance
    current_title = p.get("current_title", "").lower()
    for bad_title in DISQUALIFYING_TITLES:
        if bad_title in current_title:
            score -= 0.30
            break

    ml_titles = ["ml engineer", "ai engineer", "machine learning", "data scientist",
                 "research engineer", "nlp engineer", "applied scientist",
                 "software engineer", "backend engineer", "senior engineer"]
    for good_title in ml_titles:
        if good_title in current_title:
            score += 0.15
            break

    # Current company type — consulting firms are disqualified
    current_company = p.get("current_company", "").lower()
    for bad_co in DISQUALIFYING_COMPANIES:
        if bad_co in current_company:
            score -= 0.15
            break

    # Career history analysis
    total_product_months = 0
    total_consulting_months = 0
    has_ml_role = False
    all_consulting = True

    for job in c.get("career_history", []):
        industry = job.get("industry", "").lower()
        title = job.get("title", "").lower()
        company = job.get("company", "").lower()
        months = safe_float(job.get("duration_months", 0))

        # Check if any role is non-consulting
        is_consulting = any(co in company for co in DISQUALIFYING_COMPANIES)
        if not is_consulting:
            all_consulting = False
            total_product_months += months
        else:
            total_consulting_months += months

        # Check for ML/AI roles in history
        for ml_kw in ["machine learning", "ml ", "ai ", "data scientist", "nlp",
                      "research", "ranking", "recommendation", "search"]:
            if ml_kw in title or ml_kw in (job.get("description", "").lower()):
                has_ml_role = True
                break

    if all_consulting:
        score -= 0.25  # JD explicitly says entire-consulting-career is a disqualifier

    if has_ml_role:
        score += 0.15

    # Skills relevance
    candidate_skills = [s.get("name", "").lower() for s in c.get("skills", [])]
    skill_text = " ".join(candidate_skills)
    relevant_count = sum(1 for sk in RELEVANT_SKILLS if sk in skill_text)
    score += min(0.20, relevant_count * 0.03)

    # Skill assessment scores (verified skills > self-reported)
    assessments = c.get("redrob_signals", {}).get("skill_assessment_scores", {})
    if assessments:
        avg_score = np.mean(list(assessments.values()))
        score += (avg_score / 100) * 0.10

    return max(0.0, min(1.0, score))


def honeypot_check(c: dict) -> bool:
    """
    Returns True if candidate looks like a honeypot.
    Checks for impossible profile signals.
    """
    p = c.get("profile", {})
    career = c.get("career_history", [])

    yoe = safe_float(p.get("years_of_experience", 0))

    # Check: claimed experience > possible given career start dates
    if career:
        earliest = min(
            (datetime.strptime(j["start_date"][:10], "%Y-%m-%d").year
             for j in career if j.get("start_date")),
            default=2000
        )
        possible_years = date.today().year - earliest
        if yoe > possible_years + 2:
            return True

    # Check: expert in many skills with 0 endorsements and 0 duration
    skills = c.get("skills", [])
    expert_no_evidence = sum(
        1 for s in skills
        if s.get("proficiency") == "expert"
        and s.get("endorsements", 0) == 0
        and s.get("duration_months", 0) == 0
    )
    if expert_no_evidence >= 5:
        return True

    return False


# ─── MAIN PIPELINE ────────────────────────────────────────────────────────────

def load_candidates(path: str) -> list:
    if path.endswith(".gz"):
        with gzip.open(path, "rt") as f:
            return [json.loads(line) for line in f if line.strip()]
    else:
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]


def rank_candidates(candidates_path: str, output_path: str,
                    embeddings_cache: str = None):
    print(f"Loading candidates from {candidates_path}...")
    candidates = load_candidates(candidates_path)
    print(f"Loaded {len(candidates)} candidates.")

    # ── Semantic scoring ──────────────────────────────────────────────────────
    print("Loading sentence-transformer model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Computing JD embedding...")
    jd_embedding = model.encode([JD_TEXT], show_progress_bar=False)

    # Load or compute candidate embeddings
    if embeddings_cache and os.path.exists(embeddings_cache):
        print(f"Loading cached embeddings from {embeddings_cache}...")
        embeddings_data = np.load(embeddings_cache, allow_pickle=True).item()
        candidate_embeddings = embeddings_data["embeddings"]
        cand_ids_order = embeddings_data["ids"]
        # Reorder candidates to match cache order
        id_to_cand = {c["candidate_id"]: c for c in candidates}
        candidates = [id_to_cand[cid] for cid in cand_ids_order if cid in id_to_cand]
    else:
        print("Computing candidate embeddings (this takes a few minutes)...")
        profile_texts = [build_profile_text(c) for c in candidates]
        candidate_embeddings = model.encode(
            profile_texts, batch_size=256, show_progress_bar=True
        )
        if embeddings_cache:
            np.save(embeddings_cache, {
                "embeddings": candidate_embeddings,
                "ids": [c["candidate_id"] for c in candidates]
            })
            print(f"Embeddings cached to {embeddings_cache}")

    print("Computing semantic similarity scores...")
    semantic_scores = cosine_similarity(jd_embedding, candidate_embeddings)[0]

    # ── Structural scoring ────────────────────────────────────────────────────
    print("Computing career and behavioral scores...")
    career_scores = []
    behavioral_scores = []
    honeypots = []

    for c in candidates:
        is_hp = honeypot_check(c)
        honeypots.append(is_hp)
        career_scores.append(score_career(c))
        behavioral_scores.append(score_behavioral(c.get("redrob_signals", {})))

    career_scores = np.array(career_scores)
    behavioral_scores = np.array(behavioral_scores)

    # ── Combine scores ────────────────────────────────────────────────────────
    # Normalize semantic scores to 0-1
    sem_min, sem_max = semantic_scores.min(), semantic_scores.max()
    sem_norm = (semantic_scores - sem_min) / (sem_max - sem_min + 1e-9)

    final_scores = (
        WEIGHTS["semantic"]   * sem_norm +
        WEIGHTS["career"]     * career_scores +
        WEIGHTS["behavioral"] * behavioral_scores
    )

    # Apply honeypot penalty (force to near-zero)
    for i, is_hp in enumerate(honeypots):
        if is_hp:
            final_scores[i] = 0.001

    # ── Select top 100 ────────────────────────────────────────────────────────
    top_indices = np.argsort(final_scores)[::-1][:100]

    # ── Generate output ───────────────────────────────────────────────────────
    print("Generating ranked output...")
    rows = []
    for rank, idx in enumerate(top_indices, start=1):
        c = candidates[idx]
        cid = c["candidate_id"]
        score = round(float(final_scores[idx]), 4)
        reasoning = generate_reasoning(c, rank,
                                        float(sem_norm[idx]),
                                        float(career_scores[idx]),
                                        float(behavioral_scores[idx]))
        rows.append({
            "candidate_id": cid,
            "rank": rank,
            "score": score,
            "reasoning": reasoning
        })

    df = pd.DataFrame(rows, columns=["candidate_id", "rank", "score", "reasoning"])
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Submission saved to {output_path}")
    print(f"Score range: {df['score'].max():.4f} (rank 1) → {df['score'].min():.4f} (rank 100)")

    # Sanity checks
    assert len(df) == 100, f"Expected 100 rows, got {len(df)}"
    assert df["rank"].nunique() == 100, "Duplicate ranks detected"
    assert df["candidate_id"].nunique() == 100, "Duplicate candidate IDs"
    assert (df["score"].diff().dropna() <= 0).all(), "Scores not monotonically decreasing"
    honeypot_in_top = sum(honeypots[idx] for idx in top_indices)
    print(f"Honeypots in top 100: {honeypot_in_top} (must be <10 to avoid disqualification)")
    print("All format checks passed.")


def generate_reasoning(c: dict, rank: int,
                        sem_score: float, career_score: float,
                        behavioral_score: float) -> str:
    """Generate specific, fact-based reasoning for each candidate."""
    p = c.get("profile", {})
    signals = c.get("redrob_signals", {})

    name_part = p.get("current_title", "Candidate")
    yoe = p.get("years_of_experience", 0)
    company = p.get("current_company", "unknown company")
    location = p.get("location", "unknown location")

    # Skill highlights
    skills = c.get("skills", [])
    top_skills = [s["name"] for s in sorted(
        skills, key=lambda x: x.get("endorsements", 0), reverse=True
    )[:3]]
    skill_str = ", ".join(top_skills) if top_skills else "limited verified skills"

    # Behavioral highlights/flags
    days_inactive = days_since(signals.get("last_active_date", "2020-01-01"))
    rr = safe_float(signals.get("recruiter_response_rate", 0))
    icr = safe_float(signals.get("interview_completion_rate", 0))
    open_to_work = signals.get("open_to_work_flag", False)
    notice = safe_float(signals.get("notice_period_days", 90))

    # Build reasoning
    parts = []

    # Profile summary
    parts.append(
        f"{name_part} with {yoe:.1f} years experience at {company} ({location})."
    )

    # Skill match
    parts.append(f"Top skills: {skill_str} (semantic fit score: {sem_score:.2f}).")

    # Behavioral
    availability = "open to work" if open_to_work else "NOT marked open to work"
    activity = f"active {days_inactive}d ago" if days_inactive < 365 else "inactive >1 year"
    parts.append(
        f"Behavioral: {availability}, {activity}, "
        f"response rate {rr:.0%}, interview completion {icr:.0%}, "
        f"notice {int(notice)}d."
    )

    return " ".join(parts)


# ─── ENTRY POINT ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Redrob Hackathon Candidate Ranker")
    parser.add_argument("--candidates", required=True,
                        help="Path to candidates.jsonl or candidates.jsonl.gz")
    parser.add_argument("--out", required=True,
                        help="Output CSV path (e.g. team_xxx.csv)")
    parser.add_argument("--embeddings-cache", default="candidate_embeddings.npy",
                        help="Path to cache/load precomputed embeddings")
    args = parser.parse_args()

    rank_candidates(args.candidates, args.out, args.embeddings_cache)