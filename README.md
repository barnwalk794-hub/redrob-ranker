Redrob Hackathon — Intelligent Candidate Ranking System

Approach

Hybrid scoring system combining three independent components:

ComponentWeightWhat it measuresSemantic similarity40%Embedding cosine similarity between candidate profile and JDCareer signals35%Title relevance, experience years, company type, skills matchBehavioral readiness25%Activity recency, response rate, interview completion, availability

Why this architecture

The JD explicitly warns against keyword matching. A pure embedding approach would
surface candidates with AI keywords but wrong job functions (the "Marketing Manager
with ChatGPT experience" trap). The career scoring layer applies structured rules
that embeddings miss:


Penalizes candidates whose entire career is at consulting firms (TCS/Infosys/Wipro etc.)
Penalizes non-technical titles regardless of skills listed
Rewards candidates with verifiable ML/AI roles in their history
Applies experience range check (5-9 years preferred)


The behavioral layer addresses the JD's explicit note: "a perfect-on-paper candidate
who hasn't logged in for 6 months and has a 5% response rate is not actually available."

Honeypot handling

Honeypots are detected by checking for impossible profiles:


Claimed years of experience exceeding possible career length
Expert proficiency on many skills with zero endorsements and zero duration


Detected honeypots receive a near-zero score (0.001) regardless of other signals.

Setup

bashpip install sentence-transformers numpy pandas scikit-learn

Usage

Step 1 — Pre-compute embeddings (run once, no time limit)

bashpython precompute.py --candidates ./candidates.jsonl.gz --out ./candidate_embeddings.npy

Step 2 — Run the ranker (must complete in <5 minutes on CPU)

bashpython rank.py \
  --candidates ./candidates.jsonl.gz \
  --out ./submission.csv \
  --embeddings-cache ./candidate_embeddings.npy

Step 3 — Validate

bashpython validate_submission.py ./submission.csv

Compute environment


CPU only (no GPU required or used)
Ranking step (Step 2) completes in ~2-3 minutes on a standard 16GB machine
Pre-computation (Step 1) takes ~10-15 minutes on CPU, run once offline


Files


rank.py — main ranking script
precompute.py — one-time embedding pre-computation
requirements.txt — dependencies


AI tools declaration

Claude (Anthropic) was used as a development assistant for architecture design
and code review. All engineering decisions, scoring weights, and disqualifier
logic were designed and validated by the team based on analysis of the JD and
sample candidate data.