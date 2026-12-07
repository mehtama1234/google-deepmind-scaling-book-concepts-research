# Multi-Product Platform Vision & North Star (A → B → C Flywheel)

> **Status:** `draft_awaiting_meaning_review` (`claims_allowed: false` on all linked draft specs until human Meaning Review).

## 1. The Core Thesis

Every technical field produces thousands of papers, benchmarks, and blog posts — yet builders still ship the wrong architecture because three layers stay disconnected:

1. **First Principles (`mml/` + `labs/`):** Which of the **6 fundamental limits** (`information`, `waiting_or_movement`, `feedback_or_delay`, `sample_support`, `boundary_constraint`, `incentive_or_proxy_gap`) actually constrains the system?
2. **Evidence Across 3 Arenas (`papers/` + `findings/` + `analysis/trends/`):** Where do **Academia**, **Industrial Labs**, and **Industry** disagree, and what exact measurement proves or disproves each claim?
3. **Executable Product Bets (`north-star/bets/`):** What product architecture removes the tightest limit, and what falsifiable 6–12 month kill criterion tells us to stop?

Our platform unites all 10 federated domain repositories into one **Signal-Desk OS** flywheel moving from **Stage A (Internal R&D OS)** → **Stage B (Open-Source Signal Atlas trust wedge)** → **Stage C (Commercial Multi-Product SaaS)**.

---

## 2. Four Composable Products (`Learn · Track · Verify · Build`)

| Product | Core User Job | Powered By | Frontend Surface (`signal-desk-ui`) |
|---|---|---|---|
| **Learn** | Grasp a hard domain from first principles in 3 minutes without jargon | `mml/*.json`, `research/deep-surveys/`, NotebookLM kits | `CourseMap`, `ConceptLadder`, `Brief`, `site:export` |
| **Track** | Spot the real gap between Academia, Industrial Lab, and Industry | `papers/*.json`, `analysis/trends/packets/*.json` | `FrontierThemes`, `ThemeExplorer`, `TrendWatch` |
| **Verify** | Test any claim on CPU with a deterministic Zero-GPU lab and disproof test | `findings/*.json`, `labs/lab*.py`, `validate_research_graph.py` | `FindingsPage`, `EvidenceChain`, `Lab`, `SixLimits` |
| **Build** | Turn verified arena gaps into falsifiable product specs with kill criteria | `north-star/bets/*.json`, `NORTH-STAR.md` | `Bets`, `CompanyPlan`, `Payoff`, `Proof`, `AtlasPage` |

---

## 3. Three Cross-Domain North-Star Product Bets

### Bet A — Physical & Geometric AI Stack
- **Domain Repos:** `topology-geometry`, `gravity-light`, `ammi-gdl`, `eigensteve`, `stanford-aa203`
- **Shared Limits Attacked:** `boundary_constraint`, `waiting_or_movement`, `information`, `feedback_or_delay`
- **Product Thesis:** Combine topology-aware hardware/circuit routing, equivariant geometric neural architectures, sparse physics discovery (SINDy/Koopman), relativistic PNT/chronometric geodesy, and safety-filtered optimal control into a verified **Physical & Geometric AI Workbench**.
- **6–12 Month Kill Criterion:** If topology-aware / physics-constrained models fail to cut verified constraint violations or routing/sample overhead by >= 25% against unconstrained baselines on reproducible benchmarks, narrow scope to diagnostic verification tooling only.

### Bet B — Self-Verifying AI Agents Stack
- **Domain Repos:** `stanford-cs329a`, `rl-first-principles`, `mit-game-theory`, `lmu-physics`, `stanford-course`
- **Shared Limits Attacked:** `incentive_or_proxy_gap`, `sample_support`, `feedback_or_delay`, `information`
- **Product Thesis:** Combine process-level verifiers, test-time compute allocation, RL anti-collapse diagnostics, mechanism-design incentive audits, and calibrated statistical/physical checks into a **Self-Verifying Agent Evaluation & Guardrail Engine**.
- **6–12 Month Kill Criterion:** If verifier-guided test-time search fails to beat single-pass baselines at equal wall-clock/token budget on long-horizon deterministic tasks, pivot from runtime search to offline CI regression auditing.

### Bet C — Signal-Desk OS Commercial SaaS Platform
- **Domain Repos:** All 10 federated repos + private enterprise R&D corpora (`signal-desk-ui` as canonical frontend kit)
- **Shared Limits Attacked:** `information`, `incentive_or_proxy_gap`
- **Product Thesis:** Productize the exact evidence-pinned **Paper → Finding → Zero-GPU Lab → North-Star Bet** graph and `signal-desk-ui` board renderer so R&D teams, technical funds, and AI engineering orgs can turn internal papers, Slack/RFC docs, and benchmarks into audited decision boards.
- **6–12 Month Kill Criterion:** If < 5 design-partner teams run weekly automated `validate_research_graph` + `data-fidelity` checks on their own corpora within 90 days of beta launch, keep Signal-Desk OS as an internal/OSS publishing engine rather than a multi-tenant SaaS.

---

## 4. Commercial Packaging (Stage B → Stage C)

| Tier | Target ICP | What Is Included | Pricing Anchor |
|---|---|---|---|
| **Open-Source Atlas (Free)** | Researchers, students, engineers | Public 10-repo Signal Atlas, `validate_research_graph.py`, Zero-GPU labs, `signal-desk-ui` static `site:export` | Free (OSS trust wedge) |
| **Signal-Desk Team** | AI startups, applied R&D labs (5–25 seats) | Private federated repos, automated arXiv/proceedings ingestion, custom Zero-GPU CI checks, NotebookLM audio pack sync, Meaning Review approval queue | \$49–\$99 / seat / month |
| **Signal-Desk Enterprise** | Industrial labs, deep-tech VCs, corporate strategy | SSO/RBAC, multi-repo portfolio North-Star boards (`CompanyPlan`, `Bets`, `AtlasPage`), private data-fidelity audit trails, custom domain connectors | \$2,500–\$7,500 / month |

---

## 5. 90-Day MVP Build Milestones

1. **Days 1–30 (Federated Graph + Pilot Verification):** Ship `validate_research_graph.py` + `papers/`, `findings/`, `north-star/` across all 10 repos; wire `design/evidence/` and `design/data-sources/` into `signal-desk-ui` with 100% `data-fidelity` pass.
2. **Days 31–60 (Interactive `Learn · Track · Verify · Build` Portal):** Publish unified `signal-desk-ui` portfolio boards (`Bet A`, `Bet B`, `Bet C`) with live Zero-GPU lab results, 3-Arena gap filters, and human Meaning Review workflows.
3. **Days 61–90 (Private Corpus Beta & Design Partners):** Package the thin GitHub Action + `signal-desk-ui` exporter for 3–5 external R&D teams on private repositories and measure weekly active `validate_research_graph` + Meaning Review completions.
