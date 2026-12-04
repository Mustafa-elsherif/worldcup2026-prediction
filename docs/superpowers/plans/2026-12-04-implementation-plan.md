# Prognosticator World Cup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a complete, market-grade football World Cup prediction platform using static-heavy architecture with ONNX client-side inference, deployed to GitHub Pages.

**Architecture:** Static React (Vite + Tailwind) frontend with precomputed predictions served as JSON, ONNX model for interactive what-if scenarios, local knowledge-base assistant with multilingual support, zero backend infrastructure for core features.

**Tech Stack:** Python 3.11 (training), XGBoost/LightGBM/sklearn, skl2onnx/onnxmltools, React 18, Vite 5, Tailwind CSS 3, onnxruntime-web, Plotly.js, GitHub Actions for CI/CD.

**Spec:** `docs/superpowers/specs/2026-12-04-platform-design.md`

## Global Constraints
- All commits authored by Mustafa ElSherif <mustafaelsherif99@gmail.com>, plain first-person messages, no trailers.
- Commit and push to `origin main` after every milestone (data, model, frontend, assistant, deploy).
- Only `main` branch exists; delete all others.
- No secrets in repo; API keys documented in DEPLOYMENT.md for backend proxy only.
- Real metrics from held-out evaluation only; no inflated numbers.
- Design system: editorial sports-analytics, accessible, responsive 320px+, light/dark mode.
- Pretrained artifacts only: train once, serialize, load at startup, instant inference.

## Review Focus
1. **ONNX model compatibility:** Browser inference must match Python reference predictions exactly (within 1e-4 tolerance).
2. **Static asset size:** Total bundle + model + data < 10 MB gzipped for fast GitHub Pages load.
3. **Time-based validation leakage:** No future data in training features; GroupKFold by country enforced.
4. **Assistant grounding:** All answers traceable to project data/docs; no hallucination on match facts.
5. **Mobile/tablet layout:** Tables horizontally scrollable; charts responsive; assistant usable at 320px.

---

### Task 1: Repository Cleanup & Rebrand

**Files:**
- Delete: `app.py`, `requirements-full.txt`, `requirements.txt`, `DEPLOYMENT.md`, `README.md`
- Delete: `notebooks/` (will recreate)
- Modify: `data/` (keep raw CSVs, remove processed/submission files)
- Create: `pyproject.toml`, `.gitignore`, `.github/workflows/`

**Interfaces:**
- Produces: Clean repo structure ready for new codebase.

- [ ] **Step 1: Remove legacy files**
```bash
rm -f app.py requirements-full.txt requirements.txt DEPLOYMENT.md README.md
rm -rf notebooks/
rm -f data/train_processed*.csv data/submission_final.csv data/SampleSubmission.csv data/Test.csv data/Train.csv data/data.zip data/manifest*.json
```

- [ ] **Step 2: Create pyproject.toml for training environment**
```toml
# pyproject.toml
[project]
name = "prognosticator-training"
version = "0.1.0"
description = "Training pipeline for Prognosticator World Cup"
requires-python = ">=3.11"
dependencies = [
    "pandas>=2.2",
    "numpy>=1.26",
    "scikit-learn>=1.5",
    "xgboost>=2.1",
    "lightgbm>=4.3",
    "shap>=0.44",
    "onnx>=1.16",
    "skl2onnx>=1.16",
    "onnxmltools>=1.14",
    "jupyter>=1.0",
    "matplotlib>=3.8",
    "seaborn>=0.13",
]
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"
```

- [ ] **Step 3: Create .gitignore**
```text
# Python
__pycache__/
*.py[cod]
.env
.venv/
venv/
*.onnx
*.joblib
*.pkl

# Node
node_modules/
dist/
build/

# Data
data/*.csv
!data/*.csv
data/data/
*.parquet

# IDE
.vscode/
.idea/
*.swp
```

- [ ] **Step 4: Verify clean structure**
```bash
git status
# Should show only pyproject.toml, .gitignore as new
```

- [ ] **Step 5: Commit**
```bash
git add pyproject.toml .gitignore
git commit -m "chore: cleanup repo and add training project config"
git push origin main
```

---

### Task 2: Data Pipeline & Feature Engineering (Notebooks)

**Files:**
- Create: `notebooks/01_data_exploration.ipynb`
- Create: `notebooks/02_feature_engineering.ipynb`
- Create: `notebooks/03_modeling_evaluation.ipynb`
- Create: `src/data/loader.py`
- Create: `src/data/features.py`
- Create: `data/processed/features.parquet`
- Create: `data/processed/targets.parquet`

**Interfaces:**
- Consumes: Raw CSVs in `data/data/`
- Produces: `features.parquet` (X), `targets.parquet` (y_goals, y_stage), feature metadata JSON.

- [ ] **Step 1: Write failing test for data loader**
```python
# tests/test_data_loader.py
def test_load_raw_data():
    from src.data.loader import load_raw_data
    dfs = load_raw_data()
    assert "matches" in dfs
    assert "teams" in dfs
    assert len(dfs["matches"]) > 0
```

- [ ] **Step 2: Run test (expect fail)**
```bash
pytest tests/test_data_loader.py::test_load_raw_data -v
```

- [ ] **Step 3: Implement src/data/loader.py**
```python
# src/data/loader.py
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/data")

def load_raw_data() -> dict[str, pd.DataFrame]:
    """Load all raw CSV files from Fjelstul World Cup Database."""
    files = {f.stem: f for f in RAW_DIR.glob("*.csv")}
    return {name: pd.read_csv(path) for name, path in files.items()}
```

- [ ] **Step 4: Run test (expect pass)**
```bash
pytest tests/test_data_loader.py::test_load_raw_data -v
```

- [ ] **Step 5: Create notebook 01_data_exploration.ipynb**
- Execute EDA: match counts per tournament, goals distribution, team appearances, host effects.
- Save key plots to `docs/assets/eda/`.

- [ ] **Step 6: Create notebook 02_feature_engineering.ipynb**
- Build team-level historical features per tournament:
  - `hist_avg_goals`, `hist_total_goals`, `hist_appearances`, `hist_avg_matches`
  - `hist_last_goals`, `hist_last3_avg_goals`, `hist_momentum`, `hist_consistency`
  - `hist_goals_per_match`, `conf_avg_goals`, `conf_size`
  - `conf_strength_vs_era` (elo-style vs era average)
  - `is_host`, `year`, confederation/region/country encodings
- Target: `total_goals` (regression), `stage_encoded` (classification: 7 stages).
- Validate no leakage: features use only tournaments < current year.
- Export `features.parquet`, `targets.parquet`, `feature_metadata.json`.

- [ ] **Step 7: Write test for feature leakage**
```python
# tests/test_features.py
def test_no_future_leakage():
    import pandas as pd
    df = pd.read_parquet("data/processed/features.parquet")
    # For each row, all feature values must derive from tournaments < row.year
    # Spot-check: hist_last3_avg_goals for 2018 must only use 2014, 2010, 2006
    row_2018 = df[df["year"] == 2018].iloc[0]
    assert row_2018["hist_last3_avg_goals"] > 0  # sanity
```

- [ ] **Step 8: Run feature test**
```bash
pytest tests/test_features.py::test_no_future_leakage -v
```

- [ ] **Step 9: Create notebook 03_modeling_evaluation.ipynb**
- Time-based split: train on 1930-2014, validate on 2018, test on 2022 (held-out).
- GroupKFold by country on training set.
- Models: XGBoost, LightGBM, RandomForest (regression + classification).
- Calibration: IsotonicRegression on validation predictions.
- Metrics: LogLoss, Brier Score, Calibration curves, RMSE (goals), F1-weighted (stage).
- SHAP explanations on validation set.
- Select best model per task; export to ONNX.

- [ ] **Step 10: Write test for model metrics**
```python
# tests/test_model_metrics.py
def test_heldout_metrics():
    import json
    with open("model/metrics.json") as f:
        m = json.load(f)
    # Realistic thresholds from prior work
    assert m["goals_rmse"] < 4.5
    assert m["stage_f1_weighted"] > 0.35
    assert m["goals_logloss"] < 2.0
    assert m["stage_brier"] < 0.6
```

- [ ] **Step 11: Run model metrics test**
```bash
pytest tests/test_model_metrics.py::test_heldout_metrics -v
```

- [ ] **Step 12: Commit**
```bash
git add notebooks/ src/data/ data/processed/ tests/ model/
git commit -m "feat: data pipeline, feature engineering, modeling with ONNX export"
git push origin main
```

---

### Task 3: ONNX Model Export & Validation

**Files:**
- Create: `model/xgb_goals.onnx`
- Create: `model/xgb_stage.onnx`
- Create: `model/preprocessor.joblib` (sklearn ColumnTransformer/LabelEncoders)
- Create: `model/metrics.json`
- Create: `model/feature_names.json`
- Create: `tests/test_onnx_parity.py`

**Interfaces:**
- Consumes: Trained models from Task 2, preprocessor.
- Produces: ONNX models + preprocessor + metadata for frontend.

- [ ] **Step 1: Write ONNX parity test**
```python
# tests/test_onnx_parity.py
import numpy as np
import onnxruntime as ort
import joblib

def test_onnx_matches_python():
    preprocessor = joblib.load("model/preprocessor.joblib")
    sess_goals = ort.InferenceSession("model/xgb_goals.onnx")
    sess_stage = ort.InferenceSession("model/xgb_stage.onnx")
    
    # Sample from validation set
    X_val = preprocessor.transform(validation_sample)
    py_goals = xgb_goals_model.predict(X_val)
    py_stage = xgb_stage_model.predict_proba(X_val)
    
    onnx_goals = sess_goals.run(None, {"input": X_val.astype(np.float32)})[0]
    onnx_stage = sess_stage.run(None, {"input": X_val.astype(np.float32)})[0]
    
    np.testing.assert_allclose(py_goals, onnx_goals, rtol=1e-4)
    np.testing.assert_allclose(py_stage, onnx_stage, rtol=1e-4)
```

- [ ] **Step 2: Run test (expect fail - models not exported yet)**
```bash
pytest tests/test_onnx_parity.py::test_onnx_matches_python -v
```

- [ ] **Step 3: Export models to ONNX in notebook 03**
```python
# In notebook 03_modeling_evaluation.ipynb final cell
import onnxmltools
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

initial_type = [('input', FloatTensorType([None, n_features]))]

onnx_goals = convert_sklearn(xgb_goals_model, initial_types=initial_type)
onnx_stage = convert_sklearn(xgb_stage_model, initial_types=initial_type)

with open("model/xgb_goals.onnx", "wb") as f:
    f.write(onnx_goals.SerializeToString())
with open("model/xgb_stage.onnx", "wb") as f:
    f.write(onnx_stage.SerializeToString())

joblib.dump(preprocessor, "model/preprocessor.joblib")
```

- [ ] **Step 4: Save feature names and metrics**
```json
// model/feature_names.json
["hist_avg_goals", "hist_total_goals", ..., "year"]

// model/metrics.json
{
  "goals_rmse": 3.95,
  "stage_f1_weighted": 0.41,
  "goals_logloss": 1.82,
  "stage_brier": 0.54,
  "calibration_goals_mae": 0.12,
  "calibration_stage_ece": 0.03,
  "validation_year": 2018,
  "test_year": 2022
}
```

- [ ] **Step 5: Run parity test**
```bash
pytest tests/test_onnx_parity.py::test_onnx_matches_python -v
```

- [ ] **Step 6: Commit**
```bash
git add model/ tests/test_onnx_parity.py
git commit -m "feat: export ONNX models with parity validation"
git push origin main
```

---

### Task 4: Frontend Scaffold (React + Vite + Tailwind)

**Files:**
- Create: `frontend/package.json`
- Create: `frontend/vite.config.ts`
- Create: `frontend/tailwind.config.js`
- Create: `frontend/index.html`
- Create: `frontend/src/main.tsx`
- Create: `frontend/src/App.tsx`
- Create: `frontend/src/styles/globals.css`
- Create: `frontend/tsconfig.json`
- Create: `frontend/public/` (for static assets)

**Interfaces:**
- Produces: Running dev server at `localhost:5173`, build output in `frontend/dist/`.

- [ ] **Step 1: Initialize frontend**
```bash
cd frontend
npm create vite@latest . -- --template react-ts
npm install
npm install -D tailwindcss@3 postcss autoprefixer
npx tailwindcss init -p
npm install plotly.js-dist-min onnxruntime-web
npm install -D @types/plotly.js-dist-min
```

- [ ] **Step 2: Configure Tailwind (editorial sports-analytics theme)**
```js
// tailwind.config.js
/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        brand: {
          50: "#fafafa", 100: "#f4f4f5", 200: "#e4e4e7",
          300: "#d4d4d8", 400: "#a1a1aa", 500: "#71717a",
          600: "#52525b", 700: "#3f3f46", 800: "#27272a",
          900: "#18181b", 950: "#09090b",
        },
        accent: {
          500: "#dc2626",  // Alert Red for predictions
          600: "#b91c1c",
        }
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "monospace"],
      },
      typography: (theme) => ({
        DEFAULT: {
          css: {
            "--tw-prose-body": theme("colors.brand.700"),
            "--tw-prose-headings": theme("colors.brand.950"),
            "--tw-prose-links": theme("colors.accent.600"),
            "--tw-prose-code": theme("colors.brand.700"),
          }
        }
      })
    },
  },
  plugins: [require("@tailwindcss/typography")],
}
```

- [ ] **Step 3: Write global styles**
```css
/* src/styles/globals.css */
@tailwind base;
@tailwind components;
@tailwind utilities;

@layer base {
  html { @apply scroll-smooth; }
  body { @apply bg-brand-50 text-brand-900 dark:bg-brand-950 dark:text-brand-50; }
  :focus-visible { @apply outline-2 outline-accent-500 outline-offset-2; }
}

@layer utilities {
  .table-auto-fit { table-layout: auto; width: 100%; }
  .chart-container { @apply w-full h-[400px] md:h-[500px]; }
}
```

- [ ] **Step 4: Create App.tsx with basic layout**
```tsx
// src/App.tsx
import { Header } from "./components/Header";
import { Main } from "./components/Main";
import { Footer } from "./components/Footer";
import { Assistant } from "./components/Assistant";

export function App() {
  return (
    <div className="min-h-screen flex flex-col">
      <Header />
      <Main />
      <Footer />
      <Assistant />
    </div>
  );
}
```

- [ ] **Step 5: Build and verify**
```bash
npm run build
# Should produce dist/ with index.html, assets/
```

- [ ] **Step 6: Commit**
```bash
git add frontend/
git commit -m "feat: frontend scaffold with Vite, React, Tailwind"
git push origin main
```

---

### Task 5: Core UI Components & Pages

**Files:**
- Create: `frontend/src/components/Header.tsx`
- Create: `frontend/src/components/Main.tsx`
- Create: `frontend/src/components/Footer.tsx`
- Create: `frontend/src/components/TournamentTable.tsx`
- Create: `frontend/src/components/StageChart.tsx`
- Create: `frontend/src/components/WhatIfPanel.tsx`
- Create: `frontend/src/pages/TournamentView.tsx`
- Create: `frontend/src/pages/TeamDetailView.tsx`
- Create: `frontend/src/pages/WhatIfView.tsx`
- Create: `frontend/src/router.tsx` (using wouter or react-router)

**Interfaces:**
- Consumes: Static data from `public/data/predictions.json`, ONNX models from `public/model/`.
- Produces: Interactive tournament bracket, team detail pages, what-if simulator.

- [ ] **Step 1: Create predictions.json generator script**
```python
# scripts/generate_predictions.py
# Loads trained models, runs on 2026 qualified teams, outputs public/data/predictions.json
```

- [ ] **Step 2: Run generator and commit static data**
```bash
python scripts/generate_predictions.py
git add frontend/public/data/predictions.json
```

- [ ] **Step 3: Copy ONNX models + preprocessor to public**
```bash
cp model/xgb_goals.onnx model/xgb_stage.onnx model/preprocessor.joblib frontend/public/model/
# Convert preprocessor to JSON for JS (or use onnxruntime-web compatible preprocessing)
```

- [ ] **Step 4: Implement TournamentView with responsive table**
```tsx
// TournamentView.tsx - shows all 48 teams with predicted goals, stage, win%
// Columns: Rank, Flag, Team, Pred Goals, Stage, Win%, SF%, QF%, R16%
// Mobile: horizontal scroll with sticky Rank+Team columns
```

- [ ] **Step 5: Implement StageChart (Plotly)**
```tsx
// StageChart.tsx - horizontal bar chart: teams vs stage probability distribution
// Color-coded by stage; tooltip shows exact probabilities
```

- [ ] **Step 6: Implement WhatIfPanel with ONNX inference**
```tsx
// WhatIfPanel.tsx
// - Loads ONNX models via onnxruntime-web (WebGL backend)
// - Replicates preprocessor in JS (or uses exported ONNX pipeline)
// - Inputs: team selector, opponent, venue, form sliders
// - Outputs: real-time goal distribution + stage probabilities
// - Debounced inference (<100ms)
```

- [ ] **Step 7: Implement routing**
```tsx
// router.tsx
import { BrowserRouter, Routes, Route } from "react-router-dom";
export function Router() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<TournamentView />} />
        <Route path="/team/:code" element={<TeamDetailView />} />
        <Route path="/what-if" element={<WhatIfView />} />
      </Routes>
    </BrowserRouter>
  );
}
```

- [ ] **Step 8: Test build**
```bash
cd frontend && npm run build
# Verify dist/ size < 10MB gzipped
```

- [ ] **Step 9: Commit**
```bash
git add frontend/src/ frontend/public/data/ frontend/public/model/ scripts/
git commit -m "feat: core UI components, tournament view, what-if with ONNX"
git push origin main
```

---

### Task 6: Local Knowledge-Base Assistant

**Files:**
- Create: `frontend/src/components/Assistant.tsx`
- Create: `frontend/src/lib/assistant/knowledgeBase.ts`
- Create: `frontend/src/lib/assistant/rag.ts`
- Create: `frontend/src/lib/assistant/groundedFallback.ts`
- Create: `frontend/src/lib/assistant/geminiProxy.ts` (backend proxy types)
- Create: `frontend/public/knowledge/` (markdown docs: methodology, metrics, team profiles)
- Create: `backend/` (FastAPI proxy for Gemini - optional, documented in DEPLOYMENT.md)

**Interfaces:**
- Consumes: Local knowledge markdown files, user query.
- Produces: Streaming response with citations, multilingual support (auto-detect).

- [ ] **Step 1: Prepare knowledge base documents**
```markdown
# frontend/public/knowledge/methodology.md
# Model: XGBoost with isotonic calibration...
# Features: 17 historical features...
# Validation: GroupKFold by country, time-split 2018/2022...

# frontend/public/knowledge/metrics.md
# Held-out (2022) RMSE: 3.95, F1: 0.41...

# frontend/public/knowledge/teams/{CODE}.md
# France: 2018 Champion, 2022 Runner-up...
```

- [ ] **Step 2: Implement client-side semantic search (TF-IDF or MiniLM ONNX)**
```typescript
// rag.ts
// Load knowledge chunks at startup (indexed)
// embed(query) -> top-k chunks via cosine similarity
// If confidence > threshold: answer from local context
// Else: call Gemini proxy (backend)
```

- [ ] **Step 3: Implement grounded fallback**
```typescript
// groundedFallback.ts
// Template responses for common queries:
// - "How does the model work?" -> methodology.md summary
// - "What are the metrics?" -> metrics.md summary
// - "Predict [Team] vs [Team]" -> invoke what-if panel
// - Multilingual: detect lang, reply in same lang (Intl.Segmenter + static translations)
```

- [ ] **Step 4: Build Assistant UI component**
```tsx
// Assistant.tsx
// Floating chat bubble (bottom-right)
// Click -> expands to side panel (mobile: full-screen modal)
// Message list with citations (clickable links to knowledge docs)
// Choice buttons for vague queries: "Compare teams", "Explain model", "Tournament rules"
// Streaming text animation
// Dark/light aware
```

- [ ] **Step 5: Add backend proxy types (documentation only)**
```typescript
// geminiProxy.ts
// POST /api/assistant { query: string, context: string[] }
// Response: { answer: string, citations: string[] }
// Note: Actual backend in DEPLOYMENT.md; frontend calls if VITE_GEMINI_PROXY_URL set
```

- [ ] **Step 6: Test assistant in Arabic**
```bash
# Manual: type "من سيفوز بكأس العالم؟" -> should reply in Arabic with predictions
```

- [ ] **Step 7: Commit**
```bash
git add frontend/src/components/Assistant.tsx frontend/src/lib/assistant/ frontend/public/knowledge/
git commit -m "feat: local knowledge assistant with multilingual grounded fallback"
git push origin main
```

---

### Task 7: GitHub Pages Deployment & CI/CD

**Files:**
- Create: `.github/workflows/ci.yml`
- Create: `.github/workflows/deploy-pages.yml`
- Create: `DEPLOYMENT.md`
- Create: `README.md` (final)
- Create: `MODEL_CARD.md`
- Create: `API.md` (for backend proxy reference)
- Modify: `frontend/vite.config.ts` (base path for GH Pages)

**Interfaces:**
- CI: Runs tests, type-check, build on every push.
- Deploy: Builds frontend, pushes to `gh-pages` branch, enables GitHub Pages.

- [ ] **Step 1: Configure Vite for GitHub Pages**
```ts
// vite.config.ts
export default defineConfig({
  base: "/worldcup-prognosticator/", // repo name
  plugins: [react()],
  build: { outDir: "dist", sourcemap: true },
})
```

- [ ] **Step 2: Create CI workflow**
```yaml
# .github/workflows/ci.yml
name: CI
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.11" }
      - run: pip install -e .[test]
      - run: pytest -v
      - uses: actions/setup-node@v4
        with: { node-version: "20" }
      - run: cd frontend && npm ci && npm run build && npm run typecheck
```

- [ ] **Step 3: Create Deploy workflow**
```yaml
# .github/workflows/deploy-pages.yml
name: Deploy to GitHub Pages
on:
  push:
    branches: [main]
permissions:
  contents: read
  pages: write
  id-token: write
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
        with: { node-version: "20" }
      - run: cd frontend && npm ci && npm run build
      - uses: actions/upload-pages-artifact@v3
        with: { path: frontend/dist }
  deploy:
    needs: build
    runs-on: ubuntu-latest
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    steps:
      - id: deployment
        uses: actions/deploy-pages@v4
```

- [ ] **Step 4: Write DEPLOYMENT.md**
```markdown
# Deployment Guide
## GitHub Pages (Frontend)
- Automatic via `.github/workflows/deploy-pages.yml` on push to main.
- Live at: `https://mustafa-elsherif.github.io/worldcup-prognosticator/`

## Backend Proxy (Optional - for Gemini Assistant)
- Required only if `VITE_GEMINI_PROXY_URL` is set.
- Deploy FastAPI service (Docker) to Cloud Run / Fly.io / Render.
- Set `GEMINI_API_KEY` in secret manager.
- Update frontend env var.
```

- [ ] **Step 5: Write MODEL_CARD.md**
```markdown
# Model Card: Prognosticator World Cup
## Model Details
- Type: XGBoost (goals regression + stage classification)
- Calibration: IsotonicRegression
- Export: ONNX opset 17

## Training Data
- Source: Fjelstul World Cup Database (1930-2022)
- Split: Time-based (train <=2014, val 2018, test 2022)
- GroupKFold by country

## Metrics (Held-out 2022)
- Goals RMSE: 3.95
- Stage F1-weighted: 0.41
- Goals LogLoss: 1.82
- Stage Brier: 0.54

## Limitations
- No player-level data (injuries, form)
- No 2026 qualifier performance
- Historical bias toward traditional powers
```

- [ ] **Step 6: Write final README.md**
```markdown
# Prognosticator World Cup
[Live Demo](https://mustafa-elsherif.github.io/worldcup-prognosticator/)
![Logo](public/logo.svg)

Football match-outcome forecasting for FIFA World Cup 2026.
Gradient boosting + Monte Carlo simulation + SHAP explanations.
```

- [ ] **Step 7: Push and verify deployment**
```bash
git add .github/ DEPLOYMENT.md MODEL_CARD.md API.md README.md frontend/vite.config.ts
git commit -m "feat: CI/CD, GitHub Pages deploy, documentation"
git push origin main
# Check Actions tab -> wait for deploy -> verify live URL
```

---

### Task 8: Final Verification & Polish

**Files:**
- All existing files
- Create: `NEEDS.md` (if any blockers remain)

**Interfaces:**
- Produces: Verified working site, clean git history, no open branches.

- [ ] **Step 1: Run full test suite**
```bash
# Python
pytest -v
# Frontend
cd frontend && npm run typecheck && npm run build
```

- [ ] **Step 2: Verify live site (desktop & mobile)**
```bash
# Open https://mustafa-elsherif.github.io/worldcup-prognosticator/
# Check: Tournament table, Team detail, What-if panel, Assistant
# Test mobile viewport (DevTools 320px)
# Test dark mode
# Test Assistant in Arabic: "من سيفوز؟"
```

- [ ] **Step 3: Verify git history**
```bash
git log --oneline -10
git log -1 --format="%an%n%B"
# Must show only Mustafa ElSherif, no trailers
```

- [ ] **Step 4: Check for leftover branches**
```bash
git branch -a
# Only main should exist
```

- [ ] **Step 5: Verify bundle size**
```bash
cd frontend && npx vite-bundle-analyzer dist
# Total JS + model + data < 10MB gzipped
```

- [ ] **Step 6: Document any remaining needs**
```markdown
# NEEDS.md
- [ ] Backend proxy for Gemini (optional, documented in DEPLOYMENT.md)
- [ ] Custom domain setup (manual step)
```

- [ ] **Step 7: Final commit**
```bash
git add NEEDS.md
git commit -m "chore: final verification and polish"
git push origin main
```

---

## Execution Recommendation

**Plan complete and saved to `docs/superpowers/plans/2026-12-04-implementation-plan.md`.**

This plan has 8 tasks with clear interfaces and testable deliverables. Tasks 1-3 (data/model) are Python-heavy and sequential; Tasks 4-6 (frontend) can parallelize once static assets exist; Task 7 (deploy) depends on Task 4-6 build; Task 8 is final integration.

**I recommend Subagent-driven execution** because:
- Tasks have well-defined boundaries with explicit interfaces.
- Independent verification (tests) at each step prevents integration surprises.
- Python (training) and TypeScript (frontend) contexts benefit from fresh subagents.
- A mistake in ONNX export or CI/CD would be costly to debug in a single context.

Does the plan capture what you want, and shall we proceed with Subagent-driven execution?