# FireCast-Eco Web (`web/`)

Standalone, static Next.js frontend for the **BDC 2026 Alberta Wildfire Regimes, Ecosystem Recovery & Biodiversity Resilience (2020–2026)** platform.

> **Why this folder exists separately from the legacy `firecast-web` repo:**  
> The original 2018–2019 WAICY `firecast-web` repository remains untouched so the live legacy demonstration continues working. This `web/` directory is our dedicated v2 codebase (**FireCast-Eco**) inside the BDC monorepo, pre-configured with root `netlify.toml` (`base = "web"`, `publish = "out"`).

## Run Locally

Requires Node.js 22 LTS (minimum 20.9):

```bash
cd web
npm ci
npm test
npm run typecheck
npm run dev
```

Open `http://127.0.0.1:3000`. `npm run build` exports the complete static site to `web/out/` (no backend server, Python runtime, or API key needed at runtime).

## Current Starter State vs. Phase 5 Upgrade Targets

- **Starter state (shipped now):** Includes the full browser TypeScript HMM engine (`src/lib/hmm.ts` — StandardScaler, Viterbi decoding, forward-backward posteriors, multi-step state forecasting), interactive map (`src/components/fire-map.tsx`), 3D/2D terrain surface (`src/components/terrain-view.tsx`), HMM transition explorer (`src/components/model-explorer.tsx`), and a lightweight 10-fire starter subset (`public/data/`) so tests and builds pass out of the box without 52 MB of legacy 2018–2019 archives.
- **Phase 5 student upgrade targets (`FireCast-Eco`):**
  1. Update `scripts/export_data.py` to export our **314 Alberta 2020–2026 fires**, the newly trained **Phase 3 12-hour Alberta HMM (`model.json`)**, and downsampled 90 m rasters (`hmm_regime`, `dnbr`, `ndvi_recovery`, `caribou_mask`, `brpi`).
  2. Add map layer toggles in `fire-map.tsx`: **12h Burn Progression** | **Projected HMM Fire Regime** | **Landsat Burn Severity (`dNBR`)** | **Boreal Caribou & Protected Areas** | **BRPI Restoration Hotspots**.
  3. Add an **Ecological Resilience & Caribou Impact** panel showing each fire's multi-year NDVI recovery curve, surviving fire refugia %, overlapping Boreal Caribou herd disturbance vs. the federal 35% SARA threshold, and BRPI triage rank.
