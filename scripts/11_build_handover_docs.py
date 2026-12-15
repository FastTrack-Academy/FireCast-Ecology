"""Generate standalone publication SVGs (Figures 1-3) and render the multi-page
Student Handover & Visual Study Blueprint PDF via headless Chromium/Edge.
"""
from __future__ import annotations

from pathlib import Path
import re
import subprocess

PROJ = Path(__file__).resolve().parents[1]
DOCS_DIR = PROJ / "docs"
FIG_DIR = DOCS_DIR / "figures"
BLUEPRINT_HTML = DOCS_DIR / "study_architecture_visual.html"
PRINT_HTML = DOCS_DIR / "handover_report_print.html"
OUT_PDF = DOCS_DIR / "BDC_2026_Alberta_Wildfire_Resilience_Handover.pdf"

# Crisp print/light-theme palette for standalone SVGs & PDF
LIGHT_VARS = {
    "--background": "#f8fafc",
    "--content": "#f1f5f9",
    "--card": "#ffffff",
    "--border": "#cbd5e1",
    "--foreground": "#0f172a",
    "--muted-foreground": "#475569",
    "--primary": "#1d4ed8",
    "--primary-foreground": "#ffffff",
    "--success": "#15803d",
    "--warning": "#b45309",
    "--chart-1": "#1d4ed8",
    "--chart-2": "#047857",
    "--chart-3": "#7c3aed",
    "--chart-4": "#c2410c",
    "--chart-5": "#0369a1",
    "--chart-6": "#be185d",
}


def extract_and_resolve_svg(html_text: str, svg_id: str) -> str:
    pattern = rf'(<svg id="{svg_id}"[\s\S]*?</svg>)'
    m = re.search(pattern, html_text)
    if not m:
        raise ValueError(f"Could not find {svg_id} in {BLUEPRINT_HTML}")
    svg = m.group(1)
    for k, v in LIGHT_VARS.items():
        svg = svg.replace(f"var({k})", v)
    # Remove Tailwind min-width classes for clean print scaling
    svg = re.sub(r'\sclass="[^"]*"', ' style="width:100%;max-height:3.05in;height:auto;display:block;margin:0 auto;"', svg, count=1)
    return svg


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    src_html = BLUEPRINT_HTML.read_text(encoding="utf-8")

    fig1 = extract_and_resolve_svg(src_html, "svg-fig1")
    fig2 = extract_and_resolve_svg(src_html, "svg-fig2")
    fig3 = extract_and_resolve_svg(src_html, "svg-fig3")

    for fname, svg_str in [
        ("Figure1_Study_Design.svg", fig1),
        ("Figure2_Dataset_Integration_Cube.svg", fig2),
        ("Figure3_Model_Feed_Architecture.svg", fig3),
    ]:
        standalone = re.sub(r"(<svg[^>]*>)", r'\1<rect width="100%" height="100%" fill="#ffffff"/>', svg_str, count=1)
        (FIG_DIR / fname).write_text(standalone, encoding="utf-8")

    print_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>BDC 2026 Student Handover &amp; Visual Study Blueprint</title>
<style>
  @page {{ size: letter landscape; margin: 0.32in 0.42in; }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, Arial, sans-serif;
    color: #0f172a;
    background: #ffffff;
    margin: 0;
    padding: 0;
    font-size: 9.8pt;
    line-height: 1.32;
  }}
  h1 {{ font-size: 15.5pt; margin: 0 0 3px 0; color: #0f172a; }}
  h2 {{ font-size: 12.2pt; margin: 0 0 5px 0; color: #1e3a8a; border-bottom: 1.5px solid #cbd5e1; padding-bottom: 2px; }}
  h3 {{ font-size: 10.2pt; margin: 0 0 3px 0; color: #0f172a; }}
  p {{ margin: 0 0 5px 0; }}
  code {{ font-family: Consolas, "Courier New", monospace; font-size: 8.8pt; background: #f1f5f9; padding: 1px 4px; border-radius: 3px; }}
  .page {{ page-break-after: always; break-inside: avoid; }}
  .page:last-child {{ page-break-after: auto; }}
  .banner {{
    background: #eff6ff;
    border: 1.5px solid #93c5fd;
    border-radius: 9px;
    padding: 8px 12px;
    margin-bottom: 7px;
  }}
  .badge {{
    display: inline-block;
    font-size: 8.5pt;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    margin-right: 6px;
  }}
  .b-blue {{ background: #1d4ed8; color: #ffffff; }}
  .b-green {{ background: #dcfce7; color: #166534; border: 1px solid #86efac; }}
  .b-amber {{ background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }}
  .status-strip {{
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 6px;
    margin: 8px 0 10px 0;
  }}
  .st-box {{
    border: 1.5px solid #cbd5e1;
    border-radius: 7px;
    padding: 5px 8px;
    font-size: 8.8pt;
    background: #f8fafc;
  }}
  .st-done {{ border-color: #16a34a; background: #f0fdf4; }}
  .st-next {{ border-color: #d97706; background: #fffbeb; border-width: 2px; }}
  .fig-box {{
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 5px 8px;
    background: #ffffff;
    margin: 5px 0 6px 0;
  }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
  .grid-3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }}
  .card {{
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 8px 10px;
    background: #f8fafc;
  }}
  .kpi {{
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 7px 10px;
    background: #f8fafc;
  }}
  .kpi .num {{ font-size: 14pt; font-weight: 800; color: #1d4ed8; }}
  .kpi .lbl {{ font-size: 8.5pt; color: #475569; font-weight: 600; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 8.7pt; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 3.5px 6px; text-align: left; }}
  th {{ background: #e2e8f0; font-weight: 700; color: #0f172a; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  ul {{ margin: 4px 0 0 16px; padding: 0; }}
  li {{ margin-bottom: 3px; }}
</style>
</head>
<body>

<!-- ==================== PAGE 1: OVERVIEW & FIGURE 1 ==================== -->
<div class="page">
  <div class="banner">
    <div style="margin-bottom:4px;">
      <span class="badge b-blue">STEM Fellowship Big Data Challenge 2026 · Team Handover Blueprint</span>
      <span class="badge b-green">Phases 1 &amp; 2 Data Foundation: 100% Complete</span>
      <span class="badge b-amber">Current Stage: Ready for Phase 3 (12h HMM + Pixel Bridge)</span>
    </div>
    <h1>Wildfire Behavior Regimes, Ecosystem Recovery &amp; Biodiversity Resilience in Alberta (2020–2026)</h1>
    <p style="font-size:9.6pt;color:#334155;margin:0;">
      <strong>Core Research Premise:</strong> Not every burned hectare is ecologically equal. Across <strong>314 reconstructed Alberta wildfires (4.37M ha, 2020–2026)</strong>, we test whether <strong>12-hour Hidden Markov Model (HMM) fire-spread regimes</strong> predict pixel-level <strong>burn severity (dNBR)</strong>, <strong>multi-year vegetation recovery failure (NDVI)</strong>, and <strong>loss of wildlife fire refugia</strong>—and combine those predictions with <strong>Boreal Woodland Caribou, SARA Critical Habitat, and Protected Area</strong> maps to prioritize post-fire conservation action.
    </p>
  </div>

  <div class="status-strip">
    <div class="st-box st-done"><strong style="color:#15803d;">Phase 1 · DONE ✓</strong><br/>12h Fire, DEM &amp; ERA5 Weather (14,245 rows)</div>
    <div class="st-box st-done"><strong style="color:#15803d;">Phase 2 · DONE ✓</strong><br/>Landsat dNBR/NDVI, Land Cover &amp; Caribou GIS</div>
    <div class="st-box st-next"><strong style="color:#b45309;">Phase 3 · NEXT →</strong><br/>Train 12h HMM + 90 m Pixel Bridge</div>
    <div class="st-box"><strong>Phase 4 · TODO</strong><br/>XGBoost/SHAP Ablation &amp; BRPI Triage</div>
    <div class="st-box"><strong>Phase 5 · TODO</strong><br/>FireCast-Eco Next.js Web Upgrade</div>
    <div class="st-box"><strong>Phase 6 · TODO</strong><br/>Manuscript, Poster &amp; 3MT Pitch</div>
  </div>

  <div class="fig-box">
    {fig1}
  </div>

  <div class="grid-2" style="font-size:9.2pt;">
    <div class="card">
      <h3>Hypothesis 1 (Land Resilience — Topic 1)</h3>
      <p style="margin:0;">Pixels burned during HMM <strong>Extreme Growth</strong> states suffer higher crown/soil burn severity (<code>dNBR</code>) and slower 2–6 year <code>NDVI</code> recovery than mild/moderate states, even after controlling for pre-fire forest/peatland cover, topography, and total fire size.</p>
    </div>
    <div class="card">
      <h3>Hypothesis 2 (Biodiversity &amp; Caribou — Topic 2)</h3>
      <p style="margin:0;">Sustained Extreme Growth regimes erase internal <strong>unburned fire refugia</strong> (only 9.74% survived across 2020–2026) and compound industrial disturbance across Alberta's <strong>12 Boreal Woodland Caribou herds</strong>, pushing ranges far past Canada's <strong>35% SARA disturbance limit</strong>.</p>
    </div>
  </div>
</div>

<!-- ==================== PAGE 2: DATASET INTEGRATION & FIGURE 2 ==================== -->
<div class="page">
  <h2>2. Dataset Integration Architecture — The Aligned 90 m Alberta Data Cube</h2>
  <p style="font-size:9.5pt;color:#334155;">
    All 8 open satellite, meteorological, topographic, and federal/provincial biodiversity datasets have already been downloaded, cleaned, and projected onto a single common coordinate grid: <strong>Canada Albers Equal-Area (<code>ESRI:102001</code>, 90 m × 90 m = 0.81 ha per pixel)</strong>.
  </p>

  <div class="fig-box">
    {fig2}
  </div>

  <table>
    <thead>
      <tr>
        <th>Layer</th>
        <th>Authoritative Open Source</th>
        <th>Resolution &amp; Alignment</th>
        <th>Key Variables Extracted</th>
        <th>Role in AI Pipeline</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>1. Fire Spine</strong></td>
        <td>NRCan NBAC (2020–25) + AB Wildfire (2026) + NASA FIRMS MODIS/VIIRS</td>
        <td>90 m grid × 12-hour UTC steps (314 fires, 14,245 steps)</td>
        <td><code>label_new_cells</code>, <code>delta_area_ha</code>, <code>perimeter_m</code>, <code>centroid_shift_m</code>, <code>hotspot_count</code></td>
        <td>Stage A HMM dynamics + arrival step <code>t</code> per 90 m pixel</td>
      </tr>
      <tr>
        <td><strong>2. Weather &amp; Drought</strong></td>
        <td>Open-Meteo Historical ERA5 / ERA5-Land Archive</td>
        <td>Hourly → exact 12h UTC bins (0 NaNs)</td>
        <td><code>temperature_2m</code>, <code>vpd_max</code>, <code>rh_min</code>, <code>wind_gusts</code>, <code>wind_u/v</code>, <code>soil_moisture</code>, causal <code>precip_prev_7d</code></td>
        <td>Stage A HMM atmospheric emissions + local burn-step VPD</td>
      </tr>
      <tr>
        <td><strong>3. Topography</strong></td>
        <td>ESA Copernicus DEM GLO-90 (100 tiles)</td>
        <td>90 m native → exact 90 m fire grids</td>
        <td><code>elevation_m</code>, <code>slope_deg</code>, <code>northness</code>, <code>eastness</code>, <code>hillshade</code>, <code>tpi_m</code> (ridge/valley)</td>
        <td>Stage A active-front driver + Stage B terrain control + Web 3D</td>
      </tr>
      <tr>
        <td><strong>4. Pre-Fire Fuel</strong></td>
        <td>NRCan 2020 Land Cover of Canada (NALCMS)</td>
        <td>30 m S3 COG → 90 m modal class</td>
        <td>Conifer (47.3%), Boreal Wetland/Peatland (20.3%), Mixedwood (15.3%), Shrub/Grass (14.7%)</td>
        <td>Stage B ecological biome control + Eco-Value component</td>
      </tr>
      <tr>
        <td><strong>5. Severity &amp; Recovery</strong></td>
        <td>USGS Landsat 8/9 C2 L2 (Planetary Computer STAC, 2019–2026)</td>
        <td>60 m COG → 90 m fire grids (<strong>99.96% valid!</strong>)</td>
        <td><code>dnbr</code>, <code>rdnbr</code>, <code>ndvi_pre</code>, <code>ndvi_post1..2026</code>, <code>recovery_ratio_y2</code>, <code>ndvi_recovery_slope</code>, <code>is_refugium</code>, <code>dist_to_seed_source_m</code></td>
        <td>Stage B ML prediction targets + seed-isolation factor in BRPI</td>
      </tr>
      <tr>
        <td><strong>6. Biodiversity GIS</strong></td>
        <td>ECCC (Caribou Ranges, 2020 500m Footprint, CPCAD, SARA CritHab) + AB Subregions</td>
        <td>931 MB official polygons → 90 m masks + 12-herd audit</td>
        <td><code>caribou_mask</code>, <code>caribou_anthro2020_mask</code>, <code>protected_mask</code>, <code>sara_crithab_mask</code>, <code>nat_region_id</code></td>
        <td>H2 Caribou 35% SARA audit + Stage C BRPI conservation triage</td>
      </tr>
    </tbody>
  </table>
</div>

<!-- ==================== PAGE 3: MODEL INTEGRATION & FIGURE 3 ==================== -->
<div class="page">
  <h2>3. Two-Stage AI Model Feed &amp; The Temporal-to-Spatial Pixel Bridge</h2>
  <p style="font-size:9.5pt;color:#334155;">
    Our core methodological innovation connects <strong>1D time-series regime modeling (Stage A)</strong> to <strong>2D spatial ecology (Stage B)</strong>: because every burned 90 m cell has a reconstructed 12-hour arrival step <code>t</code>, each pixel inherits the decoded HMM state active when it burned.
  </p>

  <div class="fig-box">
    {fig3}
  </div>

  <div class="grid-3" style="font-size:9.1pt;">
    <div class="card">
      <h3>Stage A · 12h Gaussian HMM (Phase 3)</h3>
      <ul>
        <li><strong>Input:</strong> <code>alberta_12h_hmm_ready_2020_2026.parquet</code> (14,245 × 31 features).</li>
        <li><strong>Strict Causal Split:</strong> Fit scaler &amp; HMM on <strong>2020–2023</strong> (154 fires); evaluate causal next-12h Extreme-Growth forecasting on <strong>2024–2026</strong> (160 fires) using AUROC, F1, and Brier score.</li>
        <li><strong>Pixel Bridge:</strong> Join decoded <code>(S_t, P_extreme_t)</code> onto 90 m pixels by <code>(fire_id, step)</code>.</li>
      </ul>
    </div>
    <div class="card">
      <h3>Stage B · Resilience ML + SHAP (Phase 4)</h3>
      <ul>
        <li><strong>Input:</strong> 235,307 stratified 90 m pixels across all 314 fires (<code>alberta_90m_pixel_sample_2020_2026.parquet</code>).</li>
        <li><strong>Zero Spatial Leakage:</strong> Cross-validate via <code>GroupKFold(groups=fire_id)</code> so pixels from the same fire are never split across train/test.</li>
        <li><strong>Ablation Test:</strong> Compare <em>Model 0 (Controls Only)</em> vs. <em>Model 1 (Controls + HMM Regimes)</em> with SHAP attribution.</li>
      </ul>
    </div>
    <div class="card">
      <h3>Stage C · Conservation Triage (Phase 4–5)</h3>
      <ul>
        <li><strong>BRPI Formula:</strong> <code>Eco_Value × P(Recovery_Failure) × Seed_Isolation</code>.</li>
        <li><strong>Forward Risk Forecast:</strong> Apply Stage B to fresh <strong>2025–2026 burn scars</strong> (629k ha) to predict where natural regeneration will fail <em>before</em> multi-year collapse occurs.</li>
        <li><strong>Delivery:</strong> Interactive layers in <code>web/</code> (<strong>FireCast-Eco</strong>) + policy brief.</li>
      </ul>
    </div>
  </div>
</div>

<!-- ==================== PAGE 4: VERIFIED PHASE 1 & 2 RESULTS ==================== -->
<div class="page">
  <h2>4. Verified Phase 1 &amp; Phase 2 Empirical Findings (Ready to Cite &amp; Explore)</h2>

  <div class="grid-4" style="margin-bottom:9px;">
    <div class="kpi"><div class="num">4,366,273 ha</div><div class="lbl">314 Modeled Alberta Fires (2020–26) · 14,245 12h Steps</div></div>
    <div class="kpi"><div class="num">19.9% → 35.5%</div><div class="lbl">Area-Weighted NDVI Recovery (Yr+2 → 2026, 234 Fires)</div></div>
    <div class="kpi"><div class="num">1,959,964 ha</div><div class="lbl">Federal SARA Species-at-Risk Critical Habitat Burned (44.9%)</div></div>
    <div class="kpi"><div class="num">1,649,902 ha</div><div class="lbl">Boreal Caribou Range Burned · Only 9.74% Internal Refugia</div></div>
  </div>

  <div class="grid-2">
    <div>
      <h3>Table A · Alberta Modeled Wildfire Seasons (2020–2026)</h3>
      <table>
        <thead>
          <tr><th>Season</th><th class="num">Fires</th><th class="num">12h Steps</th><th class="num">Burned (ha)</th><th class="num">Max VPD (kPa)</th><th class="num">Max Temp (°C)</th><th class="num">Gust (km/h)</th></tr>
        </thead>
        <tbody>
          <tr><td>2020</td><td class="num">5</td><td class="num">196</td><td class="num">4,140</td><td class="num">0.94</td><td class="num">14.7</td><td class="num">40.4</td></tr>
          <tr><td>2021</td><td class="num">18</td><td class="num">304</td><td class="num">46,674</td><td class="num">1.62</td><td class="num">22.3</td><td class="num">37.0</td></tr>
          <tr><td>2022</td><td class="num">46</td><td class="num">1,671</td><td class="num">137,154</td><td class="num">1.32</td><td class="num">18.5</td><td class="num">33.6</td></tr>
          <tr><td><strong>2023</strong></td><td class="num"><strong>85</strong></td><td class="num"><strong>5,719</strong></td><td class="num"><strong>2,761,718</strong></td><td class="num"><strong>1.49</strong></td><td class="num"><strong>20.5</strong></td><td class="num"><strong>33.4</strong></td></tr>
          <tr><td><strong>2024</strong></td><td class="num"><strong>80</strong></td><td class="num"><strong>3,472</strong></td><td class="num"><strong>787,424</strong></td><td class="num"><strong>1.75</strong></td><td class="num"><strong>22.7</strong></td><td class="num"><strong>33.0</strong></td></tr>
          <tr><td><strong>2025</strong></td><td class="num"><strong>67</strong></td><td class="num"><strong>2,788</strong></td><td class="num"><strong>605,040</strong></td><td class="num"><strong>1.52</strong></td><td class="num"><strong>20.0</strong></td><td class="num"><strong>35.7</strong></td></tr>
          <tr><td>2026*</td><td class="num">13</td><td class="num">95</td><td class="num">24,123</td><td class="num">1.64</td><td class="num">19.9</td><td class="num">38.0</td></tr>
        </tbody>
      </table>
      <p style="font-size:8.2pt;color:#64748b;margin-top:4px;">*2026 uses provisional Alberta Wildfire perimeters (Dec 2026); 2020–2025 use NRCan NBAC.</p>
      <div class="card" style="margin-top:6px;font-size:8.8pt;">
        <strong>Key Early Insight:</strong> 20.3% (~886,000 ha) of all burned area was carbon-rich <strong>boreal wetland/peatland</strong>, and overnight <code>18:00–06:00 MDT</code> windows maintained elevated VPD (1.44 kPa) with rapid active fire spread.
      </div>
    </div>

    <div>
      <h3>Table B · Boreal Woodland Caribou Herd Disturbance Audit (SARA Limit = 35%)</h3>
      <table>
        <thead>
          <tr><th>Alberta Herd</th><th class="num">Range (ha)</th><th class="num">2020 Dist.</th><th class="num">2020–26 Burn</th><th class="num">2026 Dist.</th><th class="num">Shift</th></tr>
        </thead>
        <tbody>
          <tr><td><strong>Caribou Mountains</strong></td><td class="num">2,068,960</td><td class="num">56.20%</td><td class="num"><strong>531,545 ha</strong></td><td class="num"><strong>71.53%</strong></td><td class="num"><strong>+15.33%</strong></td></tr>
          <tr><td><strong>Bistcho</strong></td><td class="num">1,436,557</td><td class="num">76.55%</td><td class="num"><strong>302,304 ha</strong></td><td class="num"><strong>84.66%</strong></td><td class="num"><strong>+8.10%</strong></td></tr>
          <tr><td><strong>Red Earth</strong></td><td class="num">2,473,749</td><td class="num">72.64%</td><td class="num"><strong>312,168 ha</strong></td><td class="num"><strong>77.25%</strong></td><td class="num"><strong>+4.60%</strong></td></tr>
          <tr><td>Yates</td><td class="num">523,089</td><td class="num">58.40%</td><td class="num">40,445 ha</td><td class="num">61.39%</td><td class="num">+2.99%</td></tr>
          <tr><td>W. Side Athabasca</td><td class="num">1,572,617</td><td class="num">75.25%</td><td class="num">152,095 ha</td><td class="num">78.23%</td><td class="num">+2.98%</td></tr>
          <tr><td>Richardson</td><td class="num">707,353</td><td class="num">83.33%</td><td class="num">61,289 ha</td><td class="num">86.08%</td><td class="num">+2.75%</td></tr>
          <tr><td>Cold Lake</td><td class="num">672,475</td><td class="num">79.31%</td><td class="num">68,342 ha</td><td class="num">80.99%</td><td class="num">+1.67%</td></tr>
          <tr><td>E. Side Athabasca</td><td class="num">1,315,980</td><td class="num">85.45%</td><td class="num">43,074 ha</td><td class="num">86.39%</td><td class="num">+0.94%</td></tr>
          <tr><td>Chinchaga</td><td class="num">1,764,475</td><td class="num">80.68%</td><td class="num">101,349 ha</td><td class="num">81.51%</td><td class="num">+0.83%</td></tr>
          <tr><td>Nipisi</td><td class="num">210,764</td><td class="num">84.60%</td><td class="num">11,013 ha</td><td class="num">85.06%</td><td class="num">+0.46%</td></tr>
          <tr><td>Little Smoky</td><td class="num">308,624</td><td class="num">96.31%</td><td class="num">12,366 ha</td><td class="num">96.44%</td><td class="num">+0.13%</td></tr>
          <tr><td>Slave Lake</td><td class="num">151,912</td><td class="num">88.15%</td><td class="num">4,897 ha</td><td class="num">88.21%</td><td class="num">+0.06%</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</div>

<!-- ==================== PAGE 5: REPO GUIDE & STUDENT ROADMAP ==================== -->
<div class="page">
  <h2>5. Repository Guide, Onboarding &amp; Student Next Steps (Phases 3–6)</h2>

  <div class="grid-2" style="margin-bottom:10px;">
    <div class="card">
      <h3>Repository Structure &amp; Ready-to-Use Processed Datasets</h3>
      <ul style="font-size:9pt;">
        <li><code>docs/</code> — This PDF, interactive HTML blueprint (<code>study_architecture_visual.html</code>), and standalone vector SVGs (<code>figures/Figure1..3.svg</code>).</li>
        <li><code>data/processed/alberta_12h_hmm_ready_2020_2026.parquet</code> — <strong>14,245 rows × 79 cols</strong> (Stage A 12h HMM input table; daily version also included).</li>
        <li><code>data/processed/alberta_fires_ecology_biodiversity_2020_2026.parquet</code> — <strong>314 fires × 79 cols</strong> (Landsat severity, multi-year NDVI recovery, refugia, Caribou/Parks/SARA).</li>
        <li><code>data/processed/alberta_caribou_herd_disturbance_2020_2026.csv</code> — 12-herd 2020 vs. 2026 SARA 35% disturbance audit.</li>
        <li><code>data/processed/alberta_90m_pixel_sample_2020_2026.parquet</code> — <strong>235,307 stratified 90 m burned pixels</strong> across all 314 fires so you can run Phase 3 &amp; Phase 4 immediately on any laptop without downloading 1.2 GB of raw rasters!</li>
        <li><code>data/spine/</code> — All 7 seasonal 12h Parquets + all 314 90 m <code>burn-date-rasters/*.tif</code>.</li>
        <li><code>scripts/</code> — Reproducible pipeline scripts (<code>00</code>–<code>11</code> + <code>reconstruction/</code>).</li>
        <li><code>web/</code> — Standalone Next.js static frontend (<strong>FireCast-Eco</strong>) ready for Phase 5 upgrade.</li>
      </ul>
    </div>

    <div class="card">
      <h3>Step 1 for Students: Understand &amp; Literature Review First!</h3>
      <ul style="font-size:9pt;">
        <li><strong>Read &amp; explore first:</strong> Open <code>docs/study_architecture_visual.html</code> in your browser, play with the 12-hour Pixel Bridge slider on Tab 3, and load the <code>data/processed/*.parquet</code> tables in a Jupyter notebook to inspect the columns.</li>
        <li><strong>Literature Topic A (Boreal Fire Ecology):</strong> Why severe crown/peat fires cause conifer regeneration failure in western Canada; how <code>dNBR</code>, <code>RdNBR</code>, and post-fire <code>NDVI</code> recovery ratios are interpreted; role of unburned <em>fire refugia</em> and distance to live seed sources.</li>
        <li><strong>Literature Topic B (Boreal Caribou Conservation):</strong> Environment and Climate Change Canada's federal Species at Risk Act (SARA) Recovery Strategy—specifically why <strong>&gt;35% total range disturbance</strong> (500 m buffered human footprint + &le;40-yr fire) causes self-sustaining caribou populations to decline.</li>
        <li><strong>Literature Topic C (AI Methodology):</strong> Gaussian Hidden Markov Models (Viterbi vs. forward-backward posteriors), temporal train/test splits, <code>GroupKFold</code> spatial cross-validation, and SHAP feature attribution.</li>
      </ul>
    </div>
  </div>

  <h3>Actionable Technical &amp; Writing Roadmap (Phases 3 → 6)</h3>
  <table>
    <thead>
      <tr>
        <th style="width:14%;">Phase</th>
        <th style="width:24%;">Owner / Track</th>
        <th>Concrete Deliverables &amp; Tasks</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>Phase 3 (Next)</strong></td>
        <td>AI / Time-Series Track</td>
        <td>Fit Gaussian HMM on <strong>2020–2023</strong> 12h sequences (<code>K ∈ {{3,4,5,6}}</code> via BIC + physical interpretation); benchmark causal next-12h Extreme-Growth prediction on <strong>2024–2026</strong> (AUROC, F1, Brier vs. baseline); merge decoded <code>(S_t, P_extreme_t)</code> onto <code>alberta_90m_pixel_sample_2020_2026.parquet</code> via <code>(fire_id, step)</code>.</td>
      </tr>
      <tr>
        <td><strong>Phase 4</strong></td>
        <td>Ecology ML &amp; Conservation Track</td>
        <td>Run <code>GroupKFold(fire_id)</code> XGBoost/LightGBM ablation (<em>Controls Only</em> vs. <em>Controls + HMM Regimes</em>) predicting <code>dNBR</code>, 2-yr <code>NDVI</code> recovery, and refugia survival + SHAP plots; test H2 Caribou/refugia impact; compute <strong>BRPI</strong> triage rankings &amp; 2025–2026 forward risk forecasts.</td>
      </tr>
      <tr>
        <td><strong>Phase 5</strong></td>
        <td>Web / Visualization Track (<code>web/</code>)</td>
        <td>Update <code>web/scripts/export_data.py</code> to bundle the 314 Alberta 2020–2026 fires &amp; Phase 3 HMM; add map toggles (Progression | HMM Regime | dNBR | Caribou &amp; Parks | BRPI Hotspots) and an NDVI Recovery &amp; Caribou Herd Scorecard; deploy to Netlify with a poster QR code.</td>
      </tr>
      <tr>
        <td><strong>Phase 6</strong></td>
        <td>Manuscript, Poster &amp; 3MT Track</td>
        <td>Draft the <em>STEM Fellowship Journal</em> paper (Abstract, Intro, Methods, Results, Limitations, Alberta Policy Recommendations), design the academic poster using <code>docs/figures/Figure1..3.svg</code> + model charts, and rehearse the 3-Minute Thesis pitch.</td>
      </tr>
    </tbody>
  </table>
</div>

</body>
</html>
"""
    PRINT_HTML.write_text(print_doc, encoding="utf-8")

    # Render crisp vector PDF via Chrome or Edge headless
    browsers = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    browser = next((b for b in browsers if b.exists()), None)
    if browser is None:
        raise RuntimeError("No Chrome/Edge binary found for headless PDF export")

    cmd = [
        str(browser),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        "--print-to-pdf-no-header",
        f"--print-to-pdf={OUT_PDF}",
        PRINT_HTML.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True, timeout=60)
    print(f"PDF generated: {OUT_PDF} ({OUT_PDF.stat().st_size / 1e3:.1f} KB)")
    print("Standalone SVGs generated:", [p.name for p in sorted(FIG_DIR.glob("*.svg"))])


if __name__ == "__main__":
    main()
