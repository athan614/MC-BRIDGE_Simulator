"""Render self-contained visual primitives for the release dashboard.

Functions return escaped HTML or static CSS and hold no Streamlit session state.
Keeping presentation pure makes new views reusable and straightforward to test.
"""

from __future__ import annotations

from html import escape
from typing import Iterable, Sequence

from analysis.stages.catalog import StageEntrypoint, sort_stage_entries, stage_display_code
from mc_bridge import __version__


def dashboard_css() -> str:
    """Return the complete light/dark dashboard stylesheet."""
    return """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root,
:root[data-mcvd-theme="dark"] {
  color-scheme: dark;
  --mcvd-bg: #08121b;
  --mcvd-bg-soft: rgba(10, 21, 31, 0.9);
  --mcvd-surface: rgba(10, 20, 30, 0.82);
  --mcvd-surface-strong: rgba(8, 16, 25, 0.94);
  --mcvd-surface-solid: #0d1b29;
  --mcvd-surface-soft: rgba(255, 255, 255, 0.04);
  --mcvd-border: rgba(116, 176, 205, 0.18);
  --mcvd-border-strong: rgba(116, 176, 205, 0.32);
  --mcvd-text: #edf5fb;
  --mcvd-text-soft: #d6e5ef;
  --mcvd-muted: #92a6b5;
  --mcvd-accent: #4cb4d6;
  --mcvd-accent-soft: rgba(76, 180, 214, 0.14);
  --mcvd-accent-warm: #f2996f;
  --mcvd-code-bg: rgba(76, 180, 214, 0.12);
  --mcvd-code-text: #dff3fa;
  --mcvd-shadow: 0 24px 80px rgba(0, 0, 0, 0.28);
  --mcvd-panel-shadow: 0 14px 36px rgba(0, 0, 0, 0.18);
  --mcvd-hero-glow: radial-gradient(circle at 72% 28%, rgba(76, 180, 214, 0.18), transparent 28%);
  --mcvd-app-bg:
    radial-gradient(circle at 15% 14%, rgba(76, 180, 214, 0.12), transparent 26%),
    radial-gradient(circle at 86% 0%, rgba(242, 153, 111, 0.10), transparent 30%),
    linear-gradient(180deg, #060b10 0%, #08121b 30%, #0a1621 100%);
}

:root[data-mcvd-theme="light"] {
  color-scheme: light;
  --mcvd-bg: #f4f7fb;
  --mcvd-bg-soft: rgba(248, 250, 253, 0.98);
  --mcvd-surface: rgba(255, 255, 255, 0.96);
  --mcvd-surface-strong: rgba(255, 255, 255, 1);
  --mcvd-surface-solid: #fbfdff;
  --mcvd-surface-soft: rgba(17, 24, 39, 0.04);
  --mcvd-border: rgba(15, 23, 42, 0.12);
  --mcvd-border-strong: rgba(15, 23, 42, 0.2);
  --mcvd-text: #172233;
  --mcvd-text-soft: #2b3f57;
  --mcvd-muted: #5e7287;
  --mcvd-accent: #176b93;
  --mcvd-accent-soft: rgba(23, 107, 147, 0.1);
  --mcvd-accent-warm: #bf6a47;
  --mcvd-code-bg: rgba(23, 107, 147, 0.06);
  --mcvd-code-text: #184b66;
  --mcvd-shadow: 0 18px 42px rgba(15, 23, 42, 0.06);
  --mcvd-panel-shadow: 0 10px 30px rgba(18, 42, 74, 0.06);
  --mcvd-hero-glow: none;
  --mcvd-app-bg:
    radial-gradient(circle at 0% 0%, rgba(23, 107, 147, 0.05), transparent 24%),
    radial-gradient(circle at 100% 12%, rgba(191, 106, 71, 0.05), transparent 22%),
    linear-gradient(180deg, #f7f9fc 0%, #f3f6fb 100%);
}

@media (prefers-color-scheme: light) {
  :root:not([data-mcvd-theme]) {
    color-scheme: light;
    --mcvd-bg: #f4f7fb;
    --mcvd-bg-soft: rgba(248, 250, 253, 0.98);
    --mcvd-surface: rgba(255, 255, 255, 0.96);
    --mcvd-surface-strong: rgba(255, 255, 255, 1);
    --mcvd-surface-solid: #fbfdff;
    --mcvd-surface-soft: rgba(17, 24, 39, 0.04);
    --mcvd-border: rgba(15, 23, 42, 0.12);
    --mcvd-border-strong: rgba(15, 23, 42, 0.2);
    --mcvd-text: #172233;
    --mcvd-text-soft: #2b3f57;
    --mcvd-muted: #5e7287;
    --mcvd-accent: #176b93;
    --mcvd-accent-soft: rgba(23, 107, 147, 0.1);
    --mcvd-accent-warm: #bf6a47;
    --mcvd-code-bg: rgba(23, 107, 147, 0.06);
    --mcvd-code-text: #184b66;
    --mcvd-shadow: 0 18px 42px rgba(15, 23, 42, 0.06);
    --mcvd-panel-shadow: 0 10px 30px rgba(18, 42, 74, 0.06);
    --mcvd-hero-glow: none;
    --mcvd-app-bg:
      radial-gradient(circle at 0% 0%, rgba(23, 107, 147, 0.05), transparent 24%),
      radial-gradient(circle at 100% 12%, rgba(191, 106, 71, 0.05), transparent 22%),
      linear-gradient(180deg, #f7f9fc 0%, #f3f6fb 100%);
  }
}

@keyframes mcvdPulse {
  0% { box-shadow: 0 0 0 0 rgba(76, 180, 214, 0.00), 0 0 0 1px var(--mcvd-border) inset; }
  50% { box-shadow: 0 0 0 10px rgba(76, 180, 214, 0.00), 0 0 0 1px var(--mcvd-border-strong) inset, 0 0 24px rgba(76, 180, 214, 0.10); }
  100% { box-shadow: 0 0 0 0 rgba(76, 180, 214, 0.00), 0 0 0 1px var(--mcvd-border) inset; }
}

@keyframes mcvdHeartbeat {
  0%, 100% { transform: scale(1); opacity: 0.88; }
  35% { transform: scale(1.06); opacity: 1; }
  65% { transform: scale(0.98); opacity: 0.92; }
}

@keyframes mcvdFreshFlash {
  0% { background: rgba(255, 157, 108, 0.22); border-color: rgba(255,157,108,0.42); }
  100% { background: rgba(255,255,255,0.03); border-color: rgba(255,255,255,0.08); }
}

@keyframes mcvdProgressSheen {
  0% { transform: translateX(-120%); opacity: 0; }
  20% { opacity: 0.55; }
  100% { transform: translateX(120%); opacity: 0; }
}

@keyframes mcvdOrbitSpin {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}

@keyframes mcvdOrbitCounterSpin {
  from { transform: rotate(360deg); }
  to { transform: rotate(0deg); }
}

@keyframes mcvdOrbitFloat {
  0%, 100% { transform: translateY(0px) scale(1); opacity: 0.96; }
  50% { transform: translateY(-6px) scale(1.015); opacity: 1; }
}

@keyframes mcvdOrbitGlow {
  0%, 100% { transform: scale(0.96); opacity: 0.34; }
  50% { transform: scale(1.04); opacity: 0.52; }
}

@keyframes mcvdSatelliteOrbit {
  from { transform: rotate(0deg) translateY(-102px); }
  to { transform: rotate(360deg) translateY(-102px); }
}

.stApp {
  background: var(--mcvd-app-bg);
  color: var(--mcvd-text);
  font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
}

.stApp [data-testid="stHeader"],
.stApp [data-testid="stToolbar"] {
  background: transparent;
  pointer-events: none;
}

.stApp [data-testid="stHeader"] button,
.stApp [data-testid="stHeader"] [role="button"],
.stApp [data-testid="stToolbar"] button,
.stApp [data-testid="stToolbar"] [role="button"] {
  pointer-events: auto;
}

.stApp [data-testid="stSidebar"] {
  background: linear-gradient(180deg, var(--mcvd-bg-soft), var(--mcvd-surface));
  border-right: 1px solid var(--mcvd-border);
}

.mcvd-panel-start {
  display: none;
}

.stApp [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .mcvd-panel-start) {
  margin: 0.35rem 0 1.05rem;
  padding: 0.75rem 0.95rem 0.95rem !important;
  border: 1px solid var(--mcvd-border) !important;
  border-radius: 24px !important;
  background: linear-gradient(180deg, var(--mcvd-surface-strong), var(--mcvd-surface)) !important;
  box-shadow: var(--mcvd-panel-shadow);
}

.stApp [data-testid="stSidebar"] [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .mcvd-panel-start) {
  margin: 0.15rem 0 0.95rem;
  padding: 0.7rem 0.85rem 0.85rem !important;
  background: linear-gradient(180deg, var(--mcvd-surface), var(--mcvd-surface-solid)) !important;
  box-shadow: none;
}

.stApp [data-testid="stVerticalBlockBorderWrapper"],
.stApp [data-testid="stHorizontalBlockBorderWrapper"] {
  margin: 0.35rem 0 1.05rem;
  padding: 0.35rem 0.5rem 0.55rem !important;
  border: 1px solid var(--mcvd-border) !important;
  border-radius: 24px !important;
  background: linear-gradient(180deg, var(--mcvd-surface-strong), var(--mcvd-surface)) !important;
  box-shadow: var(--mcvd-panel-shadow);
}

.stApp [data-testid="stVerticalBlockBorderWrapper"] > div,
.stApp [data-testid="stHorizontalBlockBorderWrapper"] > div {
  background: transparent !important;
}

.stApp [data-testid="stVerticalBlockBorderWrapper"] h3,
.stApp [data-testid="stHorizontalBlockBorderWrapper"] h3 {
  margin-top: 0.1rem;
}

.stApp [data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"],
.stApp [data-testid="stSidebar"] [data-testid="stHorizontalBlockBorderWrapper"] {
  margin: 0.15rem 0 0.95rem;
  background: linear-gradient(180deg, var(--mcvd-surface), var(--mcvd-surface-solid)) !important;
  box-shadow: none;
}

.stApp .block-container {
  max-width: 1480px;
  padding-top: 2.2rem;
  padding-bottom: 3rem;
}

h1, h2, h3, h4, h5, h6,
.stMarkdown p,
.stMarkdown li,
.stMarkdown span,
label {
  color: var(--mcvd-text);
}

h1, h2, h3, h4 {
  font-family: "Space Grotesk", "IBM Plex Sans", sans-serif;
  letter-spacing: -0.03em;
}

code, pre, textarea, input {
  font-family: "IBM Plex Mono", "Consolas", monospace !important;
}

.stApp code {
  background: var(--mcvd-code-bg);
  color: var(--mcvd-code-text);
  border: 1px solid var(--mcvd-border);
  border-radius: 9px;
  padding: 0.14rem 0.38rem;
}

.stApp pre {
  background: var(--mcvd-surface-strong) !important;
  color: var(--mcvd-text) !important;
  border: 1px solid var(--mcvd-border) !important;
  border-radius: 18px !important;
  box-shadow: none !important;
}

.stApp pre code {
  border: 0;
  background: transparent;
  padding: 0;
  color: inherit;
}

.stApp hr,
.stApp [data-testid="stMarkdownContainer"] hr {
  border-color: var(--mcvd-border);
}

.stApp [data-testid="stWidgetLabel"] p,
.stApp .stCaption,
.stApp .st-emotion-cache-1s2v671,
.stApp .st-emotion-cache-y4bq5x,
.stApp .st-emotion-cache-1sqsikw p {
  color: var(--mcvd-muted) !important;
}

.stTabs [data-baseweb="tab-list"] {
  gap: 1rem;
  margin-top: 0.2rem;
  padding-top: 0.2rem;
  border-bottom: 1px solid var(--mcvd-border);
  position: relative;
  z-index: 1;
}

.stTabs [data-baseweb="tab"] {
  background: transparent !important;
  color: var(--mcvd-muted) !important;
  border: 0 !important;
  padding: 0 0 0.9rem !important;
}

.stTabs [data-baseweb="tab"][aria-selected="true"] {
  color: var(--mcvd-text) !important;
  box-shadow: inset 0 -2px 0 var(--mcvd-accent);
}

.stButton > button,
.stDownloadButton > button {
  min-height: 2.7rem;
  border-radius: 14px;
  border: 1px solid var(--mcvd-border-strong);
  background: linear-gradient(180deg, var(--mcvd-surface), var(--mcvd-surface-solid));
  color: var(--mcvd-text);
  box-shadow: none;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
  border-color: var(--mcvd-accent);
  color: var(--mcvd-text);
}

.stButton > button[kind="primary"] {
  background: linear-gradient(180deg, var(--mcvd-accent), #2d94b9);
  border-color: transparent;
  color: #f8fcff;
}

.stTextInput [data-testid="stTextInputRootElement"],
.stTextArea textarea,
.stSelectbox [data-baseweb="select"] > div,
.stMultiSelect [data-baseweb="select"] > div {
  background: var(--mcvd-surface-solid) !important;
  border: 1px solid var(--mcvd-border) !important;
  border-radius: 14px !important;
  box-shadow: none !important;
}

.stTextInput [data-baseweb="base-input"],
.stTextArea textarea,
.stSelectbox input,
.stSelectbox [role="combobox"],
.stMultiSelect input {
  color: var(--mcvd-text) !important;
  caret-color: var(--mcvd-accent);
}

.stTextInput input::placeholder,
.stTextArea textarea::placeholder,
.stSelectbox input::placeholder,
.stMultiSelect input::placeholder {
  color: var(--mcvd-muted) !important;
}

.stMultiSelect [data-baseweb="tag"] {
  background: var(--mcvd-accent-soft) !important;
  border: 1px solid var(--mcvd-border-strong) !important;
  color: var(--mcvd-text) !important;
}

.stMultiSelect [data-baseweb="tag"] * {
  color: var(--mcvd-text) !important;
}

.stCheckbox [data-baseweb="checkbox"] p,
.stRadio [data-baseweb="radio"] p {
  color: var(--mcvd-text-soft) !important;
}

.stCheckbox [data-baseweb="checkbox"] > span:first-child,
.stRadio [data-baseweb="radio"] > div:first-child {
  background: var(--mcvd-surface-solid) !important;
  border-color: var(--mcvd-border-strong) !important;
}

.stCheckbox [data-baseweb="checkbox"] > span:first-child {
  position: relative;
}

.stCheckbox [data-baseweb="checkbox"]:has(input:checked) > span:first-child,
.stCheckbox [data-baseweb="checkbox"]:has(input[aria-checked="true"]) > span:first-child {
  background: var(--mcvd-accent) !important;
  border-color: var(--mcvd-accent) !important;
  box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.08);
}

.stCheckbox [data-baseweb="checkbox"]:has(input:checked) > span:first-child::after,
.stCheckbox [data-baseweb="checkbox"]:has(input[aria-checked="true"]) > span:first-child::after {
  content: "";
  position: absolute;
  left: 5px;
  top: 1px;
  width: 5px;
  height: 10px;
  border: solid #f8fcff;
  border-width: 0 2px 2px 0;
  transform: rotate(45deg);
}

.stSlider [data-baseweb="slider"] [role="slider"] > div,
.stSlider [data-testid="stSliderTickBar"] p {
  color: var(--mcvd-text) !important;
}

.stSlider [data-testid="stSliderTickBar"] p {
  color: var(--mcvd-muted) !important;
}

.stApp [data-testid="stAlert"] {
  background: var(--mcvd-surface) !important;
  border: 1px solid var(--mcvd-border) !important;
  border-radius: 16px !important;
}

.mcvd-hero {
  position: relative;
  overflow: hidden;
  margin-bottom: 1.35rem;
  border: 1px solid var(--mcvd-border);
  border-radius: 28px;
  padding: 2rem 2.15rem;
  background:
    linear-gradient(140deg, var(--mcvd-surface-strong), var(--mcvd-surface)),
    var(--mcvd-hero-glow);
  box-shadow: var(--mcvd-shadow);
}

.mcvd-hero::after {
  content: "";
  position: absolute;
  inset: auto -12% -32% auto;
  width: 360px;
  height: 360px;
  border-radius: 999px;
  background: radial-gradient(circle, rgba(76, 180, 214, 0.26) 0%, rgba(76, 180, 214, 0.04) 38%, transparent 62%);
  filter: blur(8px);
  pointer-events: none;
}

.mcvd-hero-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.45fr) minmax(340px, 1fr);
  gap: 1.7rem;
  align-items: center;
}

.mcvd-eyebrow {
  margin: 0 0 0.4rem;
  color: var(--mcvd-accent);
  text-transform: uppercase;
  font-size: 0.76rem;
  letter-spacing: 0.18em;
}

.mcvd-hero h1 {
  margin: 0;
  font-size: clamp(2.2rem, 4vw, 3.9rem);
  line-height: 0.96;
  max-width: 12ch;
}

.mcvd-hero p {
  max-width: 56ch;
  margin: 0.8rem 0 0;
  color: var(--mcvd-text-soft);
  font-size: 1rem;
  line-height: 1.62;
}

.mcvd-chip-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.55rem;
  margin-top: 1rem;
}

.mcvd-chip {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  border: 1px solid var(--mcvd-border);
  border-radius: 999px;
  padding: 0.42rem 0.7rem;
  background: var(--mcvd-surface-soft);
  color: var(--mcvd-text-soft);
  font-size: 0.86rem;
}

.mcvd-hero-map {
  display: grid;
  grid-template-columns: minmax(200px, 0.95fr) minmax(200px, 1.05fr);
  gap: 1rem;
  align-items: center;
}

.mcvd-hero-orbit {
  position: relative;
  min-height: 250px;
  display: grid;
  place-items: center;
  --mcvd-orbit-highlight: rgba(76, 180, 214, 0.18);
  --mcvd-orbit-highlight-soft: rgba(76, 180, 214, 0.05);
  --mcvd-orbit-ring-speed: 32s;
  --mcvd-orbit-inner-ring-speed: 24s;
  --mcvd-orbit-status-border: var(--mcvd-border);
}

.mcvd-hero-orbit[data-state="active"] {
  --mcvd-orbit-highlight: rgba(76, 180, 214, 0.26);
  --mcvd-orbit-highlight-soft: rgba(76, 180, 214, 0.08);
  --mcvd-orbit-ring-speed: 24s;
  --mcvd-orbit-inner-ring-speed: 18s;
  --mcvd-orbit-status-border: rgba(76, 180, 214, 0.28);
}

.mcvd-hero-orbit[data-state="recent"] {
  --mcvd-orbit-highlight: rgba(242, 153, 111, 0.20);
  --mcvd-orbit-highlight-soft: rgba(242, 153, 111, 0.06);
  --mcvd-orbit-ring-speed: 30s;
  --mcvd-orbit-inner-ring-speed: 22s;
  --mcvd-orbit-status-border: rgba(242, 153, 111, 0.24);
}

.mcvd-hero-orbit[data-state="idle"] {
  --mcvd-orbit-highlight: rgba(124, 147, 164, 0.14);
  --mcvd-orbit-highlight-soft: rgba(124, 147, 164, 0.05);
  --mcvd-orbit-ring-speed: 42s;
  --mcvd-orbit-inner-ring-speed: 32s;
  --mcvd-orbit-status-border: rgba(124, 147, 164, 0.18);
}

.mcvd-hero-orbit::before {
  content: "";
  position: absolute;
  width: min(100%, 286px);
  aspect-ratio: 1;
  border-radius: 999px;
  background: radial-gradient(circle, var(--mcvd-orbit-highlight) 0%, var(--mcvd-orbit-highlight-soft) 40%, transparent 70%);
  opacity: 0.4;
  pointer-events: none;
  animation: mcvdOrbitGlow 14s ease-in-out infinite;
}

.mcvd-orbit-core {
  position: relative;
  width: min(100%, 240px);
  aspect-ratio: 1;
  border-radius: 999px;
  border: 1px solid var(--mcvd-border);
  background: radial-gradient(circle at 50% 50%, rgba(76, 180, 214, 0.28), rgba(76, 180, 214, 0.04) 42%, transparent 60%);
  animation: mcvdOrbitFloat 16s ease-in-out infinite;
  will-change: transform, opacity;
  z-index: 1;
}

.mcvd-orbit-core::before,
.mcvd-orbit-core::after {
  content: "";
  position: absolute;
  inset: 18px;
  border-radius: 999px;
  border: 1px dashed var(--mcvd-border);
  will-change: transform;
}

.mcvd-orbit-core::after {
  inset: 46px;
  border-style: solid;
  border-color: rgba(242, 153, 111, 0.26);
}

.mcvd-orbit-core::before {
  animation: mcvdOrbitSpin var(--mcvd-orbit-ring-speed) linear infinite;
}

.mcvd-orbit-core::after {
  animation: mcvdOrbitCounterSpin var(--mcvd-orbit-inner-ring-speed) linear infinite;
}

.mcvd-orbit-vitals {
  position: absolute;
  inset: 0;
  pointer-events: auto;
  z-index: 3;
}

.mcvd-orbit-track {
  position: absolute;
  left: 50%;
  top: 50%;
  width: var(--mcvd-track-size, 220px);
  height: var(--mcvd-track-size, 220px);
  transform: translate(-50%, -50%);
  pointer-events: none;
}

.mcvd-orbit-runner {
  position: relative;
  width: 100%;
  height: 100%;
  animation: mcvdOrbitSpin var(--mcvd-track-speed, 24s) linear infinite;
  animation-delay: var(--mcvd-track-delay, 0s);
  will-change: transform;
}

.mcvd-orbit-satellite {
  position: absolute;
  left: 50%;
  top: 0;
  transform: translate(-50%, -50%);
  width: 22px;
  height: 22px;
  display: grid;
  place-items: center;
  pointer-events: auto;
  outline: none;
  z-index: 4;
  cursor: help;
}

.mcvd-hero-orbit:hover .mcvd-orbit-runner,
.mcvd-hero-orbit:hover .mcvd-orbit-satellite-face,
.mcvd-hero-orbit:focus-within .mcvd-orbit-runner,
.mcvd-hero-orbit:focus-within .mcvd-orbit-satellite-face {
  animation-play-state: paused;
}

.mcvd-orbit-satellite-face {
  position: relative;
  width: 100%;
  height: 100%;
  display: grid;
  place-items: center;
  animation: mcvdOrbitCounterSpin var(--mcvd-track-speed, 24s) linear infinite;
  animation-delay: var(--mcvd-track-delay, 0s);
  will-change: transform;
}

.mcvd-orbit-center {
  position: absolute;
  left: 50%;
  top: 50%;
  transform: translate(-50%, -50%);
  display: grid;
  place-items: center;
  width: 28px;
  height: 28px;
  pointer-events: auto;
  outline: none;
  z-index: 4;
  cursor: help;
}

.mcvd-orbit-dot {
  width: 11px;
  height: 11px;
  border-radius: 999px;
  background: rgba(124, 147, 164, 0.84);
  box-shadow: 0 0 0 6px rgba(124, 147, 164, 0.08);
  transition: transform 0.18s ease, box-shadow 0.18s ease;
}

.mcvd-orbit-center .mcvd-orbit-dot {
  width: 14px;
  height: 14px;
  background: rgba(124, 147, 164, 0.96);
  box-shadow: 0 0 0 8px rgba(124, 147, 164, 0.10), 0 0 28px rgba(124, 147, 164, 0.16);
}

.mcvd-hero-orbit[data-state="active"] .mcvd-orbit-center .mcvd-orbit-dot {
  background: rgba(76, 180, 214, 0.98);
  box-shadow: 0 0 0 8px rgba(76, 180, 214, 0.12), 0 0 30px rgba(76, 180, 214, 0.24);
}

.mcvd-hero-orbit[data-state="recent"] .mcvd-orbit-center .mcvd-orbit-dot {
  background: rgba(242, 153, 111, 0.98);
  box-shadow: 0 0 0 8px rgba(242, 153, 111, 0.12), 0 0 28px rgba(242, 153, 111, 0.22);
}

.mcvd-center-pulse {
  animation: mcvdHeartbeat 2.2s ease-in-out infinite;
}

.mcvd-orbit-satellite.is-ok .mcvd-orbit-dot {
  background: rgba(116, 217, 165, 0.96);
  box-shadow: 0 0 0 6px rgba(116, 217, 165, 0.10), 0 0 22px rgba(116, 217, 165, 0.16);
}

.mcvd-orbit-satellite.is-info .mcvd-orbit-dot {
  background: rgba(76, 180, 214, 0.98);
  box-shadow: 0 0 0 6px rgba(76, 180, 214, 0.10), 0 0 24px rgba(76, 180, 214, 0.18);
}

.mcvd-orbit-satellite.is-warn .mcvd-orbit-dot {
  background: rgba(242, 153, 111, 0.98);
  box-shadow: 0 0 0 6px rgba(242, 153, 111, 0.10), 0 0 24px rgba(242, 153, 111, 0.18);
}

.mcvd-orbit-satellite.is-error .mcvd-orbit-dot {
  background: rgba(255, 119, 119, 0.98);
  box-shadow: 0 0 0 6px rgba(255, 119, 119, 0.10), 0 0 24px rgba(255, 119, 119, 0.18);
}

.mcvd-orbit-satellite.is-info .mcvd-orbit-dot,
.mcvd-orbit-satellite.is-warn .mcvd-orbit-dot,
.mcvd-orbit-satellite.is-error .mcvd-orbit-dot {
  animation: mcvdHeartbeat 1.9s ease-in-out infinite;
}

.mcvd-orbit-center:hover .mcvd-orbit-dot,
.mcvd-orbit-center:focus-visible .mcvd-orbit-dot,
.mcvd-orbit-satellite:hover .mcvd-orbit-dot,
.mcvd-orbit-satellite:focus-visible .mcvd-orbit-dot {
  transform: scale(1.18);
}

.mcvd-orbit-tooltip {
  position: absolute;
  left: 50%;
  bottom: calc(100% + 12px);
  transform: translate(-50%, 8px) scale(0.97);
  min-width: 148px;
  max-width: 176px;
  padding: 0.58rem 0.72rem 0.64rem;
  border: 1px solid var(--mcvd-orbit-status-border);
  border-radius: 15px;
  background: linear-gradient(180deg, rgba(8, 16, 25, 0.90), rgba(10, 20, 30, 0.82));
  backdrop-filter: blur(10px);
  box-shadow: 0 14px 30px rgba(0, 0, 0, 0.20);
  text-align: center;
  opacity: 0;
  pointer-events: none;
  transition: opacity 0.18s ease, transform 0.18s ease;
  z-index: 3;
}

.mcvd-orbit-tooltip::after {
  content: "";
  position: absolute;
  left: 50%;
  top: calc(100% - 1px);
  width: 12px;
  height: 12px;
  background: rgba(9, 18, 28, 0.92);
  border-right: 1px solid var(--mcvd-orbit-status-border);
  border-bottom: 1px solid var(--mcvd-orbit-status-border);
  transform: translateX(-50%) rotate(45deg);
}

.mcvd-orbit-center:hover .mcvd-orbit-tooltip,
.mcvd-orbit-center:focus-visible .mcvd-orbit-tooltip,
.mcvd-orbit-satellite:hover .mcvd-orbit-tooltip,
.mcvd-orbit-satellite:focus-visible .mcvd-orbit-tooltip {
  opacity: 1;
  transform: translate(-50%, 0) scale(1);
}

.mcvd-orbit-tooltip small {
  display: block;
  color: var(--mcvd-muted);
  font-size: 0.68rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
}

.mcvd-orbit-tooltip strong {
  display: block;
  margin-top: 0.18rem;
  color: var(--mcvd-text);
  font-size: 0.94rem;
  font-family: "Space Grotesk", "IBM Plex Sans", sans-serif;
}

.mcvd-orbit-tooltip span {
  display: block;
  margin-top: 0.18rem;
  color: var(--mcvd-text-soft);
  font-size: 0.74rem;
  line-height: 1.35;
}

.mcvd-system-rail {
  display: grid;
  gap: 0.8rem;
}

.mcvd-system-card {
  border: 1px solid var(--mcvd-border);
  border-radius: 18px;
  padding: 0.85rem 0.95rem;
  background: linear-gradient(180deg, var(--mcvd-surface), var(--mcvd-surface-solid));
}

.mcvd-system-card small {
  display: block;
  color: var(--mcvd-muted);
  font-size: 0.73rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
}

.mcvd-system-card span {
  display: block;
  margin-top: 0.36rem;
  color: var(--mcvd-text);
  line-height: 1.45;
}

.mcvd-metric-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: 0.9rem;
  margin: 0.85rem 0 1.15rem;
}

.mcvd-metric {
  border: 1px solid var(--mcvd-border);
  border-radius: 20px;
  padding: 1rem 1rem 0.9rem;
  background: linear-gradient(180deg, var(--mcvd-surface), var(--mcvd-surface-solid));
}

.mcvd-metric label {
  display: block;
  margin: 0;
  color: var(--mcvd-muted);
  font-size: 0.8rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
}

.mcvd-metric strong {
  display: block;
  margin-top: 0.28rem;
  font-size: 1.6rem;
  font-family: "Space Grotesk", sans-serif;
  line-height: 1;
}

.mcvd-metric span {
  display: block;
  margin-top: 0.35rem;
  color: var(--mcvd-text-soft);
  font-size: 0.88rem;
}

.mcvd-stage-rail {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 0.8rem;
  margin: 0.75rem 0 0.5rem;
}

.mcvd-stage-card {
  position: relative;
  overflow: hidden;
  min-height: 150px;
  border-radius: 20px;
  padding: 1rem 1rem 0.95rem;
  background: linear-gradient(180deg, var(--mcvd-surface), var(--mcvd-surface-solid));
  border: 1px solid var(--mcvd-border);
}

.mcvd-stage-card.is-active {
  border-color: var(--mcvd-accent);
  box-shadow: 0 0 0 1px var(--mcvd-accent-soft) inset;
}

.mcvd-stage-card::after {
  content: "";
  position: absolute;
  inset: auto -10% -44% auto;
  width: 170px;
  height: 170px;
  border-radius: 999px;
  background: radial-gradient(circle, rgba(242, 153, 111, 0.14), transparent 62%);
}

.mcvd-stage-id {
  display: inline-flex;
  min-width: 2.3rem;
  align-items: center;
  justify-content: center;
  border-radius: 999px;
  border: 1px solid var(--mcvd-border);
  padding: 0.25rem 0.58rem;
  color: var(--mcvd-accent);
  font-family: "IBM Plex Mono", monospace;
  font-size: 0.78rem;
}

.mcvd-stage-card h4 {
  margin: 0.78rem 0 0.45rem;
  font-size: 1.02rem;
}

.mcvd-stage-card p {
  margin: 0;
  color: var(--mcvd-muted);
  font-size: 0.87rem;
  line-height: 1.45;
}

.mcvd-stage-card code {
  display: block;
  margin-top: 0.7rem;
  color: var(--mcvd-code-text);
  font-size: 0.72rem;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.mcvd-architecture {
  display: grid;
  gap: 0.95rem;
  margin: 0.65rem 0 1rem;
}

.mcvd-track {
  border: 1px solid var(--mcvd-border);
  border-radius: 24px;
  padding: 1rem;
  background: linear-gradient(180deg, var(--mcvd-surface), var(--mcvd-surface-solid));
}

.mcvd-track h4 {
  margin: 0 0 0.7rem;
  font-size: 0.9rem;
  color: var(--mcvd-accent);
  text-transform: uppercase;
  letter-spacing: 0.12em;
}

.mcvd-track-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
  gap: 0.75rem;
}

.mcvd-node {
  position: relative;
  padding: 0.9rem 0.95rem;
  border-radius: 18px;
  background: var(--mcvd-surface-soft);
  border: 1px solid var(--mcvd-border);
  min-height: 108px;
}

.mcvd-node strong {
  display: block;
  margin-bottom: 0.35rem;
  font-size: 0.98rem;
}

.mcvd-node span {
  color: var(--mcvd-muted);
  font-size: 0.86rem;
  line-height: 1.45;
}

.mcvd-note {
  border-left: 3px solid var(--mcvd-accent-warm);
  padding: 0.75rem 0.9rem;
  background: rgba(242, 153, 111, 0.08);
  border-radius: 0 16px 16px 0;
  color: var(--mcvd-text-soft);
}

@media (max-width: 1180px) {
  .mcvd-hero-grid {
    grid-template-columns: 1fr;
  }

  .mcvd-hero-map {
    grid-template-columns: 1fr;
  }

  .mcvd-hero-orbit {
    min-height: 190px;
  }
}

.mcvd-cockpit-rail {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 0.8rem;
  margin: 0.6rem 0 1rem;
}

.mcvd-cockpit-summary {
  position: relative;
  overflow: hidden;
  display: grid;
  grid-template-columns: minmax(230px, 0.85fr) minmax(260px, 1fr) minmax(280px, 1.05fr);
  gap: 1rem;
  align-items: stretch;
  margin: 0.35rem 0 0.9rem;
  padding: 1rem;
  border: 1px solid var(--mcvd-cockpit-summary-border, var(--mcvd-border));
  border-radius: 22px;
  background:
    linear-gradient(135deg, var(--mcvd-cockpit-summary-glow, rgba(76, 180, 214, 0.08)), transparent 42%),
    linear-gradient(180deg, var(--mcvd-surface-strong), var(--mcvd-surface));
  box-shadow: var(--mcvd-panel-shadow);
}

.mcvd-cockpit-summary::before {
  content: "";
  position: absolute;
  inset: 0 auto 0 0;
  width: 4px;
  background: var(--mcvd-cockpit-summary-accent, var(--mcvd-accent));
  opacity: 0.9;
}

.mcvd-cockpit-summary-main,
.mcvd-cockpit-summary-progress,
.mcvd-cockpit-summary-facts,
.mcvd-cockpit-stage-progress-list {
  position: relative;
  z-index: 1;
}

.mcvd-cockpit-summary-heading {
  display: flex;
  align-items: center;
  gap: 0.7rem;
}

.mcvd-cockpit-summary-heading small,
.mcvd-cockpit-summary-progress-top span,
.mcvd-cockpit-summary-fact small,
.mcvd-cockpit-summary-fact em {
  display: block;
  color: var(--mcvd-muted);
  font-size: 0.72rem;
  font-style: normal;
  letter-spacing: 0;
  line-height: 1.1;
  text-transform: uppercase;
}

.mcvd-cockpit-summary-heading strong {
  display: block;
  margin-top: 0.22rem;
  color: var(--mcvd-text);
  font-size: 1.35rem;
  line-height: 1.05;
}

.mcvd-cockpit-status-dot {
  width: 0.72rem;
  height: 0.72rem;
  flex: 0 0 auto;
  border-radius: 999px;
  background: var(--mcvd-cockpit-summary-accent, var(--mcvd-accent));
  box-shadow: 0 0 0 7px var(--mcvd-cockpit-summary-dot-bg, rgba(76, 180, 214, 0.10));
}

.mcvd-cockpit-summary-main p {
  margin: 0.75rem 0 0.35rem;
  color: var(--mcvd-text-soft);
  font-size: 0.94rem;
  line-height: 1.42;
}

.mcvd-cockpit-summary-main > span {
  color: var(--mcvd-muted);
  font-size: 0.78rem;
  line-height: 1.3;
}

.mcvd-cockpit-summary-progress {
  display: grid;
  align-content: center;
  min-width: 0;
}

.mcvd-cockpit-summary-progress-top {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.8rem;
  margin-bottom: 0.55rem;
}

.mcvd-cockpit-summary-progress-top strong {
  color: var(--mcvd-text);
  font-family: "IBM Plex Mono", "Consolas", monospace;
  font-size: 1.2rem;
  font-weight: 600;
}

.mcvd-overall-meter {
  position: relative;
  overflow: hidden;
  height: 14px;
  border: 1px solid var(--mcvd-border);
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.045);
  box-shadow: inset 0 1px 1px rgba(0, 0, 0, 0.18);
}

.mcvd-overall-meter span {
  position: relative;
  display: block;
  overflow: hidden;
  height: 100%;
  min-width: 0;
  border-radius: inherit;
  background: linear-gradient(90deg, var(--mcvd-cockpit-summary-accent, var(--mcvd-accent)), var(--mcvd-accent-warm));
  transition: width 240ms ease;
}

.mcvd-cockpit-summary.is-running .mcvd-overall-meter span::after,
.mcvd-cockpit-summary.is-pending .mcvd-overall-meter span::after,
.mcvd-cockpit-summary.is-queued .mcvd-overall-meter span::after {
  content: "";
  position: absolute;
  inset: 0;
  width: 50%;
  background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.35), transparent);
  animation: mcvdProgressSheen 1.8s ease-in-out infinite;
}

.mcvd-cockpit-summary-facts {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.55rem;
  align-items: stretch;
}

.mcvd-cockpit-summary-fact {
  min-width: 0;
  border: 1px solid var(--mcvd-border);
  border-radius: 14px;
  padding: 0.62rem 0.7rem;
  background: var(--mcvd-surface-soft);
}

.mcvd-cockpit-summary-fact strong {
  display: block;
  overflow: hidden;
  margin: 0.28rem 0 0.2rem;
  color: var(--mcvd-text);
  font-family: "IBM Plex Mono", "Consolas", monospace;
  font-size: 1.05rem;
  font-weight: 600;
  line-height: 1.15;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.mcvd-cockpit-summary-fact em {
  overflow: hidden;
  letter-spacing: 0;
  text-overflow: ellipsis;
  text-transform: none;
  white-space: nowrap;
}

.mcvd-cockpit-stage-progress-list {
  grid-column: 1 / -1;
  display: grid;
  gap: 0;
  margin-top: 0.2rem;
  padding-top: 0.15rem;
  border-top: 1px solid var(--mcvd-border);
}

.mcvd-cockpit-stage-progress-row {
  display: grid;
  grid-template-columns: minmax(210px, 0.8fr) minmax(220px, 1.4fr) minmax(112px, 0.28fr);
  gap: 0.9rem;
  align-items: center;
  min-width: 0;
  padding: 0.72rem 0;
  border-bottom: 1px solid rgba(116, 176, 205, 0.10);
}

.mcvd-cockpit-stage-progress-row:last-child {
  border-bottom: 0;
  padding-bottom: 0.15rem;
}

.mcvd-stage-progress-label {
  min-width: 0;
}

.mcvd-stage-progress-label strong {
  display: block;
  overflow: hidden;
  color: var(--mcvd-text);
  font-size: 0.92rem;
  line-height: 1.2;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.mcvd-stage-progress-label small {
  display: block;
  overflow: hidden;
  margin-top: 0.22rem;
  color: var(--mcvd-muted);
  font-size: 0.76rem;
  line-height: 1.25;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.mcvd-stage-progress-track {
  position: relative;
  overflow: hidden;
  min-width: 0;
  height: 9px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.045);
}

.mcvd-stage-progress-track span {
  display: block;
  height: 100%;
  border-radius: inherit;
  background: linear-gradient(90deg, var(--mcvd-stage-progress-accent, var(--mcvd-accent)), var(--mcvd-accent-warm));
  transition: width 220ms ease;
}

.mcvd-cockpit-stage-progress-row.is-running .mcvd-stage-progress-track span {
  --mcvd-stage-progress-accent: var(--mcvd-accent);
}

.mcvd-cockpit-stage-progress-row.is-completed .mcvd-stage-progress-track span {
  --mcvd-stage-progress-accent: var(--mcvd-accent-warm);
}

.mcvd-cockpit-stage-progress-row.is-incomplete .mcvd-stage-progress-track span {
  --mcvd-stage-progress-accent: rgb(255, 197, 92);
}

.mcvd-cockpit-stage-progress-row.is-queued .mcvd-stage-progress-track span,
.mcvd-cockpit-stage-progress-row.is-pending .mcvd-stage-progress-track span,
.mcvd-cockpit-stage-progress-row.is-idle .mcvd-stage-progress-track span {
  --mcvd-stage-progress-accent: #8fb9c8;
}

.mcvd-stage-progress-state {
  display: flex;
  align-items: baseline;
  justify-content: flex-end;
  gap: 0.55rem;
  min-width: 0;
}

.mcvd-stage-progress-state span {
  overflow: hidden;
  color: var(--mcvd-muted);
  font-size: 0.72rem;
  line-height: 1;
  text-overflow: ellipsis;
  text-transform: uppercase;
  white-space: nowrap;
}

.mcvd-stage-progress-state strong {
  color: var(--mcvd-text);
  font-family: "IBM Plex Mono", "Consolas", monospace;
  font-size: 0.86rem;
  font-weight: 600;
  line-height: 1;
}

.mcvd-cockpit-summary.is-running {
  --mcvd-cockpit-summary-accent: var(--mcvd-accent);
  --mcvd-cockpit-summary-border: rgba(76, 180, 214, 0.38);
  --mcvd-cockpit-summary-glow: rgba(76, 180, 214, 0.12);
  --mcvd-cockpit-summary-dot-bg: rgba(76, 180, 214, 0.12);
}

.mcvd-cockpit-summary.is-completed {
  --mcvd-cockpit-summary-accent: var(--mcvd-accent-warm);
  --mcvd-cockpit-summary-border: rgba(242, 153, 111, 0.38);
  --mcvd-cockpit-summary-glow: rgba(242, 153, 111, 0.10);
  --mcvd-cockpit-summary-dot-bg: rgba(242, 153, 111, 0.12);
}

.mcvd-cockpit-summary.is-incomplete {
  --mcvd-cockpit-summary-accent: rgb(255, 197, 92);
  --mcvd-cockpit-summary-border: rgba(255, 197, 92, 0.42);
  --mcvd-cockpit-summary-glow: rgba(255, 197, 92, 0.10);
  --mcvd-cockpit-summary-dot-bg: rgba(255, 197, 92, 0.12);
}

.mcvd-cockpit-summary.is-queued,
.mcvd-cockpit-summary.is-pending {
  --mcvd-cockpit-summary-accent: #8fb9c8;
  --mcvd-cockpit-summary-border: var(--mcvd-border-strong);
  --mcvd-cockpit-summary-glow: rgba(143, 185, 200, 0.08);
  --mcvd-cockpit-summary-dot-bg: rgba(143, 185, 200, 0.10);
}

.mcvd-cockpit-stage {
  border-radius: 18px;
  padding: 0.95rem;
  border: 1px solid var(--mcvd-border);
  background: linear-gradient(180deg, var(--mcvd-surface), var(--mcvd-surface-solid));
  transition: transform 180ms ease, border-color 180ms ease, box-shadow 180ms ease, opacity 180ms ease;
}

.mcvd-cockpit-stage-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.6rem;
}

.mcvd-stage-state {
  text-transform: uppercase;
  letter-spacing: 0.08em;
  font-size: 0.72rem;
  color: var(--mcvd-muted);
}

.mcvd-cockpit-stage h4 {
  margin: 0.85rem 0 0.35rem;
  font-size: 1rem;
}

.mcvd-cockpit-stage p {
  margin: 0;
  min-height: 2.7rem;
  color: var(--mcvd-muted);
  font-size: 0.85rem;
  line-height: 1.4;
}

.mcvd-stage-meter {
  position: relative;
  overflow: hidden;
  margin-top: 0.85rem;
  height: 8px;
  border-radius: 999px;
  background: var(--mcvd-surface-soft);
}

.mcvd-stage-meter span {
  display: block;
  height: 100%;
  border-radius: inherit;
  background: linear-gradient(90deg, var(--mcvd-accent), var(--mcvd-accent-warm));
  transition: width 220ms ease, filter 180ms ease;
}

.mcvd-cockpit-stage small {
  display: block;
  margin-top: 0.45rem;
  color: var(--mcvd-text-soft);
}

[class*="st-key-cockpit-stage-card-"] .stButton,
[class*="st-key-cockpit-stage-card-"] div[data-testid="stButton"] {
  height: 100%;
}

[class*="st-key-cockpit-stage-card-"] .stButton > button,
[class*="st-key-cockpit-stage-card-"] div[data-testid="stButton"] > button {
  position: relative;
  display: block;
  overflow: hidden;
  width: 100%;
  min-height: 150px;
  border-radius: 18px;
  padding: 0.95rem 0.95rem 2.55rem;
  border: 1px solid var(--mcvd-stage-card-border, var(--mcvd-border));
  background:
    var(--mcvd-stage-progress-fill, linear-gradient(90deg, var(--mcvd-accent), var(--mcvd-accent-warm))) left 0.95rem bottom 1.58rem / var(--mcvd-stage-progress, 0%) 8px no-repeat,
    linear-gradient(var(--mcvd-surface-soft), var(--mcvd-surface-soft)) left 0.95rem bottom 1.58rem / calc(100% - 1.9rem) 8px no-repeat,
    linear-gradient(180deg, var(--mcvd-surface), var(--mcvd-surface-solid));
  box-shadow: var(--mcvd-stage-card-shadow, 0 0 0 0 transparent);
  opacity: var(--mcvd-stage-card-opacity, 1);
  color: var(--mcvd-text);
  text-align: left;
  transition: transform 180ms ease, border-color 180ms ease, box-shadow 180ms ease, opacity 180ms ease, background 180ms ease;
}

[class*="st-key-cockpit-stage-card-"] .stButton > button::before,
[class*="st-key-cockpit-stage-card-"] div[data-testid="stButton"] > button::before {
  content: var(--mcvd-stage-state-label, "IDLE");
  position: absolute;
  top: 0.95rem;
  right: 0.95rem;
  max-width: calc(100% - 4.3rem);
  overflow: hidden;
  border-radius: 999px;
  padding: 0.18rem 0.42rem;
  background: var(--mcvd-stage-state-bg, rgba(255, 255, 255, 0.025));
  color: var(--mcvd-stage-state-color, var(--mcvd-muted));
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  line-height: 1;
  text-overflow: ellipsis;
  white-space: nowrap;
}

[class*="st-key-cockpit-stage-card-"] .stButton > button::after,
[class*="st-key-cockpit-stage-card-"] div[data-testid="stButton"] > button::after {
  content: var(--mcvd-stage-progress-label, "0%");
  position: absolute;
  left: 0.95rem;
  bottom: 0.72rem;
  color: var(--mcvd-text-soft);
  font-size: 0.72rem;
  line-height: 1;
}

[class*="st-key-cockpit-stage-card-"] .stButton > button:hover,
[class*="st-key-cockpit-stage-card-"] div[data-testid="stButton"] > button:hover {
  border-color: var(--mcvd-border-strong);
  color: var(--mcvd-text);
  transform: translateY(-1px);
  background:
    var(--mcvd-stage-progress-fill, linear-gradient(90deg, var(--mcvd-accent), var(--mcvd-accent-warm))) left 0.95rem bottom 1.58rem / var(--mcvd-stage-progress, 0%) 8px no-repeat,
    linear-gradient(var(--mcvd-surface-soft), var(--mcvd-surface-soft)) left 0.95rem bottom 1.58rem / calc(100% - 1.9rem) 8px no-repeat,
    linear-gradient(180deg, var(--mcvd-surface), var(--mcvd-surface-solid));
}

[class*="st-key-cockpit-stage-card-"] .stButton > button:focus-visible,
[class*="st-key-cockpit-stage-card-"] div[data-testid="stButton"] > button:focus-visible {
  box-shadow: var(--mcvd-stage-card-shadow, 0 0 0 0 transparent), 0 0 0 2px rgba(76, 180, 214, 0.32);
}

[class*="st-key-cockpit-stage-card-"] .stButton > button div[data-testid="stMarkdownContainer"],
[class*="st-key-cockpit-stage-card-"] div[data-testid="stButton"] > button div[data-testid="stMarkdownContainer"] {
  width: 100%;
}

[class*="st-key-cockpit-stage-card-"] .stButton > button p,
[class*="st-key-cockpit-stage-card-"] div[data-testid="stButton"] > button p {
  margin: 0;
  width: 100%;
  color: var(--mcvd-muted);
  font-size: 0.85rem;
  line-height: 1.4;
}

[class*="st-key-cockpit-stage-card-"] .stButton > button code,
[class*="st-key-cockpit-stage-card-"] div[data-testid="stButton"] > button code {
  display: inline-flex;
  min-width: 2.3rem;
  align-items: center;
  justify-content: center;
  border-radius: 999px;
  border: 1px solid var(--mcvd-stage-state-color, rgba(76, 180, 214, 0.45));
  padding: 0.18rem 0.52rem;
  color: var(--mcvd-accent);
  background: rgba(76, 180, 214, 0.06);
  font-size: 0.78rem;
}

[class*="st-key-cockpit-stage-card-"] .stButton > button strong,
[class*="st-key-cockpit-stage-card-"] div[data-testid="stButton"] > button strong {
  display: block;
  margin: 0.85rem 0 0.35rem;
  font-size: 1rem;
  line-height: 1.2;
  color: var(--mcvd-text);
}

.mcvd-cockpit-stage.is-running {
  border-color: var(--mcvd-accent);
  box-shadow: 0 0 0 1px var(--mcvd-accent-soft) inset;
  animation: mcvdPulse 1.8s ease-in-out infinite;
  transform: translateY(-1px);
}

.mcvd-cockpit-stage.is-completed {
  border-color: rgba(242, 153, 111, 0.42);
}

.mcvd-cockpit-stage.is-incomplete {
  border-color: rgba(255, 197, 92, 0.5);
  box-shadow: 0 0 0 1px rgba(255, 197, 92, 0.18) inset;
}

.mcvd-cockpit-stage.is-queued,
.mcvd-cockpit-stage.is-pending,
.mcvd-cockpit-stage.is-idle {
  opacity: 0.84;
}

.mcvd-cockpit-stage.is-viewed {
  border-color: rgba(76, 180, 214, 0.48);
  box-shadow: 0 0 0 1px rgba(76, 180, 214, 0.14) inset;
}

.mcvd-cockpit-stage.is-viewed .mcvd-stage-id {
  border-color: rgba(76, 180, 214, 0.45);
  background: rgba(76, 180, 214, 0.08);
}

.mcvd-cockpit-stage.is-viewed .mcvd-stage-meter {
  box-shadow: 0 0 0 1px rgba(76, 180, 214, 0.16);
}

.mcvd-flow-grid {
  display: grid;
  grid-template-columns: repeat(9, minmax(0, 1fr));
  align-items: center;
  gap: 0.55rem;
  margin: 0.7rem 0 0.4rem;
}

.mcvd-flow-node {
  grid-column: span 2;
  min-height: 102px;
  border-radius: 18px;
  padding: 0.8rem;
  border: 1px solid var(--mcvd-border);
  background: var(--mcvd-surface-soft);
  transition: transform 180ms ease, border-color 180ms ease, background 180ms ease, box-shadow 180ms ease, opacity 180ms ease;
}

.mcvd-flow-node strong {
  display: block;
  margin-top: 0.45rem;
  font-size: 0.96rem;
}

.mcvd-flow-node small {
  display: block;
  margin-top: 0.55rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--mcvd-muted);
  font-size: 0.7rem;
}

.mcvd-flow-step {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 2rem;
  height: 2rem;
  border-radius: 999px;
  border: 1px solid var(--mcvd-border);
  font-family: "IBM Plex Mono", monospace;
  font-size: 0.76rem;
}

.mcvd-flow-connector {
  height: 2px;
  background: linear-gradient(90deg, rgba(76, 180, 214, 0.55), rgba(242, 153, 111, 0.55));
  border-radius: 999px;
}

.mcvd-flow-node.is-running {
  border-color: var(--mcvd-accent);
  background: radial-gradient(circle at 10% 10%, rgba(76, 180, 214, 0.14), var(--mcvd-surface-soft));
  animation: mcvdPulse 1.6s ease-in-out infinite;
  transform: translateY(-1px);
}

.mcvd-flow-node.is-completed {
  border-color: rgba(242, 153, 111, 0.42);
  background: radial-gradient(circle at 10% 10%, rgba(242, 153, 111, 0.12), var(--mcvd-surface-soft));
}

.mcvd-flow-node.is-incomplete {
  border-color: rgba(255, 197, 92, 0.5);
  background: radial-gradient(circle at 10% 10%, rgba(255, 197, 92, 0.12), var(--mcvd-surface-soft));
}

.mcvd-flow-node.is-queued,
.mcvd-flow-node.is-idle {
  opacity: 0.72;
}

.mcvd-telemetry-list,
.mcvd-result-list,
.mcvd-task-list {
  display: grid;
  gap: 0.6rem;
}

.mcvd-worker-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 0.6rem;
  margin: 0.35rem 0 1rem;
}

.mcvd-worker-summary {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 0.55rem;
  margin: 0.35rem 0 0.45rem;
}

.mcvd-worker-summary-item {
  min-width: 0;
  border-radius: 12px;
  padding: 0.58rem 0.68rem;
  border: 1px solid var(--mcvd-border);
  background: rgba(255, 255, 255, 0.025);
}

.mcvd-worker-summary-item strong {
  display: block;
  font-size: 0.84rem;
  overflow-wrap: anywhere;
}

.mcvd-worker-summary-item small {
  display: block;
  margin-top: 0.12rem;
  color: var(--mcvd-muted);
  line-height: 1.25;
}

.mcvd-worker-note {
  margin: 0.15rem 0 0.55rem;
  color: var(--mcvd-muted);
  font-size: 0.78rem;
  line-height: 1.35;
}

.mcvd-telemetry-card,
.mcvd-result-item,
.mcvd-task-item {
  border-radius: 16px;
  padding: 0.85rem 0.9rem;
  border: 1px solid var(--mcvd-border);
  background: var(--mcvd-surface-soft);
  transition: transform 160ms ease, border-color 160ms ease, background 160ms ease, box-shadow 160ms ease;
}

.mcvd-worker-card {
  min-width: 0;
  min-height: 92px;
  border-radius: 12px;
  padding: 0.7rem 0.78rem;
  border: 1px solid var(--mcvd-border);
  background: var(--mcvd-surface-soft);
  transition: transform 160ms ease, border-color 160ms ease, background 160ms ease, box-shadow 160ms ease;
}

.mcvd-worker-card-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 0.6rem;
  margin-bottom: 0.5rem;
}

.mcvd-telemetry-card strong,
.mcvd-result-item strong,
.mcvd-task-item strong {
  display: block;
  font-size: 0.92rem;
  overflow-wrap: anywhere;
  word-break: break-word;
}

.mcvd-task-title {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 0.75rem;
}

.mcvd-task-state {
  flex: 0 0 auto;
  border-radius: 999px;
  padding: 0.12rem 0.42rem;
  border: 1px solid var(--mcvd-border);
  background: var(--mcvd-surface);
  color: var(--mcvd-text-soft);
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0;
  text-transform: uppercase;
}

.mcvd-worker-card strong {
  display: block;
  font-size: 0.84rem;
  overflow-wrap: anywhere;
}

.mcvd-worker-card-head span {
  flex: 0 0 auto;
  max-width: 42%;
  border-radius: 999px;
  padding: 0.1rem 0.38rem;
  border: 1px solid var(--mcvd-border);
  color: var(--mcvd-muted);
  background: rgba(255, 255, 255, 0.025);
  font-size: 0.68rem;
  line-height: 1.2;
  text-align: right;
  overflow-wrap: anywhere;
}

.mcvd-telemetry-card small,
.mcvd-result-item small,
.mcvd-task-item small {
  display: block;
  margin-top: 0.25rem;
  color: var(--mcvd-muted);
  line-height: 1.35;
}

.mcvd-worker-card small {
  display: block;
  margin-top: 0.22rem;
  color: var(--mcvd-muted);
  line-height: 1.25;
  overflow-wrap: anywhere;
}

.mcvd-worker-assignment {
  min-width: 0;
  margin-top: 0.45rem;
  padding: 0.48rem 0.54rem;
  border-radius: 10px;
  border: 1px solid rgba(148, 163, 184, 0.16);
  background: rgba(255, 255, 255, 0.025);
}

.mcvd-worker-card-head + .mcvd-worker-assignment {
  margin-top: 0;
}

.mcvd-worker-assignment b {
  display: block;
  color: var(--mcvd-text);
  font-size: 0.78rem;
  line-height: 1.25;
  overflow-wrap: anywhere;
}

.mcvd-worker-assignment.is-active {
  border-color: rgba(71, 176, 232, 0.28);
  background: rgba(71, 176, 232, 0.055);
}

.mcvd-worker-assignment.is-idle {
  opacity: 0.72;
}

.mcvd-task-item .mcvd-stage-meter {
  margin-top: 0.55rem;
}

.mcvd-task-item.is-running {
  border-color: var(--mcvd-border-strong);
  box-shadow: 0 0 0 1px var(--mcvd-accent-soft) inset;
}

.mcvd-task-item.is-completed,
.mcvd-task-item.is-complete {
  border-color: rgba(56, 189, 148, 0.42);
}

.mcvd-task-item.is-incomplete {
  border-color: rgba(242, 153, 111, 0.52);
  box-shadow: 0 0 0 1px rgba(242, 153, 111, 0.14) inset;
}

.mcvd-task-item.is-queued,
.mcvd-task-item.is-pending,
.mcvd-task-item.is-idle {
  opacity: 0.82;
}

.mcvd-telemetry-card.is-live strong::before {
  content: "";
  display: inline-block;
  width: 0.55rem;
  height: 0.55rem;
  margin-right: 0.45rem;
  border-radius: 999px;
  background: var(--mcvd-accent);
  animation: mcvdHeartbeat 1.4s ease-in-out infinite;
}

.mcvd-telemetry-card.is-live {
  border-color: var(--mcvd-border-strong);
  box-shadow: 0 0 0 1px var(--mcvd-accent-soft) inset;
}

.mcvd-result-item.is-fresh {
  animation: mcvdFreshFlash 1.6s ease-out 1;
  border-color: rgba(242, 153, 111, 0.34);
}

.mcvd-result-empty {
  border-radius: 16px;
  padding: 0.85rem 0.9rem;
  border: 1px dashed var(--mcvd-border);
  background: rgba(255, 255, 255, 0.02);
  color: var(--mcvd-muted);
}

.mcvd-log-view {
  max-height: 420px;
  overflow: auto;
  border-radius: 18px;
  border: 1px solid var(--mcvd-border);
  background: linear-gradient(180deg, var(--mcvd-surface-strong), var(--mcvd-surface));
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.02);
}

.mcvd-log-view pre {
  margin: 0;
  padding: 0.95rem 1rem;
  white-space: pre-wrap;
  word-break: break-word;
  color: var(--mcvd-text);
  font-family: "IBM Plex Mono", "Consolas", monospace;
  font-size: 0.79rem;
  line-height: 1.45;
}

.mcvd-cockpit-stage:hover,
.mcvd-flow-node:hover,
.mcvd-telemetry-card:hover,
.mcvd-worker-card:hover,
.mcvd-task-item:hover,
.mcvd-result-item:hover {
  transform: translateY(-1px);
}

@media (prefers-reduced-motion: reduce) {
  .mcvd-hero-orbit::before,
  .mcvd-orbit-core,
  .mcvd-orbit-core::before,
  .mcvd-orbit-core::after,
  .mcvd-orbit-runner,
  .mcvd-orbit-satellite-face,
  .mcvd-orbit-dot,
  .mcvd-cockpit-stage,
  .mcvd-flow-node,
  .mcvd-stage-meter span,
  .mcvd-overall-meter span,
  .mcvd-overall-meter span::after,
  .mcvd-stage-progress-track span,
  .mcvd-telemetry-card,
  .mcvd-worker-summary-item,
  .mcvd-worker-card,
  .mcvd-worker-assignment,
  .mcvd-task-item,
  .mcvd-result-item {
    transition: none !important;
    animation: none !important;
  }
}

@media (max-width: 980px) {
  .mcvd-cockpit-summary {
    grid-template-columns: 1fr;
  }

  .mcvd-cockpit-summary-facts {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }

  .mcvd-cockpit-stage-progress-row {
    grid-template-columns: minmax(0, 1fr);
    gap: 0.5rem;
  }

  .mcvd-stage-progress-state {
    justify-content: space-between;
  }

  .mcvd-flow-grid {
    grid-template-columns: 1fr;
  }

  .mcvd-flow-node,
  .mcvd-flow-connector {
    grid-column: auto;
  }

  .mcvd-flow-connector {
    height: 18px;
    width: 2px;
    justify-self: center;
  }
}
</style>
"""


def hero_html(
    stats: Sequence[tuple[str, str]],
    *,
    signal: dict[str, str] | None = None,
    vitals: Sequence[dict[str, str]] | None = None,
) -> str:
    """Render the escaped release banner and optional status badges."""
    chips = "".join(
        f'<span class="mcvd-chip"><strong>{escape(value)}</strong>&nbsp;{escape(label)}</span>'
        for label, value in stats
    )
    beacon = signal or {
        "state": "idle",
        "label": "Idle",
        "detail": "No live run or recent outputs",
    }
    signal_state = escape(str(beacon.get("state") or "idle"))
    signal_label = escape(str(beacon.get("label") or "Idle"))
    signal_detail = escape(str(beacon.get("detail") or "No live run or recent outputs"))
    default_vitals = (
        {"label": "Stage", "value": "—", "detail": "No run", "tone": "idle"},
        {"label": "Health", "value": "Normal", "detail": "Workspace healthy", "tone": "ok"},
        {"label": "Outputs", "value": "Idle", "detail": "No recent artefacts", "tone": "idle"},
    )
    orbit_tracks = (
        {"size": "240px", "speed": "34s", "delay": "-4s"},
        {"size": "204px", "speed": "24s", "delay": "-11s"},
        {"size": "148px", "speed": "18s", "delay": "-7s"},
    )
    center_markup = (
        f'<article class="mcvd-orbit-center is-{signal_state}" tabindex="0" '
        f'aria-label="System: {signal_label}. {signal_detail}">'
        '<span class="mcvd-orbit-dot mcvd-center-pulse" aria-hidden="true"></span>'
        '<div class="mcvd-orbit-tooltip">'
        '<small>System</small>'
        f"<strong>{signal_label}</strong>"
        f"<span>{signal_detail}</span>"
        "</div>"
        "</article>"
    )
    vital_markup = "".join(
        (
            f'<div class="mcvd-orbit-track" style="--mcvd-track-size: {track["size"]}; --mcvd-track-speed: {track["speed"]}; --mcvd-track-delay: {track["delay"]};">'
            '<div class="mcvd-orbit-runner">'
            f'<article class="mcvd-orbit-satellite is-{escape(str(item.get("tone") or "idle"))}" tabindex="0" '
            f'aria-label="{escape(str(item.get("label") or "Vital"))}: {escape(str(item.get("value") or "—"))}. {escape(str(item.get("detail") or ""))}">'
            '<div class="mcvd-orbit-satellite-face">'
            '<span class="mcvd-orbit-dot" aria-hidden="true"></span>'
            '<div class="mcvd-orbit-tooltip">'
            f"<small>{escape(str(item.get('label') or 'Vital'))}</small>"
            f"<strong>{escape(str(item.get('value') or '—'))}</strong>"
            f"<span>{escape(str(item.get('detail') or ''))}</span>"
            "</div>"
            "</div>"
            "</article>"
            "</div>"
            "</div>"
        )
        for item, track in zip((vitals or default_vitals), orbit_tracks)
    )
    return f"""
<section class="mcvd-hero">
  <div class="mcvd-hero-grid">
    <div>
      <p class="mcvd-eyebrow">MC-BRIDGE v{escape(__version__)}</p>
      <h1>MC-BRIDGE Control Panel</h1>
      <p>
        Configure stage runs, inspect outputs, and keep track of which part of the
        codebase owns transport, binding, OECT response, and detection logic.
      </p>
      <div class="mcvd-chip-row">{chips}</div>
    </div>
    <div class="mcvd-hero-map">
      <div class="mcvd-hero-orbit" data-state="{signal_state}">
        <div class="mcvd-orbit-core"></div>
        {center_markup}
        <div class="mcvd-orbit-vitals">{vital_markup}</div>
      </div>
      <div class="mcvd-system-rail">
        <div class="mcvd-system-card">
          <small>Run setup</small>
          <span>Stage selection, presets, and CLI-safe overrides.</span>
        </div>
        <div class="mcvd-system-card">
          <small>Simulation core</small>
          <span>Transport, binding, OECT transduction, and decision logic.</span>
        </div>
        <div class="mcvd-system-card">
          <small>Saved outputs</small>
          <span>CSV results, figures, tables, and execution logs.</span>
        </div>
      </div>
    </div>
  </div>
</section>
"""


def metric_grid_html(metrics: Sequence[tuple[str, str, str]]) -> str:
    """Render a compact grid of label, value, and detail triples."""
    cards = "".join(
        (
            '<div class="mcvd-metric">'
            f"<label>{escape(label)}</label>"
            f"<strong>{escape(value)}</strong>"
            f"<span>{escape(caption)}</span>"
            "</div>"
        )
        for label, value, caption in metrics
    )
    return f'<div class="mcvd-metric-grid">{cards}</div>'


def stage_rail_html(
    stages: Iterable[StageEntrypoint],
    active_stage_ids: set[int] | None = None,
) -> str:
    """Render ordered stage nodes from catalog entries and status metadata."""
    active_stage_ids = active_stage_ids or set()
    cards = []
    for stage in sort_stage_entries(stages):
        is_active = " is-active" if stage.stage_id in active_stage_ids else ""
        cards.append(
            (
                f'<article class="mcvd-stage-card{is_active}">'
                f'<span class="mcvd-stage-id">{escape(stage_display_code(stage.stage_id))}</span>'
                f"<h4>{escape(stage.title)}</h4>"
                f"<p>{escape(stage.description)}</p>"
                f"<code>{escape(stage.backend)}</code>"
                "</article>"
            )
        )
    return f'<section class="mcvd-stage-rail">{"".join(cards)}</section>'


def architecture_html() -> str:
    """Render the static transmitter-to-receiver architecture summary."""
    return """
<section class="mcvd-architecture">
  <div class="mcvd-track">
    <h4>Physics path</h4>
    <div class="mcvd-track-grid">
      <div class="mcvd-node">
        <strong>Transport</strong>
        <span>Finite-burst diffusion kernels, extracellular clearance, and tortuosity handling.</span>
      </div>
      <div class="mcvd-node">
        <strong>Binding</strong>
        <span>Aptamer occupancy, Damkohler-limited kinetics, and symbol memory effects.</span>
      </div>
      <div class="mcvd-node">
        <strong>OECT trio</strong>
        <span>DA, SERO, and CTRL channels with correlated thermal, 1/f, and drift noise.</span>
      </div>
      <div class="mcvd-node">
        <strong>Detection</strong>
        <span>MoSK, CSK, and Hybrid decision rules with raw, z-score, and whitened statistics.</span>
      </div>
    </div>
  </div>
  <div class="mcvd-track">
    <h4>Analysis path</h4>
    <div class="mcvd-track-grid">
      <div class="mcvd-node">
        <strong>Core stages</strong>
        <span>Core stages cover 01, 02A, 02B, 03, and 04: SER, LoD, Hybrid HDS, device FoM, and guard/ISI sweeps around the operating point.</span>
      </div>
      <div class="mcvd-node">
        <strong>Advanced analyses</strong>
        <span>Stages 08-11 cover sensitivity studies, timing sweeps, information-retention diagnostics, and Hybrid benchmarks.</span>
      </div>
      <div class="mcvd-node">
        <strong>Dashboard</strong>
        <span>A thin launch and inspection layer over the existing scripts, with command parity preserved.</span>
      </div>
      <div class="mcvd-node">
        <strong>Results browser</strong>
        <span>Dataset, figure, and log views grounded in the canonical <code>results/</code> tree.</span>
      </div>
    </div>
  </div>
</section>
"""
