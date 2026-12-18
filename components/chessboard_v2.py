"""Interactive modern SVG Chessboard + live Blitz clock built with Streamlit CCv2."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import streamlit as st

_CHESSBOARD_HTML = """
<div class="pg-arena" id="pg-arena">
  <div class="pg-player-bar" id="bar-top">
    <div class="pg-player-meta">
      <span class="pg-dot" id="dot-top"></span>
      <span class="pg-name" id="name-top">Opponent</span>
    </div>
    <div class="pg-clock" id="clock-top">03:00.0</div>
  </div>

  <div class="pg-board-stage">
    <div class="pg-eval-wrap" aria-label="Position evaluation bar">
      <div class="pg-eval-track">
        <div class="pg-eval-white" id="eval-white"></div>
      </div>
      <div class="pg-eval-label" id="eval-label">+0.2</div>
    </div>

    <div class="pg-board-shell" id="board-shell">
      <div class="pg-board" id="board-grid" role="grid" aria-label="Interactive Blitz chessboard"></div>
      <div class="pg-promo-overlay" id="promo-overlay" hidden>
        <div class="pg-promo-box">
          <div class="pg-promo-title">Pilih bidak promosi</div>
          <div class="pg-promo-choices" id="promo-choices"></div>
        </div>
      </div>
    </div>
  </div>

  <div class="pg-player-bar" id="bar-bottom">
    <div class="pg-player-meta">
      <span class="pg-dot" id="dot-bottom"></span>
      <span class="pg-name" id="name-bottom">Anda</span>
      <span class="pg-risk-chip" id="risk-chip">10.4% risiko</span>
    </div>
    <div class="pg-clock" id="clock-bottom">03:00.0</div>
  </div>
</div>
"""

_CHESSBOARD_CSS = """
:host {
  display: block;
  width: 100%;
  font-family: var(--st-font, 'Inter', system-ui, sans-serif);
  color: var(--st-text-color, #EDF2FA);
  user-select: none;
  -webkit-user-select: none;
}

.pg-arena {
  width: 100%;
  max-width: 560px;
  margin: 0 auto;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.pg-player-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 8px 12px;
  border-radius: var(--st-base-radius, 10px);
  background: var(--st-secondary-background-color, #101D36);
  border: 1px solid var(--st-border-color, #1E3358);
  transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

.pg-player-bar.active-turn {
  border-color: var(--st-primary-color, #3B82F6);
  box-shadow: 0 0 0 1px rgba(59, 130, 246, 0.25);
}

.pg-player-meta {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
}

.pg-dot {
  width: 10px;
  height: 10px;
  border-radius: 999px;
  background: #64748B;
  flex-shrink: 0;
}

.pg-dot.white-piece {
  background: #F8FAFC;
  border: 1.5px solid #475569;
}

.pg-dot.black-piece {
  background: #0F172A;
  border: 1.5px solid #94A3B8;
}

.pg-name {
  font-size: 13px;
  font-weight: 600;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.pg-risk-chip {
  font-size: 11px;
  font-weight: 700;
  padding: 2px 8px;
  border-radius: 999px;
  letter-spacing: 0.02em;
  border: 1px solid transparent;
}

.pg-clock {
  font-family: var(--st-code-font, 'JetBrains Mono', monospace);
  font-size: 16px;
  font-weight: 700;
  padding: 4px 10px;
  border-radius: 7px;
  background: var(--st-background-color, #091224);
  border: 1px solid var(--st-border-color, #1E3358);
  min-width: 82px;
  text-align: center;
  font-variant-numeric: tabular-nums;
}

.pg-clock.low-time {
  background: rgba(217, 119, 6, 0.14);
  border-color: #D97706;
  color: #B45309;
}

.pg-clock.critical-time {
  background: rgba(220, 38, 38, 0.16);
  border-color: #DC2626;
  color: #DC2626;
  animation: pg-pulse 0.9s infinite ease-in-out;
}

@keyframes pg-pulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.72; }
}

.pg-board-stage {
  display: flex;
  align-items: stretch;
  gap: 8px;
}

.pg-eval-wrap {
  width: 24px;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 4px;
  flex-shrink: 0;
}

.pg-eval-track {
  flex: 1;
  width: 14px;
  border-radius: 999px;
  overflow: hidden;
  background: #172542;
  border: 1px solid var(--st-border-color, #1E3358);
  display: flex;
  flex-direction: column;
  justify-content: flex-end;
}

.pg-eval-white {
  width: 100%;
  background: linear-gradient(180deg, #E2E8F0 0%, #FFFFFF 100%);
  height: 50%;
  transition: height 0.35s cubic-bezier(0.22, 1, 0.36, 1);
}

.pg-eval-label {
  font-family: var(--st-code-font, 'JetBrains Mono', monospace);
  font-size: 10px;
  font-weight: 600;
  opacity: 0.85;
}

.pg-board-shell {
  position: relative;
  flex: 1;
  aspect-ratio: 1 / 1;
  border-radius: 12px;
  overflow: hidden;
  border: 2.5px solid var(--st-border-color, #CBD5E1);
  box-shadow: 0 10px 26px rgba(15, 30, 58, 0.14);
  transition: border-color 0.25s ease, box-shadow 0.25s ease;
}

.pg-board {
  width: 100%;
  height: 100%;
  display: grid;
  grid-template-columns: repeat(8, 1fr);
  grid-template-rows: repeat(8, 1fr);
}

.pg-sq {
  position: relative;
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  transition: background-color 0.12s ease;
}

.pg-sq.light { background: #DCE6F4; }
.pg-sq.dark  { background: #5C7AA3; }

.pg-sq.last-move.light { background: #BCE0FD; }
.pg-sq.last-move.dark  { background: #3B82C4; }

.pg-sq.selected.light { background: #93C5FD; }
.pg-sq.selected.dark  { background: #2563EB; }

.pg-sq.in-check {
  background: radial-gradient(circle, #EF4444 0%, #B91C1C 72%, #7F1D1D 100%) !important;
}

.pg-sq.fragile-hot::after {
  content: "";
  position: absolute;
  inset: 2px;
  border-radius: 6px;
  border: 2px solid rgba(245, 158, 11, 0.92);
  box-shadow: inset 0 0 10px rgba(239, 68, 68, 0.35);
  pointer-events: none;
}

.pg-coord {
  position: absolute;
  font-size: 9.5px;
  font-weight: 700;
  pointer-events: none;
  opacity: 0.78;
  line-height: 1;
}

.pg-sq.light .pg-coord { color: #365075; }
.pg-sq.dark  .pg-coord { color: #E2ECF9; }

.pg-coord.rank { top: 3px; left: 4px; }
.pg-coord.file { bottom: 3px; right: 4px; }

.pg-piece {
  width: 84%;
  height: 84%;
  pointer-events: none;
  filter: drop-shadow(0 2px 2px rgba(9, 18, 36, 0.32));
  transition: transform 0.12s ease;
}

.pg-sq.has-movable:hover .pg-piece {
  transform: scale(1.06);
}

.pg-hint-dot {
  width: 28%;
  height: 28%;
  border-radius: 999px;
  background: rgba(15, 23, 42, 0.32);
  pointer-events: none;
}

.pg-hint-ring {
  position: absolute;
  inset: 6%;
  border-radius: 999px;
  border: 4.5px solid rgba(15, 23, 42, 0.36);
  pointer-events: none;
}

.pg-promo-overlay {
  position: absolute;
  inset: 0;
  background: rgba(9, 18, 36, 0.72);
  backdrop-filter: blur(4px);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 20;
}

.pg-promo-overlay[hidden] {
  display: none;
}

.pg-promo-box {
  background: var(--st-secondary-background-color, #101D36);
  border: 1px solid var(--st-border-color, #2563EB);
  border-radius: 12px;
  padding: 14px 16px;
  text-align: center;
  box-shadow: 0 14px 36px rgba(0, 0, 0, 0.45);
}

.pg-promo-title {
  font-size: 13px;
  font-weight: 700;
  margin-bottom: 10px;
}

.pg-promo-choices {
  display: flex;
  gap: 8px;
}

.pg-promo-btn {
  width: 54px;
  height: 54px;
  border-radius: 9px;
  border: 1px solid var(--st-border-color, #334155);
  background: var(--st-background-color, #091224);
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 4px;
  transition: transform 0.12s ease, border-color 0.12s ease;
}

.pg-promo-btn:hover {
  transform: translateY(-2px);
  border-color: var(--st-primary-color, #3B82F6);
}
"""

_CHESSBOARD_JS = r"""
const INSTANCES = new WeakMap();

const PIECE_SVGS = {
  P: `<svg viewBox="0 0 45 45"><path d="M22.5 9c-2.21 0-4 1.79-4 4 0 .89.29 1.71.78 2.38C17.33 16.5 16 18.59 16 21c0 2.03.94 3.84 2.41 5.03-3 1.06-7.41 5.55-7.41 13.47h23c0-7.92-4.41-12.41-7.41-13.47 1.47-1.19 2.41-3 2.41-5.03 0-2.41-1.33-4.5-3.28-5.62.49-.67.78-1.49.78-2.38 0-2.21-1.79-4-4-4z" fill="#FFFFFF" stroke="#0F172A" stroke-width="1.8" stroke-linecap="round"/></svg>`,
  R: `<svg viewBox="0 0 45 45"><g fill="#FFFFFF" stroke="#0F172A" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M9 39h27v-3H9v3zM12 36v-4h21v4H12zM11 14V9h4v2h5V9h5v2h5V9h4v5"/><path d="M34 14l-3 3H14l-3-3"/><path d="M31 17v12.5H14V17"/><path d="M31 29.5l1.5 2.5h-20l1.5-2.5"/></g></svg>`,
  N: `<svg viewBox="0 0 45 45"><g fill="#FFFFFF" stroke="#0F172A" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21"/><path d="M24 18c.38 2.91-5.55 7.37-8 9-3 2-2.82 4.34-5 4-1.042-.94 1.41-3.04 0-3-1 0 .19 1.23-1 2-1 0-4.003 1-4-4 0-2 6-12 6-12s1.89-1.9 2-3.5c-.73-.994-.5-2-.5-3 1-1 3 2.5 3 2.5h2s.78-1.992 2.5-3c1 0 1 3 1 3"/><circle cx="15" cy="15.5" r="1.2" fill="#0F172A"/></g></svg>`,
  B: `<svg viewBox="0 0 45 45"><g fill="#FFFFFF" stroke="#0F172A" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M9 36c3.39-.97 10.11.43 13.5-2 3.39 2.43 10.11 1.03 13.5 2 0 0 1.65.54 3 2-.68.97-1.65.99-3 .5-3.39-.97-10.11.46-13.5-1-3.39 1.46-10.11.03-13.5 1-1.354.49-2.323.47-3-.5 1.354-1.94 3-2 3-2z"/><path d="M15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z"/><circle cx="22.5" cy="8" r="2.5"/><path d="M17.5 26h10M15 30h15m-7.5-14.5v5M20 18h5" fill="none"/></g></svg>`,
  Q: `<svg viewBox="0 0 45 45"><g fill="#FFFFFF" stroke="#0F172A" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="6" cy="12" r="2.5"/><circle cx="14" cy="9" r="2.5"/><circle cx="22.5" cy="8" r="2.5"/><circle cx="31" cy="9" r="2.5"/><circle cx="39" cy="12" r="2.5"/><path d="M9 26c8.5-1.5 21-1.5 27 0l2.5-12.5L31 25l-.3-14.1-5.2 13.6-3-14.5-3 14.5-5.2-13.6L14 25 6.5 13.5 9 26z"/><path d="M9 26c0 2 1.5 2 2.5 4 1 1.5 1 1 .5 3.5-1.5 1-1.5 2.5-1.5 2.5-1.5 1.5.5 2.5.5 2.5 6.5 1 16.5 1 23 0 0 0 1.5-1 0-2.5 0 0 .5-1.5-1-2.5-.5-2.5-.5-2 .5-3.5 1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z"/><path d="M11.5 30c3.5-1 18.5-1 22 0M12 33.5c6-1 15-1 21 0" fill="none"/></g></svg>`,
  K: `<svg viewBox="0 0 45 45"><g fill="#FFFFFF" stroke="#0F172A" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M22.5 11.63V6M20 8h5" fill="none"/><path d="M22.5 25s4.5-7.5 3-10.5c0 0-1-2.5-3-2.5s-3 2.5-3 2.5c-1.5 3 3 10.5 3 10.5"/><path d="M11.5 37c5.5 3.5 15.5 3.5 21 0v-7s9-4.5 6-10.5c-4-6.5-13.5-3.5-16 4V27v-3.5c-3.5-7.5-13-10.5-16-4-3 6 5 10 5 10V37z"/><path d="M11.5 30c5.5-3 15.5-3 21 0m-21 3.5c5.5-3 15.5-3 21 0m-21 3.5c5.5-3 15.5-3 21 0" fill="none"/></g></svg>`,
  p: `<svg viewBox="0 0 45 45"><path d="M22.5 9c-2.21 0-4 1.79-4 4 0 .89.29 1.71.78 2.38C17.33 16.5 16 18.59 16 21c0 2.03.94 3.84 2.41 5.03-3 1.06-7.41 5.55-7.41 13.47h23c0-7.92-4.41-12.41-7.41-13.47 1.47-1.19 2.41-3 2.41-5.03 0-2.41-1.33-4.5-3.28-5.62.49-.67.78-1.49.78-2.38 0-2.21-1.79-4-4-4z" fill="#111C33" stroke="#E2E8F0" stroke-width="1.5" stroke-linecap="round"/></svg>`,
  r: `<svg viewBox="0 0 45 45"><g fill="#111C33" stroke="#E2E8F0" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M9 39h27v-3H9v3zM12.5 32l1.5-2.5h17l1.5 2.5h-20zM12 36v-4h21v4H12z"/><path d="M14 29.5v-13h17v13H14zM14 16.5L11 14h23l-3 2.5H14zM11 14V9h4v2h5V9h5v2h5V9h4v5H11z"/></g></svg>`,
  n: `<svg viewBox="0 0 45 45"><g fill="#111C33" stroke="#E2E8F0" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21"/><path d="M24 18c.38 2.91-5.55 7.37-8 9-3 2-2.82 4.34-5 4-1.042-.94 1.41-3.04 0-3-1 0 .19 1.23-1 2-1 0-4.003 1-4-4 0-2 6-12 6-12s1.89-1.9 2-3.5c-.73-.994-.5-2-.5-3 1-1 3 2.5 3 2.5h2s.78-1.992 2.5-3c1 0 1 3 1 3"/><circle cx="15" cy="15.5" r="1.2" fill="#E2E8F0"/></g></svg>`,
  b: `<svg viewBox="0 0 45 45"><g fill="#111C33" stroke="#E2E8F0" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M9 36c3.39-.97 10.11.43 13.5-2 3.39 2.43 10.11 1.03 13.5 2 0 0 1.65.54 3 2-.68.97-1.65.99-3 .5-3.39-.97-10.11.46-13.5-1-3.39 1.46-10.11.03-13.5 1-1.354.49-2.323.47-3-.5 1.354-1.94 3-2 3-2z"/><path d="M15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z"/><circle cx="22.5" cy="8" r="2.5"/><path d="M17.5 26h10M15 30h15m-7.5-14.5v5M20 18h5" fill="none" stroke="#CBD5E1"/></g></svg>`,
  q: `<svg viewBox="0 0 45 45"><g fill="#111C33" stroke="#E2E8F0" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="6" cy="12" r="2.5"/><circle cx="14" cy="9" r="2.5"/><circle cx="22.5" cy="8" r="2.5"/><circle cx="31" cy="9" r="2.5"/><circle cx="39" cy="12" r="2.5"/><path d="M9 26c8.5-1.5 21-1.5 27 0l2.5-12.5L31 25l-.3-14.1-5.2 13.6-3-14.5-3 14.5-5.2-13.6L14 25 6.5 13.5 9 26z"/><path d="M9 26c0 2 1.5 2 2.5 4 1 1.5 1 1 .5 3.5-1.5 1-1.5 2.5-1.5 2.5-1.5 1.5.5 2.5.5 2.5 6.5 1 16.5 1 23 0 0 0 1.5-1 0-2.5 0 0 .5-1.5-1-2.5-.5-2.5-.5-2 .5-3.5 1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z"/><path d="M11.5 30c3.5-1 18.5-1 22 0M12 33.5c6-1 15-1 21 0" fill="none" stroke="#CBD5E1"/></g></svg>`,
  k: `<svg viewBox="0 0 45 45"><g fill="#111C33" stroke="#E2E8F0" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22.5 11.63V6M20 8h5" fill="none"/><path d="M22.5 25s4.5-7.5 3-10.5c0 0-1-2.5-3-2.5s-3 2.5-3 2.5c-1.5 3 3 10.5 3 10.5"/><path d="M11.5 37c5.5 3.5 15.5 3.5 21 0v-7s9-4.5 6-10.5c-4-6.5-13.5-3.5-16 4V27v-3.5c-3.5-7.5-13-10.5-16-4-3 6 5 10 5 10V37z"/><path d="M11.5 30c5.5-3 15.5-3 21 0m-21 3.5c5.5-3 15.5-3 21 0m-21 3.5c5.5-3 15.5-3 21 0" fill="none" stroke="#CBD5E1"/></g></svg>`,
};

function fmtClock(sec) {
  const s = Math.max(0, sec);
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  if (s < 20) {
    return `${String(mins).padStart(2, "0")}:${rem.toFixed(1).padStart(4, "0")}`;
  }
  return `${String(mins).padStart(2, "0")}:${String(Math.floor(rem)).padStart(2, "0")}`;
}

function applyClockClasses(el, sec, active) {
  el.textContent = fmtClock(sec);
  el.classList.remove("low-time", "critical-time");
  if (sec < 10) el.classList.add("critical-time");
  else if (sec < 30) el.classList.add("low-time");
  if (active) el.style.opacity = "1";
  else el.style.opacity = "0.78";
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  if (!data) return;

  let st = INSTANCES.get(parentElement);
  if (!st) {
    st = {
      selectedSq: null,
      pendingPromo: null,
      lastSeqId: -1,
      turnAnchorMs: performance.now(),
      baseWhiteClock: 180,
      baseBlackClock: 180,
      timerId: null,
      latestData: data,
      emitMove: null,
    };
    INSTANCES.set(parentElement, st);
  }

  st.latestData = data;
  if (st.lastSeqId !== data.moveSeqId) {
    st.lastSeqId = data.moveSeqId;
    st.selectedSq = null;
    st.pendingPromo = null;
    st.turnAnchorMs = performance.now();
    st.baseWhiteClock = Number(data.whiteClock ?? 180);
    st.baseBlackClock = Number(data.blackClock ?? 180);
  }

  const boardGrid = parentElement.querySelector("#board-grid");
  const boardShell = parentElement.querySelector("#board-shell");
  const promoOverlay = parentElement.querySelector("#promo-overlay");
  const promoChoices = parentElement.querySelector("#promo-choices");
  const clockTop = parentElement.querySelector("#clock-top");
  const clockBottom = parentElement.querySelector("#clock-bottom");
  const barTop = parentElement.querySelector("#bar-top");
  const barBottom = parentElement.querySelector("#bar-bottom");
  const nameTop = parentElement.querySelector("#name-top");
  const nameBottom = parentElement.querySelector("#name-bottom");
  const dotTop = parentElement.querySelector("#dot-top");
  const dotBottom = parentElement.querySelector("#dot-bottom");
  const riskChip = parentElement.querySelector("#risk-chip");
  const evalWhite = parentElement.querySelector("#eval-white");
  const evalLabel = parentElement.querySelector("#eval-label");

  if (!boardGrid) return;

  const isWhiteBottom = data.orientation !== "black";
  const topColor = isWhiteBottom ? "black" : "white";
  const bottomColor = isWhiteBottom ? "white" : "black";

  nameTop.textContent = topColor === "white" ? data.whiteLabel : data.blackLabel;
  nameBottom.textContent = bottomColor === "white" ? data.whiteLabel : data.blackLabel;
  dotTop.className = `pg-dot ${topColor}-piece`;
  dotBottom.className = `pg-dot ${bottomColor}-piece`;
  barTop.classList.toggle("active-turn", data.turn === topColor);
  barBottom.classList.toggle("active-turn", data.turn === bottomColor);

  // Risk badge & board border glow
  const riskPct = ((data.riskProb ?? 0.1) * 100).toFixed(1);
  const riskColor = data.riskColor || "#0284C7";
  riskChip.textContent = `${riskPct}% · ${data.riskTier || "Waspada"}`;
  riskChip.style.color = riskColor;
  riskChip.style.borderColor = `${riskColor}66`;
  riskChip.style.background = `${riskColor}1A`;
  boardShell.style.borderColor = data.showRiskAura ? riskColor : "var(--st-border-color, #CBD5E1)";
  boardShell.style.boxShadow = data.showRiskAura
    ? `0 0 0 1px ${riskColor}55, 0 12px 28px rgba(15, 30, 58, 0.18)`
    : "0 10px 26px rgba(15, 30, 58, 0.14)";

  // Eval bar (sigmoid win prob for White)
  const cp = Number(data.evalWhiteCp ?? 0);
  const winW = 100 / (1 + Math.exp(-0.00368208 * Math.max(-1000, Math.min(1000, cp))));
  evalWhite.style.height = `${Math.max(4, Math.min(96, winW)).toFixed(1)}%`;
  const pawns = cp / 100;
  evalLabel.textContent = (pawns >= 0 ? "+" : "") + pawns.toFixed(1);

  st.emitMove = (uci) => {
    const elapsedSec = Math.max(0.15, (performance.now() - st.turnAnchorMs) / 1000);
    setTriggerValue("move_event", {
      uci,
      elapsed_sec: Number(elapsedSec.toFixed(2)),
      seq_id: st.latestData.moveSeqId,
    });
  };

  function renderBoard() {
    const d = st.latestData;
    const legal = d.legalMoves || {};
    const pieces = d.pieces || {};
    const attacked = d.showFragility ? (d.attackedFragility || {}) : {};
    const lastUci = d.lastMove || "";
    const lastFrom = lastUci.length >= 4 ? lastUci.slice(0, 2) : "";
    const lastTo = lastUci.length >= 4 ? lastUci.slice(2, 4) : "";

    const targets = new Map();
    if (st.selectedSq && legal[st.selectedSq]) {
      for (const mv of legal[st.selectedSq]) {
        if (!targets.has(mv.to)) targets.set(mv.to, []);
        targets.get(mv.to).push(mv);
      }
    }

    const files = isWhiteBottom ? ["a","b","c","d","e","f","g","h"] : ["h","g","f","e","d","c","b","a"];
    const ranks = isWhiteBottom ? ["8","7","6","5","4","3","2","1"] : ["1","2","3","4","5","6","7","8"];

    boardGrid.innerHTML = "";
    for (let ri = 0; ri < 8; ri++) {
      for (let fi = 0; fi < 8; fi++) {
        const sqName = `${files[fi]}${ranks[ri]}`;
        const fileIdx = files[fi].charCodeAt(0) - 97;
        const rankIdx = parseInt(ranks[ri], 10) - 1;
        const isLight = (fileIdx + rankIdx) % 2 === 1;

        const sqEl = document.createElement("div");
        sqEl.className = `pg-sq ${isLight ? "light" : "dark"}`;
        sqEl.dataset.sq = sqName;
        sqEl.setAttribute("role", "gridcell");
        sqEl.setAttribute("aria-label", sqName);

        if (sqName === lastFrom || sqName === lastTo) sqEl.classList.add("last-move");
        if (sqName === st.selectedSq) sqEl.classList.add("selected");
        if (sqName === d.kingInCheck) sqEl.classList.add("in-check");
        if (attacked[sqName] && attacked[sqName] >= 0.02) sqEl.classList.add("fragile-hot");

        const sym = pieces[sqName];
        const canSelect = Boolean(d.interactive && legal[sqName] && legal[sqName].length > 0);
        if (canSelect) sqEl.classList.add("has-movable");

        if (fi === 0) {
          const rLbl = document.createElement("span");
          rLbl.className = "pg-coord rank";
          rLbl.textContent = ranks[ri];
          sqEl.appendChild(rLbl);
        }
        if (ri === 7) {
          const fLbl = document.createElement("span");
          fLbl.className = "pg-coord file";
          fLbl.textContent = files[fi];
          sqEl.appendChild(fLbl);
        }

        if (sym && PIECE_SVGS[sym]) {
          const wrap = document.createElement("div");
          wrap.className = "pg-piece";
          wrap.innerHTML = PIECE_SVGS[sym];
          sqEl.appendChild(wrap);
        }

        if (targets.has(sqName)) {
          const mvList = targets.get(sqName);
          const hint = document.createElement("div");
          hint.className = mvList[0].capture ? "pg-hint-ring" : "pg-hint-dot";
          sqEl.appendChild(hint);
        }

        sqEl.onclick = () => {
          if (!d.interactive) return;
          if (targets.has(sqName)) {
            const mvList = targets.get(sqName);
            if (mvList.length > 1 && mvList.some((m) => m.promo)) {
              st.pendingPromo = { moves: mvList, color: d.turn };
              renderPromoModal();
              return;
            }
            st.selectedSq = null;
            renderBoard();
            st.emitMove(mvList[0].uci);
            return;
          }
          if (st.selectedSq === sqName) {
            st.selectedSq = null;
          } else if (canSelect) {
            st.selectedSq = sqName;
          } else {
            st.selectedSq = null;
          }
          renderBoard();
        };

        // Drag-and-drop support
        sqEl.draggable = canSelect;
        sqEl.ondragstart = (ev) => {
          if (!canSelect) { ev.preventDefault(); return; }
          st.selectedSq = sqName;
          ev.dataTransfer.setData("text/plain", sqName);
          ev.dataTransfer.effectAllowed = "move";
        };
        sqEl.ondragover = (ev) => {
          if (d.interactive) ev.preventDefault();
        };
        sqEl.ondrop = (ev) => {
          ev.preventDefault();
          if (!d.interactive) return;
          const fromSq = ev.dataTransfer.getData("text/plain") || st.selectedSq;
          if (!fromSq || !legal[fromSq]) return;
          const matches = legal[fromSq].filter((m) => m.to === sqName);
          if (matches.length === 0) return;
          if (matches.length > 1 && matches.some((m) => m.promo)) {
            st.pendingPromo = { moves: matches, color: d.turn };
            renderPromoModal();
            return;
          }
          st.selectedSq = null;
          renderBoard();
          st.emitMove(matches[0].uci);
        };

        boardGrid.appendChild(sqEl);
      }
    }
  }

  function renderPromoModal() {
    if (!st.pendingPromo) {
      promoOverlay.hidden = true;
      return;
    }
    promoOverlay.hidden = false;
    promoChoices.innerHTML = "";
    const order = ["q", "r", "b", "n"];
    for (const pChar of order) {
      const match = st.pendingPromo.moves.find((m) => m.promo === pChar);
      if (!match) continue;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "pg-promo-btn";
      const sym = st.pendingPromo.color === "white" ? pChar.toUpperCase() : pChar;
      btn.innerHTML = PIECE_SVGS[sym];
      btn.onclick = () => {
        promoOverlay.hidden = true;
        st.pendingPromo = null;
        st.selectedSq = null;
        renderBoard();
        st.emitMove(match.uci);
      };
      promoChoices.appendChild(btn);
    }
  }

  function updateClocks() {
    const d = st.latestData;
    const elapsed = d.clockRunning ? (performance.now() - st.turnAnchorMs) / 1000 : 0;
    const curW = d.turn === "white" ? Math.max(0, st.baseWhiteClock - elapsed) : st.baseWhiteClock;
    const curB = d.turn === "black" ? Math.max(0, st.baseBlackClock - elapsed) : st.baseBlackClock;

    const topSec = topColor === "white" ? curW : curB;
    const botSec = bottomColor === "white" ? curW : curB;
    applyClockClasses(clockTop, topSec, d.turn === topColor);
    applyClockClasses(clockBottom, botSec, d.turn === bottomColor);
  }

  renderBoard();
  renderPromoModal();
  updateClocks();

  if (st.timerId) clearInterval(st.timerId);
  st.timerId = setInterval(updateClocks, 100);

  return () => {
    if (st.timerId) {
      clearInterval(st.timerId);
      st.timerId = null;
    }
  };
}
"""

_CHESSBOARD_COMPONENT = st.components.v2.component(
    "psychgraph_blitz_chessboard",
    html=_CHESSBOARD_HTML,
    css=_CHESSBOARD_CSS,
    js=_CHESSBOARD_JS,
)


def blitz_chessboard(
    payload: dict[str, Any],
    *,
    show_fragility: bool = True,
    show_risk_aura: bool = True,
    key: str = "blitz_board",
    on_move_event_change: Callable[[], None] | None = None,
):
    """Mount the interactive CCv2 chessboard and return its state/trigger result object."""
    if on_move_event_change is None:
        on_move_event_change = lambda: None  # noqa: E731

    full_payload = {
        **payload,
        "showFragility": bool(show_fragility),
        "showRiskAura": bool(show_risk_aura),
    }
    return _CHESSBOARD_COMPONENT(
        data=full_payload,
        key=key,
        on_move_event_change=on_move_event_change,
    )
