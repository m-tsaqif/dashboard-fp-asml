"""Scoped modern web-app styling helpers respecting Streamlit Light & Dark theme tokens."""

from __future__ import annotations

import streamlit as st


def inject_app_chrome_css() -> None:
    """Apply subtle, non-intrusive web-app polish targeting keyed containers only."""
    st.html(
        """
        <style>
        .st-key-tour_hero_actions,
        .st-key-hero_banner {
            background: linear-gradient(135deg, rgba(29, 78, 216, 0.08) 0%, rgba(2, 132, 199, 0.04) 55%, rgba(255, 255, 255, 0.02) 100%);
            border-left: 4px solid var(--st-primary-color, #1D4ED8) !important;
        }
        .st-key-risk_hero_low {
            border-left: 4px solid #059669 !important;
            background: linear-gradient(135deg, rgba(5, 150, 105, 0.08) 0%, transparent 70%);
        }
        .st-key-risk_hero_moderate {
            border-left: 4px solid #0284C7 !important;
            background: linear-gradient(135deg, rgba(2, 132, 199, 0.08) 0%, transparent 70%);
        }
        .st-key-risk_hero_elevated {
            border-left: 4px solid #D97706 !important;
            background: linear-gradient(135deg, rgba(217, 119, 6, 0.10) 0%, transparent 70%);
        }
        .st-key-risk_hero_critical {
            border-left: 4px solid #DC2626 !important;
            background: linear-gradient(135deg, rgba(220, 38, 38, 0.11) 0%, transparent 70%);
        }
        .st-key-sim_hero {
            background: linear-gradient(135deg, rgba(2, 132, 199, 0.08) 0%, rgba(29, 78, 216, 0.04) 100%);
            border-left: 4px solid var(--st-primary-color, #1D4ED8) !important;
        }
        .pg-section-kicker {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: var(--st-primary-color, #1D4ED8);
            margin-bottom: 0.15rem;
        }
        </style>
        """
    )


def card_header(title: str, caption: str | None = None, *, badge: str | None = None) -> None:
    """Consistent BI-style card header with optional status badge."""
    with st.container(gap=None):
        suffix = f" {badge}" if badge else ""
        st.markdown(f"**{title}**{suffix}")
        if caption:
            st.caption(caption)
