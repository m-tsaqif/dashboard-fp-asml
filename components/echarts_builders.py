"""Modular Apache ECharts 6.1 builders tuned for Light & Dark modes with Indonesian labels."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.constants import BASE_BLUNDER_RATE, CHANNEL_SHORT


def build_risk_gauge_option(blunder_prob: float, risk_tier: str, accent_hex: str) -> dict[str, Any]:
    """Semi-circular speedometer gauge for real-time blunder probability (0–60% scale)."""
    pct = round(blunder_prob * 100.0, 1)
    return {
        "series": [
            {
                "type": "gauge",
                "startAngle": 200,
                "endAngle": -20,
                "min": 0,
                "max": 60,
                "splitNumber": 6,
                "radius": "94%",
                "center": ["50%", "64%"],
                "axisLine": {
                    "lineStyle": {
                        "width": 16,
                        "color": [
                            [0.183, "#059669"],  # 0-11% Rendah
                            [0.30, "#0284C7"],   # 11-18% Waspada
                            [0.467, "#D97706"],  # 18-28% Tinggi
                            [1.0, "#DC2626"],    # 28-60% Kritis
                        ],
                    }
                },
                "pointer": {
                    "length": "62%",
                    "width": 5,
                    "itemStyle": {"color": accent_hex},
                },
                "axisTick": {"distance": -16, "length": 5, "lineStyle": {"color": "auto", "width": 1}},
                "splitLine": {"distance": -18, "length": 12, "lineStyle": {"color": "auto", "width": 2}},
                "axisLabel": {
                    "distance": 22,
                    "fontSize": 10,
                    "formatter": "{value}%",
                },
                "detail": {
                    "valueAnimation": True,
                    "formatter": "{value}%",
                    "fontSize": 26,
                    "fontWeight": 700,
                    "color": accent_hex,
                    "offsetCenter": [0, "24%"],
                },
                "title": {
                    "offsetCenter": [0, "52%"],
                    "fontSize": 12,
                    "fontWeight": 600,
                },
                "data": [{"value": pct, "name": risk_tier}],
            }
        ]
    }


def build_live_risk_timeline_option(df: pd.DataFrame) -> dict[str, Any]:
    """Real-time ply-by-ply predicted blunder risk vs actual WPLoss and Graph Fragility."""
    plot_df = df.assign(
        ply_label=df["ply"].astype(str),
        pred_pct=(df["pred_blunder_prob_before"] * 100.0).round(2),
        wploss_pct=(df["actual_wploss"] * 100.0).round(2),
        frag_scaled=(df["fragility_f"] * 100.0).round(2),
    )[["ply_label", "san", "pred_pct", "wploss_pct", "frag_scaled"]]

    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis"},
        "grid": {"left": 48, "right": 48, "top": 36, "bottom": 30},
        "dataset": {"source": plot_df},
        "xAxis": {"type": "category", "name": "Ply"},
        "yAxis": [
            {"type": "value", "name": "Risiko / WPLoss (%)", "min": 0},
            {"type": "value", "name": "Fragility ×100", "min": 0, "splitLine": {"show": False}},
        ],
        "series": [
            {
                "type": "line",
                "name": "Prediksi risiko blunder (%)",
                "smooth": True,
                "encode": {"x": "ply_label", "y": "pred_pct"},
                "lineStyle": {"width": 3, "color": "#0284C7"},
                "itemStyle": {"color": "#0284C7"},
                "areaStyle": {"opacity": 0.14},
                "markLine": {
                    "silent": True,
                    "symbol": "none",
                    "data": [{"yAxis": round(BASE_BLUNDER_RATE * 100, 2), "name": "Prior Lichess"}],
                    "label": {"formatter": "Prior 10,4%"},
                },
            },
            {
                "type": "bar",
                "name": "WPLoss aktual (%)",
                "encode": {"x": "ply_label", "y": "wploss_pct"},
                "itemStyle": {"color": "#D97706", "opacity": 0.78},
                "barMaxWidth": 18,
            },
            {
                "type": "line",
                "name": "Graph Fragility (×100)",
                "yAxisIndex": 1,
                "smooth": True,
                "encode": {"x": "ply_label", "y": "frag_scaled"},
                "lineStyle": {"width": 2, "type": "dashed", "color": "#7C3AED"},
                "itemStyle": {"color": "#7C3AED"},
            },
        ],
    }


def build_attention_heatmap_option(
    matrix: np.ndarray | list[list[float]],
    *,
    diverging: bool = False,
    title_unit: str = "Bobot atensi",
    compact: bool = False,
) -> dict[str, Any]:
    """Interactive 14x14 ECharts heatmap for live attention, Elo cohorts, or B_causal."""
    arr = np.asarray(matrix, dtype=np.float32)
    labels = CHANNEL_SHORT
    n = len(labels)
    y_labels = list(reversed(labels))
    data_pts = []
    for r in range(n):
        y_idx = n - 1 - r
        for c in range(n):
            data_pts.append([c, y_idx, round(float(arr[r, c]), 4)])

    if diverging:
        vmax = float(max(abs(arr.min()), abs(arr.max()), 0.005))
        vmin = -vmax
        colors = ["#0D4F66", "#2B7A96", "#8BBAD0", "#F8FAFC", "#F3B09A", "#D95D39", "#9B2226"]
    else:
        vmin = float(arr.min())
        vmax = float(max(arr.max(), vmin + 1e-4))
        colors = ["#EFF6FF", "#BFDBFE", "#60A5FA", "#2563EB", "#1E40AF", "#0F2447"]

    return {
        "tooltip": {
            "position": "top",
            "formatter": "{b}: {c}",
        },
        "grid": {
            "left": 78 if compact else 92,
            "right": 56 if compact else 70,
            "top": 12,
            "bottom": 70 if compact else 86,
        },
        "xAxis": {
            "type": "category",
            "data": labels,
            "axisLabel": {"rotate": 45, "fontSize": 9 if compact else 10.5, "interval": 0},
            "splitArea": {"show": True},
        },
        "yAxis": {
            "type": "category",
            "data": y_labels,
            "axisLabel": {"fontSize": 9 if compact else 10.5, "interval": 0},
            "splitArea": {"show": True},
        },
        "visualMap": {
            "min": round(vmin, 4),
            "max": round(vmax, 4),
            "calculable": True,
            "orient": "vertical",
            "right": 4,
            "top": "middle",
            "precision": 3,
            "itemWidth": 12,
            "itemHeight": 140 if compact else 210,
            "inRange": {"color": colors},
        },
        "series": [
            {
                "name": title_unit,
                "type": "heatmap",
                "data": data_pts,
                "emphasis": {"itemStyle": {"shadowBlur": 8, "shadowColor": "rgba(0,0,0,0.35)"}},
            }
        ],
    }


def build_convergence_option(hist_df: pd.DataFrame, metric_col: str, y_label: str) -> dict[str, Any]:
    """Validation PR-AUC or Brier Score trajectory across epochs 1–25 for all 4 models."""
    wide = hist_df.pivot(index="epoch", columns="model", values=metric_col).reset_index()
    wide["epoch"] = wide["epoch"].astype(str)
    model_order = [
        ("PsychGraph v2.1", "#0284C7", 3.2, "solid"),
        ("2-Layer LSTM", "#D97706", 2.4, "solid"),
        ("PatchTST", "#7C3AED", 2.0, "dashed"),
        ("Vanilla iTransformer", "#64748B", 2.0, "dotted"),
    ]
    series = []
    for m_name, clr, width, ltype in model_order:
        if m_name in wide.columns:
            series.append(
                {
                    "type": "line",
                    "name": m_name,
                    "encode": {"x": "epoch", "y": m_name},
                    "showSymbol": False,
                    "smooth": False,
                    "lineStyle": {"width": width, "color": clr, "type": ltype},
                    "itemStyle": {"color": clr},
                }
            )
    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.4f"},
        "grid": {"left": 58, "right": 18, "top": 38, "bottom": 36},
        "dataset": {"source": wide},
        "xAxis": {"type": "category", "name": "Epoch", "nameLocation": "middle", "nameGap": 24},
        "yAxis": {"type": "value", "name": y_label, "scale": True},
        "series": series,
    }


def build_pr_curve_option(pr_curves: dict[str, dict[str, list[float]]]) -> dict[str, Any]:
    """Interactive Precision-Recall comparison across all 4 models with base-rate prior."""
    model_styles = [
        ("PsychGraph v2.1", "#0284C7", 3.0, "solid"),
        ("2-Layer LSTM", "#D97706", 2.2, "solid"),
        ("PatchTST", "#7C3AED", 1.9, "dashed"),
        ("Vanilla iTransformer", "#64748B", 1.9, "dotted"),
    ]
    series = []
    for idx, (name, clr, width, ltype) in enumerate(model_styles):
        if name not in pr_curves:
            continue
        pts = list(zip(pr_curves[name]["recall"], pr_curves[name]["precision"]))
        s_obj: dict[str, Any] = {
            "type": "line",
            "name": name,
            "showSymbol": False,
            "lineStyle": {"width": width, "color": clr, "type": ltype},
            "itemStyle": {"color": clr},
            "data": [[r, p] for r, p in pts],
        }
        if idx == 0:
            s_obj["markLine"] = {
                "silent": True,
                "symbol": "none",
                "data": [{"yAxis": BASE_BLUNDER_RATE, "name": "Prior"}],
                "label": {"formatter": "Prior 10,38%"},
                "lineStyle": {"color": "#DC2626", "type": "dotted", "width": 1.6},
            }
        series.append(s_obj)

    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis"},
        "grid": {"left": 54, "right": 20, "top": 38, "bottom": 42},
        "xAxis": {"type": "value", "name": "Recall", "min": 0, "max": 1, "nameLocation": "middle", "nameGap": 26},
        "yAxis": {"type": "value", "name": "Precision", "min": 0.05, "max": 0.72},
        "series": series,
    }


def build_calibration_option(cal_curves: dict[str, dict[str, list[float]]]) -> dict[str, Any]:
    """12-quantile reliability diagram comparing calibration across all 4 models."""
    model_styles = [
        ("PsychGraph v2.1", "#0284C7", 2.8, "solid"),
        ("2-Layer LSTM", "#D97706", 2.2, "solid"),
        ("PatchTST", "#7C3AED", 1.8, "dashed"),
        ("Vanilla iTransformer", "#64748B", 1.8, "dotted"),
    ]
    series: list[dict[str, Any]] = [
        {
            "type": "line",
            "name": "Kalibrasi ideal",
            "showSymbol": False,
            "lineStyle": {"width": 1.5, "type": "dashed", "color": "#64748B"},
            "data": [[0.0, 0.0], [0.42, 0.42]],
            "silent": True,
        }
    ]
    for name, clr, width, ltype in model_styles:
        if name not in cal_curves:
            continue
        pts = list(zip(cal_curves[name]["mean_pred"], cal_curves[name]["frac_pos"]))
        series.append(
            {
                "type": "line",
                "name": name,
                "symbolSize": 7,
                "lineStyle": {"width": width, "color": clr, "type": ltype},
                "itemStyle": {"color": clr},
                "data": [[x, y] for x, y in pts],
            }
        )

    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "item"},
        "grid": {"left": 58, "right": 20, "top": 38, "bottom": 42},
        "xAxis": {"type": "value", "name": "Rerata probabilitas prediksi", "min": 0, "max": 0.42, "nameLocation": "middle", "nameGap": 26},
        "yAxis": {"type": "value", "name": "Proporsi blunder aktual", "min": 0, "max": 0.42},
        "series": series,
    }


def build_critical_slices_option(master_df: pd.DataFrame) -> dict[str, Any]:
    """Grouped bar chart of PR-AUC across the 5 critical test stress slices."""
    slice_cols = [
        ("Zeitnot (<30d) PR-AUC", "Zeitnot <30 dtk"),
        ("Zeitnot (<10d) PR-AUC", "Zeitnot <10 dtk"),
        ("Post-Inacc Tilt (5-15%) PR-AUC", "Pasca-Tilt 5–15%"),
        ("High Fragility (Top 20%) PR-AUC", "Fragility Tinggi"),
        ("Unseen Players PR-AUC", "Unseen Players"),
    ]
    short_names = {
        "Tier 1: 2-Layer LSTM (Baseline)": "2-Layer LSTM",
        "Tier 2a: PatchTST (ICLR 2023)": "PatchTST",
        "Tier 2b: Vanilla iTransformer (ICLR 2024)": "Vanilla iTransformer",
        "Tier 3: PsychGraph-iTransformer v2.1 (Ours)": "PsychGraph v2.1",
    }
    rows = []
    for col, label in slice_cols:
        entry: dict[str, Any] = {"slice": label}
        for _, r in master_df.iterrows():
            sname = short_names.get(str(r["Model"]), str(r["Model"]))
            entry[sname] = round(float(r[col]), 4)
        rows.append(entry)
    wide = pd.DataFrame(rows)

    order = [
        ("PatchTST", "#7C3AED"),
        ("Vanilla iTransformer", "#64748B"),
        ("2-Layer LSTM", "#D97706"),
        ("PsychGraph v2.1", "#0D4F66"),
    ]
    series = [
        {
            "type": "bar",
            "name": name,
            "encode": {"x": "slice", "y": name},
            "itemStyle": {"color": clr},
            "label": {
                "show": name == "PsychGraph v2.1",
                "position": "top",
                "fontSize": 10,
                "fontWeight": 700,
                "formatter": "%.4f",
            },
        }
        for name, clr in order
        if name in wide.columns
    ]
    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%.4f"},
        "grid": {"left": 50, "right": 18, "top": 40, "bottom": 34},
        "dataset": {"source": wide},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "name": "PR-AUC", "min": 0.20, "max": 0.44},
        "series": series,
    }


def build_ablation_prauc_option(abl_df: pd.DataFrame) -> dict[str, Any]:
    """Ablation ladder comparing Global PR-AUC vs Zeitnot (<10s) PR-AUC from A1 to A7."""
    labels = ["A1: Dasar", "A2: +Fusion", "A3: +MultiScale", "A4: +CausalPrior", "A5: +SoftElo", "A6: +ResGate", "A7: +ProperLoss"]
    df_plot = pd.DataFrame(
        {
            "stage": labels[: len(abl_df)],
            "PR-AUC Global": abl_df["Global PR-AUC"].round(4),
            "PR-AUC Zeitnot (<10 dtk)": abl_df["Zeitnot (<10d) PR-AUC"].round(4),
        }
    )
    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.4f"},
        "grid": {"left": 52, "right": 18, "top": 40, "bottom": 48},
        "dataset": {"source": df_plot},
        "xAxis": {"type": "category", "axisLabel": {"rotate": 18, "fontSize": 10}},
        "yAxis": {"type": "value", "name": "PR-AUC", "min": 0.22, "max": 0.44},
        "series": [
            {
                "type": "line",
                "name": "PR-AUC Zeitnot (<10 dtk)",
                "encode": {"x": "stage", "y": "PR-AUC Zeitnot (<10 dtk)"},
                "symbolSize": 8,
                "lineStyle": {"width": 2.8, "type": "dashed", "color": "#DC2626"},
                "itemStyle": {"color": "#DC2626"},
                "label": {"show": True, "position": "top", "fontSize": 10, "formatter": "%.4f"},
            },
            {
                "type": "line",
                "name": "PR-AUC Global",
                "encode": {"x": "stage", "y": "PR-AUC Global"},
                "symbolSize": 8,
                "lineStyle": {"width": 3.0, "color": "#0D4F66"},
                "itemStyle": {"color": "#0D4F66"},
                "label": {"show": True, "position": "bottom", "fontSize": 10, "formatter": "%.4f"},
            },
        ],
    }


def build_ablation_ece_option(abl_df: pd.DataFrame) -> dict[str, Any]:
    """Ablation ECE reduction bar chart across A1–A7."""
    labels = ["A1", "A2", "A3", "A4", "A5", "A6", "A7"]
    df_plot = pd.DataFrame(
        {
            "stage": labels[: len(abl_df)],
            "ECE": abl_df["Global ECE"].round(4),
        }
    )
    return {
        "tooltip": {"trigger": "axis", "valueFormatter": "%.4f"},
        "grid": {"left": 56, "right": 16, "top": 28, "bottom": 34},
        "dataset": {"source": df_plot},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "name": "ECE (lebih kecil lebih baik)", "min": 0, "max": 0.014},
        "series": [
            {
                "type": "bar",
                "name": "ECE",
                "encode": {"x": "stage", "y": "ECE"},
                "itemStyle": {"color": "#1D4ED8"},
                "label": {"show": True, "position": "top", "fontSize": 10, "formatter": "%.4f"},
            }
        ],
    }


def build_empirical_trigger_option(
    records: list[dict[str, Any]],
    *,
    accent_color: str = "#0284C7",
    chart_type: str = "bar",
) -> dict[str, Any]:
    """Empirical blunder rate bar/line chart from real Lichess test partition."""
    df = pd.DataFrame(
        {
            "bucket": [r["label"] for r in records],
            "rate": [round(float(r["rate"]) * 100.0, 2) for r in records],
        }
    )
    series_item: dict[str, Any] = {
        "type": chart_type,
        "name": "Laju blunder",
        "encode": {"x": "bucket", "y": "rate"},
        "itemStyle": {"color": accent_color},
        "label": {"show": True, "position": "top", "fontSize": 10, "formatter": "%.1f%%"},
    }
    if chart_type == "line":
        series_item["lineStyle"] = {"width": 3, "color": accent_color}
        series_item["symbolSize"] = 8

    return {
        "tooltip": {"trigger": "axis", "valueFormatter": "%.1f%%"},
        "grid": {"left": 46, "right": 14, "top": 28, "bottom": 34},
        "dataset": {"source": df},
        "xAxis": {"type": "category", "axisLabel": {"fontSize": 10}},
        "yAxis": {"type": "value", "name": "Blunder (%)", "min": 0},
        "series": [series_item],
    }


def build_whatif_sweep_option(sweep_df: pd.DataFrame) -> dict[str, Any]:
    """Live model sensitivity sweep: Blunder probability vs remaining clock across Elo tiers."""
    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.1f%%"},
        "grid": {"left": 52, "right": 20, "top": 38, "bottom": 42},
        "dataset": {"source": sweep_df},
        "xAxis": {
            "type": "category",
            "name": "Sisa waktu (detik)",
            "nameLocation": "middle",
            "nameGap": 26,
        },
        "yAxis": {"type": "value", "name": "Prediksi risiko blunder (%)", "min": 0},
        "series": [
            {
                "type": "line",
                "name": "Elo Rendah (1000)",
                "encode": {"x": "clock_label", "y": "Elo 1000"},
                "smooth": True,
                "lineStyle": {"width": 2.6, "color": "#DC2626"},
                "itemStyle": {"color": "#DC2626"},
            },
            {
                "type": "line",
                "name": "Menengah (1500)",
                "encode": {"x": "clock_label", "y": "Elo 1500"},
                "smooth": True,
                "lineStyle": {"width": 2.8, "color": "#D97706"},
                "itemStyle": {"color": "#D97706"},
            },
            {
                "type": "line",
                "name": "Master (2100)",
                "encode": {"x": "clock_label", "y": "Elo 2100"},
                "smooth": True,
                "lineStyle": {"width": 3.0, "color": "#0284C7"},
                "itemStyle": {"color": "#0284C7"},
            },
            {
                "type": "line",
                "name": "Elo pilihan Anda",
                "encode": {"x": "clock_label", "y": "Selected Elo"},
                "smooth": True,
                "lineStyle": {"width": 3.2, "type": "dashed", "color": "#059669"},
                "itemStyle": {"color": "#059669"},
            },
        ],
    }
