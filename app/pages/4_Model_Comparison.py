"""Model Comparison & Evaluation page (Role 6 + Role 5)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if sys.path[:1] != [str(ROOT)]:
    sys.path.insert(0, str(ROOT))

import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from app._shared import CINEMA_PALETTE, CINEMA_SCALE, safe_load_all, style_fig  # noqa: E402
from src import config  # noqa: E402
from src.app_helpers import load_csv_artifact  # noqa: E402

st.set_page_config(page_title="Model Comparison | CineMatch", page_icon=":material/analytics:", layout="wide")

safe_load_all()

st.title("Model Comparison & Evaluation")
st.caption(
    "Chronological split (70% train / 10% val / 20% test · relevance ≥ 4 · headline K = 10)."
)

comp_df, comp_err = load_csv_artifact(config.RESULTS / "model_comparison.csv")
sig_df, _ = load_csv_artifact(config.RESULTS / "significance_tests.csv")
exp_df, exp_err = load_csv_artifact(config.RESULTS / "experiments.csv")

if comp_df is not None:
    st.subheader("Final Model Comparison Table")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    model_col = "model" if "model" in comp_df.columns else comp_df.columns[0]
    numeric_cols = [c for c in comp_df.columns if c != model_col and comp_df[c].dtype.kind in "if"]

    if numeric_cols:
        st.subheader("Interactive Metric Comparison")
        col1, col2 = st.columns(2)
        with col1:
            metric_1 = st.selectbox(
                "Primary Metric",
                options=numeric_cols,
                index=numeric_cols.index("NDCG@10") if "NDCG@10" in numeric_cols else 0,
            )
            fig1 = px.bar(
                comp_df,
                x=model_col,
                y=metric_1,
                color=metric_1,
                color_continuous_scale=CINEMA_SCALE,
                text_auto=".4f",
                title=f"{metric_1} by Model",
            )
            fig1.update_layout(coloraxis_showscale=False, xaxis_title="")
            st.plotly_chart(style_fig(fig1, height=380), use_container_width=True)

        with col2:
            default_2 = "RMSE" if "RMSE" in numeric_cols else numeric_cols[min(1, len(numeric_cols) - 1)]
            metric_2 = st.selectbox("Secondary Metric", options=numeric_cols, index=numeric_cols.index(default_2))
            fig2 = px.bar(
                comp_df,
                x=model_col,
                y=metric_2,
                color=metric_2,
                color_continuous_scale=CINEMA_SCALE,
                text_auto=".4f",
                title=f"{metric_2} by Model",
            )
            fig2.update_layout(coloraxis_showscale=False, xaxis_title="")
            st.plotly_chart(style_fig(fig2, height=380), use_container_width=True)

        if len(numeric_cols) >= 2:
            st.subheader("Accuracy vs. Beyond-Accuracy Trade-Off")
            x_col = st.selectbox("X-Axis", options=numeric_cols, index=0, key="trade_x")
            y_col = st.selectbox("Y-Axis", options=numeric_cols, index=min(1, len(numeric_cols) - 1), key="trade_y")
            fig_sc = px.scatter(
                comp_df,
                x=x_col,
                y=y_col,
                text=model_col,
                color_discrete_sequence=[CINEMA_PALETTE[1]],
                size_max=18,
                title=f"{x_col} vs. {y_col}",
            )
            fig_sc.update_traces(textposition="top center", marker={"size": 12})
            st.plotly_chart(style_fig(fig_sc, height=400), use_container_width=True)

    if sig_df is not None:
        st.subheader("Statistical Significance Tests (Paired Bootstrap & Wilcoxon)")
        st.dataframe(sig_df, use_container_width=True, hide_index=True)
else:
    st.info(
        "`results/model_comparison.csv` has not been generated yet. "
        "It will appear here automatically once the evaluation harness has been run."
    )

st.divider()
st.subheader("Hyperparameter Tuning & Experiment Log")
if exp_df is not None:
    st.dataframe(exp_df, use_container_width=True, hide_index=True)
else:
    st.caption("No entries in `results/experiments.csv` yet.")
