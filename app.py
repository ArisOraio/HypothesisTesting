# app.py
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from scipy.stats import norm

# ---- 1. App title and explanation ----
st.set_page_config(page_title="Confidence Interval & Sample Size", layout="wide")

st.title("Confidence Interval & Sample Size Simulator")

st.markdown(
    """
Explore how **sample size** affects the **width of a 95% confidence interval** for a mean.

- Assume a population \(X \\sim N(\\mu, \\sigma^2)\).
- We repeatedly draw a random sample of size \(n\).
- For each sample we compute a 95% confidence interval for the mean.

Use the controls on the left and see how the confidence interval tightens as \(n\) increases.
"""
)

# ---- 2. Sidebar controls ----
st.sidebar.header("Simulation controls")

true_mean = st.sidebar.number_input("True mean (μ)", value=50.0, step=1.0)
true_sd = st.sidebar.number_input("True standard deviation (σ)", value=10.0, step=1.0, min_value=0.1)
n = st.sidebar.slider("Sample size (n)", min_value=5, max_value=500, value=30, step=5)
alpha = st.sidebar.select_slider("Confidence level", options=[0.90, 0.95, 0.99], value=0.95)

st.sidebar.caption(
    "Tip: Increase n and watch how the confidence interval narrows because the "
    "standard error shrinks with \(1/\\sqrt{n}\\)."
)

# ---- 3. Draw one sample and compute CI ----
np.random.seed()  # different each time page is refreshed
sample = np.random.normal(loc=true_mean, scale=true_sd, size=n)
sample_mean = sample.mean()
sample_sd = sample.std(ddof=1)

z = norm.ppf(1 - (1 - alpha) / 2)
se = sample_sd / np.sqrt(n)
ci_lower = sample_mean - z * se
ci_upper = sample_mean + z * se

# ---- 4. Build data for plotting ----
# Sample points (jittered vertically)
df_points = pd.DataFrame(
    {
        "value": sample,
        "y": 0.0 + 0.02 * np.random.randn(n),
    }
)

# CI and means as separate rows
df_segments = pd.DataFrame(
    {
        "label": ["CI lower", "CI upper", "Sample mean", "True mean"],
        "value": [ci_lower, ci_upper, sample_mean, true_mean],
    }
)

# ---- 5. Plot with Altair ----
x_min = true_mean - 4 * true_sd
x_max = true_mean + 4 * true_sd

points = (
    alt.Chart(df_points)
    .mark_circle(size=40, opacity=0.5, color="#4f46e5")
    .encode(
        x=alt.X("value", scale=alt.Scale(domain=(x_min, x_max)), title="Value"),
        y=alt.Y("y", axis=None),
        tooltip=[alt.Tooltip("value", format=".2f")],
    )
)

# CI line + sample mean
ci_line = (
    alt.Chart(pd.DataFrame({"x": [ci_lower, ci_upper]}))
    .mark_rule(color="#10b981", strokeWidth=4)
    .encode(x="x:Q")
)

ci_caps = (
    alt.Chart(pd.DataFrame({"x": [ci_lower, ci_upper]}))
    .mark_tick(color="#10b981", size=30, thickness=3)
    .encode(x="x:Q")
)

sample_mean_rule = (
    alt.Chart(pd.DataFrame({"x": [sample_mean]}))
    .mark_rule(color="#10b981", strokeDash=[4, 4])
    .encode(x="x:Q")
)

true_mean_rule = (
    alt.Chart(pd.DataFrame({"x": [true_mean]}))
    .mark_rule(color="#dc2626", strokeDash=[4, 4])
    .encode(x="x:Q")
)

chart = (
    (points + ci_line + ci_caps + sample_mean_rule + true_mean_rule)
    .properties(height=200)
    .configure_axis(grid=True)
)

st.altair_chart(chart, use_container_width=True)

# ---- 6. Textual summary ----
st.markdown(
    f"""
### Current sample

- Sample size: **n = {n}**
- Sample mean: **{sample_mean:.2f}**
- Sample standard deviation: **{sample_sd:.2f}**
- Confidence level: **{int(alpha*100)}%**
- {int(alpha*100)}% CI for the mean: **[{ci_lower:.2f}, {ci_upper:.2f}]**

As **n increases**, the standard error \(\\text{{SE}} = s / \\sqrt{{n}}\\) decreases,
so the confidence interval becomes **narrower** around the true mean.
"""
)