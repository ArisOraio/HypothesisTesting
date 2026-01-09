import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from scipy.stats import norm

st.set_page_config(page_title="Two-Sample Mean Test Simulator", layout="wide")

st.title("Two-Sample Mean Comparison: Hypothesis Testing Simulator")

st.markdown(
    """
Compare the mean of two groups (A vs B) and see how **effect size**, **sample size**, and
**confidence level** shape your conclusions.

Think of:
- Group A = Control (current offer)
- Group B = Treatment (new offer)
"""
)

# Sidebar controls
st.sidebar.header("Simulation controls")

true_mean_A = st.sidebar.number_input("True mean of Group A (μA)", value=50.0, step=1.0)
true_mean_B = st.sidebar.number_input("True mean of Group B (μB)", value=52.0, step=1.0)
true_sd = st.sidebar.number_input("Common std dev (σ)", value=10.0, step=1.0, min_value=0.1)

n_A = st.sidebar.slider("Sample size Group A (nA)", 5, 1000, 100, 5)
n_B = st.sidebar.slider("Sample size Group B (nB)", 5, 1000, 100, 5)

confidence = st.sidebar.select_slider(
    "Confidence level",
    options=[0.80, 0.90, 0.95, 0.99],
    value=0.95
)
alpha = 1 - confidence

assumed_diff = st.sidebar.number_input(
    "Null hypothesis: assumed difference (μB - μA)",
    value=0.0, step=0.5
)

st.sidebar.caption(
    "Set the null difference to 0 for a classic A/B test, then vary true means and sample sizes."
)

# Simulate data
np.random.seed()
sample_A = np.random.normal(loc=true_mean_A, scale=true_sd, size=n_A)
sample_B = np.random.normal(loc=true_mean_B, scale=true_sd, size=n_B)

mean_A = sample_A.mean()
mean_B = sample_B.mean()
sd_A = sample_A.std(ddof=1)
sd_B = sample_B.std(ddof=1)

diff_hat = mean_B - mean_A
se_diff = np.sqrt(sd_A**2 / n_A + sd_B**2 / n_B)

z_crit = norm.ppf(1 - alpha/2)
ci_lower = diff_hat - z_crit * se_diff
ci_upper = diff_hat + z_crit * se_diff

z_stat = (diff_hat - assumed_diff) / se_diff
p_value = 2 * (1 - norm.cdf(abs(z_stat)))
reject = p_value < alpha

# Top metrics
col1, col2, col3, col4 = st.columns(4)
col1.metric("Sample mean A", f"{mean_A:.2f}")
col2.metric("Sample mean B", f"{mean_B:.2f}")
col3.metric("Observed diff (B - A)", f"{diff_hat:.2f}")
col4.metric(f"{int(confidence*100)}% CI (B - A)", f"[{ci_lower:.2f}, {ci_upper:.2f}]")

col5, col6, col7 = st.columns(3)
col5.metric("z-statistic", f"{z_stat:.2f}")
col6.metric("p-value", f"{p_value:.3f}")
col7.metric("Decision", "Reject H₀" if reject else "Do not reject H₀")

# Executive interpretation
st.markdown("### Executive interpretation")

if reject:
    st.markdown(
        f"""
**Result:** At the **{int(confidence*100)}% confidence level (α = {alpha:.2f})**, 
the observed difference of **{diff_hat:.2f}** is **statistically significant**.

- The confidence interval **[{ci_lower:.2f}, {ci_upper:.2f}]** does **not** include the assumed difference of {assumed_diff:.2f}.
- p-value **{p_value:.3f} < α = {alpha:.2f}**.
- In business terms: the data are consistent with **a real difference** between Group B and Group A.
"""
    )
else:
    st.markdown(
        f"""
**Result:** At the **{int(confidence*100)}% confidence level (α = {alpha:.2f})**, 
the observed difference of **{diff_hat:.2f}** is **not statistically significant**.

- The confidence interval **[{ci_lower:.2f}, {ci_upper:.2f}]** **includes** the assumed difference of {assumed_diff:.2f}.
- p-value **{p_value:.3f} ≥ α = {alpha:.2f}**.
- In business terms: with this sample size and variability, the data are **inconclusive** about a difference.
"""
    )

# Visual 1: sample distributions
st.markdown("### Sample distributions")

df_A = pd.DataFrame({"value": sample_A, "group": "A (Control)"})
df_B = pd.DataFrame({"value": sample_B, "group": "B (Treatment)"})
df = pd.concat([df_A, df_B], ignore_index=True)

hist = (
    alt.Chart(df)
    .transform_density(
        "value",
        as_=["value", "density"],
        groupby=["group"],
    )
    .mark_area(opacity=0.4)
    .encode(
        x=alt.X("value:Q", title="Outcome"),
        y=alt.Y("density:Q", title="Density"),
        color=alt.Color("group:N", scale=alt.Scale(range=["#2563eb", "#dc2626"])),
    )
)

means_df = pd.DataFrame(
    {
        "value": [mean_A, mean_B],
        "group": ["A (Control)", "B (Treatment)"],
    }
)

mean_lines = (
    alt.Chart(means_df)
    .mark_rule(size=3)
    .encode(
        x="value:Q",
        color=alt.Color("group:N", legend=None),
    )
)

st.altair_chart((hist + mean_lines).properties(height=250), use_container_width=True)

# Visual 2: CI for difference
st.markdown("### Confidence interval for (μB - μA)")

ci_df = pd.DataFrame(
    {
        "diff_hat": [diff_hat],
        "ci_lower": [ci_lower],
        "ci_upper": [ci_upper],
        "assumed_diff": [assumed_diff],
    }
)

ci_band = (
    alt.Chart(ci_df)
    .mark_rule(size=4, color="#10b981")
    .encode(x="ci_lower:Q", x2="ci_upper:Q")
)

point = (
    alt.Chart(ci_df)
    .mark_point(size=70, color="#10b981")
    .encode(x="diff_hat:Q")
)

null_line = (
    alt.Chart(ci_df)
    .mark_rule(color="#9ca3af", strokeDash=[4, 4])
    .encode(x="assumed_diff:Q")
)

st.altair_chart((ci_band + point + null_line).properties(height=80).configure_axis(grid=True),
                use_container_width=True)

st.markdown(
    """
Green bar = confidence interval for the difference in means (B - A).  
Green dot = observed difference.  
Grey dashed line = assumed difference under the null (e.g., 0 for “no effect”).

If the grey line is **outside** the green bar → statistically significant.  
If the grey line is **inside** the green bar → not statistically significant at this confidence level.
"""
)