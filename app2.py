"""RideOps Support Control Room: v0 dashboard for the Support Lead.

Run:  streamlit run app.py
Data: put rideops_support_tickets.csv next to this file, or upload it in the sidebar.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="RideOps support control room", page_icon="🎧", layout="wide")

CSV = Path(__file__).parent / "rideops_support_tickets.csv"
TIME_COLS = ["created_at", "first_response_at", "first_closed_at", "final_closed_at"]
AVOIDABLE = ["Insufficient info - returned to L1", "Config issue - returned to L1", "Not a bug - how-to"]
INK, ACCENT, WARN, MUTED = "#1F2A44", "#2F6FED", "#D9480F", "#A7AEBF"
PLOT_CFG = {"displayModeBar": False, "responsive": True}

st.markdown(
    """<style>
    .block-container {padding-top: 2rem; max-width: 1250px;}
    [data-testid="stMetricValue"] {font-size: 1.7rem;}
    h1, h2, h3 {letter-spacing: -0.01em;}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def prep(raw: pd.DataFrame):
    df = raw.copy()
    for c in TIME_COLS:
        df[c] = pd.to_datetime(df[c])
    asof = max(df[c].max() for c in TIME_COLS)
    df["escalated"] = df["escalated_to_eng"].eq("Yes")
    df["is_open"] = df["final_closed_at"].isna()
    df["res_h"] = (df["final_closed_at"] - df["created_at"]).dt.total_seconds() / 3600
    df["first_h"] = (df["first_closed_at"] - df["created_at"]).dt.total_seconds() / 3600
    df["reopened"] = df["reopen_count"] > 0
    df["avoidable"] = df["eng_outcome"].isin(AVOIDABLE)
    df["fixed"] = df["eng_outcome"].eq("Fixed")
    df["week"] = df["created_at"].dt.to_period("W").dt.start_time
    df["month_period"] = df["created_at"].dt.to_period("M")
    df["month"] = df["month_period"].dt.strftime("%b %Y")
    df["age_h"] = np.where(df["is_open"], (asof - df["created_at"]).dt.total_seconds() / 3600, np.nan)
    return df, asof


def pct(x):
    return "n/a" if pd.isna(x) else f"{x:.0%}"


def dur(x):
    if pd.isna(x):
        return "n/a"
    return f"{x:.0f} h" if x < 72 else f"{x / 24:.1f} days"


# ---------- load ----------
with st.sidebar:
    st.header("Filters")
    up = st.file_uploader("Ticket CSV (optional)", type="csv")

if up is not None:
    raw = pd.read_csv(up)
elif CSV.exists():
    raw = pd.read_csv(CSV)
else:
    st.title("RideOps support control room")
    st.info("Upload rideops_support_tickets.csv in the sidebar, or place it next to app.py.")
    st.stop()

df, asof = prep(raw)

with st.sidebar:
    lo, hi = df["created_at"].min().date(), df["created_at"].max().date()
    dr = st.date_input("Created between", (lo, hi), min_value=lo, max_value=hi)
    picks = {}
    for label, col in [("Category", "category"), ("Priority", "priority"), ("Client tier", "client_tier"),
                       ("Agent", "assigned_agent"), ("Channel", "channel")]:
        picks[col] = st.multiselect(label, sorted(df[col].unique()))
    st.caption("Leave a filter empty to include everything.")

f = df
if isinstance(dr, (tuple, list)) and len(dr) == 2:
    f = f[(f["created_at"].dt.date >= dr[0]) & (f["created_at"].dt.date <= dr[1])]
for col, vals in picks.items():
    if vals:
        f = f[f[col].isin(vals)]
if f.empty:
    st.warning("No tickets match these filters. Clear a filter in the sidebar.")
    st.stop()

closed = f[~f["is_open"]]
esc = f[f["escalated"]]
esc_closed = esc[~esc["is_open"]]

# ---------- header + KPIs ----------
st.title("Support control room")
st.caption(f"Data pulled {asof:%d %b %Y}. {len(f):,} tickets in view. "
           "Resolution times and reopen rates use closed tickets only; open tickets are shown as age.")

k = st.columns(4)
k[0].metric("Tickets raised", f"{len(f):,}")
k[1].metric("Open now", int(f["is_open"].sum()))
k[2].metric("Open for more than 72 h", int((f["age_h"] > 72).sum()))
k[3].metric("Median time to final close", dur(closed["res_h"].median()))
k = st.columns(4)
k[0].metric("Escalated to engineering", pct(f["escalated"].mean()))
k[1].metric("Avoidable escalations", pct(esc["avoidable"].mean() if len(esc) else np.nan),
            help="Strict 3 outcomes: insufficient info, config issue, or how-to. Adding duplicates makes it 52% across the full dataset.")
k[2].metric("Reopen rate", pct(closed["reopened"].mean()))
rated = closed["csat_score"].notna().sum()
k[3].metric("CSAT", "n/a" if rated == 0 else f"{closed['csat_score'].mean():.2f} / 5",
            help=f"{rated} rated tickets, response rate {rated / max(len(closed), 1):.0%}. Blank ratings are not counted as zero.")

# ---------- headlines ----------
lines = []
top = f["category"].value_counts()
lines.append(f"**{top.index[0]}** is the biggest source of tickets ({top.iloc[0] / len(f):.0%} of the view).")
if len(esc_closed) and (~f["escalated"] & ~f["is_open"]).any():
    a = closed[~closed["escalated"]]["res_h"].median()
    lines.append(f"Escalated tickets take **{dur(esc_closed['res_h'].median())}** to close versus **{dur(a)}** for tickets L1 resolves alone.")
if len(esc):
    ret = esc[~esc["fixed"]].shape[0] / len(esc)
    lines.append(f"**{ret:.0%}** of escalations came back without a fix; **{esc['avoidable'].mean():.0%}** were avoidable.")
ag_n = f.groupby("assigned_agent").agg(n=("ticket_id", "size"))
rr = closed.groupby("assigned_agent")["reopened"].mean()
rr = rr[ag_n.loc[rr.index, "n"] >= 50]
if len(rr) > 1 and rr.max() > 2 * closed["reopened"].mean():
    lines.append(f"**{rr.idxmax()}** has a reopen rate of {rr.max():.0%}, against {closed['reopened'].mean():.0%} for the team.")
st.info("\n\n".join(f"- {l}" for l in lines))

tab1, tab2, tab3, tab4 = st.tabs(["Backlog and flow", "Escalations", "Agents", "Open tickets"])

# ---------- tab 1 ----------
with tab1:
    weeks = pd.date_range(f["week"].min(), asof.to_period("W").start_time, freq="7D")
    rows = []
    for w in weeks:
        end = w + pd.Timedelta(days=7)
        rows.append({
            "week": w,
            "Created": int((f["week"] == w).sum()),
            "Closed": int(((f["final_closed_at"] >= w) & (f["final_closed_at"] < end)).sum()),
            "Open at week end": int(((f["created_at"] < end) & (f["final_closed_at"].isna() | (f["final_closed_at"] >= end))).sum()),
        })
    wk = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_bar(x=wk["week"], y=wk["Created"], name="Created", marker_color=MUTED)
    fig.add_bar(x=wk["week"], y=wk["Closed"], name="Closed", marker_color=ACCENT)
    fig.add_scatter(x=wk["week"], y=wk["Open at week end"], name="Open at week end",
                    mode="lines+markers", line=dict(color=WARN, width=3))
    fig.update_layout(
        barmode="group",
        height=410,
        margin=dict(t=75, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        title="Weekly tickets: created vs closed vs backlog",
        xaxis_title="Week starting",
    )
    st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG)
    st.caption("The first and last weeks are partial. The backlog grows when created stays above closed.")

    c1, c2 = st.columns([3, 2])
    with c1:
        order = f.sort_values("month_period")["month"].drop_duplicates().tolist()
        m = f.groupby(["category", "month"]).size().reset_index(name="tickets")
        colors = ["#C9D6F5", "#7C9CEB", INK, ACCENT, "#0F766E", "#D97706"]
        fig = px.bar(m, y="category", x="tickets", color="month", orientation="h", barmode="stack",
                     category_orders={"month": order}, color_discrete_sequence=colors,
                     title="Tickets by category and month")
        fig.update_layout(height=420, margin=dict(t=45, b=15), yaxis_title=None, yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG)
    with c2:
        cat = f.groupby("category").agg(Tickets=("ticket_id", "size"), Escalated=("escalated", "mean"))
        cat["Reopen"] = closed.groupby("category")["reopened"].mean()
        cat["Median close"] = closed.groupby("category")["res_h"].median().div(24).round(1)
        cat[["Escalated", "Reopen"]] = (cat[["Escalated", "Reopen"]] * 100).round(0)
        st.markdown("**Category scorecard**")
        st.dataframe(cat.sort_values("Tickets", ascending=False), use_container_width=True, height=380,
                     column_config={"Escalated": st.column_config.NumberColumn(format="%d%%"),
                                    "Reopen": st.column_config.NumberColumn(format="%d%%"),
                                    "Median close": st.column_config.NumberColumn("Median close (days)", format="%.1f")})

# ---------- tab 2 ----------
with tab2:
    if esc.empty:
        st.info("No escalated tickets in this view.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            oc = esc["eng_outcome"].value_counts().rename_axis("outcome").reset_index(name="tickets")
            oc["Type"] = np.where(oc["outcome"].eq("Fixed"), "Fixed by engineering",
                          np.where(oc["outcome"].isin(AVOIDABLE), "Avoidable return", "Other return"))
            fig = px.bar(oc, y="outcome", x="tickets", color="Type", orientation="h",
                         color_discrete_map={"Fixed by engineering": ACCENT, "Avoidable return": WARN, "Other return": MUTED},
                         title="What engineering did with escalations")
            fig.update_layout(height=380, margin=dict(t=45, b=65), yaxis_title=None,
                              yaxis=dict(autorange="reversed"), legend=dict(orientation="h", yanchor="top", y=-0.18, x=0))
            st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG)
        with c2:
            h = esc_closed.groupby("eng_handoffs").agg(days=("res_h", lambda s: s.median() / 24), tickets=("ticket_id", "size"),
                                                       csat=("csat_score", "mean")).reset_index()
            if not h.empty:
                fig = px.bar(h, x="eng_handoffs", y="days", text=h["days"].round(1),
                             title="Median days to close, by number of engineering handoffs", color_discrete_sequence=[INK])
                fig.update_layout(height=380, margin=dict(t=45, b=20), xaxis_title="Handoffs to engineering",
                                  yaxis_title="Days", xaxis=dict(dtick=1))
                st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG)
                st.caption("CSAT by handoffs: " + ", ".join(f"{int(r.eng_handoffs)} → {r.csat:.1f}" for r in h.itertuples() if pd.notna(r.csat)))
            else:
                st.info("No closed escalated tickets in this view.")

        ce = esc.groupby("category").agg(Escalations=("ticket_id", "size"), Avoidable=("avoidable", "mean"),
                                         Fixed=("fixed", "mean"))
        ce["Median days to close"] = esc_closed.groupby("category")["res_h"].median().div(24).round(1)
        ce[["Avoidable", "Fixed"]] = (ce[["Avoidable", "Fixed"]] * 100).round(0)
        st.markdown("**Where avoidable escalations come from (by category)**")
        st.dataframe(ce.sort_values("Escalations", ascending=False), use_container_width=True,
                     column_config={"Avoidable": st.column_config.NumberColumn(format="%d%%"),
                                    "Fixed": st.column_config.NumberColumn(format="%d%%")})

# ---------- tab 3 ----------
with tab3:
    team_reopen = closed["reopened"].mean()
    team_esc = f["escalated"].mean()
    g = f.groupby("assigned_agent")
    ag = pd.DataFrame({
        "Tickets": g.size(),
        "Escalation rate": g["escalated"].mean() * 100,
        "Avoidable of escalated": esc.groupby("assigned_agent")["avoidable"].mean() * 100,
        "Hours to first close (not escalated)": f[~f["escalated"]].groupby("assigned_agent")["first_h"].median(),
        "Reopen rate": closed.groupby("assigned_agent")["reopened"].mean() * 100,
        "CSAT": g["csat_score"].mean(),
        "Open now": g["is_open"].sum(),
    })

    def flag(r):
        out = []
        if r["Tickets"] >= 30 and pd.notna(r["Reopen rate"]) and r["Reopen rate"] > 2 * team_reopen * 100:
            out.append("Closing fast, reopening often")
        if r["Tickets"] >= 30 and r["Escalation rate"] > 1.5 * team_esc * 100:
            out.append("High escalation")
        return ", ".join(out)

    ag["Flag"] = ag.apply(flag, axis=1)
    st.dataframe(ag.sort_values("Tickets", ascending=False).round(2), use_container_width=True,
                 column_config={"Escalation rate": st.column_config.NumberColumn(format="%d%%"),
                                "Avoidable of escalated": st.column_config.NumberColumn(format="%d%%"),
                                "Reopen rate": st.column_config.NumberColumn(format="%d%%"),
                                "Hours to first close (not escalated)": st.column_config.NumberColumn(format="%.1f"),
                                "CSAT": st.column_config.NumberColumn(format="%.2f")})
    sc = ag.reset_index().dropna(subset=["Hours to first close (not escalated)", "Reopen rate"])
    fig = px.scatter(sc, x="Hours to first close (not escalated)", y="Reopen rate", size="Tickets", text="assigned_agent",
                     color="CSAT", color_continuous_scale=["#D9480F", "#E9ECF4", "#2F6FED"],
                     title="Speed versus quality: who closes fast and gets reopened")
    fig.update_traces(textposition="top center")
    fig.update_layout(height=420, margin=dict(t=45, b=20), yaxis_title="Reopen rate (%)")
    st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG)
    st.caption("Fast with a high reopen rate means tickets are being closed before they are fixed. "
               "Judge speed and reopen rate together. Small samples (under 30 tickets) are not flagged.")

# ---------- tab 4 ----------
with tab4:
    o = f[f["is_open"]].copy()
    if o.empty:
        st.success("No open tickets in this view.")
    else:
        c = st.columns(3)
        c[0].metric("With L1", int((o["status"] == "Open - with L1").sum()))
        c[1].metric("With engineering", int((o["status"] == "Open - with Engineering").sum()))
        c[2].metric("Oldest ticket", dur(o["age_h"].max()))
        sc1, sc2 = st.columns([1.2, 1.8])
        sort_mode = sc1.radio("Sort queue by", ["Priority + Tier + Age", "Oldest first"], horizontal=True)
        min_age = sc2.slider("Show tickets older than (hours)", 0, max(1, int(o["age_h"].max()) + 1), 0)
        o = o[o["age_h"] >= min_age].copy()
        if sort_mode == "Priority + Tier + Age":
            o["p_rank"] = o["priority"].map({"P1": 1, "P2": 2, "P3": 3, "P4": 4}).fillna(9)
            o["t_rank"] = o["client_tier"].map({"Enterprise": 1, "Mid-market": 2, "SMB": 3}).fillna(9)
            o = o.sort_values(["p_rank", "t_rank", "age_h"], ascending=[True, True, False])
        else:
            o = o.sort_values("age_h", ascending=False)
        o["Age (days)"] = (o["age_h"] / 24).round(1)
        o["Reopened"] = o["reopen_count"]
        show = o[["ticket_id", "client_name", "client_tier", "category", "priority", "status", "assigned_agent",
                  "eng_handoffs", "Reopened", "Age (days)", "description"]]
        st.dataframe(show, use_container_width=True, hide_index=True)
        st.download_button("Download this list (CSV)", show.to_csv(index=False), "open_tickets.csv", "text/csv")