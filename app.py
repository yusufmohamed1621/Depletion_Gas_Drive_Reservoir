import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import gas_engine as ge

st.set_page_config(page_title="Gas Depletion Calculator", layout="wide")
st.title("Gas depletion-drive calculator")
st.caption("Z-factor, LHV/HHV, P/Z material balance, well-by-well forecast, economic limit, reserves and contingent resources. "
           "Volumes in standard m3 (0 degC, 1 atm); pressures in bara.")

COMP_DEFAULT = pd.DataFrame({
    "Component": list(ge.COMPONENTS),
    "Mole %": [86.89, 5.35, 1.14, 0.16, 0.20, 0.08, 0.07, 0.83, 3.69, 1.59, 0.0]})

HIST_DEFAULT = pd.DataFrame({
    "Year": list(range(2005, 2016)),
    "Annual gas (MNm3)": [300, 420, 520, 480, 450, 420, 390, 360, 340, 320, 300],
    "Pressure (bara)": [296, 264, 256, 237, 222, 210, 194, 187, 176, 174, 160],
    "Use in fit": [True] * 11})

WELL_DEFAULTS = [([30, 100, 200, 300], [0.05, 0.20, 0.40, 0.55]),
                 ([30, 100, 200, 300], [0.04, 0.17, 0.35, 0.50]),
                 ([30, 100, 200, 300], [0.03, 0.13, 0.27, 0.40])]


# ================================================================ cached calculations
# Each function depends only on its arguments, so a change elsewhere on the page returns instantly.

@st.cache_data(show_spinner=False)
def get_grid(t_k, tpc, ppc):
    return ge.pz_table(t_k, tpc, ppc, pmax=1000.0, n=800)


@st.cache_data(show_spinner=False)
def material_balance(hist_in, gp_init, t_k, tpc, ppc, g_override, n_boot):
    """P/Z regression, IGIP base and P90/P10. Returns a dict; 'error' is set when the data cannot be fitted."""
    hist = hist_in.dropna(subset=["Year", "Annual gas (MNm3)"]).sort_values("Year").reset_index(drop=True)
    if hist.empty:
        return {"error": "Add at least one production row."}
    hist["Gp (GNm3)"] = gp_init + hist["Annual gas (MNm3)"].cumsum() / 1000.0
    has_p = hist["Pressure (bara)"].notna()
    hist["Z"] = np.nan
    if has_p.any():
        hist.loc[has_p, "Z"] = ge.z_dak(hist.loc[has_p, "Pressure (bara)"].values, t_k, tpc, ppc)
    hist["P/Z"] = hist["Pressure (bara)"] / hist["Z"]
    fit = hist[has_p & hist["Use in fit"].fillna(False).astype(bool)]
    if len(fit) < 3:
        return {"error": "At least 3 pressure points are needed for the P/Z regression."}

    gp_now = float(hist["Gp (GNm3)"].iloc[-1])
    last_year = int(hist["Year"].iloc[-1])
    b0, m0, G_reg = ge.fit_pz(fit["Gp (GNm3)"].values, fit["P/Z"].values)
    if not np.isfinite(G_reg) or G_reg <= gp_now:
        return {"error": "P/Z does not decline with production (or IGIP < produced gas). Check the data."}

    use_override = g_override > gp_now
    G_base = g_override if use_override else G_reg
    pz_now = b0 + m0 * gp_now
    b_base = pz_now / (1 - gp_now / G_base) if use_override else b0

    boots = ge.bootstrap_G(fit["Gp (GNm3)"].values, fit["P/Z"].values, n=n_boot)
    if len(boots) >= 20:
        G_lo, G_hi = float(np.percentile(boots, 10)), float(np.percentile(boots, 90))
    else:
        G_lo = G_hi = G_base

    return dict(error=None, hist=hist, fit=fit, gp_now=gp_now, last_year=last_year,
                G_base=G_base, G_lo=G_lo, G_hi=G_hi, b_base=b_base, pz_now=pz_now)


@st.cache_data(show_spinner=False)
def cached_forecast(G, b, gp0, wells, grid_key, start_year, qcap, uptime, qecon, margin, fixed_opex, disc, max_years):
    grid = get_grid(*grid_key)
    return ge.forecast(G, b, gp0, wells, grid, start_year, qcap=qcap or None, uptime=uptime,
                       qecon=qecon, margin=margin, fixed_opex=fixed_opex, disc=disc, max_years=max_years)


# ================================================================ sidebar (scalar inputs)
with st.sidebar:
    st.header("General")
    t_c = st.number_input("Reservoir temperature (degC)", 20.0, 250.0, 120.0, 1.0)
    uptime = st.slider("Uptime / availability", 0.5, 1.0, 0.95, 0.01)
    qcap = st.number_input("Facility rate cap (MNm3/d, 0 = none)", 0.0, 100.0, 0.0, 0.1)
    max_years = st.number_input("Max forecast length (years)", 5, 100, 60, 5)
    st.header("Economics")
    price = st.number_input("Gas price (EUR/MWh, HHV basis)", 0.0, 200.0, 15.0, 0.5)
    var_opex = st.number_input("Variable OPEX (EUR/Nm3)", 0.0, 1.0, 0.012, 0.001, format="%.4f")
    fixed_opex = st.number_input("Fixed OPEX (M EUR/yr)", 0.0, 500.0, 4.5, 0.1)
    fuel = st.number_input("Fuel/shrinkage (% of gas)", 0.0, 30.0, 0.0, 0.1) / 100
    disc = st.number_input("Discount rate (%)", 0.0, 30.0, 8.0, 0.5) / 100
    st.header("IGIP method")
    g_override = st.number_input("Manual IGIP (GNm3, 0 = use P/Z regression)", 0.0, 1000.0, 0.0, 0.1)
    n_boot = st.slider("Bootstrap samples for IGIP range", 50, 500, 100, 50)

t_k = t_c + 273.15

tab1, tab2, tab3, tab4 = st.tabs(["1. Gas & Z-factor", "2. History & material balance", "3. Wells", "4. Results"])

# ================================================================ tab 1: gas composition
with tab1:
    st.write("Enter the gas composition (mole %). It is normalised to 100%.")
    comp_df = st.data_editor(COMP_DEFAULT, hide_index=True, disabled=["Component"], key="comp", use_container_width=True)
    try:
        props = ge.gas_properties(dict(zip(comp_df["Component"], comp_df["Mole %"].fillna(0.0))))
    except ValueError as e:
        st.error(str(e))
        props = None

    if props is not None:
        c = st.columns(6)
        c[0].metric("Molecular weight", f"{props['mw']:.2f}")
        c[1].metric("Gas gravity (air=1)", f"{props['sg']:.3f}")
        c[2].metric("Tpc (K, corrected)", f"{props['tpc']:.1f}")
        c[3].metric("Ppc (bar, corrected)", f"{props['ppc']:.1f}")
        c[4].metric("LHV (kWh/Nm3)", f"{props['lhv']:.2f}")
        c[5].metric("HHV (kWh/Nm3)", f"{props['hhv']:.2f}")
        st.caption("Pseudo-criticals by Kay's rule with the Wichert-Aziz sour-gas correction; Z by Dranchuk-Abou-Kassem. "
                   "Heating values at 0 degC from component tables; HHV = LHV + latent heat of the water formed.")
        pp = np.linspace(1, 500, 100)
        fig = go.Figure(go.Scatter(x=pp, y=ge.z_dak(pp, t_k, props["tpc"], props["ppc"]), mode="lines"))
        fig.update_layout(title=f"Z-factor at {t_c:.0f} degC", xaxis_title="Pressure (bara)", yaxis_title="Z",
                          height=330, margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

# ================================================================ tab 2: history and material balance
with tab2:
    st.write("Enter annual production and the reservoir pressure at the end of each year (leave pressure blank if not measured). "
             "Untick *Use in fit* to exclude an outlier.")
    gp_init = st.number_input("Cumulative production before the first row (GNm3)", 0.0, 1000.0, 0.0, 0.1)
    hist_in = st.data_editor(HIST_DEFAULT, hide_index=True, num_rows="dynamic", key="hist", use_container_width=True)

mb = None
if props is not None:
    mb = material_balance(hist_in, gp_init, t_k, props["tpc"], props["ppc"], g_override, n_boot)

with tab2:
    if mb is None:
        st.warning("Fix the gas composition in tab 1 first.")
    elif mb["error"]:
        st.warning(mb["error"])
    else:
        hist, fit = mb["hist"], mb["fit"]
        c = st.columns(4)
        c[0].metric("IGIP - base (GNm3)", f"{mb['G_base']:.2f}")
        c[1].metric("IGIP P90 / P10 (GNm3)", f"{mb['G_lo']:.2f} / {mb['G_hi']:.2f}")
        c[2].metric("Initial pressure from fit (bara)", f"{float(ge.p_from_pz(mb['b_base'], get_grid(t_k, props['tpc'], props['ppc']))):.0f}")
        c[3].metric(f"Produced to end-{mb['last_year']} (GNm3)", f"{mb['gp_now']:.2f}")
        fig = go.Figure()
        fig.add_scatter(x=hist["Gp (GNm3)"], y=hist["P/Z"], mode="markers", name="Data", marker=dict(size=9))
        fig.add_scatter(x=fit["Gp (GNm3)"], y=fit["P/Z"], mode="markers", name="Used in fit",
                        marker=dict(size=9, symbol="x", color="black"))
        fig.add_scatter(x=np.array([0.0, mb["G_base"]]), y=np.array([mb["b_base"], 0.0]), mode="lines",
                        name="P/Z line (base)", line=dict(dash="dash"))
        fig.update_layout(title="P/Z vs cumulative gas", xaxis_title="Gp (GNm3)", yaxis_title="P/Z (bara)",
                          height=400, margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(hist.round(3), hide_index=True, use_container_width=True)

# ================================================================ tab 3: wells
with tab3:
    n_wells = int(st.number_input("Number of wells", 1, 20, 3, 1))
    st.write("For each well enter rate against **reservoir pressure** (from the well tests / IPR runs), the abandonment pressure "
             "and the start time. The table should extend down to the abandonment pressure.")
    well_inputs = []
    cols = st.columns(min(n_wells, 3))
    for i in range(n_wells):
        dp, dq = WELL_DEFAULTS[min(i, len(WELL_DEFAULTS) - 1)]
        with cols[i % len(cols)]:
            with st.expander(f"Well {i+1}", expanded=True):
                pab = st.number_input("Abandonment pressure (bara)", 1.0, 500.0, float(30 + 5 * i), 1.0, key=f"pab{i}")
                start = st.number_input("On-stream (years after evaluation date)", 0.0, 50.0, 0.0, 0.5, key=f"st{i}")
                tab = st.data_editor(pd.DataFrame({"P (bara)": dp, "q (MNm3/d)": dq}), hide_index=True, num_rows="dynamic",
                                     key=f"qp{i}", use_container_width=True)
                tab = tab.dropna().sort_values("P (bara)")
                if len(tab) >= 2:
                    well_inputs.append(dict(p=tab["P (bara)"].values.astype(float), q=tab["q (MNm3/d)"].values.astype(float),
                                            pab=float(pab), start=float(start)))
                else:
                    st.warning("Need at least 2 points.")

# ================================================================ tab 4: forecast and results
with tab4:
    if mb is None or mb["error"]:
        st.warning("Fix the material balance in tab 2 first.")
    elif not well_inputs:
        st.warning("Define at least one well in tab 3.")
    else:
        margin, q_lim = ge.econ_limit(props["hhv"], price, var_opex, fixed_opex, fuel)
        c = st.columns(3)
        c[0].metric("Net margin (M EUR per MNm3)", f"{margin:.4f}")
        c[1].metric("Economic limit rate (MNm3/d)", f"{q_lim:.3f}" if np.isfinite(q_lim) else "not economic")
        c[2].metric("Economic limit (MNm3/yr)", f"{q_lim*365.25:.1f}" if np.isfinite(q_lim) else "-")
        st.caption("Economic limit rate = fixed OPEX / net margin per unit gas, where margin = (1 - fuel) x (HHV/1000 x price - variable OPEX). "
                   "The forecast stops when the field rate falls below it (after all wells have started).")

        if not np.isfinite(q_lim):
            st.error("Margin is zero or negative: the field is not economic at this price/OPEX.")
        else:
            grid_key = (float(t_k), float(props["tpc"]), float(props["ppc"]))
            gp_now, last_year = mb["gp_now"], mb["last_year"]
            scen = {"Low (IGIP P90)": mb["G_lo"], "Base": mb["G_base"], "High (IGIP P10)": mb["G_hi"]}
            results, tables = [], {}
            for name, G in scen.items():
                b = mb["b_base"] if name == "Base" else mb["pz_now"] / (1 - gp_now / G)
                common = dict(wells=well_inputs, grid_key=grid_key, start_year=last_year + 1, qcap=qcap, uptime=uptime,
                              margin=margin, fixed_opex=fixed_opex, disc=disc, max_years=int(max_years))
                df_e, gp_e = cached_forecast(G, b, gp_now, qecon=q_lim, **common)
                _, gp_t = cached_forecast(G, b, gp_now, qecon=0.0, **common)
                tables[name] = df_e
                eol = float(df_e["Year"].iloc[-1] + 1 / 12) if len(df_e) else float(last_year + 1)
                results.append({"Case": name, "IGIP (GNm3)": G, "Produced to date (GNm3)": gp_now,
                                "Reserves (GNm3)": gp_e - gp_now, "EUR (GNm3)": gp_e,
                                "Recovery factor (EUR/IGIP)": gp_e / G,
                                "Contingent resources (GNm3)": gp_t - gp_e,
                                "Technical EUR (GNm3)": gp_t, "Technical RF": gp_t / G,
                                "Unrecoverable (GNm3)": G - gp_t, "End of life (year)": eol,
                                "NPV of forecast (M EUR)": float(df_e["NPV (M EUR)"].iloc[-1]) if len(df_e) else 0.0})
            res = pd.DataFrame(results).set_index("Case")
            base = res.loc["Base"]

            c = st.columns(5)
            c[0].metric("IGIP (GNm3)", f"{base['IGIP (GNm3)']:.2f}")
            c[1].metric("Reserves (GNm3)", f"{base['Reserves (GNm3)']:.2f}")
            c[2].metric("EUR (GNm3)", f"{base['EUR (GNm3)']:.2f}")
            c[3].metric("Recovery factor", f"{base['Recovery factor (EUR/IGIP)']*100:.1f}%")
            c[4].metric("End of life", f"{base['End of life (year)']:.1f}")
            st.dataframe(res.T.round(3), use_container_width=True)
            st.caption("Reserves = gas still to be produced to the economic limit. Contingent resources = technically recoverable gas "
                       "(down to the well abandonment pressures) that lies below the economic limit. Unrecoverable = IGIP minus technical EUR.")

            colors = {"Low (IGIP P90)": "#d62728", "Base": "#1f77b4", "High (IGIP P10)": "#2ca02c"}
            f1 = go.Figure()
            for n, d in tables.items():
                if len(d): f1.add_scatter(x=d["Year"], y=d["Rate (MNm3/d)"], name=n, line=dict(color=colors[n]))
            f1.add_hline(y=q_lim, line_dash="dot", annotation_text="economic limit")
            f1.update_layout(title="Production forecast", xaxis_title="Year", yaxis_title="Rate (MNm3/d)", height=360, margin=dict(t=40, b=10))
            f2 = go.Figure()
            for n, d in tables.items():
                if len(d): f2.add_scatter(x=d["Year"], y=d["Cum Gp (GNm3)"], name=n, line=dict(color=colors[n]))
            f2.update_layout(title="Cumulative production", xaxis_title="Year", yaxis_title="Gp (GNm3)", height=360, margin=dict(t=40, b=10))
            a, bcol = st.columns(2)
            a.plotly_chart(f1, use_container_width=True); bcol.plotly_chart(f2, use_container_width=True)

            f3 = go.Figure()
            for lab, val, col in [("Produced", base["Produced to date (GNm3)"], "#7f7f7f"), ("Reserves", base["Reserves (GNm3)"], "#2ca02c"),
                                  ("Contingent", base["Contingent resources (GNm3)"], "#ff7f0e"),
                                  ("Unrecoverable", base["Unrecoverable (GNm3)"], "#d3d3d3")]:
                f3.add_bar(x=["Base case"], y=[val], name=lab, marker_color=col)
            f3.update_layout(barmode="stack", title="Where the IGIP goes (base case)", yaxis_title="GNm3", height=360, margin=dict(t=40, b=10))
            d = tables["Base"]
            f4 = go.Figure()
            if len(d):
                for col in [c_ for c_ in d.columns if c_.startswith("Well ")]:
                    f4.add_scatter(x=d["Year"], y=d[col], name=col, stackgroup="one")
            f4.update_layout(title="Rate by well (base case)", xaxis_title="Year", yaxis_title="MNm3/d", height=360, margin=dict(t=40, b=10))
            a, bcol = st.columns(2)
            a.plotly_chart(f3, use_container_width=True); bcol.plotly_chart(f4, use_container_width=True)

            st.subheader("Annual forecast (base case)")
            st.dataframe(ge.annualise(tables["Base"]).round(2), hide_index=True, use_container_width=True)
            st.download_button("Download base-case monthly forecast (CSV)", tables["Base"].to_csv(index=False).encode(),
                               "forecast_base.csv", "text/csv")
            st.download_button("Download summary (CSV)", res.T.to_csv().encode(), "summary.csv", "text/csv")
