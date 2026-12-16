
"""Core calculations for a simple depletion-drive gas reservoir (numpy only, fast)."""
import numpy as np
import pandas as pd

# name: (MW g/mol, Tc K, Pc bar, LHV kWh/Nm3, mol H2O formed per mol)
COMPONENTS = {
    "Methane (C1)":   (16.043, 190.6, 46.0, 9.94, 2),
    "Ethane (C2)":    (30.070, 305.4, 48.8, 17.4, 3),
    "Propane (C3)":   (44.097, 369.8, 42.5, 24.9, 4),
    "i-Butane (iC4)": (58.123, 408.1, 36.5, 32.3, 5),
    "n-Butane (nC4)": (58.123, 425.2, 38.0, 32.3, 5),
    "i-Pentane (iC5)":(72.150, 460.4, 33.8, 39.7, 6),
    "n-Pentane (nC5)":(72.150, 469.7, 33.7, 39.7, 6),
    "C6+ (as hexane)":(86.180, 507.6, 30.3, 47.0, 7),
    "Nitrogen (N2)":  (28.014, 126.2, 33.9, 0.0, 0),
    "CO2":            (44.010, 304.2, 73.8, 0.0, 0),
    "H2S":            (34.080, 373.5, 89.6, 6.4, 1),
}
LATENT = 0.545  # kWh per Nm3 per mol of water formed (HHV - LHV)
M_AIR = 28.964

def gas_properties(mole_fractions: dict):
    names = list(COMPONENTS)
    y = np.array([max(float(mole_fractions.get(n, 0.0)), 0.0) for n in names])
    if y.sum() <= 0:
        raise ValueError("Composition is empty")
    y = y / y.sum()
    P = np.array([COMPONENTS[n] for n in names])
    mw = float(y @ P[:, 0]); sg = mw / M_AIR
    tpc = float(y @ P[:, 1]); ppc = float(y @ P[:, 2])
    yco2 = y[names.index("CO2")]; yh2s = y[names.index("H2S")]
    a = yco2 + yh2s; b = yh2s
    eps = 120 * (a ** 0.9 - a ** 1.6) + 15 * (b ** 0.5 - b ** 4)   # Wichert-Aziz
    tpc_c = tpc - eps
    ppc_c = ppc * tpc_c / (tpc + b * (1 - b) * eps) if (tpc + b * (1 - b) * eps) else ppc
    lhv = float(y @ P[:, 3]); hhv = lhv + LATENT * float(y @ P[:, 4])
    return dict(mw=mw, sg=sg, tpc=tpc_c, ppc=ppc_c, tpc_raw=tpc, ppc_raw=ppc, lhv=lhv, hhv=hhv, y_norm=dict(zip(names, y)))

def z_dak(p_bar, t_k, tpc, ppc):
    """Dranchuk-Abou-Kassem Z-factor, vectorised Newton solver."""
    p = np.maximum(np.atleast_1d(np.asarray(p_bar, float)), 0.05)
    ppr = p / ppc; tr = t_k / tpc
    A = [0.3265, -1.0700, -0.5339, 0.01569, -0.05165, 0.5475, -0.7361, 0.1844, 0.1056, 0.6134, 0.7210]
    c1 = A[0] + A[1] / tr + A[2] / tr**3 + A[3] / tr**4 + A[4] / tr**5
    c2 = A[5] + A[6] / tr + A[7] / tr**2
    c3 = A[8] * (A[6] / tr + A[7] / tr**2)
    def zf(r):
        return 1 + c1 * r + c2 * r**2 - c3 * r**5 + A[9] * (1 + A[10] * r**2) * (r**2 / tr**3) * np.exp(-A[10] * r**2)
    lo = np.full_like(ppr, 1e-6); hi = np.full_like(ppr, 3.0)
    for _ in range(50):   # bisection: robust for any pressure
        mid = 0.5 * (lo + hi)
        f = zf(mid) - 0.27 * ppr / (mid * tr)
        pos = f > 0
        hi = np.where(pos, mid, hi); lo = np.where(pos, lo, mid)
    r = 0.5 * (lo + hi)
    return 0.27 * ppr / (r * tr)

def pz_table(t_k, tpc, ppc, pmax=1000.0, n=800):
    pg = np.linspace(1.0, pmax, n)
    return pg, pg / z_dak(pg, t_k, tpc, ppc)

def p_from_pz(pz, grid):
    pg, pzg = grid
    return np.interp(pz, pzg, pg)

def fit_pz(gp, pz):
    """P/Z = b + m*Gp -> G = -b/m. returns b, m, G"""
    m, b = np.polyfit(gp, pz, 1)
    return b, m, (-b / m if m < 0 else np.nan)

def bootstrap_G(gp, pz, n=400, seed=1):
    rng = np.random.default_rng(seed); out = []
    k = len(gp)
    for _ in range(n):
        i = rng.integers(0, k, k)
        if len(np.unique(gp[i])) < 2: continue
        m, b = np.polyfit(gp[i], pz[i], 1)
        if m < 0 and b > 0: out.append(-b / m)
    return np.array(out)

def econ_limit(hhv, price, var_opex, fixed_opex, fuel_frac=0.0):
    """returns net margin M EUR/MNm3 and Q limit MNm3/d"""
    margin = (1 - fuel_frac) * (hhv / 1000.0 * price - var_opex)
    q = fixed_opex / margin / 365.25 if margin > 0 else np.inf
    return margin, q

def forecast(G, b, gp0, wells, grid, start_year, qcap=None, uptime=1.0, qecon=0.0,
             margin=0.0, fixed_opex=0.0, disc=0.08, max_years=60, dt_days=365.25 / 12):
    """wells: list of dict(p=array, q=array [MNm3/d], pab=float, start=float years). G, gp0 in GNm3."""
    rows = []; gp = gp0; t = 0.0; df_ = (1 + disc) ** (-dt_days / 365.25)
    disc_f = 1.0; npv = 0.0; max_start = max([w["start"] for w in wells] + [0])
    nstep = int(max_years * 365.25 / dt_days)
    for _ in range(nstep):
        pz = b * (1 - gp / G)
        if pz <= grid[1][0] or gp >= G * 0.9995: break
        p = float(p_from_pz(pz, grid))
        qs = []
        for w in wells:
            on = (t >= w["start"]) and (p > w["pab"])
            qs.append(float(np.interp(p, w["p"], w["q"])) * uptime if on else 0.0)
        q = sum(qs)
        if qcap: 
            if q > qcap: qs = [x * qcap / q for x in qs]; q = qcap
        if q <= 0 and t >= max_start: break
        if q < qecon and t >= max_start: break
        dg = min(q * dt_days / 1000.0, G * 0.9995 - gp)
        cash = (dg * 1000.0) * margin - fixed_opex * dt_days / 365.25
        disc_f *= df_; npv += cash * disc_f
        rows.append((start_year + t, p, pz, q, gp, qs, npv))
        gp += dg; t += dt_days / 365.25
    if not rows:
        return pd.DataFrame(columns=["Year", "P (bara)", "P/Z", "Rate (MNm3/d)", "Gp start (GNm3)", "Cum Gp (GNm3)", "NPV (M EUR)"]), gp
    df = pd.DataFrame({"Year": [r[0] for r in rows], "P (bara)": [r[1] for r in rows], "P/Z": [r[2] for r in rows],
                       "Rate (MNm3/d)": [r[3] for r in rows], "Gp start (GNm3)": [r[4] for r in rows],
                       "NPV (M EUR)": [r[6] for r in rows]})
    for i in range(len(wells)): df[f"Well {i+1}"] = [r[5][i] for r in rows]
    df["Cum Gp (GNm3)"] = df["Gp start (GNm3)"] + df["Rate (MNm3/d)"] * dt_days / 1000.0
    return df, gp

def annualise(df):
    if df.empty: return df
    d = df.copy(); d["Y"] = np.floor(d["Year"]).astype(int)
    out = d.groupby("Y").agg(**{"Rate (MNm3/d)": ("Rate (MNm3/d)", "mean"), "P (bara)": ("P (bara)", "last"),
                                "Cum Gp (GNm3)": ("Cum Gp (GNm3)", "last")})
    out["Annual gas (MNm3)"] = out["Rate (MNm3/d)"] * 365.25
    return out.reset_index().rename(columns={"Y": "Year"})
