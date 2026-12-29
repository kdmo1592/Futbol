"""
MÉTRICAS NUEVAS: xG ESTIMADO, PRIMERA PARTE Y VALOR FRENTE A BET365 POR LIGA
===========================================================================

1. xG ESTIMADO
   No hay una fuente gratuita y fiable de goles esperados (xG) para estas ligas. Se estima con
   lo que sí hay: tiros a puerta y resto de tiros. Los pesos se ajustan fuera de la prueba.
   NO es el xG de Opta: no sabe desde dónde se tiró ni si fue penalti.

2. PRIMERA PARTE
   Goles esperados de la 1ª parte = goles esperados del partido x parte que se marca antes del
   descanso en esa liga. Se mide contra decir siempre la frecuencia media.

3. BET365 POR LIGA
   Responde con datos a "¿son más flojas las cuotas de Bet365 en las ligas raras?":
     - margen: lo que se queda la casa;
     - la regla de la etiqueta naranja de la app (Bet365 paga un 2 % o más sobre la cuota justa
       del resto del mercado, con cuota de 4 como mucho): cuántas veces se da, qué beneficio
       habría dado y si batió la cuota de cierre.
   Con muchas ligas, alguna sale en positivo por pura suerte. Por eso se separan las temporadas
   antiguas de las recientes: solo cuenta lo que funciona en las dos.
"""

import numpy as np
import pandas as pd
from scipy.optimize import nnls

import estrategias as es
import modelo_mercado as mm

EV_MINIMO, CUOTA_MAXIMA = 0.02, 4.0
MIN_SENALES = 100                      # con menos, no se saca ninguna conclusión


# ============================================================
# 1. xG ESTIMADO
# ============================================================

def _lados(d):
    sot = np.r_[d["hst"], d["ast"]].astype(float)
    return np.column_stack([sot, np.r_[d["hs"], d["as_"]] - sot]), np.r_[d["gl"], d["gv"]].astype(float)


def xg_estimado(hist, temporadas_test):
    h = hist.dropna(subset=["hs", "as_", "hst", "ast"])
    h = h[(h["hs"] >= h["hst"]) & (h["as_"] >= h["ast"])]
    test = h["temporada"].isin(temporadas_test).to_numpy()
    if (~test).sum() < 1000 or test.sum() < 300:
        return None
    X, y = _lados(h[~test])
    b, _ = nnls(X, y)
    Xt, yt = _lados(h[test])
    ligas = {}
    recientes = h[h["temporada"].isin(sorted(h["temporada"].unique())[-3:])]
    for liga, g in recientes.groupby("liga"):
        Xl, yl = _lados(g)
        if len(g) >= 150:
            ligas[liga] = float(np.clip(yl.sum() / max((Xl @ b).sum(), 1e-9), 0.6, 1.6))
    return {"puerta": float(b[0]), "fuera": float(b[1]), "ligas": ligas, "n_test": int(test.sum()),
            "corr_xg": float(np.corrcoef(Xt @ b, yt)[0, 1]),
            "media_xg": float((Xt @ b).mean()), "media_goles": float(yt.mean())}


# ============================================================
# 2. PRIMERA PARTE
# ============================================================

def _reparto(h):
    tot = h["gl"].sum() + h["gv"].sum()
    return float((h["htgl"].sum() + h["htgv"].sum()) / tot) if tot else np.nan


def primera_parte(hist, v, temporadas_test):
    """v: variables con ape_l, ape_v (goles esperados según las cuotas del partido)."""
    h = hist.dropna(subset=["htgl", "htgv"])
    if len(h) < 1000:
        return None
    general = _reparto(h)
    rec = h[h["temporada"].isin(sorted(h["temporada"].unique())[-4:])]
    ligas = {}
    for liga, g in rec.groupby("liga"):
        if len(g) >= 200:                                  # con pocos partidos se acerca a la media general
            w = len(g) / (len(g) + 500)
            ligas[liga] = round(w * _reparto(g) + (1 - w) * general, 4)
    d = v.dropna(subset=["htgl", "htgv", "ape_l", "ape_v"])
    test = d["temporada"].isin(temporadas_test).to_numpy()
    tabla = []
    if test.sum() >= 300 and (~test).sum() >= 1000:
        r = _reparto(d[~test])
        ll, lv = d["ape_l"].to_numpy(float) * r, d["ape_v"].to_numpy(float) * r
        gl, gv, tot = d["htgl"].to_numpy(float), d["htgv"].to_numpy(float), ll + lv
        casos = [("Más de 0.5 en la 1ª parte", 1 - np.exp(-tot), gl + gv >= 1),
                 ("Más de 1.5 en la 1ª parte", 1 - np.exp(-tot) * (1 + tot), gl + gv >= 2),
                 ("Ambos marcan en la 1ª parte", (1 - np.exp(-ll)) * (1 - np.exp(-lv)), (gl > 0) & (gv > 0))]
        for nombre, p, y in casos:
            y = y.astype(float)
            cte = es._ll(np.full(test.sum(), y[~test].mean()), y[test]).mean()
            tabla.append({"mercado": nombre, "n": int(test.sum()), "dijo": float(p[test].mean()),
                          "paso": float(y[test].mean()), "mejora": float(1 - es._ll(p[test], y[test]).mean() / cte)})
    return {"general": round(general, 4), "ligas": ligas, "tabla": tabla}


# ============================================================
# 3. BET365 POR LIGA
# ============================================================

MERCADOS = (("1X2", 3, "b365", ("ps", "avg"), "b365c", ("psc", "cierre"), "y"),
            ("Más/Menos 2.5", 2, "b365ou", ("psou", "avgou"), "b365cou", ("pscou", "cierreou"), "y_ou"))


def _senales(h):
    """Todas las selecciones con cuota de Bet365 y precio justo del resto del mercado."""
    trozos = []
    for mercado, K, b3, refs, b3c, cierres, y in MERCADOS:
        O, P = mm.cuotas(h, b3, K), mm.preferir(*[mm.justas(mm.cuotas(h, g, K)) for g in refs])
        Oc, Pc = mm.cuotas(h, b3c, K), mm.preferir(*[mm.justas(mm.cuotas(h, g, K)) for g in cierres])
        # en las ligas "extra" solo hay cuotas de cierre: se usan esas, y entonces no se puede medir si batió el cierre
        previa = np.isfinite(O).all(1) & np.isfinite(P).all(1)
        solo_cierre = ~previa & np.isfinite(Oc).all(1) & np.isfinite(Pc).all(1)
        O, P = np.where(solo_cierre[:, None], Oc, O), np.where(solo_cierre[:, None], Pc, P)
        ok = previa | solo_cierre
        margen, res = (1 / O).sum(1) - 1, h[y].to_numpy(int)
        for k in range(K):
            trozos.append(pd.DataFrame({
                "liga": h["liga"].to_numpy(), "temporada": h["temporada"].to_numpy(), "mercado": mercado, "sel": k,
                "cuota": O[:, k], "ev": P[:, k] * O[:, k] - 1, "margen": margen,
                "gana": np.where(res == k, O[:, k] - 1, -1.0),
                "clv": np.where(previa, O[:, k] * Pc[:, k] - 1, np.nan)})[ok])
    return pd.concat(trozos, ignore_index=True)


def _medir(s):
    n = len(s)
    if n < 2:
        return {"n": n, "roi": None, "ic_lo": None, "ic_hi": None, "clv": None}
    m, se = float(s["gana"].mean()), float(s["gana"].std(ddof=1) / np.sqrt(n))
    return {"n": n, "roi": m, "ic_lo": m - 1.96 * se, "ic_hi": m + 1.96 * se,
            "clv": float(s["clv"].mean()) if s["clv"].notna().any() else None}


def _veredicto(antes, ahora):
    if antes["n"] < MIN_SENALES or ahora["n"] < MIN_SENALES:
        return "pocos casos"
    if antes["ic_lo"] > 0 and ahora["ic_lo"] > 0:
        return "prometedora"
    if antes["roi"] > 0 and ahora["roi"] > 0:
        return "positiva, puede ser suerte"
    return "pierde" if antes["roi"] <= 0 and ahora["roi"] <= 0 else "inestable"


def bet365_por_liga(hist, temporadas_test):
    s = _senales(hist)
    if s.empty:
        return None
    s["test"] = s["temporada"].isin(temporadas_test)
    elegidas = s[(s["ev"] >= EV_MINIMO) & (s["cuota"] <= CUOTA_MAXIMA)]
    filas = []
    for liga, g in s.groupby("liga"):
        e = elegidas[elegidas["liga"] == liga]
        antes, ahora = _medir(e[~e["test"]]), _medir(e[e["test"]])
        uno = g[g["test"] & (g["sel"] == 0)]                # una fila por partido y mercado
        m1, m2 = uno.loc[uno["mercado"] == "1X2", "margen"], uno.loc[uno["mercado"] != "1X2", "margen"]
        filas.append({"liga": liga, "partidos": int(len(m1)), "margen_1x2": float(m1.mean()) if len(m1) else None,
                      "margen_ou": float(m2.mean()) if len(m2) else None,
                      "antes": antes, "ahora": ahora, "veredicto": _veredicto(antes, ahora)})
    return {"ev_minimo": EV_MINIMO, "cuota_maxima": CUOTA_MAXIMA, "test": list(temporadas_test), "ligas": filas,
            "regla": {"antes": _medir(elegidas[~elegidas["test"]]), "ahora": _medir(elegidas[elegidas["test"]])},
            "ciegas": {"antes": _medir(s[~s["test"]]), "ahora": _medir(s[s["test"]])}}
