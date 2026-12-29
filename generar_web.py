"""
GENERADOR DE DATOS PARA LA APP WEB
==================================

Lo ejecuta el robot de GitHub (GitHub Actions) automáticamente cada día.
No hace falta que lo ejecutes tú.

Qué hace:
  1. Descarga resultados y cuotas de football-data.co.uk
     (las grandes ligas, sus segundas divisiones y las ligas menos seguidas de LIGAS y LIGAS_EXTRA).
  2. Descarga los próximos partidos con sus cuotas.
  3. Calcula las fuerzas de cada equipo (goles, rating de mercado, córners y tarjetas)
     y entrena el modelo de mercado.
  4. Mide cada modelo en temporadas que no ha visto (pestaña Fiable), hace el backtest
     de la regla de "Ambos marcan", mide los mercados derivados de las cuotas del propio
     partido y comprueba si la forma, el descanso o los tiros añaden algo.
  5. Pide a The Odds API las cuotas de Ambos marcan que football-data no tiene
     (solo si hay clave: secreto ODDSPAPI_KEY) y las archiva con su resultado.
  6. Estima el xG con los tiros, los mercados de la 1ª parte y mide a Bet365 liga por liga.
  7. Escribe data.json (lo común) y partidos/<LIGA>.json (los partidos de cada liga, que la
     app solo descarga cuando hacen falta).
"""

import io
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

import cuotas_api as ca
import estrategias as es
import modelo_mercado as mm
import motor_futbol as mf
import valor

# ---------------------------------------------------------------- configuración
VIDA_MEDIA, K_PRIOR, RHO = 365.0, 3.0, -0.10          # modelo de goles
TEMPORADAS_PARTIDOS = 3                                # temporadas que viajan a la app (forma, cara a cara)
TEMPORADAS_ARBITROS = 3                                # temporadas para la media de tarjetas de cada árbitro

# Ligas "extra" de football-data (formato distinto: un archivo con todas las temporadas).
# Solo existen primeras divisiones, con resultados y cuotas pero sin tiros, córners ni tarjetas.
# Para quitar una liga, borra su línea. Para añadir otra: código del archivo, nombre y país.
LIGAS_EXTRA = {
    "SWE": ("Allsvenskan (Suecia)", "Sweden"),
    "NOR": ("Eliteserien (Noruega)", "Norway"),
    "DNK": ("Superliga (Dinamarca)", "Denmark"),
    "FIN": ("Veikkausliiga (Finlandia)", "Finland"),
    "IRL": ("Premier Division (Irlanda)", "Ireland"),
    "POL": ("Ekstraklasa (Polonia)", "Poland"),
    "ROU": ("Superliga (Rumanía)", "Romania"),
    "AUT": ("Bundesliga (Austria)", "Austria"),
    "SWZ": ("Super League (Suiza)", "Switzerland"),
}
FUERZAS = {"cor": "corners", "tar": "tarjetas", "pue": "puerta", "tir": "tiros", "fal": "faltas"}
# football-data publica las horas en hora británica; la app las enseña en hora española
ZONA_DATOS, ZONA_APP = ZoneInfo("Europe/London"), ZoneInfo("Europe/Madrid")
URL_EXTRA = "https://www.football-data.co.uk/new/{cod}.csv"
URL_FIXTURES_EXTRA = "https://www.football-data.co.uk/new_league_fixtures.csv"

SALIDA = Path(__file__).resolve().parent / "data.json"
CARPETA_PARTIDOS = "partidos"                          # junto a data.json: un archivo por liga
AQUI = Path(__file__).resolve().parent
ESTADO_CUOTAS = AQUI / "cuotas_btts.json"              # cuotas ya pedidas (para no pagarlas dos veces)
HISTORICO_BTTS = AQUI / "historico_btts.json"          # cuotas + resultado, para medir la regla de verdad


def aviso(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------- ligas extra
def temporada_codigo(valor):
    """'2025' -> '2526' (año natural) · '2012/2013' -> '1213'."""
    s = str(valor).strip()
    if "/" in s:
        a, b = s.split("/")[:2]
        return f"{int(a) % 100:02d}{int(b) % 100:02d}"
    y = int(float(s))
    return f"{y % 100:02d}{(y + 1) % 100:02d}"


def cargar_extra(descargador, cod):
    """Convierte el formato de las ligas extra al formato de las ligas principales."""
    raw = descargador(URL_EXTRA.format(cod=cod))
    ren = {"Home": "HomeTeam", "Away": "AwayTeam", "HG": "FTHG", "AG": "FTAG", "Res": "FTR"}
    faltan = [c for c in ("Season", "Date", "Home", "Away", "HG", "AG", "Res") if c not in raw.columns]
    if faltan:
        raise ValueError(f"formato inesperado, faltan columnas {faltan}")
    df = raw.rename(columns=ren).copy()
    df["temporada"] = df["Season"].map(temporada_codigo)
    df = df[df["temporada"] >= mf.TEMPORADAS[0]].copy()      # las de año natural van medio año por delante
    df["liga"] = cod
    return df


def cargar_fixtures_extra(descargador):
    raw = descargador(URL_FIXTURES_EXTRA)
    pais_a_cod = {pais: cod for cod, (_, pais) in LIGAS_EXTRA.items()}
    if "Country" not in raw.columns:
        raise ValueError("formato inesperado (sin columna Country)")
    df = raw[raw["Country"].isin(pais_a_cod)].copy()
    if df.empty:
        return pd.DataFrame()
    df["Div"] = df["Country"].map(pais_a_cod)
    df = df.rename(columns={"Home": "HomeTeam", "Away": "AwayTeam"})
    return mf.normalizar_fixtures(df)


# ---------------------------------------------------------------- carga
def cargar_todo(descargador=mf.descargar_csv):
    for cod, (nombre, _) in LIGAS_EXTRA.items():
        mf.LIGAS[cod] = nombre
    trozos, errores = [], []
    for liga in [c for c in mf.LIGAS if c not in LIGAS_EXTRA]:
        for t in mf.TEMPORADAS:
            try:
                raw = descargador(mf.URL_HISTORICO.format(t=t, liga=liga))
                if "HomeTeam" not in raw.columns:
                    errores.append(f"{liga} {t}: sin columna HomeTeam")
                    continue
                raw = raw.copy()
                raw["liga"], raw["temporada"] = liga, t
                trozos.append(raw)
            except Exception as e:                      # noqa: BLE001
                errores.append(f"{liga} {t}: {e}")
    for cod in LIGAS_EXTRA:
        try:
            trozos.append(cargar_extra(descargador, cod))
        except Exception as e:                          # noqa: BLE001
            errores.append(f"{cod}: {e}")
    if not trozos:
        raise RuntimeError("No se pudo descargar ningún histórico.")
    hist = mf.normalizar_historico(pd.concat(trozos, ignore_index=True))

    fx = []
    try:
        fx.append(mf.normalizar_fixtures(descargador(mf.URL_FIXTURES)))
    except Exception as e:                              # noqa: BLE001
        errores.append(f"próximos partidos: {e}")
    try:
        f2 = cargar_fixtures_extra(descargador)
        if len(f2):
            fx.append(f2)
    except Exception as e:                              # noqa: BLE001
        errores.append(f"próximos partidos ligas extra: {e}")
    fx = pd.concat(fx, ignore_index=True) if fx else pd.DataFrame()
    return hist, fx, errores


# ---------------------------------------------------------------- exportación
def _num(x, dec=4):
    x = float(x)
    return round(x, dec) if np.isfinite(x) else None


def texto(x):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) or pd.isna(x) else str(x)


def _lista(a, dec=4):
    return [_num(v, dec) for v in np.asarray(a, float)]


def dia_y_hora(fecha, hora):
    """(fecha, hora) en España a partir de la hora británica de football-data."""
    try:
        h, m = str(hora).split(":")[:2]
        t = datetime(fecha.year, fecha.month, fecha.day, int(h), int(m), tzinfo=ZONA_DATOS).astimezone(ZONA_APP)
        return f"{t:%Y-%m-%d}", f"{t:%H:%M}"
    except (ValueError, TypeError):
        return f"{fecha:%Y-%m-%d}", texto(hora)


def cierre_mil(p1, pou):
    """Probabilidades justas de cierre en tantos por mil: [local, empate, visitante, más de 2.5]."""
    if not np.isfinite(p1).all():
        return None
    return [int(round(1000 * x)) for x in p1] + [int(round(1000 * pou[0])) if np.isfinite(pou).all() else None]


def fuerzas_json(d, aj):
    if aj is None:
        return None
    att, dfn, mu_l, mu_v, nj = aj
    return {"att": _lista(att), "dfn": _lista(dfn), "mu_l": _num(mu_l), "mu_v": _num(mu_v),
            "n": [int(v) for v in nj]}


def primeras_cuotas(salida):
    """Primera probabilidad de mercado que vio el robot para cada partido (para ver cómo se mueve la cuota)."""
    try:
        previo = json.loads(Path(salida).read_text(encoding="utf-8"))
        return {(f["liga"], f["local"], f["visitante"]): (f.get("mer_ini") or f.get("mer1x2"), f.get("mer_ini_fecha") or previo.get("hoy"))
                for f in previo.get("proximos", []) if f.get("mer_ini") or f.get("mer1x2")}
    except Exception:                                   # noqa: BLE001
        return {}


def exportar(hist, fx, modelo, errores, hoy, conteos=None, btts=None, derivados=None, variables=None,
             previas=None, btts_cuotas=None, btts_hist=None, extras=None):
    hoy_d = int(np.datetime64(hoy.to_datetime64(), "D").astype(np.int64))
    ligas, fuerzas, ultimo, recientes = [], {}, {}, {}
    for cod in mf.LIGAS:
        sub = hist[hist["liga"] == cod].reset_index(drop=True)
        if sub.empty:
            continue
        d = mf.construir_datos(sub)
        corte = max(int(d.f.max()) + 1, hoy_d)
        aj_g = mf.ajustar_fuerzas(d, corte, VIDA_MEDIA, K_PRIOR)
        aj_m = None
        if modelo is not None:
            d_mkt, _ = modelo.datos_mercado(cod)
            aj_m = mf.ajustar_fuerzas(d_mkt, corte, mm.VIDA_MEDIA_MKT, mm.K_PRIOR_MKT)
        equipos = [None] * d.n_eq
        for k, i in d.indice.items():
            equipos[i] = k.split(":", 1)[1]
        fuerzas[cod] = {"equipos": equipos, "gol": fuerzas_json(d, aj_g), "mkt": fuerzas_json(d, aj_m),
                        **{c: fuerzas_json(d, es.fuerzas_conteo(sub, tipo, corte)) for c, tipo in FUERZAS.items()}}
        temp = sub["temporada"].max()
        # liga de año natural = casi todos los partidos de la temporada caen en el mismo año
        anual = cod in LIGAS_EXTRA and (sub.loc[sub["temporada"] == temp, "fecha"].dt.year == 2000 + int(temp[:2])).all() \
            and sub.loc[sub["temporada"] == temp, "fecha"].dt.month.min() < 6
        nombre_t = f"20{temp[:2]}" if anual else f"{temp[:2]}/{temp[2:]}"
        ult = sub[sub["temporada"].isin(sorted(sub["temporada"].unique())[-2:])]
        ligas.append({"cod": cod, "nombre": mf.LIGAS[cod], "temporada": temp, "temporada_nombre": nombre_t,
                      "metricas": bool(ult["hc"].notna().mean() > 0.5), "partidos": int((sub["temporada"] == temp).sum()),
                      "equipos_temporada": sorted(set(sub.loc[sub["temporada"] == temp, "local_n"])
                                                  | set(sub.loc[sub["temporada"] == temp, "visitante_n"]))})
        largo = pd.concat([sub[["local_n", "fecha"]].rename(columns={"local_n": "e"}),
                           sub[["visitante_n", "fecha"]].rename(columns={"visitante_n": "e"})])
        ultimo[cod] = {e: f"{f:%Y-%m-%d}" for e, f in largo.groupby("e")["fecha"].max().items()}
        recientes[cod] = {e: int(n) for e, n in
                          largo[largo["fecha"] >= hoy - pd.Timedelta(days=365)].groupby("e").size().items()}

    # las últimas temporadas DE CADA LIGA (las de año natural van desfasadas)
    puesto = hist.groupby("liga")["temporada"].transform(lambda s: s.map({t: k for k, t in enumerate(sorted(s.unique(), reverse=True))}))
    rec = hist[puesto < TEMPORADAS_PARTIDOS].sort_values("fecha")
    tar_l, tar_v = es.columnas_conteo(rec, "tarjetas")
    p1c, pouc = mm.probs_mercado(rec, cierre=True)
    rec = rec.assign(tar_l=tar_l, tar_v=tar_v, cie=[cierre_mil(a, b) for a, b in zip(p1c, pouc)])
    ent = lambda x: None if pd.isna(x) else int(x)
    # [liga, fecha, local, visitante, gl, gv, tiros a puerta l, v, temporada, córners l, v, tarjetas l, v,
    #  tiros l, v, faltas l, v, goles al descanso l, v, rojas l, v, probabilidades de cierre]
    # Lo nuevo va siempre al final: así la app sigue leyendo los archivos antiguos.
    partidos = [[r.liga, f"{r.fecha:%Y-%m-%d}", r.local_n, r.visitante_n, int(r.gl), int(r.gv),
                 ent(r.hst), ent(r.ast), r.temporada, ent(r.hc), ent(r.ac), ent(r.tar_l), ent(r.tar_v),
                 ent(r.hs), ent(r.as_), ent(r.hf), ent(r.af), ent(r.htgl), ent(r.htgv), ent(r.hr), ent(r.ar), r.cie]
                for r in rec.itertuples()]

    # media de tarjetas por árbitro (solo ligas en las que football-data publica el árbitro)
    arbitros = {}
    t_arb = sorted(hist["temporada"].unique())[-TEMPORADAS_ARBITROS:]
    h_arb = hist[hist["temporada"].isin(t_arb) & hist["arbitro"].notna()]
    if len(h_arb):
        tl, tv = es.columnas_conteo(h_arb, "tarjetas")
        h_arb = h_arb.assign(tot=tl + tv).dropna(subset=["tot"])
        for cod, g in h_arb.groupby("liga"):
            s_ = g.groupby("arbitro")["tot"].agg(["size", "mean"])
            arbitros[cod] = {"media_liga": _num(g["tot"].mean(), 2),
                             "arbitros": {a: [int(r["size"]), _num(r["mean"], 2)] for a, r in s_.iterrows()}}

    proximos = []
    if len(fx):
        f = fx[fx["fecha"] >= hoy - pd.Timedelta(days=1)].sort_values(["fecha", "hora"])
        for _, r in f.iterrows():
            d = pd.DataFrame([r])
            p1, pou = mm.probs_mercado(d, cierre=False)
            b1, bou = mm.cuotas(d, "b365", 3)[0], mm.cuotas(d, "b365ou", 2)[0]
            dia_es, hora_es = dia_y_hora(r["fecha"], r.get("hora"))
            proximos.append({
                "liga": r["liga"], "fecha": f"{r['fecha']:%Y-%m-%d}", "hora": texto(r.get("hora")),
                "dia_es": dia_es, "hora_es": hora_es,
                "local": r["local_n"], "visitante": r["visitante_n"], "arbitro": texto(r.get("arbitro")),
                "mer1x2": _lista(p1[0]) if np.isfinite(p1[0]).all() else None,
                "merou": _lista(pou[0]) if np.isfinite(pou[0]).all() else None,
                "b365": _lista(b1, 2) if np.isfinite(b1).all() else None,
                "b365ou": _lista(bou, 2) if np.isfinite(bou).all() else None,
            })
            ini = (previas or {}).get((r["liga"], r["local_n"], r["visitante_n"]))
            if ini and ini[0] and proximos[-1]["mer1x2"]:
                proximos[-1]["mer_ini"], proximos[-1]["mer_ini_fecha"] = ini[0], ini[1]
            cb = (btts_cuotas or {}).get(ca.clave_partido(r["liga"], f"{r['fecha']:%Y-%m-%d}",
                                                          r["local_n"], r["visitante_n"]))
            if cb:
                proximos[-1]["btts"] = cb

    mod = None
    if modelo is not None and modelo.modelos:
        mod = {"ligas": modelo.ligas, "principal": modelo.principal,
               "softmax": {k: {"W": np.round(m.W, 6).tolist(), "mu": np.round(m.mu, 6).tolist(),
                               "sd": np.round(m.sd, 6).tolist()} for k, m in modelo.modelos.items()},
               "metricas": [{k: (_num(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}
                            for r in modelo.metricas.to_dict("records")],
               "info": modelo.info}

    x = extras or {}
    return {"version": 4, "generado": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC"),
            "hoy": f"{hoy:%Y-%m-%d}", "datos_hasta": f"{hist['fecha'].max():%Y-%m-%d}",
            "cobertura_proximos": ([f"{fx['fecha'].min():%Y-%m-%d}", f"{fx['fecha'].max():%Y-%m-%d}"]
                                   if len(fx) else None),
            "parametros": {"rho_goles": RHO, "vida_media": VIDA_MEDIA, "k_prior": K_PRIOR,
                           "min_partidos": mf.MIN_PARTIDOS_EQUIPO, "tope_conteo": es.TOPE_CONTEO,
                           "rho_mercado": (derivados or {}).get("rho_mercado", RHO)},
            "ligas": ligas, "fuerzas": fuerzas, "ultimo_partido": ultimo, "recientes": recientes, "modelo": mod,
            "xg": limpiar(x.get("xg")), "primera_parte": limpiar(x.get("primera_parte")), "bet365": limpiar(x.get("bet365")),
            "conteos": limpiar(conteos), "estrategias": {"btts": limpiar(btts)}, "arbitros": arbitros,
            "derivados": limpiar(derivados), "variables": limpiar(variables),
            "btts_real": limpiar(btts_hist),
            "partidos": partidos, "proximos": proximos, "avisos": errores}


def limpiar(x):
    """Convierte numpy/NaN a tipos JSON (NaN -> null)."""
    if isinstance(x, dict):
        return {k: limpiar(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [limpiar(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return _num(x, 4)
    return x


def cuotas_btts(proximos, hoy, errores):
    """Cuotas reales de Ambos marcan. Sin clave, no hace nada (la app sigue igual)."""
    clave = os.environ.get("ODDSPAPI_KEY") or os.environ.get("ODDS_API_KEY") or ""
    if not clave.strip():
        aviso("Sin clave de cuotas: Ambos marcan se queda sin precios de mercado.")
        return {}, None
    estado = ca.cargar_estado(ESTADO_CUOTAS)
    try:
        btts, estado_nuevo, avisos, resumen = ca.recoger(clave.strip(), proximos, estado, f"{hoy:%Y-%m-%d}", aviso)
    except Exception as e:                              # noqa: BLE001
        errores.append(f"cuotas de Ambos marcan no disponibles: {e}")
        traceback.print_exc()
        return {}, None
    errores.extend(avisos)
    ca.guardar_estado(ESTADO_CUOTAS, estado_nuevo)
    aviso(f"Cuotas: {resumen['partidos_con_cuota']} partidos con Ambos marcan, "
          f"{resumen.get('con_corners', 0)} con córners · {resumen['consultas']} consultas · "
          f"{resumen['creditos']} créditos · quedan {resumen['restantes']}")
    return btts, resumen


def archivar_btts(hist, errores):
    """Guarda cuota + resultado de los partidos ya jugados: con el tiempo permite medir la regla."""
    try:
        estado = ca.cargar_estado(ESTADO_CUOTAS)
        try:
            historico = json.loads(HISTORICO_BTTS.read_text(encoding="utf-8"))
        except Exception:                               # noqa: BLE001
            historico = []
        ya = {(r["liga"], r["fecha"], r["local"], r["visitante"]) for r in historico}
        jug = {(r.liga, f"{r.fecha:%Y-%m-%d}", r.local_n, r.visitante_n): (int(r.gl), int(r.gv))
               for r in hist.itertuples()}
        n = 0
        for k, v in estado.items():
            try:
                liga, fecha, local, visitante = k.split("|", 3)
            except ValueError:
                continue
            if (liga, fecha, local, visitante) in ya:
                continue
            res = None
            for dia in (fecha, _mas_dias(fecha, 1), _mas_dias(fecha, -1)):
                res = jug.get((liga, dia, local, visitante))
                if res:
                    break
            c = v.get("cuotas") or {}
            if not res or not c.get("p"):
                continue
            historico.append({"liga": liga, "fecha": fecha, "local": local, "visitante": visitante,
                              "p": c["p"], "n_casas": c.get("n"), "mejor_si": c.get("mejor_si"),
                              "mejor_no": c.get("mejor_no"), "gl": res[0], "gv": res[1],
                              "ambos": int(res[0] > 0 and res[1] > 0)})
            n += 1
        historico.sort(key=lambda r: (r["fecha"], r["liga"]))
        HISTORICO_BTTS.write_text(json.dumps(historico, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        aviso(f"Histórico de Ambos marcan: {len(historico)} partidos con cuota y resultado (+{n})")
        return historico
    except Exception as e:                              # noqa: BLE001
        errores.append(f"histórico de Ambos marcan: {e}")
        traceback.print_exc()
        return []


def _mas_dias(fecha, d):
    return f"{pd.Timestamp(fecha) + pd.Timedelta(days=d):%Y-%m-%d}"


def resumen_historico(historico):
    """Con cuota real: acierto, ROI de apostar 'Sí' siempre y calidad de la estimación."""
    if len(historico) < 20:
        return {"n": len(historico), "suficiente": False}
    n = len(historico)
    ambos = sum(r["ambos"] for r in historico)
    ben = sum((r["mejor_si"][1] - 1) if r["ambos"] else -1 for r in historico if r.get("mejor_si"))
    con_cuota = [r for r in historico if r.get("mejor_si")]
    return {"n": n, "suficiente": True, "frecuencia": round(ambos / n, 4),
            "p_media": round(sum(r["p"] for r in historico) / n, 4),
            "cuota_media": round(sum(r["mejor_si"][1] for r in con_cuota) / max(len(con_cuota), 1), 3),
            "roi_si": round(ben / max(len(con_cuota), 1), 4), "n_cuota": len(con_cuota),
            "desde": historico[0]["fecha"], "hasta": historico[-1]["fecha"]}


def escribir(datos, salida):
    """data.json sin los partidos + un archivo de partidos por liga."""
    compacto = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":"))
    carpeta = salida.parent / CARPETA_PARTIDOS
    carpeta.mkdir(exist_ok=True)
    por_liga = {}
    for p in datos["partidos"]:
        por_liga.setdefault(p[0], []).append(p)
    for cod, filas in por_liga.items():
        (carpeta / f"{cod}.json").write_text(compacto(filas), encoding="utf-8")
    salida.write_text(compacto({k: v for k, v in datos.items() if k != "partidos"}), encoding="utf-8")


def main(descargador=mf.descargar_csv, salida=SALIDA, hoy=None):
    t0 = time.time()
    hoy = pd.Timestamp(hoy) if hoy is not None else pd.Timestamp.today().normalize()
    hist, fx, errores = cargar_todo(descargador)
    aviso(f"Histórico: {len(hist):,} partidos · próximos: {len(fx)} · avisos: {len(errores)}")
    for e in errores:
        aviso(f"  aviso: {e}")
    modelo = None
    try:
        modelo = mm.ModeloMercado(hist, (VIDA_MEDIA, K_PRIOR, RHO))
        modelo.entrenar(progreso=aviso)
        aviso(modelo.metricas.round(4).to_string(index=False))
    except Exception as e:                              # noqa: BLE001
        errores.append(f"modelo de mercado no entrenado: {e}")
        traceback.print_exc()
        modelo = None if modelo is None or not modelo.modelos else modelo
    conteos, btts = None, None
    if modelo is not None and modelo.info:
        dev = list(modelo.info["entreno"]) + [modelo.info["validacion"]]
        test = list(modelo.info["test"])
        try:
            conteos = es.evaluar_conteos(hist, dev[-2:], test)
            for k, c in conteos.items():
                aviso(f"{c['nombre']}: dispersión total {c['k_total']}, por equipo {c['k_lado']}")
            aj = es.ajuste_tarjetas(es.anadir_implicitas(modelo.variables, modelo.inv), hist, test)
            if aj and "tarjetas" in conteos:
                conteos["tarjetas"]["ajuste"] = aj
                aviso(f"Ajuste de tarjetas por contexto: brier {aj['brier_sin']:.5f} -> {aj['brier_con']:.5f} "
                      f"(IC {aj['ic_lo']:+.5f}, {aj['ic_hi']:+.5f}) · se usa: {aj['usar']}")
        except Exception as e:                          # noqa: BLE001
            errores.append(f"córners/tarjetas sin evaluar: {e}")
            traceback.print_exc()
        try:
            btts = es.backtest_btts(modelo.variables, dev, test)
        except Exception as e:                          # noqa: BLE001
            errores.append(f"backtest de Ambos marcan no disponible: {e}")
            traceback.print_exc()
    derivados, variables = None, None
    if modelo is not None and modelo.variables is not None and modelo.info:
        try:
            v = es.anadir_implicitas(modelo.variables, modelo.inv)
            derivados = es.evaluar_derivados(v, test, RHO)
            aviso(f"Mercados derivados: {derivados['n']} partidos de prueba, ajuste de empates {derivados['rho_mercado']}")
            variables = es.probar_variables(v, hist, test, derivados["rho_mercado"])
        except Exception as e:                          # noqa: BLE001
            errores.append(f"mercados derivados sin evaluar: {e}")
            traceback.print_exc()
    extras, test = {}, (list(modelo.info["test"]) if modelo is not None and modelo.info
                        else sorted(hist["temporada"].unique())[-2:])
    for nombre, f in (("xg", lambda: valor.xg_estimado(hist, test)),
                      ("primera_parte", lambda: valor.primera_parte(
                          hist, es.anadir_implicitas(modelo.variables, modelo.inv), test)
                          if modelo is not None and modelo.variables is not None else None),
                      ("bet365", lambda: valor.bet365_por_liga(hist, test))):
        try:
            extras[nombre] = f()
        except Exception as e:                          # noqa: BLE001
            errores.append(f"{nombre} no disponible: {e}")
            traceback.print_exc()
    previas = primeras_cuotas(salida)
    datos_prev = exportar(hist, fx, modelo, errores, hoy, conteos, btts, derivados, variables, previas)
    cuotas, _res = cuotas_btts(datos_prev["proximos"], hoy, errores)
    btts_hist = resumen_historico(archivar_btts(hist, errores))
    datos = exportar(hist, fx, modelo, errores, hoy, conteos, btts, derivados, variables, previas, cuotas, btts_hist, extras)
    escribir(datos, Path(salida))
    aviso(f"Escrito {salida} ({Path(salida).stat().st_size / 1024:.0f} KB) en {time.time() - t0:.0f} s")
    return datos


if __name__ == "__main__":
    try:
        main()
    except Exception:                                   # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
