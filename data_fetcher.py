import pandas as pd
import numpy as np
from datetime import datetime, timezone
from typing import Dict, Any, List
import io
import requests

HISTORICAL_SOURCES = [
    ("2025-2026", "https://www.football-data.co.uk/mmz4281/2526/E0.csv"),
    ("2026-2027", "https://www.football-data.co.uk/mmz4281/2627/E0.csv"),
]

TEAM_ALIASES = {
    "arsenal": "Arsenal",
    "aston villa": "Aston Villa",
    "bournemouth": "Bournemouth",
    "afc bournemouth": "Bournemouth",
    "brentford": "Brentford",
    "brighton": "Brighton",
    "brighton & hove albion": "Brighton",
    "burnley": "Burnley",
    "chelsea": "Chelsea",
    "coventry": "Coventry",
    "coventry city": "Coventry",
    "coventry city fc": "Coventry",
    "crystal palace": "Crystal Palace",
    "everton": "Everton",
    "fulham": "Fulham",
    "hull": "Hull",
    "hull city": "Hull",
    "ipswich": "Ipswich",
    "ipswich town": "Ipswich",
    "leeds": "Leeds",
    "leeds united": "Leeds",
    "leicester": "Leicester",
    "leicester city": "Leicester",
    "liverpool": "Liverpool",
    "man city": "Man City",
    "manchester city": "Man City",
    "man united": "Man United",
    "manchester united": "Man United",
    "man utd": "Man United",
    "newcastle": "Newcastle",
    "newcastle united": "Newcastle",
    "nott'm forest": "Nott'm Forest",
    "nottingham forest": "Nott'm Forest",
    "sheffield united": "Sheffield United",
    "southampton": "Southampton",
    "sunderland": "Sunderland",
    "tottenham": "Tottenham",
    "tottenham hotspur": "Tottenham",
    "spurs": "Tottenham",
    "west ham": "West Ham",
    "west ham united": "West Ham",
    "wolves": "Wolves",
    "wolverhampton": "Wolves",
    "wolverhampton wanderers": "Wolves",
}


def normalize_team(raw_name: str, known_teams: List[str] = None) -> str:
    if not raw_name:
        return ""
    clean = raw_name.strip()
    low = clean.lower()
    if low in TEAM_ALIASES:
        mapped = TEAM_ALIASES[low]
        if not known_teams or mapped in known_teams:
            return mapped
    if known_teams:
        for kt in known_teams:
            if kt.lower() == low or kt.lower() in low or low in kt.lower():
                return kt
    return clean


def load_historical_data() -> pd.DataFrame:
    frames = []
    numeric_cols = [
        "FTHG", "FTAG", "HTHG", "HTAG",
        "HS", "AS", "HST", "AST",
        "HC", "AC", "HF", "AF",
        "HY", "AY", "HR", "AR",
        "B365H", "B365D", "B365A",
        "AvgH", "AvgD", "AvgA",
        "MaxH", "MaxD", "MaxA"
    ]

    for season_label, url in HISTORICAL_SOURCES:
        try:
            resp = requests.get(url, timeout=8)
            if resp.status_code != 200 or not resp.text:
                continue
            df_part = pd.read_csv(io.StringIO(resp.text))
            if "HomeTeam" not in df_part.columns or "AwayTeam" not in df_part.columns:
                continue
            df_part = df_part.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
            df_part["Season"] = season_label
            df_part["DateParsed"] = pd.to_datetime(df_part["Date"], dayfirst=True, errors="coerce", utc=True)
            df_part = df_part.dropna(subset=["DateParsed"])

            for col in numeric_cols:
                if col in df_part.columns:
                    df_part[col] = pd.to_numeric(df_part[col], errors="coerce")
                else:
                    df_part[col] = np.nan

            fill_defaults = {
                "HS": 13.0, "AS": 11.0,
                "HST": 4.5, "AST": 3.8,
                "HC": 5.6, "AC": 4.7,
                "HF": 10.8, "AF": 11.2,
                "HY": 1.8, "AY": 2.0,
                "HR": 0.06, "AR": 0.08,
            }
            for col, default_val in fill_defaults.items():
                df_part[col] = df_part[col].fillna(default_val)

            frames.append(df_part)
        except Exception:
            continue

    if not frames:
        raise RuntimeError("No se pudieron descargar los datos históricos de la Premier League.")

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("DateParsed").reset_index(drop=True)
    return df


def _summarize_team_matches(sub_df: pd.DataFrame, team: str) -> Dict[str, Any]:
    if sub_df.empty:
        return {
            "partidos": 0,
            "puntos_por_partido": 1.35,
            "gf_prom": 1.35,
            "gc_prom": 1.25,
            "tiros_favor": 12.0,
            "tiros_contra": 12.0,
            "tiros_puerta_favor": 4.2,
            "corners_favor": 5.1,
            "corners_contra": 5.1,
            "ratio_juego_bandas": 0.42,
            "faltas_cometidas": 11.0,
            "amarillas_favor": 1.9,
            "rojas_favor": 0.07,
            "tarjetas_provocadas": 1.9,
            "racha_ultimos_5": "N/D",
            "ultimos_5_detallados": []
        }

    pts_list, gf_list, gc_list = [], [], []
    hs_list, hsc_list, hst_list = [], [], []
    cf_list, cc_list = [], []
    ff_list, yf_list, rf_list, y_prov_list = [], [], [], []
    resultados_letras = []
    detalles_partidos = []

    for _, row in sub_df.iterrows():
        is_home = row["HomeTeam"] == team
        rival = str(row["AwayTeam"] if is_home else row["HomeTeam"])
        gf_int = int(row["FTHG"] if is_home else row["FTAG"])
        gc_int = int(row["FTAG"] if is_home else row["FTHG"])
        gf = float(gf_int)
        gc = float(gc_int)
        gf_list.append(gf)
        gc_list.append(gc)

        if gf > gc:
            pts_list.append(3.0)
            res_letra = "G"
        elif gf == gc:
            pts_list.append(1.0)
            res_letra = "E"
        else:
            pts_list.append(0.0)
            res_letra = "P"
        resultados_letras.append(res_letra)

        detalles_partidos.append({
            "rival": rival,
            "sede": "H" if is_home else "A",
            "marcador": f"{gf_int}-{gc_int}",
            "resultado": res_letra
        })

        tiros_f = float(row["HS"] if is_home else row["AS"])
        tiros_c = float(row["AS"] if is_home else row["HS"])
        tiros_p = float(row["HST"] if is_home else row["AST"])
        corn_f = float(row["HC"] if is_home else row["AC"])
        corn_c = float(row["AC"] if is_home else row["HC"])
        faltas = float(row["HF"] if is_home else row["AF"])
        amar_f = float(row["HY"] if is_home else row["AY"])
        roja_f = float(row["HR"] if is_home else row["AR"])
        amar_rival = float(row["AY"] if is_home else row["HY"])
        roja_rival = float(row["AR"] if is_home else row["HR"])

        hs_list.append(tiros_f)
        hsc_list.append(tiros_c)
        hst_list.append(tiros_p)
        cf_list.append(corn_f)
        cc_list.append(corn_c)
        ff_list.append(faltas)
        yf_list.append(amar_f)
        rf_list.append(roja_f)
        y_prov_list.append(amar_rival + roja_rival)

    mean_shots = max(float(np.mean(hs_list)), 1.0)
    mean_corners = float(np.mean(cf_list))
    ratio_bandas = round(mean_corners / mean_shots, 3)

    return {
        "partidos": len(sub_df),
        "puntos_por_partido": round(float(np.mean(pts_list)), 3),
        "gf_prom": round(float(np.mean(gf_list)), 3),
        "gc_prom": round(float(np.mean(gc_list)), 3),
        "tiros_favor": round(mean_shots, 2),
        "tiros_contra": round(float(np.mean(hsc_list)), 2),
        "tiros_puerta_favor": round(float(np.mean(hst_list)), 2),
        "corners_favor": round(mean_corners, 2),
        "corners_contra": round(float(np.mean(cc_list)), 2),
        "ratio_juego_bandas": ratio_bandas,
        "faltas_cometidas": round(float(np.mean(ff_list)), 2),
        "amarillas_favor": round(float(np.mean(yf_list)), 2),
        "rojas_favor": round(float(np.mean(rf_list)), 3),
        "tarjetas_provocadas": round(float(np.mean(y_prov_list)), 2),
        "racha_ultimos_5": "-".join(resultados_letras[-5:]),
        "ultimos_5_detallados": detalles_partidos[-5:]
    }


def extract_team_windows(
    df: pd.DataFrame,
    home_team: str,
    away_team: str,
    ref_date: datetime
) -> Dict[str, Any]:
    if ref_date.tzinfo is None:
        ref_date = ref_date.replace(tzinfo=timezone.utc)

    past = df[df["DateParsed"] < ref_date].copy()

    def build_profile(team: str) -> Dict[str, Any]:
        team_all = past[(past["HomeTeam"] == team) | (past["AwayTeam"] == team)]
        team_home = past[past["HomeTeam"] == team]
        team_away = past[past["AwayTeam"] == team]

        dias_descanso = 7
        if not team_all.empty:
            last_dt = team_all["DateParsed"].max()
            dias_descanso = max(2, int((ref_date - last_dt).days))

        return {
            "global": _summarize_team_matches(team_all, team),
            "reciente_6": _summarize_team_matches(team_all.tail(6), team),
            "reciente_12": _summarize_team_matches(team_all.tail(12), team),
            "como_local": _summarize_team_matches(team_home.tail(15), team),
            "como_visitante": _summarize_team_matches(team_away.tail(15), team),
            "dias_descanso_liga": dias_descanso,
        }

    h2h_df = past[
        ((past["HomeTeam"] == home_team) & (past["AwayTeam"] == away_team)) |
        ((past["HomeTeam"] == away_team) & (past["AwayTeam"] == home_team))
    ].tail(6)

    h2h_corners = []
    h2h_cards = []
    for _, r in h2h_df.iterrows():
        h2h_corners.append(float(r["HC"]) + float(r["AC"]))
        h2h_cards.append(float(r["HY"]) + float(r["AY"]) + float(r["HR"]) + float(r["AR"]))

    return {
        "local": build_profile(home_team),
        "visitante": build_profile(away_team),
        "h2h": {
            "enfrentamientos": len(h2h_df),
            "corners_promedio_h2h": round(float(np.mean(h2h_corners)), 2) if h2h_corners else None,
            "tarjetas_promedio_h2h": round(float(np.mean(h2h_cards)), 2) if h2h_cards else None,
        }
    }
