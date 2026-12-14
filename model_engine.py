import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional

# Índice relativo de jerarquía financiera de plantilla (M€ estimados Premier League)
SQUAD_VALUE_INDEX: Dict[str, float] = {
    "Man City": 1280.0,
    "Arsenal": 1160.0,
    "Liverpool": 970.0,
    "Chelsea": 960.0,
    "Man United": 840.0,
    "Tottenham": 810.0,
    "Newcastle": 660.0,
    "Aston Villa": 630.0,
    "Brighton": 540.0,
    "Nott'm Forest": 470.0,
    "Brentford": 440.0,
    "Crystal Palace": 435.0,
    "Bournemouth": 420.0,
    "Fulham": 370.0,
    "Everton": 360.0,
    "Ipswich": 280.0,
    "Leeds": 265.0,
    "Sunderland": 210.0,
    "Hull": 145.0,
    "Coventry": 135.0,
}

# Clásicos y rivalidades de alta fricción disciplinaria
DERBY_PAIRS = {
    frozenset({"Arsenal", "Tottenham"}),
    frozenset({"Arsenal", "Chelsea"}),
    frozenset({"Liverpool", "Everton"}),
    frozenset({"Liverpool", "Man United"}),
    frozenset({"Man City", "Man United"}),
    frozenset({"Newcastle", "Sunderland"}),
    frozenset({"Brentford", "Fulham"}),
    frozenset({"Crystal Palace", "Brighton"}),
    frozenset({"Hull", "Leeds"}),
}


def _american_to_decimal(odd_val: Any) -> Optional[float]:
    if odd_val is None:
        return None
    try:
        v = float(odd_val)
    except Exception:
        return None
    if v == 0:
        return None
    if 1.01 <= v <= 60.0:
        return round(v, 3)
    if v >= 100.0:
        return round((v / 100.0) + 1.0, 3)
    if v <= -100.0:
        return round((100.0 / abs(v)) + 1.0, 3)
    return None


def analyze_market_only(
    odds_raw: Dict[str, Any],
    historical_df: pd.DataFrame,
    home_team: str,
    away_team: str
) -> Dict[str, Any]:
    d1 = _american_to_decimal((odds_raw or {}).get("home_moneyline"))
    dx = _american_to_decimal((odds_raw or {}).get("draw_moneyline"))
    d2 = _american_to_decimal((odds_raw or {}).get("away_moneyline"))

    if not (d1 and dx and d2):
        h2h = historical_df[
            (historical_df["HomeTeam"] == home_team) &
            (historical_df["AwayTeam"] == away_team)
        ].tail(3)
        if not h2h.empty:
            last = h2h.iloc[-1]
            d1 = d1 or _american_to_decimal(last.get("AvgH") or last.get("B365H"))
            dx = dx or _american_to_decimal(last.get("AvgD") or last.get("B365D"))
            d2 = d2 or _american_to_decimal(last.get("AvgA") or last.get("B365A"))

    probs_imp = {"local_1": 0.0, "empate_X": 0.0, "visita_2": 0.0}
    vig_pct = 0.0
    if d1 and dx and d2:
        inv1, invx, inv2 = 1.0 / d1, 1.0 / dx, 1.0 / d2
        s = inv1 + invx + inv2
        vig_pct = round((s - 1.0) * 100.0, 2)
        probs_imp = {
            "local_1": round((inv1 / s) * 100.0, 2),
            "empate_X": round((invx / s) * 100.0, 2),
            "visita_2": round((inv2 / s) * 100.0, 2),
        }

    return {
        "fuente_cuotas": (odds_raw or {}).get("proveedor", "Histórico / Estimado"),
        "over_under_linea_mercado": (odds_raw or {}).get("over_under_linea") or 2.5,
        "cuotas_decimales": {
            "local_1": d1,
            "empate_X": dx,
            "visita_2": d2,
        },
        "probabilidades_implicitas_sin_vig_pct": probs_imp,
        "margen_casa_vig_pct": vig_pct,
    }


def _compute_dynamic_elo(df: pd.DataFrame, home_team: str, away_team: str) -> Dict[str, Any]:
    elos: Dict[str, float] = {}
    for _, row in df.iterrows():
        h = row["HomeTeam"]
        a = row["AwayTeam"]
        hg = float(row["FTHG"])
        ag = float(row["FTAG"])

        eh = elos.get(h, 1500.0)
        ea = elos.get(a, 1500.0)

        exp_h = 1.0 / (1.0 + 10.0 ** ((ea - (eh + 55.0)) / 400.0))
        res_h = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        goal_diff = abs(hg - ag)
        k = 20.0 * (1.0 + 0.25 * max(0.0, goal_diff - 1.0))

        delta = k * (res_h - exp_h)
        elos[h] = eh + delta
        elos[a] = ea - delta

    elo_h = round(elos.get(home_team, 1500.0), 1)
    elo_a = round(elos.get(away_team, 1500.0), 1)
    return {
        "elo_local": elo_h,
        "elo_visitante": elo_a,
        "diferencial_elo": round((elo_h + 55.0) - elo_a, 1),
    }


def analyze_sports_and_context(
    df: pd.DataFrame,
    home_team: str,
    away_team: str,
    windows: Dict[str, Any],
    injuries: Dict[str, List[str]],
    former_players: List[str],
    cup_fatigue: Optional[Dict[str, Any]] = None,
    standings_context: Optional[Dict[str, Any]] = None,
    weather_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    recent_df = df.tail(380)
    avg_home_goals = max(float(recent_df["FTHG"].mean()), 1.05)
    avg_away_goals = max(float(recent_df["FTAG"].mean()), 0.85)
    league_avg = (avg_home_goals + avg_away_goals) / 2.0
    home_adv_ratio = round(avg_home_goals / max(avg_away_goals, 0.85), 3)

    w_loc = windows["local"]
    w_vis = windows["visitante"]

    # 1. Fuerzas ofensivas y defensivas ponderadas (60% sede específica + 40% forma reciente 6)
    att_h_raw = (0.60 * w_loc["como_local"]["gf_prom"] + 0.40 * w_loc["reciente_6"]["gf_prom"]) / max(avg_home_goals, 0.9)
    def_h_raw = (0.60 * w_loc["como_local"]["gc_prom"] + 0.40 * w_loc["reciente_6"]["gc_prom"]) / max(avg_away_goals, 0.8)

    att_a_raw = (0.60 * w_vis["como_visitante"]["gf_prom"] + 0.40 * w_vis["reciente_6"]["gf_prom"]) / max(avg_away_goals, 0.8)
    def_a_raw = (0.60 * w_vis["como_visitante"]["gc_prom"] + 0.40 * w_vis["reciente_6"]["gc_prom"]) / max(avg_home_goals, 0.9)

    elo_info = _compute_dynamic_elo(df.tail(500), home_team, away_team)
    elo_factor = np.clip((elo_info["diferencial_elo"]) / 1600.0, -0.14, 0.14)

    xg_h = avg_home_goals * att_h_raw * def_a_raw * (1.0 + elo_factor)
    xg_a = avg_away_goals * att_a_raw * def_h_raw * (1.0 - elo_factor * 0.85)

    # 2. Fatiga por descanso y Copas/UEFA
    cup_fatigue = cup_fatigue or {}
    c_loc = cup_fatigue.get("local")
    c_vis = cup_fatigue.get("visitante")

    dias_h = c_loc["dias_desde_copa"] if c_loc else w_loc.get("dias_descanso_liga", 7)
    dias_a = c_vis["dias_desde_copa"] if c_vis else w_vis.get("dias_descanso_liga", 7)

    if dias_h <= 3:
        xg_h *= 0.94
    if dias_a <= 3:
        xg_a *= 0.93

    etiqueta_h = f"{dias_h}d ({c_loc['torneo']})" if c_loc else f"{dias_h}d (Premier League)"
    etiqueta_a = f"{dias_a}d ({c_vis['torneo']})" if c_vis else f"{dias_a}d (Premier League)"

    # 3. Penalización por bajas / suspensiones reportadas
    inj_h = injuries.get("local", [])
    inj_a = injuries.get("visitante", [])
    xg_h *= max(0.86, 1.0 - 0.025 * len(inj_h))
    xg_a *= max(0.86, 1.0 - 0.025 * len(inj_a))

    # 4. Ajuste por Clima extremo (lluvia fuerte / viento > 26 km/h)
    if weather_context and weather_context.get("factor_xg_clima"):
        f_clima = float(weather_context["factor_xg_clima"])
        xg_h *= f_clima
        xg_a *= f_clima

    # 5. MÓDULO NUEVO A: Ajuste calibrado por Rival Directo en Tabla (<= 2 puestos o <= 3 pts)
    es_rival_directo = False
    nota_rival_directo = "Sin paridad crítica en tabla"
    if standings_context and isinstance(standings_context.get("local"), dict):
        pos_h = standings_context["local"].get("posicion_actual")
        pos_a = standings_context["visitante"].get("posicion_actual")
        pts_h = standings_context["local"].get("puntos")
        pts_a = standings_context["visitante"].get("puntos")
        if isinstance(pos_h, int) and isinstance(pos_a, int) and isinstance(pts_h, int) and isinstance(pts_a, int):
            if abs(pos_h - pos_a) <= 2 or abs(pts_h - pts_a) <= 3:
                es_rival_directo = True
                # Comprimir 15% la brecha de xG manteniendo la ventaja natural de localía
                xg_mid = (xg_h + xg_a) / 2.0
                xg_h = xg_h - 0.15 * (xg_h - xg_mid)
                xg_a = xg_a - 0.15 * (xg_a - xg_mid)
                nota_rival_directo = f"Duelo directo (#{pos_h} vs #{pos_a}, dif {abs(pts_h - pts_a)} pts) · brecha xG comprimida 15%"

    # 6. MÓDULO NUEVO B: Valor de Plantilla vs. Buena Racha (impulso calibrado hasta +5.5%)
    val_h = SQUAD_VALUE_INDEX.get(home_team, 400.0)
    val_a = SQUAD_VALUE_INDEX.get(away_team, 400.0)
    ppg6_h = w_loc["reciente_6"]["puntos_por_partido"]
    ppg6_a = w_vis["reciente_6"]["puntos_por_partido"]

    nota_plantilla_racha = "Equilibrio plantilla / forma reciente"
    if val_h < val_a * 0.72 and (ppg6_h - ppg6_a) >= 0.45:
        bono_h = min(0.055, 0.03 + 0.025 * (ppg6_h - ppg6_a))
        xg_h *= (1.0 + bono_h)
        nota_plantilla_racha = f"{home_team} (plantilla menor valor, racha {w_loc['reciente_6']['racha_ultimos_5']}) recibe bono calibrado +{round(bono_h * 100, 1)}% xG"
    elif val_a < val_h * 0.72 and (ppg6_a - ppg6_h) >= 0.45:
        bono_a = min(0.055, 0.03 + 0.025 * (ppg6_a - ppg6_h))
        xg_a *= (1.0 + bono_a)
        nota_plantilla_racha = f"{away_team} (plantilla menor valor, racha {w_vis['reciente_6']['racha_ultimos_5']}) recibe bono calibrado +{round(bono_a * 100, 1)}% xG"

    xg_h = float(np.clip(xg_h, 0.45, 3.35))
    xg_a = float(np.clip(xg_a, 0.35, 3.05))

    # 7. Simulación Monte Carlo (25,000 iteraciones) con corrección Dixon-Coles
    rng = np.random.default_rng(seed=abs(hash(f"{home_team}_{away_team}")) % (2**31))
    n_sims = 25000
    sim_h = rng.poisson(xg_h, size=n_sims)
    sim_a = rng.poisson(xg_a, size=n_sims)

    # Ajuste sutil Dixon-Coles para marcadores bajos (0-0, 1-0, 0-1, 1-1)
    rho = -0.055
    u_dc = rng.random(size=n_sims)
    mask_00 = (sim_h == 0) & (sim_a == 0) & (u_dc < abs(rho) * 0.5)
    sim_h[mask_00] = 1
    mask_11 = (sim_h == 1) & (sim_a == 1) & (u_dc < abs(rho) * 0.4)
    sim_h[mask_11] = 2

    p1 = round(float(np.mean(sim_h > sim_a)) * 100.0, 2)
    pX = round(float(np.mean(sim_h == sim_a)) * 100.0, 2)
    p2 = round(max(0.0, 100.0 - p1 - pX), 2)

    tot_goals = sim_h + sim_a
    over_15 = round(float(np.mean(tot_goals >= 2)) * 100.0, 2)
    over_25 = round(float(np.mean(tot_goals >= 3)) * 100.0, 2)
    under_25 = round(100.0 - over_25, 2)
    over_35 = round(float(np.mean(tot_goals >= 4)) * 100.0, 2)
    btts_si = round(float(np.mean((sim_h >= 1) & (sim_a >= 1))) * 100.0, 2)
    btts_no = round(100.0 - btts_si, 2)
    goleada_h = round(float(np.mean(sim_h >= 3)) * 100.0, 2)
    goleada_a = round(float(np.mean(sim_a >= 3)) * 100.0, 2)

    # Top 8 marcadores exactos
    pairs, counts = np.unique(np.column_stack((sim_h, sim_a)), axis=0, return_counts=True)
    order_idx = np.argsort(-counts)[:8]
    top_scores = [
        {
            "marcador": f"{int(pairs[i][0])}-{int(pairs[i][1])}",
            "probabilidad_pct": round((counts[i] / n_sims) * 100.0, 2)
        }
        for i in order_idx
    ]

    # 8. MÓDULO NUEVO C: Simulación Empírica de Córners (ataque por bandas vs centro)
    c_fav_h = 0.60 * w_loc["como_local"]["corners_favor"] + 0.40 * w_loc["reciente_6"]["corners_favor"]
    c_con_a = 0.60 * w_vis["como_visitante"]["corners_contra"] + 0.40 * w_vis["reciente_6"]["corners_contra"]

    c_fav_a = 0.60 * w_vis["como_visitante"]["corners_favor"] + 0.40 * w_vis["reciente_6"]["corners_favor"]
    c_con_h = 0.60 * w_loc["como_local"]["corners_contra"] + 0.40 * w_loc["reciente_6"]["corners_contra"]

    ratio_bandas_h = w_loc["reciente_12"]["ratio_juego_bandas"]
    ratio_bandas_a = w_vis["reciente_12"]["ratio_juego_bandas"]

    # Bono por amplitud ofensiva si ambos generan alto volumen por banda (>= 0.44 córners/tiro)
    mult_bandas_h = 1.05 if ratio_bandas_h >= 0.45 else (0.95 if ratio_bandas_h <= 0.34 else 1.0)
    mult_bandas_a = 1.05 if ratio_bandas_a >= 0.45 else (0.95 if ratio_bandas_a <= 0.34 else 1.0)

    exp_corners_h = ((c_fav_h + c_con_a) / 2.0) * mult_bandas_h
    exp_corners_a = ((c_fav_a + c_con_h) / 2.0) * mult_bandas_a

    h2h_c = windows.get("h2h", {}).get("corners_promedio_h2h")
    if h2h_c is not None:
        exp_corners_tot = 0.85 * (exp_corners_h + exp_corners_a) + 0.15 * float(h2h_c)
    else:
        exp_corners_tot = exp_corners_h + exp_corners_a

    exp_corners_tot = float(np.clip(exp_corners_tot, 6.5, 14.5))
    sim_corners = rng.poisson(exp_corners_tot, size=n_sims)
    over_85_c = round(float(np.mean(sim_corners >= 9)) * 100.0, 2)
    over_95_c = round(float(np.mean(sim_corners >= 10)) * 100.0, 2)
    under_95_c = round(100.0 - over_95_c, 2)
    over_105_c = round(float(np.mean(sim_corners >= 11)) * 100.0, 2)

    estilo_bandas_desc = (
        "Juego amplio por bandas (alto volumen de centros)"
        if (ratio_bandas_h + ratio_bandas_a) / 2.0 >= 0.43
        else "Ataque interior / elaboración central (córners moderados)"
    )

    # 9. MÓDULO NUEVO D: Simulación Empírica de Tarjetas (agresividad + derbi + presión tabla)
    y_h = 0.55 * w_loc["reciente_6"]["amarillas_favor"] + 0.45 * w_loc["reciente_12"]["amarillas_favor"]
    y_a = 0.55 * w_vis["reciente_6"]["amarillas_favor"] + 0.45 * w_vis["reciente_12"]["amarillas_favor"]
    prov_h = w_loc["reciente_12"]["tarjetas_provocadas"]
    prov_a = w_vis["reciente_12"]["tarjetas_provocadas"]
    rojas_extra = (w_loc["reciente_12"]["rojas_favor"] + w_vis["reciente_12"]["rojas_favor"]) * 1.5

    exp_cards = ((y_h + prov_a) / 2.0) + ((y_a + prov_h) / 2.0) + rojas_extra

    es_derbi = frozenset({home_team, away_team}) in DERBY_PAIRS
    if es_derbi:
        exp_cards += 0.75
    if es_rival_directo:
        exp_cards += 0.40

    h2h_cards = windows.get("h2h", {}).get("tarjetas_promedio_h2h")
    if h2h_cards is not None:
        exp_cards = 0.85 * exp_cards + 0.15 * float(h2h_cards)

    exp_cards = float(np.clip(exp_cards, 2.0, 6.8))
    sim_cards = rng.poisson(exp_cards, size=n_sims)
    over_35_cards = round(float(np.mean(sim_cards >= 4)) * 100.0, 2)
    under_35_cards = round(100.0 - over_35_cards, 2)
    over_45_cards = round(float(np.mean(sim_cards >= 5)) * 100.0, 2)

    motivo_tarjetas = []
    if es_derbi:
        motivo_tarjetas.append("Derbi histórico de alta fricción")
    if es_rival_directo:
        motivo_tarjetas.append("Rival directo en tabla")
    if not motivo_tarjetas:
        motivo_tarjetas.append(f"Faltas/j: {w_loc['reciente_6']['faltas_cometidas']} vs {w_vis['reciente_6']['faltas_cometidas']}")

    return {
        "fuerzas_y_elo_dinamico": {
            "elo_local": elo_info["elo_local"],
            "elo_visitante": elo_info["elo_visitante"],
            "diferencial_elo": elo_info["diferencial_elo"],
            "fuerza_ataque_local": round(att_h_raw, 2),
            "fuerza_defensa_local": round(def_h_raw, 2),
            "fuerza_ataque_visitante": round(att_a_raw, 2),
            "fuerza_defensa_visitante": round(def_a_raw, 2),
            "factor_localia_empirico": home_adv_ratio,
            "media_goles_liga": round(league_avg, 2),
            "xg_proyectado_local": round(xg_h, 3),
            "xg_proyectado_visitante": round(xg_a, 3),
            "ajuste_rival_directo": nota_rival_directo,
            "ajuste_plantilla_vs_racha": nota_plantilla_racha,
            "valor_plantilla_meur": {"local": val_h, "visitante": val_a},
        },
        "desgaste_y_doble_competencia": {
            "local": {"dias_descanso_efectivos": dias_h, "etiqueta": etiqueta_h},
            "visitante": {"dias_descanso_efectivos": dias_a, "etiqueta": etiqueta_a},
        },
        "simulacion_monte_carlo": {
            "iteraciones": n_sims,
            "probabilidades_1X2_pct": {
                "local_1": p1,
                "empate_X": pX,
                "visita_2": p2,
            },
            "mercados_goles_pct": {
                "over_1_5": over_15,
                "over_2_5": over_25,
                "under_2_5": under_25,
                "over_3_5": over_35,
                "ambos_anotan_SI": btts_si,
                "ambos_anotan_NO": btts_no,
                "goleada_local_3plus_pct": goleada_h,
                "goleada_visita_3plus_pct": goleada_a,
            },
            "mercados_corners_pct": {
                "corners_proyectados_total": round(exp_corners_tot, 1),
                "corners_proyectados_local": round(exp_corners_h, 1),
                "corners_proyectados_visita": round(exp_corners_a, 1),
                "over_8_5": over_85_c,
                "over_9_5": over_95_c,
                "under_9_5": under_95_c,
                "over_10_5": over_105_c,
                "ratio_bandas_local": ratio_bandas_h,
                "ratio_bandas_visita": ratio_bandas_a,
                "lectura_bandas": estilo_bandas_desc,
            },
            "mercados_tarjetas_pct": {
                "tarjetas_proyectadas_total": round(exp_cards, 1),
                "over_3_5": over_35_cards,
                "under_3_5": under_35_cards,
                "over_4_5": over_45_cards,
                "es_derbi": es_derbi,
                "lectura_disciplina": " · ".join(motivo_tarjetas),
            },
            "marcadores_exactos_mas_probables": top_scores,
        },
        "factores_extra_cancha": {
            "bajas_y_lesiones_reportadas": {
                "local": inj_h,
                "visitante": inj_a,
            },
            "jugadores_en_ambos_equipos": former_players,
        },
    }
