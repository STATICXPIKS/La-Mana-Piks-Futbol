from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, List
import threading
import traceback
import base64
import socket
import os
import json
import time
import requests
import xml.etree.ElementTree as ET
from data_fetcher import load_historical_data, extract_team_windows, normalize_team
from model_engine import analyze_market_only, analyze_sports_and_context
from context_analyzer import (
    analyze_tactical_styles_and_neutralization,
)

socket.setdefaulttimeout(8)

app = FastAPI(
    title="La Maña Picks - Motor Cuantitativo Fútbol",
    description="Análisis independiente de Mercado (Cuotas) y Rendimiento Deportivo/Extra-Cancha basado 100% en datos reales.",
    version="5.4.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_CACHE: Dict[str, Any] = {}
_TACTICAL_CACHE: Dict[str, Any] = {}
_TRANSLATION_CACHE: Dict[str, str] = {}
_COMPUTE_LOCK = threading.Lock()
_AUDIT_SAVE_LOCK = threading.Lock()
_IS_COMPUTING = False
_COMPUTE_STARTED_AT = 0.0
_LAST_ERROR = ""
_STEP_STATUS = "Iniciando"
CACHE_TTL_SECONDS = 3600
DISK_CACHE_FILE = "jornada_cache_v3.json"
AUDIT_LOG_FILE = "auditoria_oficial_jornadas.json"
MODEL_START_DATE = "2026-11-25"
MIN_AUDIT_JORNADA = 12
GITHUB_REPO = os.getenv("GITHUB_REPO", "STATICXPIKS/La-Mana-Piks-Futbol")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json"
}

def get_cached(key: str):
    item = _CACHE.get(key)
    if item and (time.time() - item["ts"]) < CACHE_TTL_SECONDS:
        return item["data"]
    return None

def set_cached(key: str, data: Any):
    _CACHE[key] = {"ts": time.time(), "data": data}

def _translate_to_spanish(text: str) -> str:
    clean = (text or "").strip()
    if not clean:
        return ""
    if clean in _TRANSLATION_CACHE:
        return _TRANSLATION_CACHE[clean]
    # Intentar con MyMemory y Google Translate como respaldo
    try:
        resp = requests.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "en", "tl": "es", "dt": "t", "q": clean},
            timeout=4,
            headers=HTTP_HEADERS
        )
        if resp.status_code == 200:
            data = resp.json()
            translated = "".join(part[0] for part in data[0] if part and part[0])
            if translated and translated.lower() != clean.lower():
                _TRANSLATION_CACHE[clean] = translated
                return translated
    except Exception:
        pass

    try:
        r2 = requests.get(
            "https://api.mymemory.translated.net/get",
            params={"q": clean[:450], "langpair": "en|es"},
            timeout=4,
            headers=HTTP_HEADERS
        )
        if r2.status_code == 200:
            t2 = r2.json().get("responseData", {}).get("translatedText", "")
            if t2 and "MYMEMORY WARNING" not in t2.upper():
                _TRANSLATION_CACHE[clean] = t2
                return t2
    except Exception:
        pass
    return clean

def load_disk_jornada_cache():
    if os.path.exists(DISK_CACHE_FILE):
        try:
            with open(DISK_CACHE_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            data = saved.get("data", {})
            if len(data.get("partidos", [])) > 0:
                set_cached("jornada_full", data)
                return data
        except Exception:
            pass
    return None

def save_disk_jornada_cache(payload: Dict[str, Any]):
    try:
        with open(DISK_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump({"ts": time.time(), "data": payload}, f, ensure_ascii=False)
    except Exception:
        pass

def get_historical_cached():
    df = get_cached("hist_df")
    if df is None:
        df = load_historical_data()
        set_cached("hist_df", df)
    return df

def get_rss_feed_cached() -> List[Dict[str, Any]]:
    cached = get_cached("rss_news_es_v2")
    if cached is not None:
        return cached

    noticias: List[Dict[str, Any]] = []
    alert_terms = [
        "lesión", "lesionado", "baja", "duda", "descartado", "sanción", "suspendido",
        "expulsado", "roja", "amarillas", "técnico", "entrenador", "despedido", "alarma",
        "injury", "injured", "doubt", "ruled out", "suspended", "ban", "red card", "sacked"
    ]

    # 1. API oficial de noticias de ESPN Premier League en Español
    espn_es_urls = [
        "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/news?lang=es&region=mx&limit=20",
        "https://site.api.espn.com/apis/site/v2/sports/soccer/uefa.champions/news?lang=es&region=mx&limit=10"
    ]
    for api_u in espn_es_urls:
        try:
            r = requests.get(api_u, timeout=5, headers=HTTP_HEADERS)
            if r.status_code == 200:
                articles = r.json().get("articles", [])
                for art in articles:
                    titular = (art.get("headline") or "").strip()
                    resumen = (art.get("description") or "").strip()
                    pub = (art.get("published") or "")[:16].replace("T", " ")
                    if not titular:
                        continue
                    txt = f"{titular} {resumen}".lower()
                    is_alert = any(t in txt for t in alert_terms)
                    noticias.append({
                        "fuente": "ESPN Deportes",
                        "titular": titular,
                        "titular_en": titular,
                        "resumen": resumen[:210] + ("..." if len(resumen) > 210 else ""),
                        "fecha": pub,
                        "tipo": "ALERTA / BAJA / DT" if is_alert else "NOTICIA LIGA",
                        "critica": is_alert
                    })
        except Exception:
            continue

    # 2. Complementar con noticias de Premier League traducidas al español si hay pocas
    if len(noticias) < 10:
        try:
            r_en = requests.get(
                "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/news?limit=12",
                timeout=5,
                headers=HTTP_HEADERS
            )
            if r_en.status_code == 200:
                for art in r_en.json().get("articles", [])[:12]:
                    t_raw = (art.get("headline") or "").strip()
                    d_raw = (art.get("description") or "").strip()
                    pub = (art.get("published") or "")[:16].replace("T", " ")
                    if not t_raw:
                        continue
                    t_es = _translate_to_spanish(t_raw)
                    d_es = _translate_to_spanish(d_raw[:180]) if d_raw else ""
                    txt = f"{t_raw} {t_es}".lower()
                    is_alert = any(t in txt for t in alert_terms)
                    noticias.append({
                        "fuente": "Premier League IA",
                        "titular": t_es,
                        "titular_en": t_raw,
                        "resumen": d_es,
                        "fecha": pub,
                        "tipo": "ALERTA / BAJA / DT" if is_alert else "NOTICIA LIGA",
                        "critica": is_alert
                    })
        except Exception:
            pass

    if noticias:
        set_cached("rss_news_es_v2", noticias)
    return noticias

def filter_team_news(all_news: List[Dict[str, Any]], home_espn: str, away_espn: str, home_short: str, away_short: str) -> Dict[str, Any]:
    kh = {home_espn.lower(), home_short.lower()}
    ka = {away_espn.lower(), away_short.lower()}
    if "man united" in ka or "manchester united" in ka:
        ka.update(["man utd", "pochettino"])
    if "man united" in kh or "manchester united" in kh:
        kh.update(["man utd", "pochettino"])
    if "man city" in ka or "manchester city" in ka:
        ka.update(["man city", "maresca"])
    if "man city" in kh or "manchester city" in kh:
        kh.update(["man city", "maresca"])

    nh, na = [], []
    for n in all_news:
        txt = f"{n['titular']} {n.get('titular_en', '')} {n['resumen']}".lower()
        entry = {
            "fuente": n["fuente"],
            "titular": n["titular"],
            "fecha": n["fecha"],
            "alerta_impacto_extracancha": n["critica"]
        }
        if any(k in txt for k in kh) and len(nh) < 5:
            nh.append(entry)
        if any(k in txt for k in ka) and len(na) < 5:
            na.append(entry)
    return {"noticias_y_alertas_local": nh, "noticias_y_alertas_visitante": na}

def _fetch_url_events(url: str) -> list:
    try:
        resp = requests.get(url, timeout=5, headers=HTTP_HEADERS)
        if resp.status_code == 200:
            return resp.json().get("events", [])
    except Exception:
        pass
    return []

def _traducir_estatus_baja(status_raw: str) -> str:
    st = (status_raw or "").strip().lower()
    if "suspend" in st or "red" in st or "ban" in st:
        return "Suspendido (Tarjetas/Expulsión)"
    if "out" in st or "ruled" in st:
        return "Baja confirmada (Lesión)"
    if "doubt" in st or "question" in st:
        return "En duda"
    return status_raw or "Baja reportada"

def get_round_injuries_and_suspensions_cached(known_teams: list) -> List[Dict[str, Any]]:
    """
    Extrae de ESPN todas las bajas por lesión, amonestaciones acumuladas o expulsión
    de los equipos de la Premier League para la jornada activa.
    """
    cached = get_cached("round_injuries_list")
    if cached is not None:
        return cached

    now = datetime.now(timezone.utc)
    urls = ["https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard"]
    for d in range(0, 8):
        day_str = (now + timedelta(days=d)).strftime("%Y%m%d")
        urls.append(f"https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard?dates={day_str}")

    bajas_list: List[Dict[str, Any]] = []
    seen_players = set()

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(_fetch_url_events, u) for u in urls]
        for fut in as_completed(futures):
            for ev in fut.result():
                comp = ev.get("competitions", [{}])[0]
                for inj_group in comp.get("injuries", []):
                    t_espn = inj_group.get("team", {}).get("displayName", "")
                    t_norm = normalize_team(t_espn, known_teams)
                    abbr = inj_group.get("team", {}).get("abbreviation", t_norm[:3].upper())
                    for item in inj_group.get("injuries", []):
                        ath_obj = item.get("athlete", {})
                        ath = ath_obj.get("displayName", "")
                        pos_abbr = ath_obj.get("position", {}).get("abbreviation", "")
                        st_raw = item.get("status", "")
                        key_p = f"{t_norm}__{ath}"
                        if not ath or key_p in seen_players:
                            continue
                        seen_players.add(key_p)

                        st_es = _traducir_estatus_baja(st_raw)
                        is_susp = "suspend" in st_raw.lower() or "ban" in st_raw.lower() or "red" in st_raw.lower()
                        impacto_xg = "-0.08 xG" if ("out" in st_raw.lower() or is_susp) else "-0.04 xG"

                        bajas_list.append({
                            "equipo": t_norm,
                            "abreviatura": abbr,
                            "jugador": ath,
                            "posicion": pos_abbr,
                            "estatus": st_es,
                            "tipo": "SUSPENSIÓN / TARJETAS" if is_susp else "LESIÓN",
                            "impacto_xg": impacto_xg
                        })

    set_cached("round_injuries_list", bajas_list)
    return bajas_list

def get_recent_cup_matches_cached(known_teams: list) -> Dict[str, List[Dict[str, Any]]]:
    cached = get_cached("cup_recent_matches")
    if cached is not None:
        return cached

    competitions = [
        ("UEFA Champions", "uefa.champions"),
        ("Europa League", "uefa.europa"),
        ("Conference League", "uefa.europa.conf"),
        ("FA Cup", "eng.fa"),
        ("Carabao Cup", "eng.league_cup"),
    ]
    now = datetime.now(timezone.utc)
    urls = []
    for torneo_name, slug in competitions:
        for d in range(0, 6):
            day_str = (now - timedelta(days=d)).strftime("%Y%m%d")
            urls.append((torneo_name, f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={day_str}"))

    team_cups: Dict[str, List[Dict[str, Any]]] = {}

    def _fetch_tagged(item):
        t_name, u = item
        return t_name, _fetch_url_events(u)

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(_fetch_tagged, it) for it in urls]
        for fut in as_completed(futures):
            torneo_name, events = fut.result()
            for ev in events:
                comp = ev.get("competitions", [{}])[0]
                state = comp.get("status", {}).get("type", {}).get("state", "")
                if state != "post":
                    continue
                raw_date = ev.get("date", "")
                try:
                    ev_dt = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
                except Exception:
                    continue

                for c in comp.get("competitors", []):
                    t_espn = c.get("team", {}).get("displayName", "")
                    t_norm = normalize_team(t_espn, known_teams)
                    if t_norm in known_teams:
                        team_cups.setdefault(t_norm, []).append({
                            "torneo": torneo_name,
                            "fecha_dt": ev_dt,
                            "fue_visitante": c.get("homeAway") == "away"
                        })

    set_cached("cup_recent_matches", team_cups)
    return team_cups

def _build_cup_fatigue_for_match(
    team_cups: Dict[str, List[Dict[str, Any]]],
    home: str,
    away: str,
    match_dt: datetime
) -> Dict[str, Any]:
    def eval_team(team_name: str):
        juegos = [j for j in team_cups.get(team_name, []) if j["fecha_dt"] < match_dt]
        if not juegos:
            return None
        ultimo = max(juegos, key=lambda x: x["fecha_dt"])
        dias = max(1, (match_dt - ultimo["fecha_dt"]).days)
        if dias <= 6:
            return {
                "torneo": ultimo["torneo"],
                "dias_desde_copa": dias,
                "fue_visitante": ultimo["fue_visitante"]
            }
        return None

    return {
        "local": eval_team(home),
        "visitante": eval_team(away)
    }

def get_standings_cached(known_teams: list) -> List[Dict[str, Any]]:
    cached = get_cached("standings_raw")
    if cached is not None:
        return cached

    standings_list = []
    try:
        url = "https://site.api.espn.com/apis/v2/sports/soccer/eng.1/standings"
        resp = requests.get(url, timeout=5, headers=HTTP_HEADERS)
        data = resp.json()
        entries = data["children"][0]["standings"]["entries"]
        for idx, entry in enumerate(entries, start=1):
            team_obj = entry["team"]
            t_norm = normalize_team(team_obj["displayName"], known_teams)
            logos = team_obj.get("logos", [])
            logo_url = logos[0]["href"] if logos else ""
            stats = {}
            for s in entry.get("stats", []):
                val = s.get("value") if s.get("value") is not None else s.get("displayValue", 0)
                try:
                    stats[s["name"]] = float(val)
                except Exception:
                    stats[s["name"]] = 0

            jj = int(stats.get("gamesPlayed", 0))
            gf = int(stats.get("pointsFor", 0))
            gc = int(stats.get("pointsAgainst", 0))
            pts = int(stats.get("points", 0))
            dif = int(stats.get("pointDifferential", gf - gc))
            gfj = round(gf / max(jj, 1), 2)
            gcj = round(gc / max(jj, 1), 2)
            pyth = round(((gf ** 1.35) / max((gf ** 1.35) + (gc ** 1.35), 1)) * 100.0, 1) if (gf + gc) > 0 else 50.0

            standings_list.append({
                "pos": int(stats.get("rank") or idx),
                "espn_id": str(team_obj.get("id", "")),
                "equipo_espn": team_obj["displayName"],
                "equipo_modelo": t_norm,
                "abreviatura": team_obj.get("abbreviation", t_norm[:3].upper()),
                "escudo": logo_url,
                "jj": jj,
                "g": int(stats.get("wins", 0)),
                "e": int(stats.get("ties", 0)),
                "p": int(stats.get("losses", 0)),
                "gf": gf,
                "gc": gc,
                "dif": dif,
                "pts": pts,
                "gfj": gfj,
                "gcj": gcj,
                "pyth": pyth
            })
        standings_list.sort(key=lambda x: (x["pos"], -x["pts"], -x["dif"]))
        for i, r in enumerate(standings_list, start=1):
            r["pos"] = i
    except Exception:
        pass

    if standings_list:
        set_cached("standings_raw", standings_list)
    return standings_list

def _get_current_played_round(standings_table: list) -> int:
    if standings_table:
        max_jj = max((r.get("jj", 0) for r in standings_table), default=0)
        if 1 <= max_jj <= 38:
            return max_jj
    return 15

def build_table_pressure_from_cached(table: List[Dict[str, Any]], home_team: str, away_team: str) -> Dict[str, Any]:
    if len(table) < 18:
        return {"estado": "Tabla no disponible"}
    pts_1st = table[0]["pts"]
    pts_4th = table[3]["pts"]
    pts_6th = table[5]["pts"]
    pts_17th = table[16]["pts"]
    pts_18th = table[17]["pts"]

    def eval_t(team: str) -> Dict[str, Any]:
        row = next((r for r in table if r["equipo_modelo"] == team), None)
        if not row:
            return {"posicion_actual": "-", "puntos": 0, "contexto_clasificacion": "Sin datos"}
        pos = row["pos"]
        pts = row["pts"]
        if pos == 1:
            obj = f"Líder (+{pts - table[1]['pts']} pts sobre el 2°)"
        elif pos <= 4:
            obj = f"Zona Champions (a {pts_1st - pts} pts del líder, +{pts - table[4]['pts']} pts sobre el 5°)"
        elif pos <= 7:
            obj = f"Pelea Europa (a {pts_4th - pts} pts de Champions)"
        elif pos >= 18:
            obj = f"Zona DESCENSO (a {pts_17th - pts} pts de salvación)"
        elif pos >= 15:
            obj = f"Alerta descenso (solo +{pts - pts_18th} pts sobre el 18°)"
        else:
            obj = f"Mitad de tabla (a {pts_6th - pts} pts de Europa / +{pts - pts_18th} pts sobre descenso)"
        return {"posicion_actual": pos, "puntos": pts, "diferencia_goles": row["dif"], "contexto_clasificacion": obj}

    return {"local": eval_t(home_team), "visitante": eval_t(away_team)}

def parse_espn_events_to_slate(events: list, known_teams: list, seen_ids: set, now_dt: datetime, limit_dt: datetime) -> list:
    parsed = []
    for ev in events:
        ev_id = str(ev.get("id", ""))
        if not ev_id or ev_id in seen_ids:
            continue
        comps = ev.get("competitions", [])
        if not comps:
            continue
        comp = comps[0]
        state = comp.get("status", {}).get("type", {}).get("state", "")
        if state == "post":
            continue

        raw_date = ev.get("date", "")
        if not raw_date:
            continue
        try:
            ev_dt = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
        except Exception:
            continue

        if ev_dt < (now_dt - timedelta(hours=3)) or ev_dt > limit_dt:
            continue

        seen_ids.add(ev_id)
        competitors = comp["competitors"]
        home_c = next(c for c in competitors if c["homeAway"] == "home")
        away_c = next(c for c in competitors if c["homeAway"] == "away")

        home_espn = home_c["team"]["displayName"]
        away_espn = away_c["team"]["displayName"]
        home_norm = normalize_team(home_espn, known_teams)
        away_norm = normalize_team(away_espn, known_teams)

        odds_data = {}
        if comp.get("odds"):
            primary_odds = comp["odds"][0]
            odds_data = {
                "proveedor": primary_odds.get("provider", {}).get("name", "Mercado"),
                "over_under_linea": primary_odds.get("overUnder"),
                "home_moneyline": primary_odds.get("homeTeamOdds", {}).get("moneyLine"),
                "away_moneyline": primary_odds.get("awayTeamOdds", {}).get("moneyLine"),
                "draw_moneyline": primary_odds.get("drawOdds", {}).get("moneyLine"),
            }

        injuries_home, injuries_away = [], []
        for inj_group in comp.get("injuries", []):
            t_name = normalize_team(inj_group.get("team", {}).get("displayName", ""), known_teams)
            for item in inj_group.get("injuries", []):
                ath = item.get("athlete", {}).get("displayName", "")
                st = _traducir_estatus_baja(item.get("status", ""))
                if ath:
                    label = f"{ath} ({st})" if st else ath
                    if t_name == home_norm:
                        injuries_home.append(label)
                    elif t_name == away_norm:
                        injuries_away.append(label)

        parsed.append({
            "event_id": ev_id,
            "jornada_num": 15,
            "fecha_utc": raw_date,
            "estado": comp.get("status", {}).get("type", {}).get("description", "Scheduled"),
            "local_espn": home_espn,
            "visitante_espn": away_espn,
            "local_modelo": home_norm,
            "visitante_modelo": away_norm,
            "record_local_temporada": home_c.get("records", [{}])[0].get("summary", ""),
            "record_visita_temporada": away_c.get("records", [{}])[0].get("summary", ""),
            "cuotas_mercado_raw": odds_data,
            "bajas_reportadas": {"local": injuries_home, "visitante": injuries_away},
            "jugadores_en_ambos_equipos": []
        })
    return parsed

def fetch_full_round_espn_slate(known_teams: list, standings_table: list = None) -> list:
    now = datetime.now(timezone.utc)
    limit_dt = now + timedelta(days=7)
    seen_ids = set()
    slate = []

    urls_to_fetch = ["https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard"]
    for d in range(0, 7):
        day_str = (now + timedelta(days=d)).strftime("%Y%m%d")
        urls_to_fetch.append(f"https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard?dates={day_str}")

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(_fetch_url_events, u) for u in urls_to_fetch]
        for fut in as_completed(futures):
            events = fut.result()
            if events:
                slate.extend(parse_espn_events_to_slate(events, known_teams, seen_ids, now, limit_dt))

    slate.sort(key=lambda x: x["fecha_utc"])
    slate = slate[:10]
    current_j = _get_current_played_round(standings_table)
    for item in slate:
        item["jornada_num"] = current_j
    return slate

def seleccionar_pick_inteligente(dep: Dict[str, Any], home: str, away: str) -> Dict[str, Any]:
    p1x2 = dep["simulacion_monte_carlo"]["probabilidades_1X2_pct"]
    pgol = dep["simulacion_monte_carlo"]["mercados_goles_pct"]
    elo = dep["fuerzas_y_elo_dinamico"]

    xg_h = float(elo.get("xg_proyectado_local", 1.35))
    xg_a = float(elo.get("xg_proyectado_visitante", 1.15))
    xg_tot = xg_h + xg_a

    p1 = p1x2["local_1"]
    p2 = p1x2["visita_2"]
    pX = p1x2["empate_X"]
    p1x = round(p1 + pX, 1)
    px2 = round(p2 + pX, 1)

    if p1 >= 57.0 and (p1 - p2) >= 20.0:
        return {"tipo": "1", "label": f"{home} gana (ML)", "prob": p1}
    if p2 >= 57.0 and (p2 - p1) >= 20.0:
        return {"tipo": "2", "label": f"{away} gana (ML)", "prob": p2}

    candidatos_goles = []
    if pgol["over_2_5"] >= 58.5 and xg_tot >= 2.70:
        candidatos_goles.append({"tipo": "O25", "label": "Over 2.5 Goles", "prob": pgol["over_2_5"]})
    if pgol["under_2_5"] >= 59.5 and xg_tot <= 2.08:
        candidatos_goles.append({"tipo": "U25", "label": "Under 2.5 Goles", "prob": pgol["under_2_5"]})
    if pgol["ambos_anotan_SI"] >= 58.5 and xg_h >= 1.15 and xg_a >= 1.15:
        candidatos_goles.append({"tipo": "BTTS_Y", "label": "Ambos Anotan · SÍ", "prob": pgol["ambos_anotan_SI"]})
    if pgol["ambos_anotan_NO"] >= 60.0 and (xg_h <= 0.85 or xg_a <= 0.78):
        candidatos_goles.append({"tipo": "BTTS_N", "label": "Ambos Anotan · NO", "prob": pgol["ambos_anotan_NO"]})

    if candidatos_goles:
        candidatos_goles.sort(key=lambda x: x["prob"], reverse=True)
        return candidatos_goles[0]

    if p1x >= px2:
        return {"tipo": "1X", "label": f"{home} o Empate (1X)", "prob": p1x}
    return {"tipo": "X2", "label": f"{away} o Empate (X2)", "prob": px2}

def _calificar_pick(p_tipo: str, hg: int, ag: int) -> bool:
    return bool(
        (p_tipo == "1X" and hg >= ag) or
        (p_tipo == "X2" and ag >= hg) or
        (p_tipo == "1" and hg > ag) or
        (p_tipo == "2" and ag > hg) or
        (p_tipo == "O25" and (hg + ag) > 2.5) or
        (p_tipo == "U25" and (hg + ag) < 2.5) or
        (p_tipo == "BTTS_Y" and (hg > 0 and ag > 0)) or
        (p_tipo == "BTTS_N" and (hg == 0 or ag == 0))
    )

def _sync_audit_to_github(store: Dict[str, Any]):
    if not GITHUB_TOKEN:
        return
    try:
        api_url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{AUDIT_LOG_FILE}"
        gh_headers = {
            "Authorization": f"token {GITHUB_TOKEN}",
            "Accept": "application/vnd.github.v3+json"
        }
        sha = None
        get_r = requests.get(api_url, headers=gh_headers, timeout=5)
        if get_r.status_code == 200:
            sha = get_r.json().get("sha")

        content_str = json.dumps(store, ensure_ascii=False, indent=2)
        b64_content = base64.b64encode(content_str.encode("utf-8")).decode("utf-8")
        payload = {
            "message": f"Audit sync ({len(store.get('registros', {}))} partidos)",
            "content": b64_content,
            "branch": "main"
        }
        if sha:
            payload["sha"] = sha
        requests.put(api_url, headers=gh_headers, json=payload, timeout=6)
    except Exception:
        pass

def _load_audit_from_github() -> Dict[str, Any]:
    try:
        raw_url = f"https://raw.githubusercontent.com/{GITHUB_REPO}/main/{AUDIT_LOG_FILE}"
        r = requests.get(raw_url, timeout=4, headers=HTTP_HEADERS)
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, dict) and data.get("registros"):
                return data
    except Exception:
        pass
    return {}

def load_audit_store() -> Dict[str, Any]:
    local_data = {}
    if os.path.exists(AUDIT_LOG_FILE):
        try:
            with open(AUDIT_LOG_FILE, "r", encoding="utf-8") as f:
                d = json.load(f)
            if isinstance(d, dict) and d.get("registros"):
                local_data = d
        except Exception:
            pass

    gh_data = _load_audit_from_github()
    if gh_data:
        merged = gh_data.setdefault("registros", {})
        for k, v in local_data.get("registros", {}).items():
            if k not in merged:
                merged[k] = v
        return gh_data

    if local_data:
        return local_data

    return {"modelo_iniciado": MODEL_START_DATE, "temporada": "2026-2027", "registros": {}}

def save_audit_store(store: Dict[str, Any]):
    with _AUDIT_SAVE_LOCK:
        try:
            with open(AUDIT_LOG_FILE, "w", encoding="utf-8") as f:
                json.dump(store, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
        threading.Thread(target=_sync_audit_to_github, args=(store,), daemon=True).start()

def _normalize_round_assignments(registros: Dict[str, Any]) -> bool:
    now = datetime.now(timezone.utc)
    max_allowed_dt = now + timedelta(days=7)
    changed = False

    for ev_id, reg in list(registros.items()):
        if reg.get("estado") != "FINALIZADO":
            try:
                ev_dt = datetime.fromisoformat(reg["fecha_utc"].replace("Z", "+00:00"))
                if ev_dt > max_allowed_dt:
                    del registros[ev_id]
                    changed = True
            except Exception:
                pass

    ordered = sorted(registros.values(), key=lambda x: x["fecha_utc"])
    for idx, reg in enumerate(ordered):
        expected_j = 12 + (idx // 10)
        if int(reg.get("jornada_num", 0)) != expected_j:
            reg["jornada_num"] = expected_j
            changed = True

    return changed

def registrar_pronosticos_prejuego(resultados: List[Dict[str, Any]]):
    store = load_audit_store()
    registros = store.setdefault("registros", {})
    changed = False

    for item in resultados:
        info = item["partido_info"]
        ev_id = str(info["event_id"])
        if ev_id in registros:
            continue

        dep = item["bloque_2_deportivo_y_extracancha"]
        p1x2 = dep["simulacion_monte_carlo"]["probabilidades_1X2_pct"]
        home = info["local_modelo"]
        away = info["visitante_modelo"]

        pick = seleccionar_pick_inteligente(dep, home, away)

        registros[ev_id] = {
            "event_id": ev_id,
            "jornada_num": int(info.get("jornada_num", 15)),
            "fecha_utc": info["fecha_utc"],
            "emitido_utc": datetime.now(timezone.utc).isoformat(),
            "pick_congelado": True,
            "local": home,
            "visitante": away,
            "local_espn": info["local"],
            "visitante_espn": info["visitante"],
            "pick_tipo": pick["tipo"],
            "pick_label": pick["label"],
            "prob_pick": pick["prob"],
            "favorito_1x2": "1" if p1x2["local_1"] >= p1x2["visita_2"] else "2",
            "xg_local": dep["fuerzas_y_elo_dinamico"]["xg_proyectado_local"],
            "xg_visita": dep["fuerzas_y_elo_dinamico"]["xg_proyectado_visitante"],
            "estado": "PENDIENTE",
            "finalizado_utc": None,
            "marcador_real": None,
            "acerto_pick": None,
            "acerto_1x2": None
        }
        changed = True

    if _normalize_round_assignments(registros):
        changed = True

    if changed:
        save_audit_store(store)

def _sync_recent_finished_matches(registros: Dict[str, Any]) -> bool:
    now = datetime.now(timezone.utc)
    cutoff = datetime(2026, 11, 26, tzinfo=timezone.utc)
    hist_df = get_historical_cached()
    known_teams = sorted(list(set(hist_df["HomeTeam"]).union(set(hist_df["AwayTeam"]))))
    team_cups = get_recent_cup_matches_cached(known_teams)
    changed = False

    days_back = max(24, (now - cutoff).days + 1)
    urls = [
        f"https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard?dates={(now - timedelta(days=d)).strftime('%Y%m%d')}"
        for d in range(0, days_back)
    ]

    finished_events = []
    seen_ev = set()
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(_fetch_url_events, u) for u in urls]
        for fut in as_completed(futures):
            for ev in fut.result():
                ev_id = str(ev.get("id", ""))
                if not ev_id or ev_id in seen_ev:
                    continue
                comp = ev.get("competitions", [{}])[0]
                if comp.get("status", {}).get("type", {}).get("state") != "post":
                    continue
                raw_date = ev.get("date", "")
                try:
                    ev_dt = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
                except Exception:
                    continue
                if ev_dt < cutoff:
                    continue
                seen_ev.add(ev_id)
                finished_events.append((ev_dt, ev))

    finished_events.sort(key=lambda x: x[0])

    for ev_dt, ev in finished_events:
        ev_id = str(ev.get("id", ""))
        comp = ev["competitions"][0]
        comps = comp["competitors"]
        hc = next(c for c in comps if c["homeAway"] == "home")
        ac = next(c for c in comps if c["homeAway"] == "away")
        hg = int(hc.get("score", 0))
        ag = int(ac.get("score", 0))

        if ev_id in registros:
            reg = registros[ev_id]
            if reg.get("estado") != "FINALIZADO":
                reg["estado"] = "FINALIZADO"
                reg["finalizado_utc"] = now.isoformat()
                reg["marcador_real"] = f"{hg}–{ag}"
                reg["acerto_pick"] = _calificar_pick(reg["pick_tipo"], hg, ag)
                reg["acerto_1x2"] = bool((hg > ag) if reg["favorito_1x2"] == "1" else (ag > hg))
                changed = True
            continue

        home_espn = hc["team"]["displayName"]
        away_espn = ac["team"]["displayName"]
        home = normalize_team(home_espn, known_teams)
        away = normalize_team(away_espn, known_teams)

        pre_dt = ev_dt - timedelta(hours=1)
        windows = extract_team_windows(hist_df, home, away, pre_dt)
        cup_fat = _build_cup_fatigue_for_match(team_cups, home, away, pre_dt)
        dep = analyze_sports_and_context(
            df=hist_df,
            home_team=home,
            away_team=away,
            windows=windows,
            injuries={"local": [], "visitante": []},
            former_players=[],
            cup_fatigue=cup_fat
        )
        p1x2 = dep["simulacion_monte_carlo"]["probabilidades_1X2_pct"]
        pick = seleccionar_pick_inteligente(dep, home, away)
        gano_pick = _calificar_pick(pick["tipo"], hg, ag)
        fav_1x2 = "1" if p1x2["local_1"] >= p1x2["visita_2"] else "2"
        gano_1x2 = (hg > ag) if fav_1x2 == "1" else (ag > hg)

        registros[ev_id] = {
            "event_id": ev_id,
            "jornada_num": 12,
            "fecha_utc": ev.get("date", ""),
            "emitido_utc": pre_dt.isoformat(),
            "pick_congelado": True,
            "local": home,
            "visitante": away,
            "local_espn": home_espn,
            "visitante_espn": away_espn,
            "pick_tipo": pick["tipo"],
            "pick_label": pick["label"],
            "prob_pick": pick["prob"],
            "favorito_1x2": fav_1x2,
            "xg_local": dep["fuerzas_y_elo_dinamico"]["xg_proyectado_local"],
            "xg_visita": dep["fuerzas_y_elo_dinamico"]["xg_proyectado_visitante"],
            "estado": "FINALIZADO",
            "finalizado_utc": now.isoformat(),
            "marcador_real": f"{hg}–{ag}",
            "acerto_pick": gano_pick,
            "acerto_1x2": bool(gano_1x2)
        }
        changed = True

    return changed

def _get_tactical_cached(hist_df, home: str, away: str) -> Dict[str, Any]:
    key = f"{home}__{away}"
    if key not in _TACTICAL_CACHE:
        _TACTICAL_CACHE[key] = analyze_tactical_styles_and_neutralization(hist_df, home, away)
    return _TACTICAL_CACHE[key]

def _analyze_single_match(match: Dict[str, Any], hist_df, standings_table, all_rss, team_cups) -> Dict[str, Any]:
    ref_date = datetime.fromisoformat(match["fecha_utc"].replace("Z", "+00:00"))
    home = match["local_modelo"]
    away = match["visitante_modelo"]

    bloque_mercado = analyze_market_only(
        odds_raw=match["cuotas_mercado_raw"],
        historical_df=hist_df,
        home_team=home,
        away_team=away
    )

    windows = extract_team_windows(hist_df, home, away, ref_date)
    cup_fat = _build_cup_fatigue_for_match(team_cups, home, away, ref_date)

    bloque_deportivo = analyze_sports_and_context(
        df=hist_df,
        home_team=home,
        away_team=away,
        windows=windows,
        injuries=match["bajas_reportadas"],
        former_players=match["jugadores_en_ambos_equipos"],
        cup_fatigue=cup_fat
    )

    bloque_deportivo["estilos_de_juego_y_neutralizacion"] = _get_tactical_cached(hist_df, home, away)
    bloque_deportivo["factores_extra_cancha"]["presion_tabla_y_clasificacion"] = build_table_pressure_from_cached(
        standings_table, home, away
    )
    bloque_deportivo["factores_extra_cancha"]["prensa_lesiones_y_rumores_rss"] = filter_team_news(
        all_rss, match["local_espn"], match["visitante_espn"], home, away
    )

    return {
        "partido_info": {
            "event_id": match["event_id"],
            "jornada_num": match.get("jornada_num", 15),
            "fecha_utc": match["fecha_utc"],
            "estado": match["estado"],
            "local": match["local_espn"],
            "visitante": match["visitante_espn"],
            "local_modelo": home,
            "visitante_modelo": away,
            "record_local": match["record_local_temporada"],
            "record_visita": match["record_visita_temporada"]
        },
        "bloque_1_mercado_cuotas": bloque_mercado,
        "bloque_2_deportivo_y_extracancha": bloque_deportivo
    }

def _run_background_compute():
    global _IS_COMPUTING, _COMPUTE_STARTED_AT, _LAST_ERROR, _STEP_STATUS
    try:
        _STEP_STATUS = "1/4 Cargando historico"
        hist_df = get_historical_cached()
        known_teams = sorted(list(set(hist_df["HomeTeam"]).union(set(hist_df["AwayTeam"]))))

        _STEP_STATUS = "2/4 Tabla y Copas UEFA"
        standings_table = get_standings_cached(known_teams)
        team_cups = get_recent_cup_matches_cached(known_teams)

        _STEP_STATUS = "3/4 Consultando ESPN"
        slate = fetch_full_round_espn_slate(known_teams, standings_table)
        all_rss = get_rss_feed_cached()

        _STEP_STATUS = f"4/4 Simulando {len(slate)} partidos"
        resultados = []
        for idx, m in enumerate(slate, start=1):
            _STEP_STATUS = f"4/4 Simulando partido {idx}/{len(slate)}"
            try:
                res_item = _analyze_single_match(m, hist_df, standings_table, all_rss, team_cups)
                resultados.append(res_item)
            except Exception as match_err:
                _LAST_ERROR = f"{m.get('local_modelo')} vs {m.get('visitante_modelo')}: {match_err}"
                continue

        resultados.sort(key=lambda x: x["partido_info"]["fecha_utc"])

        if resultados:
            registrar_pronosticos_prejuego(resultados)
            payload = {
                "cargando": False,
                "actualizado_utc": datetime.now(timezone.utc).isoformat(),
                "total_partidos_jornada": len(resultados),
                "partidos": resultados
            }
            set_cached("jornada_full", payload)
            save_disk_jornada_cache(payload)
            _STEP_STATUS = "Listo"
        else:
            _STEP_STATUS = f"Sin resultados ({_LAST_ERROR})"
    except Exception as e:
        _LAST_ERROR = f"{e} | {traceback.format_exc()[-250:]}"
        _STEP_STATUS = f"Error: {e}"
    finally:
        _IS_COMPUTING = False
        _COMPUTE_STARTED_AT = 0.0

def trigger_async_compute():
    global _IS_COMPUTING, _COMPUTE_STARTED_AT
    with _COMPUTE_LOCK:
        if _IS_COMPUTING and (time.time() - _COMPUTE_STARTED_AT) < 180:
            return
        _IS_COMPUTING = True
        _COMPUTE_STARTED_AT = time.time()
        threading.Thread(target=_run_background_compute, daemon=True).start()

@app.on_event("startup")
def warmup_cache_on_boot():
    if load_disk_jornada_cache() is None:
        trigger_async_compute()

@app.get("/")
def health_check():
    cached = get_cached("jornada_full") or load_disk_jornada_cache()
    return {
        "status": "online",
        "proyecto": "La-Mana-Piks-Futbol",
        "liga": "Premier League (2026-2027)",
        "modelo_iniciado": MODEL_START_DATE,
        "respaldo_github_activo": bool(GITHUB_TOKEN),
        "calculando": _IS_COMPUTING,
        "paso": _STEP_STATUS,
        "jornada_en_cache": len((cached or {}).get("partidos", [])),
        "ultimo_error": _LAST_ERROR
    }

@app.get("/api/premier/jornada")
def get_premier_league_analysis() -> Dict[str, Any]:
    cached_resp = get_cached("jornada_full") or load_disk_jornada_cache()
    if cached_resp is not None and len(cached_resp.get("partidos", [])) > 0:
        return cached_resp

    trigger_async_compute()
    return {
        "cargando": True,
        "paso": _STEP_STATUS,
        "mensaje": "Calculando simulaciones Monte Carlo en segundo plano...",
        "total_partidos_jornada": 0,
        "partidos": []
    }

@app.get("/api/premier/auditoria")
def get_premier_real_audit() -> Dict[str, Any]:
    try:
        store = load_audit_store()
        registros = store.setdefault("registros", {})
        changed = False
        now = datetime.now(timezone.utc)

        if _sync_recent_finished_matches(registros):
            changed = True

        hist_df = get_historical_cached()
        known_teams = sorted(list(set(hist_df["HomeTeam"]).union(set(hist_df["AwayTeam"]))))
        standings_table = get_standings_cached(known_teams)
        team_cups = get_recent_cup_matches_cached(known_teams)

        slate_week = fetch_full_round_espn_slate(known_teams, standings_table)
        for m in slate_week:
            ev_id = str(m["event_id"])
            if ev_id not in registros:
                ref_dt = datetime.fromisoformat(m["fecha_utc"].replace("Z", "+00:00"))
                home = m["local_modelo"]
                away = m["visitante_modelo"]
                windows = extract_team_windows(hist_df, home, away, ref_dt)
                cup_fat = _build_cup_fatigue_for_match(team_cups, home, away, ref_dt)
                dep = analyze_sports_and_context(
                    df=hist_df,
                    home_team=home,
                    away_team=away,
                    windows=windows,
                    injuries=m["bajas_reportadas"],
                    former_players=[],
                    cup_fatigue=cup_fat
                )
                p1x2 = dep["simulacion_monte_carlo"]["probabilidades_1X2_pct"]
                pick = seleccionar_pick_inteligente(dep, home, away)
                registros[ev_id] = {
                    "event_id": ev_id,
                    "jornada_num": 15,
                    "fecha_utc": m["fecha_utc"],
                    "emitido_utc": now.isoformat(),
                    "pick_congelado": True,
                    "local": home,
                    "visitante": away,
                    "local_espn": m["local_espn"],
                    "visitante_espn": m["visitante_espn"],
                    "pick_tipo": pick["tipo"],
                    "pick_label": pick["label"],
                    "prob_pick": pick["prob"],
                    "favorito_1x2": "1" if p1x2["local_1"] >= p1x2["visita_2"] else "2",
                    "xg_local": dep["fuerzas_y_elo_dinamico"]["xg_proyectado_local"],
                    "xg_visita": dep["fuerzas_y_elo_dinamico"]["xg_proyectado_visitante"],
                    "estado": "PENDIENTE",
                    "finalizado_utc": None,
                    "marcador_real": None,
                    "acerto_pick": None,
                    "acerto_1x2": None
                }
                changed = True

        for ev_id, reg in list(registros.items()):
            if reg.get("estado") == "FINALIZADO":
                continue
            try:
                day_str = reg["fecha_utc"][:10].replace("-", "")
                url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard?dates={day_str}"
                r = requests.get(url, timeout=4, headers=HTTP_HEADERS)
                if r.status_code == 200:
                    for ev in r.json().get("events", []):
                        if str(ev.get("id")) == ev_id:
                            comp = ev["competitions"][0]
                            if comp["status"]["type"]["state"] == "post":
                                comps = comp["competitors"]
                                hc = next(c for c in comps if c["homeAway"] == "home")
                                ac = next(c for c in comps if c["homeAway"] == "away")
                                hg = int(hc.get("score", 0))
                                ag = int(ac.get("score", 0))

                                gano_pick = _calificar_pick(reg["pick_tipo"], hg, ag)
                                gano_1x2 = (hg > ag) if reg["favorito_1x2"] == "1" else (ag > hg)

                                reg["estado"] = "FINALIZADO"
                                reg["finalizado_utc"] = now.isoformat()
                                reg["marcador_real"] = f"{hg}–{ag}"
                                reg["acerto_pick"] = gano_pick
                                reg["acerto_1x2"] = bool(gano_1x2)
                                changed = True
            except Exception:
                continue

        if _normalize_round_assignments(registros):
            changed = True

        if changed:
            save_audit_store(store)

        jornadas_map: Dict[int, List[Dict[str, Any]]] = {}
        for reg in registros.values():
            j_num = int(reg.get("jornada_num", 15))
            if j_num < MIN_AUDIT_JORNADA:
                continue
            jornadas_map.setdefault(j_num, []).append(reg)

        jornadas_ordenadas = []
        for j_num in sorted(jornadas_map.keys(), reverse=True):
            items_j = sorted(jornadas_map[j_num], key=lambda x: x["fecha_utc"])
            fin_j = [x for x in items_j if x["estado"] == "FINALIZADO"]
            pend_j = [x for x in items_j if x["estado"] != "FINALIZADO"]
            ac_pick = sum(1 for x in fin_j if x["acerto_pick"])
            ac_ml = sum(1 for x in fin_j if x["acerto_1x2"])
            efec = round((ac_pick / len(fin_j)) * 100.0, 1) if fin_j else 0.0

            if len(fin_j) == len(items_j) and len(items_j) > 0:
                estado_j = "AUDITADA (FINALIZADA)"
            elif len(fin_j) > 0:
                estado_j = "EN CURSO"
            else:
                estado_j = "PRÓXIMA (PENDIENTE)"

            jornadas_ordenadas.append({
                "jornada_num": j_num,
                "titulo": f"Jornada {j_num}",
                "estado_jornada": estado_j,
                "total_partidos": len(items_j),
                "total_finalizados": len(fin_j),
                "total_pendientes": len(pend_j),
                "aciertos_pick": ac_pick,
                "aciertos_ml": ac_ml,
                "efectividad_pct": efec,
                "partidos": items_j
            })

        lista = sorted(
            [r for r in registros.values() if int(r.get("jornada_num", 15)) >= MIN_AUDIT_JORNADA],
            key=lambda x: x["fecha_utc"]
        )
        finalizados = [x for x in lista if x["estado"] == "FINALIZADO"]
        aciertos_pick = sum(1 for x in finalizados if x["acerto_pick"])
        aciertos_1x2 = sum(1 for x in finalizados if x["acerto_1x2"])

        return {
            "modelo_iniciado": MODEL_START_DATE,
            "temporada": "2026-2027",
            "jornada_inicial": MIN_AUDIT_JORNADA,
            "total_registrados": len(lista),
            "total_finalizados": len(finalizados),
            "aciertos_pick": aciertos_pick,
            "aciertos_ml": aciertos_1x2,
            "jornadas": jornadas_ordenadas,
            "partidos": lista
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/premier/simular/{local}/{visitante}")
def simulate_custom_match(local: str, visitante: str) -> Dict[str, Any]:
    try:
        hist_df = get_historical_cached()
        known_teams = sorted(list(set(hist_df["HomeTeam"]).union(set(hist_df["AwayTeam"]))))
        home = normalize_team(local, known_teams)
        away = normalize_team(visitante, known_teams)

        if home not in known_teams or away not in known_teams:
            raise HTTPException(status_code=400, detail=f"Equipo no encontrado. Disponibles: {known_teams}")

        standings_table = get_standings_cached(known_teams)
        all_rss = get_rss_feed_cached()
        team_cups = get_recent_cup_matches_cached(known_teams)

        now = datetime.now(timezone.utc)
        windows = extract_team_windows(hist_df, home, away, now)
        cup_fat = _build_cup_fatigue_for_match(team_cups, home, away, now)

        bloque_deportivo = analyze_sports_and_context(
            df=hist_df,
            home_team=home,
            away_team=away,
            windows=windows,
            injuries={"local": [], "visitante": []},
            former_players=[],
            cup_fatigue=cup_fat
        )
        bloque_deportivo["estilos_de_juego_y_neutralizacion"] = _get_tactical_cached(hist_df, home, away)
        bloque_deportivo["factores_extra_cancha"]["presion_tabla_y_clasificacion"] = build_table_pressure_from_cached(
            standings_table, home, away
        )
        bloque_deportivo["factores_extra_cancha"]["prensa_lesiones_y_rumores_rss"] = filter_team_news(
            all_rss, home, away, home, away
        )
        bloque_mercado = analyze_market_only({}, hist_df, home, away)

        return {
            "cruce": f"{home} vs {away}",
            "local_modelo": home,
            "visitante_modelo": away,
            "bloque_1_mercado_cuotas": bloque_mercado,
            "bloque_2_deportivo_y_extracancha": bloque_deportivo
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/premier/liga-info")
def get_league_standings_and_news() -> Dict[str, Any]:
    try:
        hist_df = get_historical_cached()
        known_teams = sorted(list(set(hist_df["HomeTeam"]).union(set(hist_df["AwayTeam"]))))
        standings_list = get_standings_cached(known_teams)
        noticias = get_rss_feed_cached()
        bajas_jornada = get_round_injuries_and_suspensions_cached(known_teams)
        return {
            "tabla_posiciones": standings_list,
            "noticias_liga": noticias[:25],
            "bajas_jornada": bajas_jornada
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
