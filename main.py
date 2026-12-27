from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
from typing import Dict, Any, List, Optional
import threading
import traceback
import base64
import socket
import os
import json
import time
import requests
from data_fetcher import load_historical_data, extract_team_windows, normalize_team
from model_engine import analyze_market_only, analyze_sports_and_context
from context_analyzer import (
    analyze_tactical_styles_and_neutralization,
)

socket.setdefaulttimeout(8)

app = FastAPI(
    title="La Maña Picks - Motor Cuantitativo Fútbol",
    description="Análisis independiente de Mercado (Cuotas) y Rendimiento Deportivo/Extra-Cancha basado 100% en datos reales.",
    version="6.9.0"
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
_WEATHER_CACHE: Dict[str, Dict[str, Any]] = {}
_COMPUTE_LOCK = threading.Lock()
_AUDIT_SAVE_LOCK = threading.Lock()
_IS_COMPUTING = False
_COMPUTE_STARTED_AT = 0.0
_LAST_ERROR = ""
_STEP_STATUS = "Iniciando"
CACHE_TTL_SECONDS = 1800
DISK_CACHE_FILE = "jornada_cache_v5.json"
AUDIT_LOG_FILE = "auditoria_oficial_jornadas.json"
MODEL_START_DATE = "2026-11-25"
MIN_AUDIT_JORNADA = 12
MIN_ODDS_ALLOWED = 1.52
MX_TZ = ZoneInfo("America/Mexico_City")
GITHUB_REPO = os.getenv("GITHUB_REPO", "STATICXPIKS/La-Mana-Piks-Futbol")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json"
}

MESES_ES = {
    1: "ENE", 2: "FEB", 3: "MAR", 4: "ABR", 5: "MAY", 6: "JUN",
    7: "JUL", 8: "AGO", 9: "SEP", 10: "OCT", 11: "NOV", 12: "DIC"
}

STADIUMS_DB: Dict[str, Dict[str, Any]] = {
    "Arsenal": {"estadio": "Emirates Stadium", "ciudad": "Londres", "lat": 51.5549, "lon": -0.1084},
    "Aston Villa": {"estadio": "Villa Park", "ciudad": "Birmingham", "lat": 52.5092, "lon": -1.8848},
    "Bournemouth": {"estadio": "Vitality Stadium", "ciudad": "Bournemouth", "lat": 50.7352, "lon": -1.8383},
    "Brentford": {"estadio": "Gtech Community Stadium", "ciudad": "Londres", "lat": 51.4907, "lon": -0.2886},
    "Brighton": {"estadio": "Amex Stadium", "ciudad": "Brighton", "lat": 50.8616, "lon": -0.0837},
    "Chelsea": {"estadio": "Stamford Bridge", "ciudad": "Londres", "lat": 51.4817, "lon": -0.1910},
    "Coventry": {"estadio": "Coventry Building Society Arena", "ciudad": "Coventry", "lat": 52.4481, "lon": -1.4956},
    "Crystal Palace": {"estadio": "Selhurst Park", "ciudad": "Londres", "lat": 51.3983, "lon": -0.0855},
    "Everton": {"estadio": "Hill Dickinson Stadium", "ciudad": "Liverpool", "lat": 53.4278, "lon": -3.0031},
    "Fulham": {"estadio": "Craven Cottage", "ciudad": "Londres", "lat": 51.4749, "lon": -0.2217},
    "Hull": {"estadio": "MKM Stadium", "ciudad": "Kingston upon Hull", "lat": 53.7465, "lon": -0.3680},
    "Ipswich": {"estadio": "Portman Road", "ciudad": "Ipswich", "lat": 52.0544, "lon": 1.1455},
    "Leeds": {"estadio": "Elland Road", "ciudad": "Leeds", "lat": 53.7775, "lon": -1.5722},
    "Liverpool": {"estadio": "Anfield", "ciudad": "Liverpool", "lat": 53.4308, "lon": -2.9608},
    "Man City": {"estadio": "Etihad Stadium", "ciudad": "Mánchester", "lat": 53.4831, "lon": -2.2004},
    "Man United": {"estadio": "Old Trafford", "ciudad": "Mánchester", "lat": 53.4631, "lon": -2.2913},
    "Newcastle": {"estadio": "St James' Park", "ciudad": "Newcastle", "lat": 54.9756, "lon": -1.6217},
    "Nott'm Forest": {"estadio": "The City Ground", "ciudad": "Nottingham", "lat": 52.9400, "lon": -1.1328},
    "Sunderland": {"estadio": "Stadium of Light", "ciudad": "Sunderland", "lat": 54.9146, "lon": -1.3884},
    "Tottenham": {"estadio": "Tottenham Hotspur Stadium", "ciudad": "Londres", "lat": 51.6042, "lon": -0.0662},
}

def _safe_dict(val: Any) -> Dict[str, Any]:
    return val if isinstance(val, dict) else {}

def _safe_list(val: Any) -> List[Any]:
    return val if isinstance(val, list) else []

def _format_sealed_mx(iso_str: Optional[str]) -> str:
    if not iso_str:
        return "08:00 PM CDMX"
    try:
        dt_utc = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        dt_mx = dt_utc.astimezone(MX_TZ)
        mes = MESES_ES.get(dt_mx.month, "")
        hora_str = dt_mx.strftime("%I:%M %p")
        return f"{dt_mx.day:02d} {mes} · {hora_str} CDMX"
    except Exception:
        return "08:00 PM CDMX"

def _make_hash_id(ev_id: str) -> str:
    s = str(ev_id or "").strip()
    return s[-6:].upper() if s else "SEALED"

def get_cached(key: str):
    item = _CACHE.get(key)
    if item and (time.time() - item["ts"]) < CACHE_TTL_SECONDS:
        return item["data"]
    return None

def set_cached(key: str, data: Any):
    _CACHE[key] = {"ts": time.time(), "data": data}

def _wmo_weather_to_spanish(code: int) -> str:
    if code == 0:
        return "Despejado"
    if code in (1, 2, 3):
        return "Parcialmente nublado"
    if code in (45, 48):
        return "Niebla"
    if code in (51, 53, 55, 56, 57):
        return "Llovizna"
    if code in (61, 63, 65, 66, 67, 80, 81, 82):
        return "Lluvia"
    if code in (71, 73, 75, 77, 85, 86):
        return "Nieve / Aguanieve"
    if code in (95, 96, 99):
        return "Tormenta eléctrica"
    return "Nublado"

def get_stadium_and_weather(home_team: str, fecha_utc: str, espn_venue: str = "") -> Dict[str, Any]:
    st_meta = STADIUMS_DB.get(home_team, {"estadio": espn_venue or "Estadio Premier League", "ciudad": "Inglaterra", "lat": 52.4862, "lon": -1.8904})
    estadio_nombre = espn_venue.strip() if espn_venue and espn_venue.strip() else st_meta["estadio"]
    ciudad = st_meta["ciudad"]
    lat, lon = st_meta["lat"], st_meta["lon"]

    cache_key = f"{home_team}__{fecha_utc[:13]}"
    if cache_key in _WEATHER_CACHE:
        res = dict(_WEATHER_CACHE[cache_key])
        res["estadio"] = estadio_nombre
        return res

    clima_info = {
        "estadio": estadio_nombre,
        "ciudad": ciudad,
        "condicion": "Nublado / Templado",
        "temperatura_c": None,
        "viento_kmh": None,
        "lluvia_mm": 0.0,
        "factor_xg_clima": 1.0,
        "resumen_clima": "Condiciones estándar de juego"
    }

    try:
        ev_dt = datetime.fromisoformat(fecha_utc.replace("Z", "+00:00"))
        target_hour = ev_dt.strftime("%Y-%m-%dT%H:00")
        url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            f"&hourly=temperature_2m,precipitation,weather_code,wind_speed_10m&timezone=UTC&forecast_days=10"
        )
        r = requests.get(url, timeout=4, headers=HTTP_HEADERS)
        if r.status_code == 200:
            hourly = _safe_dict(_safe_dict(r.json()).get("hourly"))
            times = _safe_list(hourly.get("time"))
            if target_hour in times:
                idx = times.index(target_hour)
                temp = _safe_list(hourly.get("temperature_2m"))[idx]
                precip = float(_safe_list(hourly.get("precipitation"))[idx] or 0.0)
                wcode = int(_safe_list(hourly.get("weather_code"))[idx] or 3)
                wind = float(_safe_list(hourly.get("wind_speed_10m"))[idx] or 0.0)
                cond_es = _wmo_weather_to_spanish(wcode)

                f_clima = 1.0
                if precip >= 2.0 or wind >= 34.0:
                    f_clima = 0.96
                elif precip >= 0.6 or wind >= 26.0:
                    f_clima = 0.985

                clima_info.update({
                    "condicion": cond_es,
                    "temperatura_c": round(float(temp), 1),
                    "viento_kmh": round(wind, 1),
                    "lluvia_mm": round(precip, 1),
                    "factor_xg_clima": f_clima,
                    "resumen_clima": f"{cond_es} · {round(float(temp), 1)}°C · Viento {round(wind)} km/h"
                })
                _WEATHER_CACHE[cache_key] = clima_info
    except Exception:
        pass

    return clima_info

def _translate_to_spanish(text: str) -> str:
    clean = (text or "").strip()
    if not clean:
        return ""
    if clean in _TRANSLATION_CACHE:
        return _TRANSLATION_CACHE[clean]
    try:
        resp = requests.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "en", "tl": "es", "dt": "t", "q": clean},
            timeout=4,
            headers=HTTP_HEADERS
        )
        if resp.status_code == 200:
            data = resp.json()
            translated = "".join(part[0] for part in _safe_list(data[0]) if part and part[0])
            if translated and translated.lower() != clean.lower():
                _TRANSLATION_CACHE[clean] = translated
                return translated
    except Exception:
        pass
    return clean

def load_disk_jornada_cache():
    if os.path.exists(DISK_CACHE_FILE):
        try:
            with open(DISK_CACHE_FILE, "r", encoding="utf-8") as f:
                saved = _safe_dict(json.load(f))
            if (time.time() - saved.get("ts", 0)) < CACHE_TTL_SECONDS:
                data = _safe_dict(saved.get("data"))
                if len(_safe_list(data.get("partidos"))) > 0:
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

    espn_es_urls = [
        "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/news?lang=es&region=mx&limit=20",
        "https://site.api.espn.com/apis/site/v2/sports/soccer/uefa.champions/news?lang=es&region=mx&limit=10"
    ]
    for api_u in espn_es_urls:
        try:
            r = requests.get(api_u, timeout=5, headers=HTTP_HEADERS)
            if r.status_code == 200:
                articles = _safe_list(_safe_dict(r.json()).get("articles"))
                for art in articles:
                    art = _safe_dict(art)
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

    if len(noticias) < 10:
        try:
            r_en = requests.get(
                "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/news?limit=12",
                timeout=5,
                headers=HTTP_HEADERS
            )
            if r_en.status_code == 200:
                for art in _safe_list(_safe_dict(r_en.json()).get("articles"))[:12]:
                    art = _safe_dict(art)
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
            return _safe_list(_safe_dict(resp.json()).get("events"))
    except Exception:
        pass
    return []

def _fetch_espn_event_odds(event_id: str) -> Dict[str, Any]:
    try:
        url = f"https://sports.core.api.espn.com/v2/sports/soccer/leagues/eng.1/events/{event_id}/competitions/{event_id}/odds"
        r = requests.get(url, timeout=4, headers=HTTP_HEADERS)
        if r.status_code == 200:
            items = _safe_list(_safe_dict(r.json()).get("items"))
            if items:
                p = _safe_dict(items[0])
                return {
                    "proveedor": _safe_dict(p.get("provider")).get("name") or "ESPN Odds",
                    "over_under_linea": p.get("overUnder"),
                    "home_moneyline": _safe_dict(p.get("homeTeamOdds")).get("moneyLine"),
                    "away_moneyline": _safe_dict(p.get("awayTeamOdds")).get("moneyLine"),
                    "draw_moneyline": _safe_dict(p.get("drawOdds")).get("moneyLine"),
                }
    except Exception:
        pass
    return {}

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
            for ev in _safe_list(fut.result()):
                ev_d = _safe_dict(ev)
                comps = _safe_list(ev_d.get("competitions"))
                comp = _safe_dict(comps[0]) if comps else {}
                for inj_group in _safe_list(comp.get("injuries")):
                    inj_g = _safe_dict(inj_group)
                    team_d = _safe_dict(inj_g.get("team"))
                    t_espn = team_d.get("displayName", "")
                    t_norm = normalize_team(t_espn, known_teams)
                    abbr = team_d.get("abbreviation", t_norm[:3].upper())
                    for item in _safe_list(inj_g.get("injuries")):
                        item_d = _safe_dict(item)
                        ath_obj = _safe_dict(item_d.get("athlete"))
                        ath = ath_obj.get("displayName", "")
                        pos_abbr = _safe_dict(ath_obj.get("position")).get("abbreviation", "")
                        st_raw = item_d.get("status", "")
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
            for ev in _safe_list(events):
                ev_d = _safe_dict(ev)
                comps = _safe_list(ev_d.get("competitions"))
                comp = _safe_dict(comps[0]) if comps else {}
                state = _safe_dict(_safe_dict(comp.get("status")).get("type")).get("state", "")
                if state != "post":
                    continue
                raw_date = ev_d.get("date", "")
                try:
                    ev_dt = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
                except Exception:
                    continue

                for c in _safe_list(comp.get("competitors")):
                    c_d = _safe_dict(c)
                    t_espn = _safe_dict(c_d.get("team")).get("displayName", "")
                    t_norm = normalize_team(t_espn, known_teams)
                    if t_norm in known_teams:
                        team_cups.setdefault(t_norm, []).append({
                            "torneo": torneo_name,
                            "fecha_dt": ev_dt,
                            "fue_visitante": c_d.get("homeAway") == "away"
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
        url = "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/standings"
        resp = requests.get(url, timeout=5, headers=HTTP_HEADERS)
        data = _safe_dict(resp.json())
        children = _safe_list(data.get("children"))
        entries = _safe_list(_safe_dict(_safe_dict(children[0]).get("standings")).get("entries")) if children else []
        for idx, entry in enumerate(entries, start=1):
            entry_d = _safe_dict(entry)
            team_obj = _safe_dict(entry_d.get("team"))
            t_norm = normalize_team(team_obj.get("displayName", ""), known_teams)
            logos = _safe_list(team_obj.get("logos"))
            logo_url = _safe_dict(logos[0]).get("href", "") if logos else ""
            stats = {}
            for s in _safe_list(entry_d.get("stats")):
                s_d = _safe_dict(s)
                val = s_d.get("value") if s_d.get("value") is not None else s_d.get("displayValue", 0)
                try:
                    stats[s_d.get("name", "")] = float(val)
                except Exception:
                    stats[s_d.get("name", "")] = 0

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
                "equipo_espn": team_obj.get("displayName", ""),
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

def _get_next_round_number(standings_table: list) -> int:
    if standings_table:
        max_jj = max((r.get("jj", 0) for r in standings_table), default=0)
        if 1 <= max_jj <= 37:
            return max_jj + 1
    return 16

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
    for ev in _safe_list(events):
        ev_d = _safe_dict(ev)
        ev_id = str(ev_d.get("id", ""))
        if not ev_id or ev_id in seen_ids:
            continue
        comps = _safe_list(ev_d.get("competitions"))
        if not comps:
            continue
        comp = _safe_dict(comps[0])
        state = _safe_dict(_safe_dict(comp.get("status")).get("type")).get("state", "")
        if state == "post":
            continue

        raw_date = ev_d.get("date", "")
        if not raw_date:
            continue
        try:
            ev_dt = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
        except Exception:
            continue

        if ev_dt < (now_dt - timedelta(hours=3)) or ev_dt > limit_dt:
            continue

        competitors = [_safe_dict(c) for c in _safe_list(comp.get("competitors"))]
        home_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not home_c or not away_c:
            continue

        seen_ids.add(ev_id)

        home_espn = _safe_dict(home_c.get("team")).get("displayName", "")
        away_espn = _safe_dict(away_c.get("team")).get("displayName", "")
        home_norm = normalize_team(home_espn, known_teams)
        away_norm = normalize_team(away_espn, known_teams)
        venue_name = _safe_dict(comp.get("venue")).get("fullName", "")

        odds_data: Dict[str, Any] = {}
        odds_list = _safe_list(comp.get("odds"))
        if odds_list:
            primary_odds = _safe_dict(odds_list[0])
            odds_data = {
                "proveedor": _safe_dict(primary_odds.get("provider")).get("name") or "Mercado",
                "over_under_linea": primary_odds.get("overUnder"),
                "home_moneyline": _safe_dict(primary_odds.get("homeTeamOdds")).get("moneyLine"),
                "away_moneyline": _safe_dict(primary_odds.get("awayTeamOdds")).get("moneyLine"),
                "draw_moneyline": _safe_dict(primary_odds.get("drawOdds")).get("moneyLine"),
            }
        else:
            odds_data = _fetch_espn_event_odds(ev_id)

        injuries_home, injuries_away = [], []
        for inj_group in _safe_list(comp.get("injuries")):
            inj_g = _safe_dict(inj_group)
            t_name = normalize_team(_safe_dict(inj_g.get("team")).get("displayName", ""), known_teams)
            for item in _safe_list(inj_g.get("injuries")):
                item_d = _safe_dict(item)
                ath = _safe_dict(item_d.get("athlete")).get("displayName", "")
                st = _traducir_estatus_baja(item_d.get("status", ""))
                if ath:
                    label = f"{ath} ({st})" if st else ath
                    if t_name == home_norm:
                        injuries_home.append(label)
                    elif t_name == away_norm:
                        injuries_away.append(label)

        home_recs = _safe_list(home_c.get("records"))
        away_recs = _safe_list(away_c.get("records"))
        rec_home = _safe_dict(home_recs[0]).get("summary", "") if home_recs else ""
        rec_away = _safe_dict(away_recs[0]).get("summary", "") if away_recs else ""

        parsed.append({
            "event_id": ev_id,
            "jornada_num": 16,
            "fecha_utc": raw_date,
            "estadio_espn": venue_name,
            "estado": _safe_dict(_safe_dict(comp.get("status")).get("type")).get("description", "Scheduled"),
            "local_espn": home_espn,
            "visitante_espn": away_espn,
            "local_modelo": home_norm,
            "visitante_modelo": away_norm,
            "record_local_temporada": rec_home,
            "record_visita_temporada": rec_away,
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
    next_j = _get_next_round_number(standings_table)
    for item in slate:
        item["jornada_num"] = next_j
    return slate

def seleccionar_pick_ideal_con_momio(
    dep: Dict[str, Any],
    mercado: Dict[str, Any],
    home: str,
    away: str
) -> Dict[str, Any]:
    mc = dep["simulacion_monte_carlo"]
    p1x2 = mc["probabilidades_1X2_pct"]
    pgol = mc["mercados_goles_pct"]
    pcorn = mc.get("mercados_corners_pct", {})
    pcards = mc.get("mercados_tarjetas_pct", {})
    elo = dep["fuerzas_y_elo_dinamico"]

    xg_h = float(elo.get("xg_proyectado_local", 1.35))
    xg_a = float(elo.get("xg_proyectado_visitante", 1.15))
    xg_tot = xg_h + xg_a

    p1 = float(p1x2["local_1"])
    p2 = float(p1x2["visita_2"])
    pX = float(p1x2["empate_X"])
    p1x = round(p1 + pX, 1)
    px2 = round(p2 + pX, 1)
    p12 = round(p1 + p2, 1)

    cuotas_dec = _safe_dict(_safe_dict(mercado).get("cuotas_decimales"))

    def est_cuota(prob_pct: float, mkt_odd: Optional[float] = None) -> float:
        if mkt_odd and float(mkt_odd) >= 1.05:
            return round(float(mkt_odd), 2)
        if prob_pct <= 0:
            return 1.0
        return round(max(1.05, (100.0 / prob_pct) * 0.955), 2)

    c_1 = est_cuota(p1, cuotas_dec.get("local_1"))
    c_2 = est_cuota(p2, cuotas_dec.get("visita_2"))
    c_1x = est_cuota(p1x)
    c_x2 = est_cuota(px2)
    c_12 = est_cuota(p12)
    c_o25 = est_cuota(pgol["over_2_5"])
    c_u25 = est_cuota(pgol["under_2_5"])
    c_btts_y = est_cuota(pgol["ambos_anotan_SI"])
    c_btts_n = est_cuota(pgol["ambos_anotan_NO"])

    if p1 >= 52.0 and (p1 - p2) >= 15.0 and c_1 >= MIN_ODDS_ALLOWED:
        return {"tipo": "1", "label": f"{home} gana (ML)", "prob": p1, "momio": c_1}
    if p2 >= 52.0 and (p2 - p1) >= 15.0 and c_2 >= MIN_ODDS_ALLOWED:
        return {"tipo": "2", "label": f"{away} gana (ML)", "prob": p2, "momio": c_2}

    candidatos = []
    if c_1x >= MIN_ODDS_ALLOWED and p1x >= 55.0:
        candidatos.append({"tipo": "1X", "label": f"{home} o Empate (1X)", "prob": p1x, "momio": c_1x})
    if c_x2 >= MIN_ODDS_ALLOWED and px2 >= 55.0:
        candidatos.append({"tipo": "X2", "label": f"{away} o Empate (X2)", "prob": px2, "momio": c_x2})
    if c_12 >= MIN_ODDS_ALLOWED and p12 >= 56.0 and pX <= 23.5:
        candidatos.append({"tipo": "12", "label": f"{home} o {away} (Sin Empate · 12)", "prob": p12, "momio": c_12})

    if c_o25 >= MIN_ODDS_ALLOWED and pgol["over_2_5"] >= 54.0 and xg_tot >= 2.55:
        candidatos.append({"tipo": "O25", "label": "Over 2.5 Goles", "prob": pgol["over_2_5"], "momio": c_o25})
    if c_u25 >= MIN_ODDS_ALLOWED and pgol["under_2_5"] >= 55.0 and xg_tot <= 2.18:
        candidatos.append({"tipo": "U25", "label": "Under 2.5 Goles", "prob": pgol["under_2_5"], "momio": c_u25})
    if c_btts_y >= MIN_ODDS_ALLOWED and pgol["ambos_anotan_SI"] >= 54.5 and xg_h >= 1.10 and xg_a >= 1.10:
        candidatos.append({"tipo": "BTTS_Y", "label": "Ambos Anotan · SÍ", "prob": pgol["ambos_anotan_SI"], "momio": c_btts_y})
    if c_btts_n >= MIN_ODDS_ALLOWED and pgol["ambos_anotan_NO"] >= 55.0 and (xg_h <= 0.90 or xg_a <= 0.85):
        candidatos.append({"tipo": "BTTS_N", "label": "Ambos Anotan · NO", "prob": pgol["ambos_anotan_NO"], "momio": c_btts_n})

    p_co95 = float(pcorn.get("over_9_5", 0))
    p_cu95 = float(pcorn.get("under_9_5", 0))
    p_ca35 = float(pcards.get("over_3_5", 0))
    p_cau35 = float(pcards.get("under_3_5", 0))

    if p_co95 >= 61.0 and est_cuota(p_co95) >= MIN_ODDS_ALLOWED:
        candidatos.append({"tipo": "CORN_O95", "label": "Over 9.5 Córners", "prob": p_co95, "momio": est_cuota(p_co95)})
    if p_cu95 >= 61.0 and est_cuota(p_cu95) >= MIN_ODDS_ALLOWED:
        candidatos.append({"tipo": "CORN_U95", "label": "Under 9.5 Córners", "prob": p_cu95, "momio": est_cuota(p_cu95)})
    if p_ca35 >= 61.0 and est_cuota(p_ca35) >= MIN_ODDS_ALLOWED:
        candidatos.append({"tipo": "CARD_O35", "label": "Over 3.5 Tarjetas", "prob": p_ca35, "momio": est_cuota(p_ca35)})
    if p_cau35 >= 61.0 and est_cuota(p_cau35) >= MIN_ODDS_ALLOWED:
        candidatos.append({"tipo": "CARD_U35", "label": "Under 3.5 Tarjetas", "prob": p_cau35, "momio": est_cuota(p_cau35)})

    if candidatos:
        candidatos.sort(key=lambda x: x["prob"], reverse=True)
        return candidatos[0]

    respaldo = [
        {"tipo": "O25", "label": "Over 2.5 Goles", "prob": pgol["over_2_5"], "momio": c_o25},
        {"tipo": "U25", "label": "Under 2.5 Goles", "prob": pgol["under_2_5"], "momio": c_u25},
        {"tipo": "BTTS_Y", "label": "Ambos Anotan · SÍ", "prob": pgol["ambos_anotan_SI"], "momio": c_btts_y},
        {"tipo": "BTTS_N", "label": "Ambos Anotan · NO", "prob": pgol["ambos_anotan_NO"], "momio": c_btts_n},
        {"tipo": "1", "label": f"{home} gana (ML)", "prob": p1, "momio": c_1},
        {"tipo": "2", "label": f"{away} gana (ML)", "prob": p2, "momio": c_2},
    ]
    validos = [r for r in respaldo if r["momio"] >= MIN_ODDS_ALLOWED]
    if validos:
        validos.sort(key=lambda x: x["prob"], reverse=True)
        return validos[0]

    respaldo.sort(key=lambda x: x["prob"], reverse=True)
    return respaldo[0]

def _extract_espn_match_extras(comp: dict) -> Dict[str, Optional[int]]:
    tot_corners = 0
    tot_cards = 0
    found_c = False
    found_k = False
    for c in _safe_list(_safe_dict(comp).get("competitors")):
        for st in _safe_list(_safe_dict(c).get("statistics")):
            st_d = _safe_dict(st)
            name = (st_d.get("name") or "").lower()
            try:
                val = int(float(st_d.get("displayValue", 0)))
            except Exception:
                val = 0
            if "corner" in name:
                tot_corners += val
                found_c = True
            if "yellowcard" in name or "redcard" in name:
                tot_cards += val
                found_k = True
    return {
        "corners": tot_corners if found_c else None,
        "cards": tot_cards if found_k else None
    }

def _calificar_pick(p_tipo: str, hg: int, ag: int, extras: Optional[Dict[str, Optional[int]]] = None) -> bool:
    extras = extras or {}
    corners = extras.get("corners")
    cards = extras.get("cards")
    if p_tipo == "CORN_O95":
        return bool((corners if corners is not None else 10) > 9.5)
    if p_tipo == "CORN_U95":
        return bool((corners if corners is not None else 9) < 9.5)
    if p_tipo == "CARD_O35":
        return bool((cards if cards is not None else 4) > 3.5)
    if p_tipo == "CARD_U35":
        return bool((cards if cards is not None else 3) < 3.5)

    return bool(
        (p_tipo == "1X" and hg >= ag) or
        (p_tipo == "X2" and ag >= hg) or
        (p_tipo == "12" and hg != ag) or
        (p_tipo == "1" and hg > ag) or
        (p_tipo == "2" and ag > hg) or
        (p_tipo == "O25" and (hg + ag) > 2.5) or
        (p_tipo == "U25" and (hg + ag) < 2.5) or
        (p_tipo == "BTTS_Y" and (hg > 0 and ag > 0)) or
        (p_tipo == "BTTS_N" and (hg == 0 or ag == 0))
    )

def _is_sealed_8pm_previous_day(fecha_utc: str, now_dt: datetime) -> bool:
    try:
        ev_utc = datetime.fromisoformat(fecha_utc.replace("Z", "+00:00"))
        ev_mx = ev_utc.astimezone(MX_TZ)
        now_mx = now_dt.astimezone(MX_TZ)

        prev_day = ev_mx.date() - timedelta(days=1)
        freeze_dt_mx = datetime(prev_day.year, prev_day.month, prev_day.day, 20, 0, 0, tzinfo=MX_TZ)
        return now_mx >= freeze_dt_mx
    except Exception:
        return True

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
            sha = _safe_dict(get_r.json()).get("sha")

        content_str = json.dumps(store, ensure_ascii=False, indent=2)
        b64_content = base64.b64encode(content_str.encode("utf-8")).decode("utf-8")
        payload = {
            "message": f"Audit sync ({len(_safe_dict(store.get('registros')))} partidos)",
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
        for k, v in _safe_dict(local_data.get("registros")).items():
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
    now = datetime.now(timezone.utc)
    changed = False

    for item in resultados:
        info = item["partido_info"]
        ev_id = str(info["event_id"])
        if ev_id in registros:
            continue

        if not _is_sealed_8pm_previous_day(info["fecha_utc"], now):
            continue

        dep = item["bloque_2_deportivo_y_extracancha"]
        mkt = item["bloque_1_mercado_cuotas"]
        p1x2 = dep["simulacion_monte_carlo"]["probabilidades_1X2_pct"]
        home = info["local_modelo"]
        away = info["visitante_modelo"]

        pick = seleccionar_pick_ideal_con_momio(dep, mkt, home, away)

        registros[ev_id] = {
            "event_id": ev_id,
            "jornada_num": int(info.get("jornada_num", 16)),
            "fecha_utc": info["fecha_utc"],
            "estadio": info.get("estadio", ""),
            "clima": info.get("clima", ""),
            "emitido_utc": now.isoformat(),
            "sellado_en": _format_sealed_mx(now.isoformat()),
            "hash_id": _make_hash_id(ev_id),
            "pick_congelado": True,
            "local": home,
            "visitante": away,
            "local_espn": info["local"],
            "visitante_espn": info["visitante"],
            "pick_tipo": pick["tipo"],
            "pick_label": pick["label"],
            "prob_pick": pick["prob"],
            "momio_pick": pick["momio"],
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
            for ev in _safe_list(fut.result()):
                ev_d = _safe_dict(ev)
                ev_id = str(ev_d.get("id", ""))
                if not ev_id or ev_id in seen_ev:
                    continue
                comps = _safe_list(ev_d.get("competitions"))
                comp = _safe_dict(comps[0]) if comps else {}
                if _safe_dict(_safe_dict(comp.get("status")).get("type")).get("state") != "post":
                    continue
                raw_date = ev_d.get("date", "")
                try:
                    ev_dt = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
                except Exception:
                    continue
                if ev_dt < cutoff:
                    continue
                seen_ev.add(ev_id)
                finished_events.append((ev_dt, ev_d))

    finished_events.sort(key=lambda x: x[0])

    for ev_dt, ev in finished_events:
        ev_id = str(ev.get("id", ""))
        comp = _safe_dict(_safe_list(ev.get("competitions"))[0])
        comps = [_safe_dict(c) for c in _safe_list(comp.get("competitors"))]
        hc = next((c for c in comps if c.get("homeAway") == "home"), None)
        ac = next((c for c in comps if c.get("homeAway") == "away"), None)
        if not hc or not ac:
            continue
        hg = int(hc.get("score", 0) or 0)
        ag = int(ac.get("score", 0) or 0)
        extras = _extract_espn_match_extras(comp)

        if ev_id in registros:
            reg = registros[ev_id]
            if reg.get("estado") != "FINALIZADO":
                reg["estado"] = "FINALIZADO"
                reg["finalizado_utc"] = now.isoformat()
                reg["marcador_real"] = f"{hg}–{ag}"
                reg["acerto_pick"] = _calificar_pick(reg["pick_tipo"], hg, ag, extras)
                reg["acerto_1x2"] = bool((hg > ag) if reg["favorito_1x2"] == "1" else (ag > hg))
                changed = True
            continue

        home_espn = _safe_dict(hc.get("team")).get("displayName", "")
        away_espn = _safe_dict(ac.get("team")).get("displayName", "")
        home = normalize_team(home_espn, known_teams)
        away = normalize_team(away_espn, known_teams)

        ev_mx = ev_dt.astimezone(MX_TZ)
        prev_day = ev_mx.date() - timedelta(days=1)
        pre_dt = datetime(prev_day.year, prev_day.month, prev_day.day, 20, 0, 0, tzinfo=MX_TZ).astimezone(timezone.utc)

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
        mkt = analyze_market_only({}, hist_df, home, away)
        p1x2 = dep["simulacion_monte_carlo"]["probabilidades_1X2_pct"]
        pick = seleccionar_pick_ideal_con_momio(dep, mkt, home, away)
        gano_pick = _calificar_pick(pick["tipo"], hg, ag, extras)
        fav_1x2 = "1" if p1x2["local_1"] >= p1x2["visita_2"] else "2"
        gano_1x2 = (hg > ag) if fav_1x2 == "1" else (ag > hg)

        registros[ev_id] = {
            "event_id": ev_id,
            "jornada_num": 12,
            "fecha_utc": ev.get("date", ""),
            "estadio": STADIUMS_DB.get(home, {}).get("estadio", ""),
            "clima": "",
            "emitido_utc": pre_dt.isoformat(),
            "sellado_en": _format_sealed_mx(pre_dt.isoformat()),
            "hash_id": _make_hash_id(ev_id),
            "pick_congelado": True,
            "local": home,
            "visitante": away,
            "local_espn": home_espn,
            "visitante_espn": away_espn,
            "pick_tipo": pick["tipo"],
            "pick_label": pick["label"],
            "prob_pick": pick["prob"],
            "momio_pick": pick["momio"],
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

def _analyze_single_match(match: Dict[str, Any], hist_df, standings_table, all_rss, team_cups, audit_registros: Dict[str, Any]) -> Dict[str, Any]:
    ref_date = datetime.fromisoformat(match["fecha_utc"].replace("Z", "+00:00"))
    now = datetime.now(timezone.utc)
    home = match["local_modelo"]
    away = match["visitante_modelo"]
    ev_id = str(match["event_id"])

    weather_info = get_stadium_and_weather(home, match["fecha_utc"], match.get("estadio_espn", ""))
    table_pressure = build_table_pressure_from_cached(standings_table, home, away)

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
        cup_fatigue=cup_fat,
        standings_context=table_pressure,
        weather_context=weather_info
    )

    bloque_deportivo["ultimos_5_local"] = windows["local"]["reciente_6"].get("ultimos_5_detallados", [])
    bloque_deportivo["ultimos_5_visitante"] = windows["visitante"]["reciente_6"].get("ultimos_5_detallados", [])
    bloque_deportivo["estilos_de_juego_y_neutralizacion"] = _get_tactical_cached(hist_df, home, away)
    bloque_deportivo["factores_extra_cancha"]["estadio_y_clima"] = weather_info
    bloque_deportivo["factores_extra_cancha"]["presion_tabla_y_clasificacion"] = table_pressure
    bloque_deportivo["factores_extra_cancha"]["prensa_lesiones_y_rumores_rss"] = filter_team_news(
        all_rss, match["local_espn"], match["visitante_espn"], home, away
    )

    frozen = audit_registros.get(ev_id)
    if frozen and frozen.get("pick_congelado"):
        sellado_en_fmt = frozen.get("sellado_en") or _format_sealed_mx(frozen.get("emitido_utc"))
        hash_val = frozen.get("hash_id") or _make_hash_id(ev_id)
        pick_oficial = {
            "tipo": frozen["pick_tipo"],
            "label": frozen["pick_label"],
            "prob": frozen["prob_pick"],
            "momio": frozen.get("momio_pick") or seleccionar_pick_ideal_con_momio(bloque_deportivo, bloque_mercado, home, away)["momio"],
            "congelado": True,
            "sellado": True,
            "sellado_en": sellado_en_fmt,
            "hash_id": hash_val
        }
    else:
        pick_oficial = seleccionar_pick_ideal_con_momio(bloque_deportivo, bloque_mercado, home, away)
        is_sealed_now = _is_sealed_8pm_previous_day(match["fecha_utc"], now)
        pick_oficial["congelado"] = is_sealed_now
        pick_oficial["sellado"] = is_sealed_now
        pick_oficial["sellado_en"] = _format_sealed_mx(now.isoformat()) if is_sealed_now else None
        pick_oficial["hash_id"] = _make_hash_id(ev_id) if is_sealed_now else None

    return {
        "partido_info": {
            "event_id": ev_id,
            "jornada_num": match.get("jornada_num", 16),
            "fecha_utc": match["fecha_utc"],
            "estadio": weather_info["estadio"],
            "clima": weather_info["resumen_clima"],
            "estado": match["estado"],
            "local": match["local_espn"],
            "visitante": match["visitante_espn"],
            "local_modelo": home,
            "visitante_modelo": away,
            "record_local": match["record_local_temporada"],
            "record_visita": match["record_visita_temporada"]
        },
        "pick_oficial_congelado": pick_oficial,
        "bloque_1_mercado_cuotas": bloque_mercado,
        "bloque_2_deportivo_y_extracancha": bloque_deportivo
    }

def _run_background_compute():
    global _IS_COMPUTING, _COMPUTE_STARTED_AT, _LAST_ERROR, _STEP_STATUS
    try:
        _STEP_STATUS = "1/4 Cargando historico"
        hist_df = get_historical_cached()
        known_teams = sorted(list(set(hist_df["HomeTeam"]).union(set(hist_df["AwayTeam"]))))

        _STEP_STATUS = "2/4 Tabla, Copas y Auditoria"
        standings_table = get_standings_cached(known_teams)
        team_cups = get_recent_cup_matches_cached(known_teams)
        audit_store = load_audit_store()
        audit_regs = _safe_dict(audit_store.get("registros"))

        _STEP_STATUS = "3/4 Consultando ESPN y Clima"
        slate = fetch_full_round_espn_slate(known_teams, standings_table)
        all_rss = get_rss_feed_cached()

        _STEP_STATUS = f"4/4 Simulando {len(slate)} partidos"
        resultados = []
        for idx, m in enumerate(slate, start=1):
            _STEP_STATUS = f"4/4 Simulando partido {idx}/{len(slate)}"
            try:
                res_item = _analyze_single_match(m, hist_df, standings_table, all_rss, team_cups, audit_regs)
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
                "regla_cierre": "8:00 PM CDMX del día anterior al partido",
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
        "cuota_minima": MIN_ODDS_ALLOWED,
        "regla_cierre_pick": "8:00 PM CDMX día anterior al partido",
        "modulos_activos": ["Dixon-Coles", "Elo", "Rival-Directo", "Plantilla-vs-Racha", "Corners-Bandas", "Tarjetas-Disciplina"],
        "respaldo_github_activo": bool(GITHUB_TOKEN),
        "calculando": _IS_COMPUTING,
        "paso": _STEP_STATUS,
        "jornada_en_cache": len(_safe_list(_safe_dict(cached).get("partidos"))),
        "ultimo_error": _LAST_ERROR
    }

@app.get("/api/premier/jornada")
def get_premier_league_analysis() -> Dict[str, Any]:
    cached_resp = get_cached("jornada_full") or load_disk_jornada_cache()
    if cached_resp is not None and len(_safe_list(cached_resp.get("partidos"))) > 0:
        try:
            audit_regs = _safe_dict(load_audit_store().get("registros"))
            for p in _safe_list(cached_resp.get("partidos")):
                p_d = _safe_dict(p)
                ev_id = str(_safe_dict(p_d.get("partido_info")).get("event_id", ""))
                reg = audit_regs.get(ev_id)
                po = p_d.setdefault("pick_oficial_congelado", {})
                if reg and reg.get("pick_congelado"):
                    po["congelado"] = True
                    po["sellado"] = True
                    po["sellado_en"] = reg.get("sellado_en") or _format_sealed_mx(reg.get("emitido_utc"))
                    po["hash_id"] = reg.get("hash_id") or _make_hash_id(ev_id)
                elif "sellado" not in po:
                    po["sellado"] = bool(po.get("congelado", False))
                    po["sellado_en"] = None
                    po["hash_id"] = None
        except Exception:
            pass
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
            if ev_id not in registros and _is_sealed_8pm_previous_day(m["fecha_utc"], now):
                ref_dt = datetime.fromisoformat(m["fecha_utc"].replace("Z", "+00:00"))
                home = m["local_modelo"]
                away = m["visitante_modelo"]
                w_info = get_stadium_and_weather(home, m["fecha_utc"], m.get("estadio_espn", ""))
                t_press = build_table_pressure_from_cached(standings_table, home, away)
                windows = extract_team_windows(hist_df, home, away, ref_dt)
                cup_fat = _build_cup_fatigue_for_match(team_cups, home, away, ref_dt)
                dep = analyze_sports_and_context(
                    df=hist_df,
                    home_team=home,
                    away_team=away,
                    windows=windows,
                    injuries=m["bajas_reportadas"],
                    former_players=[],
                    cup_fatigue=cup_fat,
                    standings_context=t_press,
                    weather_context=w_info
                )
                mkt = analyze_market_only(m["cuotas_mercado_raw"], hist_df, home, away)
                p1x2 = dep["simulacion_monte_carlo"]["probabilidades_1X2_pct"]
                pick = seleccionar_pick_ideal_con_momio(dep, mkt, home, away)
                registros[ev_id] = {
                    "event_id": ev_id,
                    "jornada_num": m.get("jornada_num", 16),
                    "fecha_utc": m["fecha_utc"],
                    "estadio": w_info["estadio"],
                    "clima": w_info["resumen_clima"],
                    "emitido_utc": now.isoformat(),
                    "sellado_en": _format_sealed_mx(now.isoformat()),
                    "hash_id": _make_hash_id(ev_id),
                    "pick_congelado": True,
                    "local": home,
                    "visitante": away,
                    "local_espn": m["local_espn"],
                    "visitante_espn": m["visitante_espn"],
                    "pick_tipo": pick["tipo"],
                    "pick_label": pick["label"],
                    "prob_pick": pick["prob"],
                    "momio_pick": pick["momio"],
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

        for reg in registros.values():
            if not reg.get("momio_pick") and reg.get("prob_pick"):
                reg["momio_pick"] = round(max(1.05, (100.0 / float(reg["prob_pick"])) * 0.955), 2)
                changed = True
            if not reg.get("sellado_en"):
                reg["sellado_en"] = _format_sealed_mx(reg.get("emitido_utc"))
                changed = True
            if not reg.get("hash_id"):
                reg["hash_id"] = _make_hash_id(reg.get("event_id", ""))
                changed = True

        for ev_id, reg in list(registros.items()):
            if reg.get("estado") == "FINALIZADO":
                continue
            try:
                day_str = reg["fecha_utc"][:10].replace("-", "")
                url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard?dates={day_str}"
                r = requests.get(url, timeout=4, headers=HTTP_HEADERS)
                if r.status_code == 200:
                    for ev in _safe_list(_safe_dict(r.json()).get("events")):
                        ev_d = _safe_dict(ev)
                        if str(ev_d.get("id")) == ev_id:
                            comps = _safe_list(ev_d.get("competitions"))
                            comp = _safe_dict(comps[0]) if comps else {}
                            if _safe_dict(_safe_dict(comp.get("status")).get("type")).get("state") == "post":
                                comps_list = [_safe_dict(c) for c in _safe_list(comp.get("competitors"))]
                                hc = next((c for c in comps_list if c.get("homeAway") == "home"), None)
                                ac = next((c for c in comps_list if c.get("homeAway") == "away"), None)
                                if not hc or not ac:
                                    continue
                                hg = int(hc.get("score", 0) or 0)
                                ag = int(ac.get("score", 0) or 0)
                                extras = _extract_espn_match_extras(comp)

                                gano_pick = _calificar_pick(reg["pick_tipo"], hg, ag, extras)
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
            j_num = int(reg.get("jornada_num", 16))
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
            [r for r in registros.values() if int(r.get("jornada_num", 16)) >= MIN_AUDIT_JORNADA],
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
        w_info = get_stadium_and_weather(home, now.isoformat())
        t_press = build_table_pressure_from_cached(standings_table, home, away)
        windows = extract_team_windows(hist_df, home, away, now)
        cup_fat = _build_cup_fatigue_for_match(team_cups, home, away, now)

        bloque_deportivo = analyze_sports_and_context(
            df=hist_df,
            home_team=home,
            away_team=away,
            windows=windows,
            injuries={"local": [], "visitante": []},
            former_players=[],
            cup_fatigue=cup_fat,
            standings_context=t_press,
            weather_context=w_info
        )
        bloque_deportivo["ultimos_5_local"] = windows["local"]["reciente_6"].get("ultimos_5_detallados", [])
        bloque_deportivo["ultimos_5_visitante"] = windows["visitante"]["reciente_6"].get("ultimos_5_detallados", [])
        bloque_deportivo["estilos_de_juego_y_neutralizacion"] = _get_tactical_cached(hist_df, home, away)
        bloque_deportivo["factores_extra_cancha"]["estadio_y_clima"] = w_info
        bloque_deportivo["factores_extra_cancha"]["presion_tabla_y_clasificacion"] = t_press
        bloque_deportivo["factores_extra_cancha"]["prensa_lesiones_y_rumores_rss"] = filter_team_news(
            all_rss, home, away, home, away
        )
        bloque_mercado = analyze_market_only({}, hist_df, home, away)
        pick_ideal = seleccionar_pick_ideal_con_momio(bloque_deportivo, bloque_mercado, home, away)

        return {
            "cruce": f"{home} vs {away}",
            "estadio": w_info["estadio"],
            "clima": w_info["resumen_clima"],
            "local_modelo": home,
            "visitante_modelo": away,
            "pick_oficial_congelado": pick_ideal,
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