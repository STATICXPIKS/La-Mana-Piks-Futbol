def _fetch_espn_event_odds(event_id: str) -> Dict[str, Any]:
    try:
        url = f"https://sports.core.api.espn.com/v2/sports/soccer/leagues/eng.1/events/{event_id}/competitions/{event_id}/odds"
        r = requests.get(url, timeout=4, headers=HTTP_HEADERS)
        if r.status_code == 200:
            items = r.json().get("items") or []
            if items and isinstance(items[0], dict):
                p = items[0]
                return {
                    "proveedor": ((p.get("provider") or {}).get("name")) or "ESPN Odds",
                    "over_under_linea": p.get("overUnder"),
                    "home_moneyline": (p.get("homeTeamOdds") or {}).get("moneyLine"),
                    "away_moneyline": (p.get("awayTeamOdds") or {}).get("moneyLine"),
                    "draw_moneyline": (p.get("drawOdds") or {}).get("moneyLine"),
                }
    except Exception:
        pass
    return {}
