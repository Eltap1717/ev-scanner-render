# ============================================================
# Positive EV Scanner (Upgraded) — v4.3.0 (FULL v4.0 + SAFE xG PROXY)
# ============================================================

import os
import time
import math
import re
import threading
import datetime as dt
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

# ============================================================
# CONFIG (Render env vars)
# ============================================================

API_BASE = os.getenv("API_FOOTBALL_BASE", "https://v3.football.api-sports.io").rstrip("/")
API_KEY = os.getenv("API_FOOTBALL_KEY", "").strip()

# scanning
SEASON_DEFAULT = int(os.getenv("SEASON_DEFAULT", "2025"))
DAYS_AHEAD = int(os.getenv("DAYS_AHEAD", "2"))
REFRESH_EVERY_SECONDS = int(os.getenv("REFRESH_EVERY_SECONDS", "900"))  # 15m

# caching
TTL_ODDS = int(os.getenv("TTL_ODDS", "180"))               # odds refresh: 3m
TTL_FIXTURES = int(os.getenv("TTL_FIXTURES", "600"))       # fixtures: 10m
TTL_PRED = int(os.getenv("TTL_PREDICTIONS", "900"))        # predictions: 15m
TTL_LONG = int(os.getenv("TTL_LONG", "21600"))             # 6h
TTL_TEAM_STATS = int(os.getenv("TTL_TEAM_STATS", "86400")) # 24h
TTL_PLAYER_STATS = int(os.getenv("TTL_PLAYER_STATS", "86400"))
CACHE_MAX_ITEMS = int(os.getenv("CACHE_MAX_ITEMS", "8000"))

# request controls
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "20"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))

# modeling
FORM_MATCHES = int(os.getenv("FORM_MATCHES", "12"))         # team stats window
MIN_EV = float(os.getenv("MIN_EV", "0"))                    # only EV > MIN_EV
MIN_ODDS = float(os.getenv("MIN_ODDS", "1.01"))

# Bayesian shrinkage / priors (higher => more pull toward league average)
PRIOR_STRENGTH_GOALS = float(os.getenv("PRIOR_STRENGTH_GOALS", "6.0"))
PRIOR_STRENGTH_STATS = float(os.getenv("PRIOR_STRENGTH_STATS", "8.0"))

# 1X2 / Dixon-Coles (rho usually around -0.1..0.1)
DIXON_COLES_RHO = float(os.getenv("DIXON_COLES_RHO", "-0.08"))
USE_DIXON_COLES = os.getenv("USE_DIXON_COLES", "true").lower() == "true"

# Overdispersion for non-goal counting stats
USE_NEG_BIN_FOR_STATS = os.getenv("USE_NEG_BIN_FOR_STATS", "true").lower() == "true"
DEFAULT_NB_K = float(os.getenv("DEFAULT_NB_K", "6.0"))  # lower => heavier tails; 4-10 typical

# Odds sanity
ENABLE_OUTLIER_ODDS_PENALTY = os.getenv("ENABLE_OUTLIER_ODDS_PENALTY", "true").lower() == "true"
OUTLIER_ODDS_Z = float(os.getenv("OUTLIER_ODDS_Z", "2.2"))
MIN_BOOKS_FOR_OUTLIER = int(os.getenv("MIN_BOOKS_FOR_OUTLIER", "3"))

# player props
ENABLE_PLAYER_PROPS = os.getenv("ENABLE_PLAYER_PROPS", "true").lower() == "true"
MAX_PLAYER_LOOKUPS_PER_SCAN = int(os.getenv("MAX_PLAYER_LOOKUPS_PER_SCAN", "60"))
ASSUMED_PLAYER_MINUTES = float(os.getenv("ASSUMED_PLAYER_MINUTES", "75"))
MIN_PLAYER_MINUTES = float(os.getenv("MIN_PLAYER_MINUTES", "600"))
MIN_PLAYER_APPS = float(os.getenv("MIN_PLAYER_APPS", "8"))

# ----------------------------
# SAFE xG PROXY (ONLY GOAL LAMBDAS)
# ----------------------------
ENABLE_XG_PROXY = os.getenv("ENABLE_XG_PROXY", "true").lower() == "true"

# alpha close to 1.0 => very conservative xG usage (recommended)
# default 0.82 means 18% xG effect
XG_BLEND_ALPHA = float(os.getenv("XG_BLEND_ALPHA", "0.82"))

# weights are intentionally simple proxies (not "true xG")
XG_W_SOT = float(os.getenv("XG_W_SOT", "0.32"))
XG_W_SHOT = float(os.getenv("XG_W_SHOT", "0.06"))

# sanity clamp to prevent proxy explosions (per-team expected goals per match)
XG_LAMBDA_MIN = float(os.getenv("XG_LAMBDA_MIN", "0.10"))
XG_LAMBDA_MAX = float(os.getenv("XG_LAMBDA_MAX", "3.50"))

# ============================================================
# BOOKMAKERS (FIXED VIA ID)  ✅ ENDA ÄNDRINGEN
# ============================================================
# bet365 (ID:8), Unibet (ID:16), Nordicbet (ID27), Expekt (ID:25),
# Comeon (ID:28), betsson (ID:26).
TARGET_BOOKMAKERS: Dict[int, str] = {
    8: "bet365",
    16: "Unibet",
    27: "Nordicbet",
    25: "Expekt",
    28: "ComeOn",
    26: "Betsson",
}

# leagues
SUPPORTED_LEAGUES = [
    ("Premier League", "Premier League", "England"),
    ("La Liga", "La Liga", "Spain"),
    ("Ligue 1", "Ligue 1", "France"),
    ("Bundesliga", "Bundesliga", "Germany"),
    ("Allsvenskan", "Allsvenskan", "Sweden"),
    ("Champions League", "UEFA Champions League", None),
    ("Serie A", "Serie A", "Italy"),
    ("Championship", "Championship", "England"),
    ("Fotbolls VM", "World Cup", None),
    ("Fotbolls EM", "Euro Championship", None),
]

# CORS
ALLOWED_ORIGINS = [x.strip() for x in os.getenv("CORS_ORIGINS", "*").split(",") if x.strip()]

# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(title="Positive EV Scanner (Upgraded + xG-safe)", version="4.3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS if ALLOWED_ORIGINS else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# THREAD-SAFE LRU-ish CACHE (in-memory)
# ============================================================

_CACHE_LOCK = threading.Lock()
_CACHE: "OrderedDict[str, Tuple[float, Any]]" = OrderedDict()

def cache_get(key: str, ttl: int) -> Optional[Any]:
    with _CACHE_LOCK:
        item = _CACHE.get(key)
        if not item:
            return None
        ts, val = item
        if time.time() - ts > ttl:
            _CACHE.pop(key, None)
            return None
        _CACHE.move_to_end(key, last=True)
        return val

def cache_set(key: str, val: Any) -> None:
    with _CACHE_LOCK:
        _CACHE[key] = (time.time(), val)
        _CACHE.move_to_end(key, last=True)
        while len(_CACHE) > CACHE_MAX_ITEMS:
            _CACHE.popitem(last=False)

# ============================================================
# HTTP CLIENT
# ============================================================

session = requests.Session()

def api_headers() -> Dict[str, str]:
    if not API_KEY:
        raise HTTPException(500, "Missing API_FOOTBALL_KEY env var")
    return {"x-apisports-key": API_KEY}

def api_get(path: str, params: Optional[Dict[str, Any]] = None, ttl: int = 0) -> Dict[str, Any]:
    params = params or {}
    ck = f"GET:{path}:" + "&".join([f"{k}={params[k]}" for k in sorted(params.keys())])
    if ttl > 0:
        cached = cache_get(ck, ttl)
        if cached is not None:
            return cached

    url = f"{API_BASE}{path}"
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            r = session.get(url, headers=api_headers(), params=params, timeout=REQUEST_TIMEOUT)
            if r.status_code == 429:
                time.sleep(1.0 + attempt)
                continue
            r.raise_for_status()
            data = r.json()
            if ttl > 0:
                cache_set(ck, data)
            return data
        except Exception as e:
            last_err = e
            time.sleep(0.5 + 0.7 * attempt)
    raise HTTPException(502, f"Upstream API error {path}: {last_err}")

# ============================================================
# EV / PROBABILITY CORE
# ============================================================

def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

def implied_probability(odds: float) -> float:
    return 0.0 if odds <= 0 else 1.0 / odds

def ev_pack(prob: float, odds: float, confidence: float) -> Dict[str, float]:
    prob = clamp01(float(prob))
    odds = float(odds)
    imp = implied_probability(odds)
    edge = prob - imp
    ev = prob * odds - 1.0

    kelly = 0.0
    if odds > 1.0:
        kelly = max(0.0, (prob * odds - 1.0) / (odds - 1.0))

    return {
        "module_probability": round(prob, 4),
        "implied_probability": round(imp, 4),
        "edge": round(edge, 4),
        "ev": round(ev, 4),
        "kelly": round(kelly, 4),
        "confidence": round(clamp01(confidence), 4),
    }

# ============================================================
# DISTRIBUTIONS
# ============================================================

def poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * (lam ** k) / math.factorial(k)

def poisson_cdf(k: int, lam: float, kmax: int = 60) -> float:
    k = min(k, kmax)
    return sum(poisson_pmf(i, lam) for i in range(0, k + 1))

def prob_over_poisson(line: float, lam: float) -> float:
    thr = int(math.floor(line + 1e-9))
    return 1.0 - poisson_cdf(thr, lam)

# Negative Binomial for overdispersed counts
# Parameterization: mean=mu, dispersion k => Var = mu + mu^2/k
def nb_pmf(kx: int, mu: float, k: float) -> float:
    if mu <= 0:
        return 1.0 if kx == 0 else 0.0
    if k <= 0:
        return poisson_pmf(kx, mu)
    r = k
    p = r / (r + mu)
    lg = math.lgamma(kx + r) - math.lgamma(r) - math.lgamma(kx + 1)
    return math.exp(lg + kx * math.log(1.0 - p) + r * math.log(p))

def nb_cdf(kx: int, mu: float, k: float, kmax: int = 120) -> float:
    kx = min(kx, kmax)
    return sum(nb_pmf(i, mu, k) for i in range(0, kx + 1))

def prob_over_nb(line: float, mu: float, k: float) -> float:
    thr = int(math.floor(line + 1e-9))
    return 1.0 - nb_cdf(thr, mu, k)

def btts_from_goals(lh: float, la: float) -> float:
    return 1.0 - math.exp(-lh) - math.exp(-la) + math.exp(-(lh + la))

# ============================================================
# SAFE xG PROXY (goals lambdas only)
# ============================================================

def xg_proxy(goals_mean: Optional[float], shots_mean: Optional[float], sot_mean: Optional[float]) -> Optional[float]:
    """
    Very lightweight proxy. This is NOT true xG.
    It is used conservatively and only blended into goal lambdas.
    """
    if shots_mean is None or sot_mean is None:
        return None
    g = float(goals_mean or 0.0)
    s = float(shots_mean or 0.0)
    sot = float(sot_mean or 0.0)
    if s < 0 or sot < 0:
        return None
    # ensure non-negative (shots - sot)
    rest = max(0.0, s - sot)
    val = g + XG_W_SOT * sot + XG_W_SHOT * rest
    # clamp to sane per-match range
    return clamp(val, XG_LAMBDA_MIN, XG_LAMBDA_MAX)

# ============================================================
# RESOLUTION: leagues, bookmakers
# ============================================================

def resolve_league_ids(season: int) -> Dict[str, int]:
    ck = f"league_ids:{season}"
    cached = cache_get(ck, TTL_LONG)
    if cached:
        return cached

    result: Dict[str, int] = {}
    for human, term, country in SUPPORTED_LEAGUES:
        params = {"search": term, "season": season}
        if country:
            params["country"] = country
        data = api_get("/leagues", params=params, ttl=TTL_LONG)
        resp = data.get("response", []) or []
        if not resp:
            continue

        chosen = None
        term_l = term.strip().lower()
        for it in resp:
            name = ((it.get("league") or {}).get("name") or "").strip().lower()
            if name == term_l:
                chosen = it
                break
        chosen = chosen or resp[0]
        lid = (chosen.get("league") or {}).get("id")
        if isinstance(lid, int):
            result[human] = lid

    cache_set(ck, result)
    return result

def resolve_bookmakers() -> Dict[int, str]:
    """
    ✅ ID-baserat urval (ingen textmatchning, inget /odds/bookmakers-anrop).
    Returnerar exakt de bookmaker-ID:n du vill scanna.
    """
    return dict(TARGET_BOOKMAKERS)

# ============================================================
# FIXTURES / ODDS / PREDICTIONS
# ============================================================

def date_range_iso(days_ahead: int) -> Tuple[str, str]:
    today = dt.date.today()
    end = today + dt.timedelta(days=days_ahead)
    return today.isoformat(), end.isoformat()

def get_fixtures(league_id: int, season: int) -> List[Dict[str, Any]]:
    d1, d2 = date_range_iso(DAYS_AHEAD)
    data = api_get("/fixtures", params={
        "league": league_id,
        "season": season,
        "from": d1,
        "to": d2,
        "status": "NS",
    }, ttl=TTL_FIXTURES)
    return (data.get("response", []) or [])

def get_odds_for_fixture(fixture_id: int) -> List[Dict[str, Any]]:
    data = api_get("/odds", params={"fixture": fixture_id}, ttl=TTL_ODDS)
    return (data.get("response", []) or [])

def get_prediction(fixture_id: int) -> Optional[Dict[str, Any]]:
    data = api_get("/predictions", params={"fixture": fixture_id}, ttl=TTL_PRED)
    resp = data.get("response", []) or []
    return resp[0] if resp else None

# ============================================================
# ODDS NORMALIZATION + OUTLIER STATS
# ============================================================

def extract_odds_rows(odds_response: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for item in odds_response:
        bookmakers = item.get("bookmakers") or []
        for bk in bookmakers:
            bk_id = bk.get("id")
            bk_name = bk.get("name") or ""
            if bk_id is None:
                continue
            bets = bk.get("bets") or []
            for bet in bets:
                bet_id = bet.get("id")
                bet_name = bet.get("name") or ""
                values = bet.get("values") or []
                for v in values:
                    sel = v.get("value")
                    odd = v.get("odd")
                    if bet_id is None or sel is None or odd is None:
                        continue
                    try:
                        odd_f = float(odd)
                        if odd_f < MIN_ODDS:
                            continue
                    except:
                        continue
                    rows.append({
                        "bookmaker_id": int(bk_id),
                        "bookmaker": str(bk_name),
                        "bet_id": int(bet_id),
                        "bet_name": str(bet_name),
                        "selection": str(sel),
                        "odds": odd_f,
                    })
    return rows

def odds_group_stats(rows: List[Dict[str, Any]]) -> Dict[Tuple[int, str], Dict[str, float]]:
    """
    Build per (bet_id, selection) stats across bookmakers:
    returns {(bet_id, selection): {mean, stdev, n}}
    """
    buckets: Dict[Tuple[int, str], List[float]] = {}
    for r in rows:
        key = (int(r["bet_id"]), str(r["selection"]).strip().lower())
        buckets.setdefault(key, []).append(float(r["odds"]))

    out: Dict[Tuple[int, str], Dict[str, float]] = {}
    for k, vals in buckets.items():
        n = len(vals)
        if n <= 1:
            out[k] = {"mean": vals[0], "stdev": 0.0, "n": float(n)}
            continue
        m = sum(vals) / n
        var = sum((x - m) ** 2 for x in vals) / (n - 1)
        out[k] = {"mean": m, "stdev": math.sqrt(var), "n": float(n)}
    return out

def outlier_penalty(odds: float, stats: Dict[str, float]) -> float:
    """
    Returns multiplier in [0.0..1.0] to reduce confidence if odds is an outlier vs other books.
    """
    if not ENABLE_OUTLIER_ODDS_PENALTY:
        return 1.0
    n = stats.get("n", 0.0)
    if n < MIN_BOOKS_FOR_OUTLIER:
        return 1.0
    sd = stats.get("stdev", 0.0)
    if sd <= 1e-9:
        return 1.0
    z = abs((odds - stats["mean"]) / sd)
    if z <= OUTLIER_ODDS_Z:
        return 1.0
    return clamp01(math.exp(-0.45 * (z - OUTLIER_ODDS_Z)))

# ============================================================
# TEAM STATS (Upgraded: league priors + shrinkage + home/away goals)
# ============================================================

STAT_KEYWORDS = {
    "corners": ["corner"],
    "shots": ["total shots"],
    "shots_on_target": ["shots on target"],
    "fouls": ["fouls"],
    "cards_yellow": ["yellow cards"],
    "cards_red": ["red cards"],
    "offsides": ["offsides"],
}

def get_last_finished_fixtures(team_id: int, league_id: int, season: int, n: int, home_away: Optional[str] = None) -> List[Dict[str, Any]]:
    params = {
        "team": team_id,
        "league": league_id,
        "season": season,
        "last": n,
        "status": "FT",
    }
    # API-Football supports 'home'/'away' sometimes; if not supported, it will ignore.
    if home_away in ("home", "away"):
        params["home"] = team_id if home_away == "home" else None
        params["away"] = team_id if home_away == "away" else None

    data = api_get("/fixtures", params=params, ttl=TTL_TEAM_STATS)
    return (data.get("response", []) or [])

def get_fixture_statistics(fixture_id: int) -> List[Dict[str, Any]]:
    data = api_get("/fixtures/statistics", params={"fixture": fixture_id}, ttl=TTL_TEAM_STATS)
    return (data.get("response", []) or [])

def _sum_stat_from_fixture_statistics(fx_stats: List[Dict[str, Any]], team_id: int, keyword_list: List[str]) -> Optional[float]:
    kw = [k.lower() for k in keyword_list]
    for entry in fx_stats:
        team = (entry.get("team") or {})
        if team.get("id") != team_id:
            continue
        stats = entry.get("statistics") or []
        for st in stats:
            t = (st.get("type") or "").lower()
            v = st.get("value")
            if v is None:
                continue
            if any(k in t for k in kw):
                try:
                    if isinstance(v, str) and "%" in v:
                        return None
                    return float(v)
                except:
                    return None
    return None

def league_goal_priors(league_id: int, season: int) -> Dict[str, float]:
    """
    League-level priors for goals: avg home goals, avg away goals, avg total goals.
    Uses last X finished fixtures league-wide (cheap, no stats endpoint).
    """
    ck = f"league_goal_priors:{season}:{league_id}"
    cached = cache_get(ck, TTL_LONG)
    if cached is not None:
        return cached

    data = api_get("/fixtures", params={"league": league_id, "season": season, "last": 120, "status": "FT"}, ttl=TTL_LONG)
    resp = data.get("response", []) or []

    h_vals, a_vals = [], []
    for fx in resp:
        goals = (fx.get("goals") or {})
        gh, ga = goals.get("home"), goals.get("away")
        if gh is None or ga is None:
            continue
        try:
            h_vals.append(float(gh))
            a_vals.append(float(ga))
        except:
            continue

    if not h_vals or not a_vals:
        pri = {"home": 1.4, "away": 1.1, "total": 2.5}
        cache_set(ck, pri)
        return pri

    h = sum(h_vals) / len(h_vals)
    a = sum(a_vals) / len(a_vals)
    pri = {"home": h, "away": a, "total": h + a}
    cache_set(ck, pri)
    return pri

def league_dispersion_priors(league_id: int, season: int) -> Dict[str, float]:
    """
    Estimate overdispersion k for match totals for counting stats, using last fixtures statistics.
    Expensive-ish; keep sample small and cache long.
    """
    ck = f"league_dispersion:{season}:{league_id}"
    cached = cache_get(ck, TTL_LONG)
    if cached is not None:
        return cached

    data = api_get("/fixtures", params={"league": league_id, "season": season, "last": 40, "status": "FT"}, ttl=TTL_LONG)
    resp = data.get("response", []) or []
    totals: Dict[str, List[float]] = {k: [] for k in ["corners", "shots", "shots_on_target", "fouls", "offsides", "cards"]}

    def cards_from_stats(stats_blob: List[Dict[str, Any]], team_id: int) -> Optional[float]:
        y = _sum_stat_from_fixture_statistics(stats_blob, team_id, STAT_KEYWORDS["cards_yellow"])
        r = _sum_stat_from_fixture_statistics(stats_blob, team_id, STAT_KEYWORDS["cards_red"])
        if y is None and r is None:
            return None
        return (y or 0.0) + (r or 0.0)

    for fx in resp:
        fid = ((fx.get("fixture") or {}).get("id"))
        if not fid:
            continue
        teams = fx.get("teams") or {}
        hid = (teams.get("home") or {}).get("id")
        aid = (teams.get("away") or {}).get("id")
        if not hid or not aid:
            continue
        stats = get_fixture_statistics(int(fid))

        for key, kw in [
            ("corners", STAT_KEYWORDS["corners"]),
            ("shots", STAT_KEYWORDS["shots"]),
            ("shots_on_target", STAT_KEYWORDS["shots_on_target"]),
            ("fouls", STAT_KEYWORDS["fouls"]),
            ("offsides", STAT_KEYWORDS["offsides"]),
        ]:
            vh = _sum_stat_from_fixture_statistics(stats, int(hid), kw)
            va = _sum_stat_from_fixture_statistics(stats, int(aid), kw)
            if vh is None or va is None:
                continue
            totals[key].append(float(vh) + float(va))

        ch = cards_from_stats(stats, int(hid))
        ca = cards_from_stats(stats, int(aid))
        if ch is not None and ca is not None:
            totals["cards"].append(float(ch) + float(ca))

    out: Dict[str, float] = {}
    for key, vals in totals.items():
        if len(vals) < 10:
            out[key] = DEFAULT_NB_K
            continue
        mu = sum(vals) / len(vals)
        var = sum((x - mu) ** 2 for x in vals) / (len(vals) - 1)
        if var <= mu + 1e-9:
            out[key] = 1e9  # almost Poisson
        else:
            out[key] = max(1.0, (mu * mu) / (var - mu))

    cache_set(ck, out)
    return out

def shrink(mean_team: float, n: int, mean_league: float, prior_strength: float) -> float:
    return ((n * mean_team) + (prior_strength * mean_league)) / (n + prior_strength) if (n + prior_strength) > 0 else mean_league

def get_team_goal_rate_split(team_id: int, league_id: int, season: int, n: int = FORM_MATCHES) -> Dict[str, Optional[float]]:
    """
    Returns {"home": lam_home_goals_scored, "away": lam_away_goals_scored, "overall": lam_overall}
    Uses fixture score. We split home/away for better realism.
    """
    ck = f"goalrate_split:{season}:{league_id}:{team_id}:{n}"
    cached = cache_get(ck, TTL_TEAM_STATS)
    if cached is not None:
        return cached

    fixtures = get_last_finished_fixtures(team_id, league_id, season, n)
    home_vals, away_vals, all_vals = [], [], []

    for fx in fixtures:
        teams = fx.get("teams") or {}
        home = (teams.get("home") or {}).get("id")
        away = (teams.get("away") or {}).get("id")
        goals = (fx.get("goals") or {})
        gh = goals.get("home")
        ga = goals.get("away")
        if gh is None or ga is None:
            continue
        try:
            gh = float(gh); ga = float(ga)
        except:
            continue

        if team_id == home:
            home_vals.append(gh)
            all_vals.append(gh)
        elif team_id == away:
            away_vals.append(ga)
            all_vals.append(ga)

    out = {
        "home": (sum(home_vals) / len(home_vals)) if home_vals else None,
        "away": (sum(away_vals) / len(away_vals)) if away_vals else None,
        "overall": (sum(all_vals) / len(all_vals)) if all_vals else None,
        "n_home": len(home_vals),
        "n_away": len(away_vals),
        "n_all": len(all_vals),
    }
    cache_set(ck, out)
    return out

def get_team_stat_rate(team_id: int, league_id: int, season: int, stat_key: str, n: int = FORM_MATCHES) -> Optional[Tuple[float, int]]:
    """
    Returns (mean, n_used) for stat_key by averaging last N finished fixtures.
    Uses /fixtures/statistics for each fixture.
    """
    ck = f"teamrate:{season}:{league_id}:{team_id}:{stat_key}:{n}"
    cached = cache_get(ck, TTL_TEAM_STATS)
    if cached is not None:
        return cached

    if stat_key not in STAT_KEYWORDS:
        cache_set(ck, None)
        return None

    fixtures = get_last_finished_fixtures(team_id, league_id, season, n)
    vals: List[float] = []

    for fx in fixtures:
        fid = ((fx.get("fixture") or {}).get("id"))
        if not fid:
            continue
        stats = get_fixture_statistics(int(fid))
        v = _sum_stat_from_fixture_statistics(stats, team_id, STAT_KEYWORDS[stat_key])
        if v is not None:
            vals.append(v)

    if not vals:
        cache_set(ck, None)
        return None

    mean = sum(vals) / len(vals)
    res = (mean, len(vals))
    cache_set(ck, res)
    return res

def get_team_red_card_rate(team_id: int, league_id: int, season: int, n: int = FORM_MATCHES) -> Optional[Tuple[float, int]]:
    ck = f"redrate:{season}:{league_id}:{team_id}:{n}"
    cached = cache_get(ck, TTL_TEAM_STATS)
    if cached is not None:
        return cached

    fixtures = get_last_finished_fixtures(team_id, league_id, season, n)
    hits = 0
    total = 0

    for fx in fixtures:
        fid = ((fx.get("fixture") or {}).get("id"))
        if not fid:
            continue
        stats = get_fixture_statistics(int(fid))
        v = _sum_stat_from_fixture_statistics(stats, team_id, STAT_KEYWORDS["cards_red"])
        if v is None:
            continue
        total += 1
        if v >= 1:
            hits += 1

    if total == 0:
        cache_set(ck, None)
        return None

    p = hits / total
    res = (p, total)
    cache_set(ck, res)
    return res

# ============================================================
# PREDICTIONS PARSING (for 1X2 where available)
# ============================================================

def parse_percent(val: Any) -> Optional[float]:
    if isinstance(val, str) and "%" in val:
        try:
            return float(val.replace("%", "").strip()) / 100.0
        except:
            return None
    if isinstance(val, (int, float)):
        x = float(val)
        if x > 1.0:
            return x / 100.0
        return x
    return None

def probs_1x2_from_prediction(pred: Optional[Dict[str, Any]]) -> Optional[Dict[str, float]]:
    if not pred:
        return None
    pct = ((pred.get("predictions") or {}).get("percent") or {})
    ph = parse_percent(pct.get("home"))
    pd = parse_percent(pct.get("draw"))
    pa = parse_percent(pct.get("away"))
    if ph is None or pd is None or pa is None:
        return None
    s = ph + pd + pa
    if s <= 0:
        return None
    return {"home": ph / s, "draw": pd / s, "away": pa / s}

# ============================================================
# PLAYER PROPS (Phase 3)
# ============================================================

_PLAYER_LOOKUPS_USED = 0

def player_search(team_id: int, season: int, name: str) -> Optional[Dict[str, Any]]:
    global _PLAYER_LOOKUPS_USED
    if _PLAYER_LOOKUPS_USED >= MAX_PLAYER_LOOKUPS_PER_SCAN:
        return None

    key = f"playersearch:{season}:{team_id}:{name.lower()}"
    cached = cache_get(key, TTL_PLAYER_STATS)
    if cached is not None:
        return cached

    _PLAYER_LOOKUPS_USED += 1
    data = api_get("/players", params={"team": team_id, "season": season, "search": name}, ttl=TTL_PLAYER_STATS)
    resp = data.get("response", []) or []
    player = resp[0] if resp else None
    cache_set(key, player)
    return player

def player_rates_per90(player_blob: Dict[str, Any]) -> Dict[str, float]:
    out = {
        "goals": 0.0,
        "assists": 0.0,
        "shots": 0.0,
        "shots_on_target": 0.0,
        "fouls": 0.0,
        "cards": 0.0,
        "minutes": 0.0,
        "appearances": 0.0,
        "avg_minutes": 0.0,
    }
    if not player_blob:
        return out

    stats = player_blob.get("statistics") or []
    if not stats:
        return out

    st0 = stats[0] or {}
    games = st0.get("games") or {}
    minutes = games.get("minutes") or 0
    apps = games.get("appearences") or games.get("appearances") or 0

    try:
        minutes = float(minutes or 0)
    except:
        minutes = 0.0
    try:
        apps = float(apps or 0)
    except:
        apps = 0.0

    out["minutes"] = minutes
    out["appearances"] = apps
    out["avg_minutes"] = (minutes / apps) if apps > 0 else 0.0

    def safe_get(path: List[str]) -> float:
        cur = st0
        for p in path:
            cur = (cur or {}).get(p)
        try:
            return float(cur or 0)
        except:
            return 0.0

    goals = safe_get(["goals", "total"])
    assists = safe_get(["goals", "assists"])
    shots = safe_get(["shots", "total"])
    sot = safe_get(["shots", "on"])
    fouls = safe_get(["fouls", "committed"])
    yellow = safe_get(["cards", "yellow"])
    red = safe_get(["cards", "red"])

    denom = minutes / 90.0 if minutes > 0 else 0.0
    if denom <= 0:
        return out

    out["goals"] = goals / denom
    out["assists"] = assists / denom
    out["shots"] = shots / denom
    out["shots_on_target"] = sot / denom
    out["fouls"] = fouls / denom
    out["cards"] = (yellow + red) / denom
    return out

PLAYER_OU_RE = re.compile(r"^(?P<name>.+?)\s*[-–]\s*(?P<ou>Over|Under)\s*(?P<line>\d+(\.\d+)?)$", re.IGNORECASE)
PLAYER_YN_RE = re.compile(r"^(?P<name>.+?)\s*[-–]\s*(?P<yn>Yes|No)$", re.IGNORECASE)

def extract_player_market(selection: str) -> Optional[Dict[str, Any]]:
    s = selection.strip()
    m = PLAYER_OU_RE.match(s)
    if m:
        return {"player_name": m.group("name").strip(), "type": "ou", "ou": m.group("ou").lower(), "line": float(m.group("line"))}
    m2 = PLAYER_YN_RE.match(s)
    if m2:
        return {"player_name": m2.group("name").strip(), "type": "yn", "yn": m2.group("yn").lower()}
    return None

def player_prob_over(rate_per90: float, minutes: float, line: float) -> float:
    lam = max(0.0, rate_per90 * (minutes / 90.0))
    return prob_over_poisson(line, lam)

# ============================================================
# MARKET CLASSIFICATION (auto from bet_name)
# ============================================================

def classify_market(bet_name: str) -> Optional[str]:
    n = bet_name.strip().lower()

    if "match winner" in n or (n == "winner") or ("1x2" in n and "winner" in n):
        return "match_1x2"
    if "double chance" in n:
        return "double_chance"
    if "1st half winner" in n or ("half" in n and "winner" in n and "1st" in n):
        return "half1_winner"
    if "2nd half winner" in n or ("half" in n and "winner" in n and "2nd" in n):
        return "half2_winner"

    if "both teams to score" in n:
        return "btts"
    if "red card" in n and ("yes" in n or "no" in n or "during" in n or "match" in n):
        return "redcard_yn"

    if "goals" in n and "over/under" in n and "team" not in n:
        return "goals_ou"
    if "corners" in n and "over/under" in n and "team" not in n:
        return "corners_ou"
    if "shots on target" in n and "over/under" in n and "team" not in n and "player" not in n:
        return "sot_ou"
    if "shots" in n and "over/under" in n and "target" not in n and "team" not in n and "player" not in n:
        return "shots_ou"
    if "fouls" in n and "over/under" in n and "team" not in n and "player" not in n:
        return "fouls_ou"
    if "cards" in n and "over/under" in n and "team" not in n and "player" not in n:
        return "cards_ou"
    if "offsides" in n and "over/under" in n and "team" not in n:
        return "offsides_ou"

    if "team goals" in n and "over/under" in n:
        return "team_goals_ou"
    if "team corners" in n and "over/under" in n:
        return "team_corners_ou"
    if "team shots on target" in n and "over/under" in n:
        return "team_sot_ou"
    if "team shots" in n and "over/under" in n and "target" not in n:
        return "team_shots_ou"
    if "team fouls" in n and "over/under" in n:
        return "team_fouls_ou"
    if "team cards" in n and "over/under" in n and "player" not in n:
        return "team_cards_ou"
    if "team offsides" in n and "over/under" in n and "team" not in n:
        return "team_offsides_ou"

    if "player" in n and "shots on target" in n and "over/under" in n:
        return "player_sot_ou"
    if "player" in n and "shots" in n and "over/under" in n:
        return "player_shots_ou"
    if "player" in n and "goal" in n:
        return "player_goal_yn"
    if "player" in n and "assist" in n:
        return "player_assist_yn"
    if "player" in n and "foul" in n:
        return "player_foul_ou"
    if "player" in n and "card" in n:
        return "player_card_yn"

    return None

# ============================================================
# PROBABILITY BUILDERS (Upgraded)
# ============================================================

def dixon_coles_tau(x: int, y: int, lam_h: float, lam_a: float, rho: float) -> float:
    if x == 0 and y == 0:
        return 1.0 - (lam_h * lam_a * rho)
    if x == 0 and y == 1:
        return 1.0 + (lam_h * rho)
    if x == 1 and y == 0:
        return 1.0 + (lam_a * rho)
    if x == 1 and y == 1:
        return 1.0 - rho
    return 1.0

def probs_1x2_from_lambdas(lh: float, la: float) -> Optional[Dict[str, float]]:
    maxG = 10
    p_home = p_draw = p_away = 0.0
    total = 0.0

    for gh in range(maxG + 1):
        ph = poisson_pmf(gh, lh)
        for ga in range(maxG + 1):
            pa = poisson_pmf(ga, la)
            p = ph * pa
            if USE_DIXON_COLES:
                p *= max(0.0, dixon_coles_tau(gh, ga, lh, la, DIXON_COLES_RHO))
            total += p
            if gh > ga:
                p_home += p
            elif gh == ga:
                p_draw += p
            else:
                p_away += p

    if total <= 0:
        return None
    return {"home": p_home / total, "draw": p_draw / total, "away": p_away / total}

def prob_half_winner(lh: float, la: float) -> Optional[Dict[str, float]]:
    lh_h = max(0.0, lh * 0.5)
    la_h = max(0.0, la * 0.5)
    return probs_1x2_from_lambdas(lh_h, la_h)

def parse_ou_selection(selection: str) -> Optional[Tuple[str, float]]:
    s = selection.strip().lower()
    if not (s.startswith("over") or s.startswith("under")):
        return None
    parts = s.split()
    if len(parts) < 2:
        return None
    try:
        line = float(parts[-1])
    except:
        return None
    return ("over" if s.startswith("over") else "under", line)

def parse_double_chance(selection: str) -> Optional[str]:
    s = selection.strip().upper().replace(" ", "")
    if s in ["1X", "X1"]:
        return "1X"
    if s in ["X2", "2X"]:
        return "X2"
    if s in ["12"]:
        return "12"
    return None

def parse_yesno(selection: str) -> Optional[str]:
    s = selection.strip().lower()
    if s == "yes" or "yes" in s:
        return "yes"
    if s == "no" or "no" in s:
        return "no"
    return None

# ============================================================
# CONFIDENCE MODEL (market-aware)
# ============================================================

def confidence_from_edge(edge: float) -> float:
    return clamp01(1.0 - math.exp(-12.0 * max(0.0, edge)))

def market_base_conf(market: str) -> float:
    if market in ("redcard_yn",):
        return 0.25
    if market.startswith("player_"):
        return 0.30
    if market in ("match_1x2", "double_chance"):
        return 0.62
    if market in ("half1_winner", "half2_winner"):
        return 0.50
    if market in ("btts",):
        return 0.55
    return 0.58

def data_quality_factor(has_pred: bool, has_lh_la: bool, stat_ok: bool) -> float:
    f = 1.0
    if has_pred:
        f *= 1.06
    if not has_lh_la:
        f *= 0.65
    if not stat_ok:
        f *= 0.75
    return clamp01(f)

# ============================================================
# SCAN ENGINE
# ============================================================

SCAN_LOCK = threading.Lock()
SCAN_DATA: Dict[str, Any] = {"generated_at": None, "items": [], "meta": {}}

def compute_fixture_positive_ev(
    league_name: str,
    league_id: int,
    season: int,
    fixture: Dict[str, Any],
    pred: Optional[Dict[str, Any]],
    odds_rows: List[Dict[str, Any]],
    target_books: Dict[int, str],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    fx = fixture.get("fixture") or {}
    teams = fixture.get("teams") or {}
    home = teams.get("home") or {}
    away = teams.get("away") or {}

    fixture_id = fx.get("id")
    kickoff = fx.get("date")
    home_id = home.get("id")
    away_id = away.get("id")
    home_name = home.get("name") or ""
    away_name = away.get("name") or ""

    if not (fixture_id and home_id and away_id):
        return out

    fixture_id = int(fixture_id)
    home_id = int(home_id)
    away_id = int(away_id)

    group_stats = odds_group_stats(odds_rows)

    lg_pr = league_goal_priors(league_id, season)
    disp_pr = league_dispersion_priors(league_id, season) if USE_NEG_BIN_FOR_STATS else {}

    # Team goals split + shrinkage to league home/away means
    home_goal = get_team_goal_rate_split(home_id, league_id, season, FORM_MATCHES)
    away_goal = get_team_goal_rate_split(away_id, league_id, season, FORM_MATCHES)

    h_raw = home_goal["home"] if home_goal["home"] is not None else home_goal["overall"]
    a_raw = away_goal["away"] if away_goal["away"] is not None else away_goal["overall"]

    lh = None
    la = None
    n_h = int(home_goal.get("n_home") or home_goal.get("n_all") or 0)
    n_a = int(away_goal.get("n_away") or away_goal.get("n_all") or 0)

    if h_raw is not None:
        lh = shrink(float(h_raw), max(1, n_h), lg_pr["home"], PRIOR_STRENGTH_GOALS)
    if a_raw is not None:
        la = shrink(float(a_raw), max(1, n_a), lg_pr["away"], PRIOR_STRENGTH_GOALS)

    # Stats lambdas (mean,n) and shrinkage
    def stat_shr(team_stat: Optional[Tuple[float, int]], fallback_mean: float, prior_strength: float) -> Optional[float]:
        if team_stat is None:
            return None
        mean, n = team_stat
        return shrink(float(mean), max(1, int(n)), float(fallback_mean), float(prior_strength))

    def safe_mean(x: Optional[Tuple[float, int]], default: float) -> float:
        return float(x[0]) if x else float(default)

    # home stats
    h_corners = get_team_stat_rate(home_id, league_id, season, "corners", FORM_MATCHES)
    h_shots = get_team_stat_rate(home_id, league_id, season, "shots", FORM_MATCHES)
    h_sot = get_team_stat_rate(home_id, league_id, season, "shots_on_target", FORM_MATCHES)
    h_fouls = get_team_stat_rate(home_id, league_id, season, "fouls", FORM_MATCHES)
    h_off = get_team_stat_rate(home_id, league_id, season, "offsides", FORM_MATCHES)
    h_y = get_team_stat_rate(home_id, league_id, season, "cards_yellow", FORM_MATCHES)
    h_r = get_team_stat_rate(home_id, league_id, season, "cards_red", FORM_MATCHES)

    # away stats
    a_corners = get_team_stat_rate(away_id, league_id, season, "corners", FORM_MATCHES)
    a_shots = get_team_stat_rate(away_id, league_id, season, "shots", FORM_MATCHES)
    a_sot = get_team_stat_rate(away_id, league_id, season, "shots_on_target", FORM_MATCHES)
    a_fouls = get_team_stat_rate(away_id, league_id, season, "fouls", FORM_MATCHES)
    a_off = get_team_stat_rate(away_id, league_id, season, "offsides", FORM_MATCHES)
    a_y = get_team_stat_rate(away_id, league_id, season, "cards_yellow", FORM_MATCHES)
    a_r = get_team_stat_rate(away_id, league_id, season, "cards_red", FORM_MATCHES)

    lam_home = {
        "corners": stat_shr(h_corners, safe_mean(h_corners, 5.0), PRIOR_STRENGTH_STATS),
        "shots": stat_shr(h_shots, safe_mean(h_shots, 12.0), PRIOR_STRENGTH_STATS),
        "shots_on_target": stat_shr(h_sot, safe_mean(h_sot, 4.0), PRIOR_STRENGTH_STATS),
        "fouls": stat_shr(h_fouls, safe_mean(h_fouls, 11.0), PRIOR_STRENGTH_STATS),
        "offsides": stat_shr(h_off, safe_mean(h_off, 1.8), PRIOR_STRENGTH_STATS),
        "cards_yellow": stat_shr(h_y, safe_mean(h_y, 2.0), PRIOR_STRENGTH_STATS),
        "cards_red": stat_shr(h_r, safe_mean(h_r, 0.08), PRIOR_STRENGTH_STATS),
    }
    lam_away = {
        "corners": stat_shr(a_corners, safe_mean(a_corners, 5.0), PRIOR_STRENGTH_STATS),
        "shots": stat_shr(a_shots, safe_mean(a_shots, 12.0), PRIOR_STRENGTH_STATS),
        "shots_on_target": stat_shr(a_sot, safe_mean(a_sot, 4.0), PRIOR_STRENGTH_STATS),
        "fouls": stat_shr(a_fouls, safe_mean(a_fouls, 11.0), PRIOR_STRENGTH_STATS),
        "offsides": stat_shr(a_off, safe_mean(a_off, 1.8), PRIOR_STRENGTH_STATS),
        "cards_yellow": stat_shr(a_y, safe_mean(a_y, 2.0), PRIOR_STRENGTH_STATS),
        "cards_red": stat_shr(a_r, safe_mean(a_r, 0.08), PRIOR_STRENGTH_STATS),
    }

    # ----------------------------
    # SAFE xG MERGE (ONLY GOAL LAMBDAS)
    # ----------------------------
    xg_used = False
    if ENABLE_XG_PROXY and (lh is not None and la is not None):
        # Use team shot/SOT means (already shrinked by stat_shr) as proxy inputs
        hxg_raw = xg_proxy(h_raw, lam_home.get("shots"), lam_home.get("shots_on_target"))
        axg_raw = xg_proxy(a_raw, lam_away.get("shots"), lam_away.get("shots_on_target"))

        # shrink proxy toward league goal priors (safety)
        if hxg_raw is not None:
            hxg = shrink(hxg_raw, max(1, n_h), lg_pr["home"], PRIOR_STRENGTH_GOALS)
            lh = XG_BLEND_ALPHA * lh + (1.0 - XG_BLEND_ALPHA) * hxg
            xg_used = True

        if axg_raw is not None:
            axg = shrink(axg_raw, max(1, n_a), lg_pr["away"], PRIOR_STRENGTH_GOALS)
            la = XG_BLEND_ALPHA * la + (1.0 - XG_BLEND_ALPHA) * axg
            xg_used = True

        # final safety clamp
        lh = clamp(float(lh), XG_LAMBDA_MIN, XG_LAMBDA_MAX)
        la = clamp(float(la), XG_LAMBDA_MIN, XG_LAMBDA_MAX)

    def cards_lambda(lam: Dict[str, Optional[float]]) -> Optional[float]:
        y = lam.get("cards_yellow")
        r = lam.get("cards_red")
        if y is None and r is None:
            return None
        return (y or 0.0) + (r or 0.0)

    lam_home_cards = cards_lambda(lam_home)
    lam_away_cards = cards_lambda(lam_away)

    has_lh_la = (lh is not None and la is not None)

    # 1X2 probs: prefer prediction; otherwise lambdas
    pred_probs = probs_1x2_from_prediction(pred)
    p1x2 = pred_probs if pred_probs else (probs_1x2_from_lambdas(float(lh), float(la)) if has_lh_la else None)
    has_pred = pred_probs is not None

    ph1 = prob_half_winner(float(lh), float(la)) if has_lh_la else None
    ph2 = prob_half_winner(float(lh), float(la)) if has_lh_la else None  # same simplification as original

    # red card any
    rr_h = get_team_red_card_rate(home_id, league_id, season, FORM_MATCHES)
    rr_a = get_team_red_card_rate(away_id, league_id, season, FORM_MATCHES)
    p_red_any = None
    red_n = 0
    if rr_h is not None and rr_a is not None:
        prh, nh = rr_h
        pra, na = rr_a
        red_n = min(nh, na)
        p_red_any = 1.0 - (1.0 - prh) * (1.0 - pra)

    def sum2(a: Optional[float], b: Optional[float]) -> Optional[float]:
        if a is None or b is None:
            return None
        return float(a) + float(b)

    lam_match = {
        "goals": sum2(lh, la),
        "corners": sum2(lam_home["corners"], lam_away["corners"]),
        "shots": sum2(lam_home["shots"], lam_away["shots"]),
        "sot": sum2(lam_home["shots_on_target"], lam_away["shots_on_target"]),
        "fouls": sum2(lam_home["fouls"], lam_away["fouls"]),
        "offsides": sum2(lam_home["offsides"], lam_away["offsides"]),
        "cards": sum2(lam_home_cards, lam_away_cards),
    }

    # player lookup cache within this fixture
    player_cache: Dict[str, Dict[str, Any]] = {}

    # evaluate odds rows
    for row in odds_rows:
        if row["bookmaker_id"] not in target_books:
            continue

        bet_id = int(row["bet_id"])
        bet_name = row["bet_name"]
        market = classify_market(bet_name)
        if market is None:
            continue

        sel = row["selection"]
        sel_key = str(sel).strip().lower()
        odds = float(row["odds"])

        # outlier multiplier
        st = group_stats.get((bet_id, sel_key))
        out_mult = outlier_penalty(odds, st) if st else 1.0

        # --- 1X2 ---
        if market == "match_1x2":
            if not p1x2:
                continue
            s = sel_key
            prob = None
            if s in ["home", "1"] or home_name.lower() in s:
                prob = p1x2["home"]
            elif s in ["draw", "x"]:
                prob = p1x2["draw"]
            elif s in ["away", "2"] or away_name.lower() in s:
                prob = p1x2["away"]
            if prob is None:
                continue

            edge = prob - implied_probability(odds)
            conf = market_base_conf(market) * confidence_from_edge(edge) * data_quality_factor(has_pred, has_lh_la, True) * out_mult
            pack = ev_pack(prob, odds, conf)
            if pack["ev"] > MIN_EV:
                out.append({
                    "league": league_name,
                    "fixture_id": fixture_id,
                    "kickoff": kickoff,
                    "home": home_name,
                    "away": away_name,
                    "market": "1x2 match winner",
                    "selection": sel,
                    "bookmaker": target_books[row["bookmaker_id"]],
                    "odds": odds,
                    "notes": ("pred" if has_pred else ("dixon-coles" if USE_DIXON_COLES else "poisson")) + (",xg" if xg_used else ""),
                    **pack,
                })
            continue

        # --- Double chance ---
        if market == "double_chance":
            if not p1x2:
                continue
            dc = parse_double_chance(sel)
            if not dc:
                continue
            if dc == "1X":
                prob = p1x2["home"] + p1x2["draw"]
            elif dc == "X2":
                prob = p1x2["away"] + p1x2["draw"]
            else:
                prob = p1x2["home"] + p1x2["away"]

            edge = prob - implied_probability(odds)
            conf = market_base_conf(market) * confidence_from_edge(edge) * data_quality_factor(has_pred, has_lh_la, True) * out_mult
            pack = ev_pack(prob, odds, conf)
            if pack["ev"] > MIN_EV:
                out.append({
                    "league": league_name,
                    "fixture_id": fixture_id,
                    "kickoff": kickoff,
                    "home": home_name,
                    "away": away_name,
                    "market": dc,
                    "selection": sel,
                    "bookmaker": target_books[row["bookmaker_id"]],
                    "odds": odds,
                    "notes": ("pred" if has_pred else ("dixon-coles" if USE_DIXON_COLES else "poisson")) + (",xg" if xg_used else ""),
                    **pack,
                })
            continue

        # --- Halves winner ---
        if market in ["half1_winner", "half2_winner"]:
            probs = ph1 if market == "half1_winner" else ph2
            if not probs:
                continue
            s = sel_key
            prob = None
            if s in ["home", "1"] or home_name.lower() in s:
                prob = probs["home"]
            elif s in ["draw", "x"]:
                prob = probs["draw"]
            elif s in ["away", "2"] or away_name.lower() in s:
                prob = probs["away"]
            if prob is None:
                continue

            edge = prob - implied_probability(odds)
            conf = market_base_conf(market) * confidence_from_edge(edge) * data_quality_factor(False, has_lh_la, True) * out_mult
            pack = ev_pack(prob, odds, conf)
            if pack["ev"] > MIN_EV:
                out.append({
                    "league": league_name,
                    "fixture_id": fixture_id,
                    "kickoff": kickoff,
                    "home": home_name,
                    "away": away_name,
                    "market": "1st half winner" if market == "half1_winner" else "2nd half winner",
                    "selection": sel,
                    "bookmaker": target_books[row["bookmaker_id"]],
                    "odds": odds,
                    "notes": "half-goals=0.5x" + (",xg" if xg_used else ""),
                    **pack,
                })
            continue

        # --- BTTS ---
        if market == "btts":
            if not has_lh_la:
                continue
            yn = parse_yesno(sel)
            if not yn:
                continue
            p_yes = btts_from_goals(float(lh), float(la))
            prob = p_yes if yn == "yes" else (1.0 - p_yes)

            edge = prob - implied_probability(odds)
            conf = market_base_conf(market) * confidence_from_edge(edge) * data_quality_factor(False, has_lh_la, True) * out_mult
            pack = ev_pack(prob, odds, conf)
            if pack["ev"] > MIN_EV:
                out.append({
                    "league": league_name,
                    "fixture_id": fixture_id,
                    "kickoff": kickoff,
                    "home": home_name,
                    "away": away_name,
                    "market": "btts yes/no",
                    "selection": sel,
                    "bookmaker": target_books[row["bookmaker_id"]],
                    "odds": odds,
                    "notes": "indep-goals" + (",xg" if xg_used else ""),
                    **pack,
                })
            continue

        # --- Red card yes/no ---
        if market == "redcard_yn":
            if p_red_any is None:
                continue
            yn = parse_yesno(sel)
            if not yn:
                continue
            prob = p_red_any if yn == "yes" else (1.0 - p_red_any)

            edge = prob - implied_probability(odds)
            sample_mult = clamp01((red_n / 10.0))
            conf = market_base_conf(market) * confidence_from_edge(edge) * sample_mult * out_mult
            pack = ev_pack(prob, odds, conf)
            if pack["ev"] > MIN_EV:
                out.append({
                    "league": league_name,
                    "fixture_id": fixture_id,
                    "kickoff": kickoff,
                    "home": home_name,
                    "away": away_name,
                    "market": "red card during game yes/no",
                    "selection": sel,
                    "bookmaker": target_books[row["bookmaker_id"]],
                    "odds": odds,
                    "notes": f"empirical red rate n~{red_n}",
                    **pack,
                })
            continue

        # --- Match totals O/U ---
        match_map = {
            "goals_ou": ("goals o/u", "goals", False),
            "corners_ou": ("corners o/u", "corners", True),
            "shots_ou": ("shots o/u", "shots", True),
            "sot_ou": ("shots on target o/u", "sot", True),
            "fouls_ou": ("fouls o/u", "fouls", True),
            "cards_ou": ("cards o/u", "cards", True),
            "offsides_ou": ("offsides o/u", "offsides", True),
        }
        if market in match_map:
            label, key, is_stat = match_map[market]
            lam = lam_match.get(key)
            if lam is None:
                continue
            ou = parse_ou_selection(sel)
            if not ou:
                continue
            ou_dir, line = ou

            if (market == "goals_ou") or (not USE_NEG_BIN_FOR_STATS) or (not is_stat):
                p_over = prob_over_poisson(line, float(lam))
                notes = "poisson" + (",xg" if (market == "goals_ou" and xg_used) else "")
            else:
                kdisp = disp_pr.get(key, DEFAULT_NB_K)
                p_over = prob_over_nb(line, float(lam), float(kdisp))
                notes = f"neg-bin(k={round(float(kdisp),2)})"

            prob = p_over if ou_dir == "over" else (1.0 - p_over)

            edge = prob - implied_probability(odds)
            stat_ok = True
            conf = market_base_conf(market) * confidence_from_edge(edge) * data_quality_factor(False, has_lh_la, stat_ok) * out_mult
            pack = ev_pack(prob, odds, conf)
            if pack["ev"] > MIN_EV:
                out.append({
                    "league": league_name,
                    "fixture_id": fixture_id,
                    "kickoff": kickoff,
                    "home": home_name,
                    "away": away_name,
                    "market": label,
                    "selection": sel,
                    "line": line,
                    "bookmaker": target_books[row["bookmaker_id"]],
                    "odds": odds,
                    "notes": notes,
                    **pack,
                })
            continue

        # --- Team totals O/U ---
        team_map = {
            "team_goals_ou": ("team goals o/u", lh, la, False, "goals"),
            "team_corners_ou": ("team corners o/u", lam_home["corners"], lam_away["corners"], True, "corners"),
            "team_shots_ou": ("team shots o/u", lam_home["shots"], lam_away["shots"], True, "shots"),
            "team_sot_ou": ("team shots on target o/u", lam_home["shots_on_target"], lam_away["shots_on_target"], True, "sot"),
            "team_fouls_ou": ("team fouls o/u", lam_home["fouls"], lam_away["fouls"], True, "fouls"),
            "team_cards_ou": ("team cards o/u", lam_home_cards, lam_away_cards, True, "cards"),
            "team_offsides_ou": ("team offsides o/u", lam_home["offsides"], lam_away["offsides"], True, "offsides"),
        }
        if market in team_map:
            label, lam_h, lam_a, is_stat, disp_key = team_map[market]
            if lam_h is None or lam_a is None:
                continue
            ou = parse_ou_selection(sel)
            if not ou:
                continue
            ou_dir, line = ou

            sel_l = sel_key
            team_lam = None
            team_name = None
            if home_name.lower() in sel_l or "home" in sel_l:
                team_lam = lam_h
                team_name = home_name
            elif away_name.lower() in sel_l or "away" in sel_l:
                team_lam = lam_a
                team_name = away_name
            else:
                continue

            if (disp_key == "goals") or (not USE_NEG_BIN_FOR_STATS) or (not is_stat):
                p_over = prob_over_poisson(line, float(team_lam))
                notes = "poisson" + (",xg" if (disp_key == "goals" and xg_used) else "")
            else:
                kdisp = disp_pr.get(disp_key, DEFAULT_NB_K)
                p_over = prob_over_nb(line, float(team_lam), float(kdisp))
                notes = f"neg-bin(k={round(float(kdisp),2)})"

            prob = p_over if ou_dir == "over" else (1.0 - p_over)

            edge = prob - implied_probability(odds)
            conf = market_base_conf(market) * confidence_from_edge(edge) * data_quality_factor(False, has_lh_la, True) * out_mult
            pack = ev_pack(prob, odds, conf)
            if pack["ev"] > MIN_EV:
                out.append({
                    "league": league_name,
                    "fixture_id": fixture_id,
                    "kickoff": kickoff,
                    "home": home_name,
                    "away": away_name,
                    "market": label,
                    "team": team_name,
                    "selection": sel,
                    "line": line,
                    "bookmaker": target_books[row["bookmaker_id"]],
                    "odds": odds,
                    "notes": notes,
                    **pack,
                })
            continue

        # --- Player props ---
        if ENABLE_PLAYER_PROPS and market.startswith("player_"):
            parsed = extract_player_market(sel)
            if not parsed:
                continue

            pname = parsed["player_name"]

            pb = player_cache.get(f"H:{pname}") or player_search(home_id, season, pname)
            if pb:
                player_cache[f"H:{pname}"] = pb
                rates = player_rates_per90(pb)
            else:
                pb2 = player_cache.get(f"A:{pname}") or player_search(away_id, season, pname)
                if not pb2:
                    continue
                player_cache[f"A:{pname}"] = pb2
                rates = player_rates_per90(pb2)

            if rates["minutes"] < MIN_PLAYER_MINUTES or rates["appearances"] < MIN_PLAYER_APPS:
                continue

            minutes = ASSUMED_PLAYER_MINUTES
            if rates["avg_minutes"] > 0:
                minutes = max(30.0, min(minutes, rates["avg_minutes"]))

            prob = None
            if market == "player_shots_ou" and parsed["type"] == "ou":
                p_over = player_prob_over(rates["shots"], minutes, parsed["line"])
                prob = p_over if parsed["ou"] == "over" else (1.0 - p_over)

            elif market == "player_sot_ou" and parsed["type"] == "ou":
                p_over = player_prob_over(rates["shots_on_target"], minutes, parsed["line"])
                prob = p_over if parsed["ou"] == "over" else (1.0 - p_over)

            elif market == "player_foul_ou" and parsed["type"] == "ou":
                p_over = player_prob_over(rates["fouls"], minutes, parsed["line"])
                prob = p_over if parsed["ou"] == "over" else (1.0 - p_over)

            elif market == "player_goal_yn" and parsed["type"] == "yn":
                lam = max(0.0, rates["goals"] * (minutes / 90.0))
                p_yes = 1.0 - math.exp(-lam)
                prob = p_yes if parsed["yn"] == "yes" else (1.0 - p_yes)

            elif market == "player_assist_yn" and parsed["type"] == "yn":
                lam = max(0.0, rates["assists"] * (minutes / 90.0))
                p_yes = 1.0 - math.exp(-lam)
                prob = p_yes if parsed["yn"] == "yes" else (1.0 - p_yes)

            elif market == "player_card_yn" and parsed["type"] == "yn":
                lam = max(0.0, rates["cards"] * (minutes / 90.0))
                p_yes = 1.0 - math.exp(-lam)
                prob = p_yes if parsed["yn"] == "yes" else (1.0 - p_yes)

            if prob is None:
                continue

            edge = prob - implied_probability(odds)
            sample_mult = clamp01(min(1.0, rates["minutes"] / 1200.0)) * clamp01(min(1.0, rates["appearances"] / 15.0))
            conf = market_base_conf(market) * confidence_from_edge(edge) * sample_mult * out_mult
            pack = ev_pack(prob, odds, conf)
            if pack["ev"] > MIN_EV:
                out.append({
                    "league": league_name,
                    "fixture_id": fixture_id,
                    "kickoff": kickoff,
                    "home": home_name,
                    "away": away_name,
                    "market": bet_name.lower(),
                    "selection": sel,
                    "player": pname,
                    "bookmaker": target_books[row["bookmaker_id"]],
                    "odds": odds,
                    "notes": f"per90, minutes={round(minutes,1)}",
                    **pack,
                })
            continue

    return out

def run_full_scan(season: int) -> None:
    global _PLAYER_LOOKUPS_USED
    _PLAYER_LOOKUPS_USED = 0

    league_ids = resolve_league_ids(season)
    target_books = resolve_bookmakers()

    all_items: List[Dict[str, Any]] = []
    per_league = {}

    for league_name, lid in league_ids.items():
        fixtures = get_fixtures(lid, season)
        per_league[league_name] = len(fixtures)

        for fx in fixtures:
            fixture_id = ((fx.get("fixture") or {}).get("id"))
            if not fixture_id:
                continue
            fixture_id = int(fixture_id)

            pred = get_prediction(fixture_id)
            odds_resp = get_odds_for_fixture(fixture_id)
            if not odds_resp:
                continue
            odds_rows = extract_odds_rows(odds_resp)

            items = compute_fixture_positive_ev(
                league_name=league_name,
                league_id=lid,
                season=season,
                fixture=fx,
                pred=pred,
                odds_rows=odds_rows,
                target_books=target_books,
            )
            all_items.extend(items)

    all_items.sort(key=lambda x: (x.get("confidence", 0.0), x.get("ev", 0.0)), reverse=True)

    with SCAN_LOCK:
        SCAN_DATA["generated_at"] = dt.datetime.utcnow().isoformat() + "Z"
        SCAN_DATA["items"] = all_items
        SCAN_DATA["meta"] = {
            "season": season,
            "days_ahead": DAYS_AHEAD,
            "refresh_every_seconds": REFRESH_EVERY_SECONDS,
            "fixtures_per_league": per_league,
            "bookmakers_matched": list(target_books.values()),
            "player_lookups_used": _PLAYER_LOOKUPS_USED,
            "model": {
                "shrinkage_goals_prior_strength": PRIOR_STRENGTH_GOALS,
                "shrinkage_stats_prior_strength": PRIOR_STRENGTH_STATS,
                "use_dixon_coles": USE_DIXON_COLES,
                "dixon_coles_rho": DIXON_COLES_RHO,
                "use_neg_bin_for_stats": USE_NEG_BIN_FOR_STATS,
                "outlier_odds_penalty": ENABLE_OUTLIER_ODDS_PENALTY,
                "xg_proxy": {
                    "enabled": ENABLE_XG_PROXY,
                    "blend_alpha": XG_BLEND_ALPHA,
                    "w_sot": XG_W_SOT,
                    "w_shot": XG_W_SHOT,
                    "lambda_min": XG_LAMBDA_MIN,
                    "lambda_max": XG_LAMBDA_MAX,
                },
            }
        }

def background_loop():
    try:
        run_full_scan(SEASON_DEFAULT)
    except Exception:
        pass

    while True:
        time.sleep(REFRESH_EVERY_SECONDS)
        try:
            run_full_scan(SEASON_DEFAULT)
        except Exception:
            continue

@app.on_event("startup")
def _startup():
    t = threading.Thread(target=background_loop, daemon=True)
    t.start()

# ============================================================
# ENDPOINTS
# ============================================================

@app.get("/health")
def health():
    return {"ok": True}

@app.get("/supported-leagues")
def supported_leagues():
    return {"leagues": [x[0] for x in SUPPORTED_LEAGUES]}

@app.get("/positive-ev")
def positive_ev(
    min_ev: float = Query(MIN_EV),
    limit: int = Query(300, ge=1, le=5000),
    league: Optional[str] = Query(None),
    min_confidence: float = Query(0.0, ge=0.0, le=1.0),
):
    with SCAN_LOCK:
        items = list(SCAN_DATA["items"])
        generated_at = SCAN_DATA["generated_at"]
        meta = dict(SCAN_DATA["meta"])

    if league:
        items = [x for x in items if x.get("league") == league]
    items = [x for x in items if float(x.get("ev", -999)) > float(min_ev)]
    items = [x for x in items if float(x.get("confidence", 0.0)) >= float(min_confidence)]
    items = items[:limit]

    return {
        "generated_at": generated_at,
        "count": len(items),
        "items": items,
        "meta": meta,
    }

@app.post("/refresh")
def refresh(season: int = Query(SEASON_DEFAULT)):
    run_full_scan(season)
    return {"ok": True, "generated_at": SCAN_DATA["generated_at"], "count": len(SCAN_DATA["items"])}