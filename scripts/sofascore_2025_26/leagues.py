"""The 36 training leagues (league_power_rating copied from
modules/ml_dl/src/preprocessing.py LEAGUE_POWER_RANKINGS) mapped to
Sofascore uniqueTournament IDs.

Season convention = API-Football season 2025, matching how the 2024
training set was built:
- split-season leagues  -> Sofascore season label "25/26"
- calendar-year leagues -> Sofascore season label "2025"
- Liga MX               -> Apertura 2025 + Clausura 2026, summed

Every ID was verified against a Sofascore tournament URL (2026-12-26);
the collector still verifies the tournament name returned by Sofascore
against `expect_name_contains` ("|" = alternatives) at runtime before
collecting anything. Liga MX (None) is handled via LIGA_MX_TOURNAMENTS.
"""

# key, league_name (training name), power, sofascore_id, season_kind,
# expect_name_contains (lowercase substring of Sofascore tournament name)
LEAGUES = [
    ("ucl", "UEFA Champions League (World)", 96.0, 7, "split", "champions league"),
    ("epl", "Premier League (England)", 95.0, 17, "split", "premier league"),
    ("laliga", "La Liga (Spain)", 91.5, 8, "split", "laliga"),
    ("bundesliga", "Bundesliga (Germany)", 90.5, 35, "split", "bundesliga"),
    ("serie_a_it", "Serie A (Italy)", 90.5, 23, "split", "serie a"),
    ("ligue1", "Ligue 1 (France)", 86.5, 34, "split", "ligue 1"),
    ("serie_a_br", "Serie A (Brazil)", 84.5, 325, "calendar", "brasileir|serie a"),
    ("uel", "UEFA Europa League (World)", 84.0, 679, "split", "europa league"),
    ("libertadores", "CONMEBOL Libertadores (World)", 83.0, 384, "calendar", "libertadores"),
    ("primeira", "Primeira Liga (Portugal)", 82.0, 238, "split", "primeira liga|liga portugal"),
    ("eredivisie", "Eredivisie (Netherlands)", 80.5, 37, "split", "eredivisie"),
    ("belgium", "Jupiler Pro League (Belgium)", 80.0, 38, "split", "pro league"),
    ("championship", "Championship (England)", 79.5, 18, "split", "championship"),
    ("argentina", "Liga Profesional Argentina (Argentina)", 79.0, 155, "calendar", "liga profesional"),
    ("super_lig", "Süper Lig (Turkey)", 77.0, 52, "split", "per lig"),
    ("uecl", "UEFA Europa Conference League (World)", 77.0, 17015, "split", "conference league"),
    ("mls", "Major League Soccer (USA)", 76.0, 242, "calendar", "major league soccer"),
    ("liga_mx", "Liga MX (Mexico)", 76.0, None, "mexico", "liga mx"),
    ("czech", "Czech Liga (Czech-Republic)", 75.5, 172, "split", "liga"),
    ("greece", "Super League 1 (Greece)", 75.0, 185, "split", "super league"),
    ("poland", "Ekstraklasa (Poland)", 74.5, 202, "split", "ekstraklasa"),
    ("denmark", "Superliga (Denmark)", 74.0, 39, "split", "superliga"),
    ("norway", "Eliteserien (Norway)", 73.5, 20, "calendar", "eliteserien"),
    ("switzerland", "Super League (Switzerland)", 72.5, 215, "split", "super league"),
    ("austria", "Bundesliga (Austria)", 72.0, 45, "split", "bundesliga"),
    ("russia", "Premier League (Russia)", 71.5, 203, "split", "premier"),
    ("scotland", "Premiership (Scotland)", 70.5, 36, "split", "premiership"),
    ("sweden", "Allsvenskan (Sweden)", 70.0, 40, "calendar", "allsvenskan"),
    ("ukraine", "Premier League (Ukraine)", 69.5, 218, "split", "premier league"),
    ("saudi", "Pro League (Saudi-Arabia)", 69.0, 955, "split", "saudi"),
    ("k_league", "K League 1 (South-Korea)", 68.5, 410, "calendar", "k league 1"),
    ("hungary", "NB I (Hungary)", 67.5, 187, "split", "nb i"),
    ("egypt", "Premier League (Egypt)", 66.5, 808, "split", "premier league"),
    ("morocco", "Botola Pro (Morocco)", 65.5, 937, "split", "botola"),
    ("qatar", "Stars League (Qatar)", 65.0, 825, "split", "stars league"),
    ("china", "Super League (China)", 64.0, 649, "calendar", "super league"),
]
assert len(LEAGUES) == 36

# Liga MX is two Sofascore tournaments (ScraperFC comps.yaml).
LIGA_MX_TOURNAMENTS = {"apertura": 11621, "clausura": 11620}

SEASON_LABEL = {"split": "25/26", "calendar": "2025"}
