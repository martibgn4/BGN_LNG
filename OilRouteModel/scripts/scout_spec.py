"""Everything the oil scout pulls. Each row: (key, ticker, role, family, unit, notes).

Tickers were found with scout_search.py (//blp/instruments) on 2026-12-14, then checked by
scout_build.py (NAME + bdh from 2010). A row with n_obs 0 in the catalogue is not entitled or wrong.
Frequency is detected from the data, not assumed.
"""

# --- Priority 1: freight ---------------------------------------------------------------
# DD{code}M1 / M2 / M3 / BOM / Q1 / Y1 / SPOT are Baltic FFA forward curves in USD/MT.
# M1 is a rolling front month, not constant maturity: it switches contract each month.
ROUTES = {  # route: (FFA code, Bloomberg name)
    "td3c": ("3C", "TD3C VLCC MEG-China 270kt"),
    "td22": ("22", "TD22 VLCC USG-China 270kt"),
    "td25": ("25", "TD25 Aframax USG-UKC/Med 70kt"),
    "td20": ("20", "TD20 Suezmax WAF-UKC 130kt"),
    "td7": ("7F", "TD7 Aframax North Sea-Continent 80kt"),
}
ISF_ACTIVE = {"td3c": "ZHEA", "td22": "PTYA", "td25": "PUBA", "td20": "TDIA", "td7": "ATOA"}

FREIGHT = []
for r, (code, name) in ROUTES.items():
    for tag, tkr in [("m1", f"DD{code}M1"), ("m2", f"DD{code}M2"), ("m3", f"DD{code}M3"),
                     ("bom", f"DD{code}BOM"), ("q1", f"DD{code}Q1"), ("y1", f"DD{code}Y1"),
                     ("spot", f"DD{code}SPOT")]:
        FREIGHT.append((f"fr_{r}_{tag}", f"{tkr} Index", "target", "freight_ffa", "USD/MT",
                        f"{name} FFA {tag.upper()} (Baltic, Bloomberg); spot starts 2026-10"))
    FREIGHT.append((f"fr_{r}_isf", f"{ISF_ACTIVE[r]} Cmdty", "target", "freight_exchange", "USD/MT",
                    f"{name}: exchange-traded Baltic FFA active contract (ISF)"))

FREIGHT += [
    ("fr_td3c_ws_m1", "TD3CM1 Index", "target", "freight_ws", "Worldscale",
     "TD3C Worldscale front month"),
    ("fr_td20_ws_m1", "TD20M1 Index", "target", "freight_ws", "unknown (check)",
     "TD20 front month, unit not stated in NAME"),
    ("fr_bdti", "BIDY Index", "driver", "freight_index", "index points",
     "Baltic Dirty Tanker Index (BDTI)"),
    ("fr_bcti", "BITY Index", "driver", "freight_index", "index points",
     "Baltic Clean Tanker Index (BCTI)"),
    # Baltic TCE and Worldscale route series: confirmed empty for PX_LAST on 2026-12-14
    ("fr_tce_td3c", "BTCETD3C Index", "target", "freight_tce", "USD/day", "Baltic TCE TD3C"),
    ("fr_tce_td22", "BTCETD22 Index", "target", "freight_tce", "USD/day", "Baltic TCE TD22"),
    ("fr_tce_td20", "BTCETD20 Index", "target", "freight_tce", "USD/day", "Baltic TCE TD20"),
    ("fr_tce_td25", "BTCETD25 Index", "target", "freight_tce", "USD/day", "Baltic TCE TD25"),
    ("fr_tce_vlcc", "BTCEVLCC Index", "driver", "freight_tce", "USD/day", "Baltic TCE VLCC avg"),
    ("fr_tce_suez", "BTCESUEZ Index", "driver", "freight_tce", "USD/day", "Baltic TCE Suezmax avg"),
    ("fr_tce_afra", "BTCEAFRA Index", "driver", "freight_tce", "USD/day", "Baltic TCE Aframax avg"),
    ("fr_ws_td22", "BAIXTD22 Index", "target", "freight_ws", "Worldscale/lumpsum",
     "Baltic TD22 Worldscale series"),
    ("fr_ws_td25", "BAIXTD25 Index", "target", "freight_ws", "Worldscale",
     "Baltic TD25 Worldscale series"),
]

# Tanker equities (market-implied freight). PX_LAST, USD or local currency per share.
EQUITIES = [
    ("eq_fro", "FRO US Equity", "Frontline"),
    ("eq_dht", "DHT US Equity", "DHT Holdings"),
    ("eq_insw", "INSW US Equity", "International Seaways"),
    ("eq_tnk", "TNK US Equity", "Teekay Tankers"),
    ("eq_nat", "NAT US Equity", "Nordic American Tankers"),
    ("eq_stng", "STNG US Equity", "Scorpio Tankers"),
    ("eq_cmbt", "CMBT BB Equity", "CMB.Tech (Euronav successor, Brussels)"),
    ("eq_eurn", "EURN BB Equity", "Euronav (Brussels), legacy ticker"),
    ("eq_hafn", "HAFN US Equity", "Hafnia (US)"),
]
EQUITY_ROWS = [(k, t, "driver", "tanker_equity", "USD/share", n) for k, t, n in EQUITIES]

# --- Priority 2: crude prices and differentials ------------------------------------------
PRICES = [
    ("px_dated", "BCSL0018 Index", "target", "benchmark", "USD/bbl", "Dated Brent (config)"),
    ("px_dubai", "PGCRDUBA Index", "target", "benchmark", "USD/bbl", "Dubai (config)"),
    ("px_oman", "PGCROMAN Index", "driver", "benchmark", "USD/bbl", "Oman (config)"),
    ("px_oman_dubai", "PGCROMDU Index", "driver", "benchmark", "USD/bbl", "Oman/Dubai average (config)"),
    ("px_brent_m1", "CO1 Comdty", "target", "futures_curve", "USD/bbl", "ICE Brent M1 generic (config)"),
    ("px_brent_m2", "CO2 Comdty", "driver", "futures_curve", "USD/bbl", "ICE Brent M2 generic"),
    ("px_brent_m3", "CO3 Comdty", "driver", "futures_curve", "USD/bbl", "ICE Brent M3 generic"),
    ("px_brent_m4", "CO4 Comdty", "driver", "futures_curve", "USD/bbl", "ICE Brent M4 generic"),
    ("px_brent_m5", "CO5 Comdty", "driver", "futures_curve", "USD/bbl", "ICE Brent M5 generic"),
    ("px_brent_m6", "CO6 Comdty", "driver", "futures_curve", "USD/bbl", "ICE Brent M6 generic"),
    ("px_wti_m1", "CL1 Comdty", "target", "futures_curve", "USD/bbl", "NYMEX WTI M1 generic (config)"),
    ("px_wti_m2", "CL2 Comdty", "driver", "futures_curve", "USD/bbl", "NYMEX WTI M2 generic"),
    ("px_wti_m3", "CL3 Comdty", "driver", "futures_curve", "USD/bbl", "NYMEX WTI M3 generic"),
    ("px_wti_m4", "CL4 Comdty", "driver", "futures_curve", "USD/bbl", "NYMEX WTI M4 generic"),
    ("px_wti_m5", "CL5 Comdty", "driver", "futures_curve", "USD/bbl", "NYMEX WTI M5 generic"),
    ("px_wti_m6", "CL6 Comdty", "driver", "futures_curve", "USD/bbl", "NYMEX WTI M6 generic"),
    ("px_murban_fut", "MUCA Comdty", "target", "futures", "USD/bbl", "Murban IFAD futures M1 (config)"),
    ("px_murban_ifad_sing", "GCM00643 Index", "driver", "futures", "USD/bbl", "IFAD Murban futures Singapore M1"),
    ("px_murban", "PGCRMURB Index", "target", "physical", "USD/bbl", "Murban cargo (config)"),
    ("px_upper_zakum", "PGCRUPZK Index", "driver", "physical", "USD/bbl", "Upper Zakum (config)"),
    ("px_qatar_marine", "PGCRQRMR Index", "driver", "physical", "USD/bbl", "Qatar Marine (config)"),
    ("px_kuwait", "PGCRKUWT Index", "driver", "physical", "USD/bbl", "Kuwait Export (config)"),
    ("px_basrah_heavy", "PGCRBHAS Index", "driver", "physical", "USD/bbl", "Basrah Heavy (config)"),
    ("px_iran_light", "PGCRIRLT Index", "driver", "physical", "USD/bbl", "Iranian Light (config)"),
    ("px_tapis", "APCRTAPI Index", "driver", "physical", "USD/bbl", "Tapis (config)"),
    ("px_minas", "APCRMINA Index", "driver", "physical", "USD/bbl", "Minas (config)"),
    ("px_labuan", "APCRLABU Index", "driver", "physical", "USD/bbl", "Labuan (config)"),
    ("px_wti_midland", "USCRWTIM Index", "target", "physical", "USD/bbl", "WTI Midland (config)"),
    ("px_lls", "USCRLLSS Index", "target", "physical", "USD/bbl", "LLS (config)"),
    ("px_efs", "CEFSM1 Index", "target", "spread", "USD/bbl", "Brent-Dubai EFS M1 (config; starts 2023-07)"),
    ("px_efs_swap_m1", "DEIBM1 Index", "target", "spread", "USD/bbl", "Dubai EFS vs ICE Brent swap M1"),
    ("px_efs_swap_m2", "DEIBM2 Index", "target", "spread", "USD/bbl", "Dubai EFS vs ICE Brent swap M2"),
    ("px_efs_swap_m3", "DEIBM3 Index", "target", "spread", "USD/bbl", "Dubai EFS vs ICE Brent swap M3"),
    ("px_dubai_swap_m1", "CSDBM1 Index", "driver", "futures", "USD/bbl", "Middle East Crude Dubai swap M1"),
    ("px_dfl", "CDFLM1 Index", "target", "spread", "USD/bbl", "Dated vs front-line Brent (DFL) M1 (config)"),
    ("px_wti_brent", "CLCO1 Index", "target", "spread", "USD/bbl", "WTI - Brent M1 (config)"),
    ("px_wti_meh", "WMEHSPOT Index", "target", "spread", "USD/bbl", "WTI Houston (MEH) vs WTI (config)"),
    ("px_mars_wti", "PMRSSPOT Index", "target", "spread", "USD/bbl", "Mars vs WTI physical spot (config)"),
    ("px_lls_mars", "TLLSSPOT Index", "driver", "spread", "USD/bbl", "LLS vs Mars spot spread"),
    ("px_oman_fut_gme", "OQBA Cmdty", "driver", "futures", "USD/bbl", "GME Oman futures active contract"),
]
# Monthly OSPs (Saudi and other producers): differentials, published monthly.
OSPS = [
    ("osp_al_asia", "SOSPALAS Index", "Arab Light to Asia vs Oman/Dubai"),
    ("osp_am_asia", "SOSPAMAS Index", "Arab Medium to Asia vs Oman/Dubai"),
    ("osp_ah_asia", "SOSPAHAS Index", "Arab Heavy to Asia vs Oman/Dubai"),
    ("osp_al_nwe", "SOSPALEU Index", "Arab Light to NWE vs ICE Bwave"),
    ("osp_al_med", "SOSPALME Index", "Arab Light to Med vs ICE Bwave"),
    ("osp_al_us", "SOSPALUS Index", "Arab Light to US vs ASCI"),
    ("osp_murban", "OSPPMURP Index", "Murban vs Dubai"),
    ("osp_upper_zakum", "OSPPUZKP Index", "Upper Zakum vs Dubai"),
    ("osp_es_sider", "LOSPESSI Index", "Es Sider vs Dated"),
    ("osp_saharan", "GOSPSAHA Index", "Saharan Blend vs Dated"),
    ("osp_bonny", "NOSPBONN Index", "Bonny Light vs Dated"),
    ("osp_kirkuk_eu", "ZOSPKKEU Index", "Kirkuk to Europe vs Dated"),
]
PRICE_ROWS = [(k, t, r, f, u, n) for k, t, r, f, u, n in PRICES]
OSP_ROWS = [(k, t, "driver", "osp_monthly", "USD/bbl", n) for k, t, n in OSPS]

# --- Priority 3: drivers -----------------------------------------------------------------
BUNKERS = [
    ("bk_vlsfo_sing_clearlynx", "LQM1SPVL Index", "VLSFO Singapore spot (ClearLynx)"),
    ("bk_vlsfo_sing_cockett", "CKT4SPVL Index", "VLSFO Singapore spot (Cockett Marine)"),
    ("bk_vlsfo_fujairah", "LQM1FJVL Index", "VLSFO Fujairah spot (ClearLynx)"),
    ("bk_vlsfo_rotterdam", "LQM1RTVL Index", "VLSFO Rotterdam spot (ClearLynx)"),
    ("bk_vlsfo_houston", "LQM1HOVL Index", "VLSFO Houston spot (ClearLynx)"),
    ("bk_380_sing", "CKT4SP38 Index", "380cst Singapore spot (Cockett Marine)"),
    ("bk_380_houston", "BUNKHO38 Index", "380cst Houston spot"),
    ("bk_380_weighted", "BUNKI380 Index", "Bloomberg weighted average 380cst"),
]
CRACKS = [
    ("cr_sing_gasoil_dubai_m1", "FSDSM1 Index", "Singapore gasoil - Dubai crack swap M1"),
    ("cr_sing_mogas_dubai_m1", "GSDAM1 Index", "Singapore mogas 92 - Dubai crack M1"),
    ("cr_ice_gasoil_brent_m1", "FSQCM1 Index", "ICE gasoil - Brent crack M1"),
    ("cr_rbob_brent_m1", "IBRBM1 Index", "ICE Brent RBOB gasoline crack swap M1"),
    ("cr_ebob_brent_m1", "GEBBM1 Index", "European gasoline EBOB vs ICE Brent crack M1"),
    ("cr_nwe_jet_brent_m1", "FJNBM1 Index", "NWE jet CIF - ICE Brent crack M1"),
    ("cr_nwe_ulsd_brent_front", "CJLA Cmdty", "NWE ULSD 10ppm vs Brent 1st line (ISF) front"),
    ("cr_nwe_naphtha_brent_m1", "FNNSM1 Index", "NWE naphtha - Brent crack M1"),
    ("cr_us_sweet_321", "GCC20081 Index", "US Gulf sweet 3-2-1 crack"),
    ("cr_us_sour_321", "GCC20082 Index", "US Gulf sour 3-2-1 crack"),
]
EIA = [  # DOE weekly series, published Wednesday for the week ending the previous Friday
    ("eia_crude_exports", "DOEBCEXP Index", "US crude oil exports"),
    ("eia_crude_exports_4w", "DOEBCR4W Index", "US crude exports 4-week average"),
    ("eia_crude_stocks_exspr", "DOESCRUD Index", "US crude inventories excl. SPR (total)"),
    ("eia_crude_stocks_chg", "DOEASCRD Index", "US total change in crude inventories"),
    ("eia_cushing_stocks", "DOESCROK Index", "Cushing OK crude stocks total"),
    ("eia_cushing_chg", "DOEASCUS Index", "Cushing OK change in crude inventories"),
    ("eia_refinery_util", "DOEPPERC Index", "Refinery percent utilization, operable capacity"),
    ("eia_crude_imports_exspr", "DOEICESP Index", "US crude imports excl. SPR"),
]
CHINA_OPEC = [
    ("cn_crude_imports", "CUCNIM Index", "China crude imports (monthly)"),
    ("cn_crude_imports_customs", "CCCIIQTL Index", "China customs crude oil total imports quantity"),
    ("opec_total_prod", "OPCRTOTL Index", "Bloomberg OPEC total crude production"),
    ("opec_saudi_prod", "OPCRSAUD Index", "Bloomberg OPEC Saudi crude production"),
]
FLOW_STORAGE = [
    ("ow_global_on_water", "FZWWWST Index", "Global crude oil on water"),
    ("ow_global_floating", "FZWWFST Index", "Global crude oil floating storage"),
    ("ow_mideast_floating", "FZMEFST Index", "Middle East crude floating storage"),
    ("ow_asia_floating", "FZAPFST Index", "Asia crude floating storage"),
    ("ow_europe_floating", "FZEUFST Index", "Europe crude floating storage"),
    ("ow_usgulf_floating", "FZGFFST Index", "US Gulf Coast crude floating storage"),
    ("ow_northsea_floating", "FZNSFST Index", "North Sea crude floating storage"),
    ("ow_westafrica_floating", "FZWFFST Index", "West Africa crude floating storage"),
    ("ow_global_crude_tankers", ".0431 G Index", "Global CIX: crude tankers (unit unknown)"),
]
CHOKEPOINTS = [
    ("chk_suez_daily", ".SUEZDYLY G Index", "Suez Canal total daily transits (Global CIX)"),
]
MACRO = [
    ("mac_dxy", "DXY Curncy", "US dollar index spot (FNX)"),
    ("mac_vix", "VIX Index", "CBOE volatility index"),
    ("mac_move", "MOVE Index", "ICE BofA MOVE index"),
    ("mac_ovx", "OVX Index", "CBOE crude oil volatility index"),
]

DRIVER_ROWS = (
    [(k, t, "driver", "bunker", "USD/MT", n) for k, t, n in BUNKERS]
    + [(k, t, "driver", "refinery_crack", "USD/bbl", n) for k, t, n in CRACKS]
    + [(k, t, "driver", "eia_weekly", "kb or %", n) for k, t, n in EIA]
    + [(k, t, "driver", "china_opec_monthly", "kb/d or tonnes", n) for k, t, n in CHINA_OPEC]
    + [(k, t, "driver", "oil_on_water", "kb or count", n) for k, t, n in FLOW_STORAGE]
    + [(k, t, "driver", "chokepoint", "count", n) for k, t, n in CHOKEPOINTS]
    + [(k, t, "driver", "macro", "index points", n) for k, t, n in MACRO]
)

SPEC = FREIGHT + EQUITY_ROWS + PRICE_ROWS + OSP_ROWS + DRIVER_ROWS
