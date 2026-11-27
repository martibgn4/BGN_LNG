"""Bloomberg ticker discovery through the //blp/instruments service (Desktop API, localhost:8194).

Used so that no Bloomberg ticker in this project is guessed: every ticker is found here, then
confirmed with a reference-data request (NAME, SECURITY_DES, CRNCY, ...) in `bbg_confirm`.
"""
from __future__ import annotations

import blpapi
import pandas as pd

HOST, PORT = "localhost", 8194


def _session() -> blpapi.Session:
    opts = blpapi.SessionOptions()
    opts.setServerHost(HOST)
    opts.setServerPort(PORT)
    s = blpapi.Session(opts)
    if not s.start() or not s.openService("//blp/instruments"):
        raise RuntimeError("Cannot open //blp/instruments - is the Terminal logged in?")
    return s


def _run(request_name: str, params: dict, max_results: int) -> pd.DataFrame:
    s = _session()
    try:
        svc = s.getService("//blp/instruments")
        req = svc.createRequest(request_name)
        for k, v in params.items():
            req.set(k, v)
        req.set("maxResults", max_results)
        s.sendRequest(req)
        rows = []
        while True:
            ev = s.nextEvent(10000)
            for msg in ev:
                if msg.hasElement("results"):
                    res = msg.getElement("results")
                    for i in range(res.numValues()):
                        el = res.getValueAsElement(i)
                        rows.append({str(el.getElement(j).name()): el.getElement(j).getValueAsString()
                                     for j in range(el.numElements())
                                     if el.getElement(j).numValues() == 1})
            if ev.eventType() in (blpapi.Event.RESPONSE, blpapi.Event.TIMEOUT):
                break
        return pd.DataFrame(rows)
    finally:
        s.stop()


def instrument_search(query: str, yellow_key: str = "YK_FILTER_NONE", max_results: int = 50) -> pd.DataFrame:
    """instrumentListRequest. yellow_key e.g. YK_FILTER_CMDT, YK_FILTER_INDX, YK_FILTER_CRNC."""
    return _run("instrumentListRequest", {"query": query, "yellowKeyFilter": yellow_key}, max_results)


def curve_search(query: str, max_results: int = 50, **filters) -> pd.DataFrame:
    """curveListRequest (futures/curve lookup). Optional filters: countryCode, currencyCode, type, subtype."""
    return _run("curveListRequest", {"query": query, **filters}, max_results)


def bbg_confirm(tickers: list[str], fields: list[str] | None = None) -> pd.DataFrame:
    """Reference check of candidate tickers (xbbg returns lower-case field names)."""
    from xbbg import blp
    fields = fields or ["NAME", "SECURITY_DES", "CRNCY", "QUOTE_UNITS", "FUT_CONT_SIZE",
                        "FUT_NOTICE_FIRST", "LAST_TRADEABLE_DT", "PX_LAST", "LAST_UPDATE_DT"]
    return blp.bdp(tickers, fields)
