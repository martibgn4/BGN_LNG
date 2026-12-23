"""TTF front month: latest settlement, average since it became front, projected average.

Feeds the block at the top of the daily settlement mail
(``daily_market_data_reporting``). All prices are ICE Endex TTF settlements
(Bloomberg ``px_settle``, TZT contracts) in EUR/MWh, converted day by day at that
day's 16:30 EUR/USD fix, so the $/MMBtu average is the average of the daily
$/MMBtu prices rather than an average price at an average rate.

* A contract is front from the first session after the previous contract's last
  trading day, up to and including its own last trading day.
* The front month is read as of the latest settlement, not as of today. On the
  morning after an expiry the block therefore still shows the contract that just
  expired, with its final average: the new front has not settled as front yet.
* The projected average holds the latest settlement and the latest fix flat over
  the sessions left.

Sessions are weekdays minus the contract's own Bloomberg calendar ("I!"). That
applies to the past too: on exchange holidays (Easter Monday, Boxing Day)
Bloomberg history can repeat the previous settlement with no volume, and those
repeats must not count in the average. The calendar code has to be given
explicitly: the default one lists US holidays, on which TTF does settle.
"""

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd
from xbbg import blp

from Data.lng_report.config import bbg_month_codes, dict_comm_to_tickers

MMBTU_PER_MWH = 3.412141633
FX_FIX_TICKER = "EUR F163 Curncy"  # EUR/USD, BGN 16:30 London fix
ICE_ENDEX_CALENDAR = "I!"          # CALENDAR_CODE of the TZT contracts

# Long enough to hold a full front window plus the previous one.
HISTORY_DAYS = 80


@dataclass(frozen=True)
class FrontMonth:
    month: date            # delivery month
    ticker: str
    previous_month: date
    previous_expiry: date
    expiry: date
    start: date            # first session as front
    as_of: date            # latest settlement
    sessions: int          # settled so far
    sessions_left: int
    missing: int           # sessions in the window with no settlement
    fx_latest: float
    fx_average: float
    latest: tuple          # (EUR/MWh, $/MMBtu), as are the three below
    average: tuple
    projected: tuple

    @property
    def difference(self):
        return tuple(a - b for a, b in zip(self.latest, self.average))


def _ticker(month):
    root = dict_comm_to_tickers["TTF"][0]
    return f"{root}{bbg_month_codes[month.month - 1]}{month.year % 100:02d} Comdty"


def _sessions(start, end, holidays):
    """Exchange sessions from `start` to `end`, both included."""
    return [d.date() for d in pd.bdate_range(start, end) if d.date() not in holidays]


def compute_front_month(settlements, fixes, expiries, holidays):
    """Work out the block from data already pulled.

    `settlements`: DataFrame, dates x delivery months. `fixes`: EUR/USD by date.
    `expiries`: {delivery month: last trading day}, consecutive months. `holidays`:
    set of dates the exchange is shut.
    """
    traded = [d for d in settlements.index if d.weekday() < 5 and d not in holidays]
    settlements = settlements.loc[traded].dropna(how="all").sort_index()
    if settlements.empty:
        raise ValueError("No TTF settlements returned by Bloomberg")

    last_date = settlements.index[-1]
    months = sorted(expiries)
    position = next((i for i, m in enumerate(months) if expiries[m] >= last_date), None)
    if not position:  # None, or 0: no previous contract to start the window from
        raise ValueError(f"No TTF front month found for {last_date}")
    previous, month = months[position - 1], months[position]

    window = _sessions(expiries[previous] + timedelta(days=1), expiries[month], holidays)
    prices = settlements[month].reindex(window).dropna()
    if prices.empty:
        raise ValueError(f"No settlements for {_ticker(month)} since it became front")
    as_of = prices.index[-1]

    # A session without a fix takes the last one before it.
    fixes = fixes.dropna().sort_index()
    fx = fixes.reindex(sorted(set(fixes.index) | set(prices.index))).ffill().reindex(prices.index)
    if fx.isna().any():
        raise ValueError(f"No {FX_FIX_TICKER} fix for the TTF front window")
    usd = prices * fx / MMBTU_PER_MWH

    done = len(prices)
    left = sum(d > as_of for d in window)
    latest = (float(prices.iloc[-1]), float(usd.iloc[-1]))
    average = (float(prices.mean()), float(usd.mean()))
    projected = tuple((a * done + p * left) / (done + left)
                      for a, p in zip(average, latest))

    return FrontMonth(
        month=month, ticker=_ticker(month), previous_month=previous,
        previous_expiry=expiries[previous], expiry=expiries[month],
        start=window[0], as_of=as_of, sessions=done, sessions_left=left,
        missing=len(window) - left - done,
        fx_latest=float(fx.iloc[-1]), fx_average=float(fx.mean()),
        latest=latest, average=average, projected=projected,
    )


def ttf_front_month(today=None):
    """Pull the data from Bloomberg and return the `FrontMonth` block."""
    today = today or date.today()
    # Last month's to the month after next's delivery: always holds the front
    # contract and the one before it.
    months = [p.to_timestamp().date()
              for p in pd.period_range(pd.Period(today, "M") - 1, periods=4, freq="M")]
    tickers = {_ticker(m): m for m in months}
    start = today - timedelta(days=HISTORY_DAYS)

    reference = blp.bdp(list(tickers), "last_tradeable_dt")
    expiries = {m: pd.Timestamp(reference.loc[t, "last_tradeable_dt"]).date()
                for t, m in tickers.items()}

    calendar = blp.bds(
        _ticker(months[-1]), "CALENDAR_NON_SETTLEMENT_DATES",
        SETTLEMENT_CALENDAR_CODE=ICE_ENDEX_CALENDAR,
        CALENDAR_START_DATE=start.strftime("%Y%m%d"),
        CALENDAR_END_DATE=max(expiries.values()).strftime("%Y%m%d"),
    )
    # Empty when the span has no holiday in it.
    holidays = set() if calendar.empty else {
        pd.Timestamp(d).date() for d in calendar["holiday_date"]}

    history = blp.bdh(list(tickers), "px_settle", start, today)
    history.index = [pd.Timestamp(d).date() for d in history.index]
    settlements = pd.DataFrame({m: history[(t, "px_settle")] for t, m in tickers.items()
                                if (t, "px_settle") in history.columns})

    fixes = blp.bdh(FX_FIX_TICKER, "px_last", start, today).iloc[:, 0]
    fixes.index = [pd.Timestamp(d).date() for d in fixes.index]

    return compute_front_month(settlements, fixes, expiries, holidays)
