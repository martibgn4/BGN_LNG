"""Instrument search helper for the oil scout. Run: python scout_search.py "query" [yellow_key]
Sequential, one Bloomberg session per query."""
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "PowerFundamentalsModels" / "power_stack" / "src"))
import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70); pd.set_option("display.max_rows", 200)
from bbg_search import instrument_search

if __name__ == "__main__":
    queries = sys.argv[1:]
    for q in queries:
        try:
            df = instrument_search(q, max_results=25)
        except Exception as e:
            print(f"== {q!r}: ERROR {e}")
            continue
        print(f"== {q!r}: {len(df)} hits")
        if len(df):
            cols = [c for c in ("security", "description", "name", "ticker", "security_des") if c in df.columns] or list(df.columns)[:4]
            print(df[cols].head(25).to_string(index=False))
