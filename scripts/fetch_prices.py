import os
import pandas as pd
import yfinance as yf

SYMBOLS = ["TSLA", "BMRN"]

BACKTEST_START = "2026-04-23"
BACKTEST_END = "2026-11-30"
TEST_START = "2026-09-01"
DOWNLOAD_START = "2026-03-25"
DOWNLOAD_END = "2026-12-10"

NYSE_HOLIDAYS_2026 = ["2026-05-25",  # Memorial Day
                      "2026-04-03",  # Good Friday
                      "2026-06-19",  # Juneteenth
                      "2026-07-03",  # nghỉ bù Independence Day (04/07 là thứ 7)
                      "2026-09-07",  # Labor Day
                      "2026-11-26"]  # Thanksgiving

def download_ohlcv(symbol, start, end):
    """
    Download OHLCV data for a given symbol and date range
    Input: symbol: stock ID/ crypto currency ID, start: YYYY-MM-DD, end: YYYY-MM-DD
    Output: DataFrame with OHLCV data (Open, High, Low, Close, Volume) and Date as index
    """

    df = yf.download(symbol, start=start, end=end, interval="1d", auto_adjust=True, progress=False)
    if df.empty: # type: ignore
        raise RuntimeError(f"No data found for {symbol} between {start} and {end}")

    if isinstance(df.columns, pd.MultiIndex): # type: ignore
        df.columns = df.columns.get_level_values(0) # type: ignore

    df.index = pd.to_datetime(df.index).tz_localize(None).normalize() # type: ignore
    df.index.name = "Date" # type: ignore

    return df[["Open", "High", "Low", "Close", "Volume"]] # type: ignore

def expected_trading_days(start, end):
    """
    Return a list of expected trading days between start and end dates, excluding weekends and NYSE holidays
    Input: start: YYYY-MM-DD, end: YYYY-MM-DD
    Output: List of trading days in YYYY-MM-DD format
    """

    days = pd.bdate_range(start, pd.Timestamp(end) - pd.Timedelta(days=1))
    return days[~days.isin(pd.to_datetime(NYSE_HOLIDAYS_2026))]

def check_days(symbol, df):
    """
    Compare the downloaded OHLCV data with expected trading days and print any missing days
    Input: symbol: stock ID/ crypto currency ID, df: DataFrame with OHLCV data
    Output: None (prints missing days)
    """

    expected = expected_trading_days(DOWNLOAD_START, DOWNLOAD_END)

    expected = expected[expected <= df.index.max()]
    missing = expected.difference(df.index)
    extra = df.index.difference(expected)
    if len(missing) > 0:
        print (f"{symbol}: Missing {len(missing)} days: {[d.date() for d in missing[:10]]}")
    if len(extra) > 0:
        print (f"{symbol}: Extra {len(extra)} days: {[d.date() for d in extra[:10]]}")
    if df["Close"].isna().any():
        print (f"{symbol}: Found {df['Close'].isna().sum()} days with NaN Close price")

    return len(missing) == 0 and len(extra) == 0 

def fill_calendar_days(df):
    """
    Create a DataFrame with all calendar days between the first and last date of the input DataFrame, filling close price with the last available close price
    Input: df: DataFrame with OHLCV data
    Output: DataFrame with columns: date, close, is_trading_day
    """
    
    all_days = pd.date_range(df.index.min(), df.index.max(), freq="D")
    out = pd.DataFrame(index=all_days)
    out.index.name = "date"
    
    out["close"] = df["Close"].reindex(all_days).ffill()
    out["is_trading_day"] = out.index.isin(df.index)
    return out.reset_index()

if __name__ == "__main__":
    os.makedirs("data/raw/prices", exist_ok=True)
    os.makedirs("data/processed/prices", exist_ok=True)
    
    for sym in SYMBOLS:
        print(f"\n==== {sym} ====")
        raw = download_ohlcv(sym, DOWNLOAD_START, DOWNLOAD_END)
        ok = check_days(sym, raw)
        raw.to_csv(f"data/raw/prices/{sym}.csv")
        
        daily = fill_calendar_days(raw)
        daily.to_csv(f"data/processed/prices/{sym}.csv", index=False)
        
        print(f"Trading day: {len(raw)} ({raw.index.min().date()} -> {raw.index.max().date()})"
              f" | Match platform calendar: {'yes' if ok else 'no'}")

        ev = raw.loc[TEST_START:BACKTEST_END, "Close"]
        
        print(f"Close price on first/last day of test period ({TEST_START} -> {BACKTEST_END}): " 
              f"{ev.iloc[0]:.2f} -> {ev.iloc[-1]:.2f}" )
        print(f"Buy and Hold return: {ev.iloc[-1]/ev.iloc[0]-1:.2%}")
        print(f"Saved: data/raw/prices/{sym}.csv and data/processed/prices/{sym}.csv")