#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd
import numpy as np


def normalize_cols(df):
    lc = {c.lower(): c for c in df.columns}
    time_col = lc.get('time') or lc.get('date') or None
    close_col = lc.get('close')
    low_col = lc.get('low')
    high_col = lc.get('high')
    vol_col = lc.get('volume') or lc.get('vol')
    return time_col, close_col, low_col, high_col, vol_col


def normalize_history(df):
    time_col, close_col, low_col, high_col, vol_col = normalize_cols(df)
    if close_col is None:
        return None, None, None, None, None, None
    normalized = df.copy()
    if time_col:
        normalized[time_col] = pd.to_datetime(normalized[time_col])
        normalized = normalized.sort_values(time_col).reset_index(drop=True)
    else:
        normalized = normalized.reset_index(drop=True)
    return normalized, time_col, close_col, low_col, high_col, vol_col


def find_livermore_signals(df, ticker, min_rows=20, window=10, vol_mult=1.1):
    normalized, time_col, close_col, low_col, high_col, vol_col = normalize_history(df)
    if normalized is None or vol_col is None:
        return []

    signals = []
    for idx in range(min_rows - 1, len(normalized)):
        current = normalized.iloc[idx]
        prev = normalized.iloc[idx - 1]
        current_close = float(current[close_col])
        current_vol = float(current[vol_col])

        history_slice = normalized.iloc[max(0, idx - window):idx]
        if len(history_slice) < window:
            continue

        pivot_point = history_slice[close_col].max()
        avg_vol = history_slice[vol_col].mean()
        if pd.isna(pivot_point) or pd.isna(avg_vol) or avg_vol <= 0:
            continue

        is_breakout = current_close >= float(pivot_point)
        is_vol_spike = current_vol >= (avg_vol * vol_mult)
        is_positive = current_close >= float(prev[close_col])
        if is_breakout and is_vol_spike and is_positive:
            signal_date = current[time_col] if time_col else idx
            signals.append({
                'symbol': ticker,
                'signal_index': idx,
                'signal_date': signal_date,
                'close': round(current_close, 4),
                'pivot': round(float(pivot_point), 4),
                'vol_ratio': round(current_vol / float(avg_vol), 2),
                'rows': len(normalized),
            })

    return signals


def extract_signal_window(df, signal_index, time_col=None, pre_bars=20, post_bars=10):
    segment = df.iloc[max(0, signal_index - pre_bars):min(len(df), signal_index + post_bars + 1)].copy()
    if time_col and time_col in segment.columns:
        segment[time_col] = pd.to_datetime(segment[time_col])
    segment['is_signal'] = False
    signal_local_index = signal_index - max(0, signal_index - pre_bars)
    if 0 <= signal_local_index < len(segment):
        segment.iloc[signal_local_index, segment.columns.get_loc('is_signal')] = True
    return segment


def find_buy_row(df, time_col, buy_date):
    try:
        target = pd.to_datetime(buy_date)
    except Exception:
        return None
    if time_col:
        df[time_col] = pd.to_datetime(df[time_col])
        cand = df[df[time_col] >= target]
        if cand.empty:
            return None
        return cand.iloc[0]
    return df.iloc[0]


def max_drawdown(series):
    arr = np.asarray(series)
    roll_max = np.maximum.accumulate(arr)
    drawdowns = (arr - roll_max) / roll_max
    return float(drawdowns.min())


def simulate_trade(df, ticker, buy_date, hold_days=None, end_date=None, stop_loss=None, take_profit=None):
    time_col, close_col, low_col, high_col, vol_col = normalize_cols(df)
    if close_col is None:
        return None
    df = df.copy()
    if time_col:
        df[time_col] = pd.to_datetime(df[time_col])
        df = df.sort_values(time_col).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    buy_row = find_buy_row(df, time_col, buy_date)
    if buy_row is None:
        return None

    if time_col:
        buy_idx = df.index[df[time_col] == buy_row[time_col]][0]
    else:
        buy_idx = 0

    buy_price = float(buy_row[close_col])
    if end_date:
        end_dt = pd.to_datetime(end_date)
        if time_col:
            df_h = df[df[time_col] >= buy_row[time_col]]
            df_h = df_h[df_h[time_col] <= end_dt]
        else:
            df_h = df
    elif hold_days is not None:
        df_h = df.iloc[buy_idx: buy_idx + hold_days + 1]
    else:
        df_h = df.iloc[buy_idx:]

    if df_h.empty:
        return None

    triggered = 'none'
    sell_price = float(df_h.iloc[-1][close_col])
    sell_date = None
    for _, row in df_h.iterrows():
        if take_profit is not None and high_col is not None:
            if float(row[high_col]) >= buy_price * (1 + take_profit):
                sell_price = buy_price * (1 + take_profit)
                sell_date = row[time_col] if time_col else None
                triggered = 'take-profit'
                break
        if stop_loss is not None and low_col is not None:
            if float(row[low_col]) <= buy_price * (1 - stop_loss):
                sell_price = buy_price * (1 - stop_loss)
                sell_date = row[time_col] if time_col else None
                triggered = 'stop-loss'
                break

    if sell_date is None:
        last = df_h.iloc[-1]
        sell_date = last[time_col] if time_col else None
        sell_price = float(last[close_col])

    price_series = df_h[close_col].astype(float).to_numpy()
    ret = (sell_price - buy_price) / buy_price
    mdd = max_drawdown(price_series)

    return {
        'symbol': ticker,
        'buy_date': str(buy_row[time_col]) if time_col else 'idx0',
        'buy_price': round(buy_price, 4),
        'sell_date': str(sell_date) if sell_date is not None else None,
        'sell_price': round(sell_price, 4),
        'return_pct': round(ret * 100, 2),
        'max_drawdown_pct': round(mdd * 100, 2),
        'triggered': triggered,
        'rows': len(df_h)
    }


def scan_and_simulate(data_path, tickers, buy_date, hold_days, end_date, stop_loss, take_profit, out_csv, verbose=False):
    p = Path(data_path)
    results = []
    if not p.exists():
        print('Data not found:', p)
        return results

    if p.is_file():
        df_all = pd.read_csv(p)
        lc = {c.lower(): c for c in df_all.columns}
        sym_col = lc.get('symbol') or lc.get('ticker')
        if sym_col:
            for t in (tickers or sorted(df_all[sym_col].unique())):
                grp = df_all[df_all[sym_col] == t]
                if grp.empty:
                    if verbose:
                        print('No history for', t)
                    continue
                res = simulate_trade(grp, t, buy_date, hold_days=hold_days, end_date=end_date, stop_loss=stop_loss, take_profit=take_profit)
                if res:
                    results.append(res)
                    print(res)
                elif verbose:
                    print('No signal for', t)
        else:
            ticker = p.stem
            res = simulate_trade(df_all, ticker, buy_date, hold_days=hold_days, end_date=end_date, stop_loss=stop_loss, take_profit=take_profit)
            if res:
                results.append(res)
                print(res)
    else:
        for f in sorted(p.iterdir()):
            if f.suffix.lower() != '.csv':
                continue
            ticker = f.stem
            if tickers and ticker not in tickers:
                continue
            df = pd.read_csv(f)
            res = simulate_trade(df, ticker, buy_date, hold_days=hold_days, end_date=end_date, stop_loss=stop_loss, take_profit=take_profit)
            if res:
                results.append(res)
                print(res)

    if out_csv and results:
        pd.DataFrame(results).to_csv(out_csv, index=False)
        if verbose:
            print('Saved', out_csv)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Simulate buy on a date and evaluate outcome')
    parser.add_argument('--data', default='stock_history.csv', help='CSV file or folder with historical data')
    parser.add_argument('--tickers', help='Comma-separated tickers to simulate (default: all in file/folder)')
    parser.add_argument('--buy-date', required=True, help='Buy date (YYYY-MM-DD)')
    parser.add_argument('--hold-days', type=int, help='Hold for N days if provided')
    parser.add_argument('--end-date', help='Sell at or before this date (YYYY-MM-DD)')
    parser.add_argument('--stop-loss', type=float, help='Stop-loss as decimal (0.1 for 10%)')
    parser.add_argument('--take-profit', type=float, help='Take-profit as decimal (0.2 for 20%)')
    parser.add_argument('--out', default='sim_results.csv', help='Output CSV for results')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()
    tickers = args.tickers.split(',') if args.tickers else None
    scan_and_simulate(args.data, tickers, args.buy_date, args.hold_days, args.end_date, args.stop_loss, args.take_profit, args.out, verbose=args.verbose)
