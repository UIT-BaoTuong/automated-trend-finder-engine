import os
from pathlib import Path
import argparse
import pandas as pd


def check_livermore_signal(ticker, df, min_rows=20, window=10, vol_mult=1.1):
    if df is None or len(df) < min_rows:
        return None
    # Normalize common column names
    cols = {c.lower(): c for c in df.columns}
    # support both 'time'/'date' and 'close' lowercase/Title
    time_col = cols.get('time') or cols.get('date') or None
    close_col = cols.get('close') or cols.get('close')
    vol_col = cols.get('volume') or cols.get('vol') or cols.get('volume')
    if close_col is None or vol_col is None:
        return None

    df = df.copy()
    if time_col:
        df = df.sort_values(time_col)
    else:
        df = df.reset_index(drop=True)

    current = df.iloc[-1]
    prev = df.iloc[-2]
    current_close = float(current[close_col])
    current_vol = float(current[vol_col])

    pivot_point = df[close_col].shift(1).tail(window).max()
    avg_vol = df[vol_col].shift(1).tail(window).mean()
    if pd.isna(pivot_point) or pd.isna(avg_vol) or avg_vol <= 0:
        return None

    is_breakout = current_close >= float(pivot_point)
    is_vol_spike = current_vol >= (avg_vol * vol_mult)
    is_positive = current_close >= float(prev[close_col])

    if is_breakout and is_vol_spike and is_positive:
        return {
            'symbol': ticker,
            'close': round(current_close, 2),
            'pivot': round(float(pivot_point), 2),
            'vol_ratio': round(current_vol / float(avg_vol), 2),
            'rows': len(df)
        }
    return None


# Scan either a folder of CSVs or a single CSV that contains multiple symbols
def scan_folder(folder='data', save_matches='matches.csv', min_rows=20, window=10, vol_mult=1.1, verbose=False):
    path = Path(folder)
    results = []
    if not path.exists():
        print('Data path not found:', path)
        return results

    if path.is_file():
        try:
            df_all = pd.read_csv(path)
        except Exception:
            print('Could not read file:', path)
            return results
        # find symbol column
        lc = {c.lower(): c for c in df_all.columns}
        sym_col = lc.get('symbol') or lc.get('ticker') or None
        if sym_col is None:
            # If no symbol column, try to assume file is history for single symbol
            ticker = path.stem
            res = check_livermore_signal(ticker, df_all, min_rows=min_rows, window=window, vol_mult=vol_mult)
            if res:
                results.append(res)
                print(res)
            else:
                if verbose:
                    print('No signal in file for', ticker)
        else:
            for ticker, group in df_all.groupby(sym_col):
                res = check_livermore_signal(ticker, group, min_rows=min_rows, window=window, vol_mult=vol_mult)
                if res:
                    results.append(res)
                    print(res)
                elif verbose:
                    print('No signal:', ticker)
    else:
        files = sorted([p for p in path.iterdir() if p.suffix.lower() == '.csv'])
        for p in files:
            try:
                df = pd.read_csv(p)
            except Exception:
                if verbose:
                    print('Could not read', p)
                continue
            ticker = p.stem
            res = check_livermore_signal(ticker, df, min_rows=min_rows, window=window, vol_mult=vol_mult)
            if res:
                results.append(res)
                print(res)
            elif verbose:
                print('No signal:', ticker)

    if results and save_matches:
        pd.DataFrame(results).to_csv(save_matches, index=False)
        if verbose:
            print('Saved matches to', save_matches)
    print('Scan complete. Matches found:', len(results))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Livermore scanner over CSV files in a folder')
    parser.add_argument('--data', default='data', help='folder with CSV files')
    parser.add_argument('--out', default='matches.csv', help='output CSV for matches')
    parser.add_argument('--min-rows', type=int, default=20)
    parser.add_argument('--window', type=int, default=10)
    parser.add_argument('--vol-mult', type=float, default=1.1)
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()
    scan_folder(folder=args.data, save_matches=args.out, min_rows=args.min_rows, window=args.window, vol_mult=args.vol_mult, verbose=args.verbose)
