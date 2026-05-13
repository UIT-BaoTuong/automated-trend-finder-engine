import streamlit as st
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from simulator import find_livermore_signals, normalize_cols, normalize_history, extract_signal_window, scan_and_simulate


st.set_page_config(page_title='Livermore Simulator', layout='wide')

st.title('Livermore Signal Explorer')

data_path = st.text_input('Data file or folder', value='stock_history.csv')
mode = st.radio('Mode', ['Vẽ biểu đồ cổ phiếu', 'Lọc tín hiệu Livermore', 'Mô phỏng giao dịch'], horizontal=True)

tickers_input = ''
if mode != 'Vẽ biểu đồ cổ phiếu':
    tickers_input = st.text_input('Tickers (comma-separated, empty = all)', value='')


def load_csv(path):
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    try:
        return pd.read_csv(p)
    except Exception:
        return None

if mode == 'Mô phỏng giao dịch':
    buy_date = st.date_input('Buy date')
    hold_days = st.number_input('Hold days (optional)', value=30, min_value=1)
    stop_loss = st.number_input('Stop-loss (decimal, e.g. 0.1 = 10%)', value=0.1, min_value=0.0, step=0.01)
    take_profit = st.number_input('Take-profit (decimal, e.g. 0.2 = 20%)', value=0.2, min_value=0.0, step=0.01)
    run = st.button('Run Simulation')
elif mode == 'Lọc tín hiệu Livermore':
    min_rows = st.number_input('Min rows', value=20, min_value=5)
    window = st.number_input('Lookback window', value=10, min_value=3)
    vol_mult = st.number_input('Volume multiplier', value=1.1, min_value=1.0, step=0.05)
    pre_bars = st.number_input('Bars before signal', value=20, min_value=5)
    post_bars = st.number_input('Bars after signal', value=10, min_value=1)
    max_charts = st.number_input('Max charts per ticker', value=5, min_value=1)
    run = st.button('Find Signals')

def _load_tickers(path):
    p = Path(path)
    if not p.exists():
        return []
    try:
        df = pd.read_csv(p)
    except Exception:
        return []
    lc = {c.lower(): c for c in df.columns}
    sym = lc.get('symbol') or lc.get('ticker')
    if sym:
        return sorted(df[sym].dropna().unique().tolist())
    return []


def _normalize_stock_frame(df):
    lc = {c.lower(): c for c in df.columns}
    time_col = lc.get('date') or lc.get('time')
    sym_col = lc.get('symbol') or lc.get('ticker')
    close_col = lc.get('close')
    vol_col = lc.get('volume') or lc.get('vol')
    return time_col, sym_col, close_col, vol_col


def _plot_symbol_frame(frame, time_col, close_col, vol_col, title):
    fig, ax1 = plt.subplots(figsize=(12, 4))
    x = pd.to_datetime(frame[time_col]) if time_col else frame.index
    ax1.plot(x, frame[close_col].astype(float), color='#0B5FFF', linewidth=2, label='Close')
    ax1.set_ylabel('Close')
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc='upper left')

    if vol_col and vol_col in frame.columns:
        ax2 = ax1.twinx()
        ax2.bar(x, frame[vol_col].astype(float), color='#333333', alpha=0.18, label='Volume')
        ax2.set_ylabel('Volume')

    ax1.set_title(title)
    st.pyplot(fig, clear_figure=True)


st.sidebar.header('Quick selection')
available = _load_tickers(data_path)
if mode != 'Vẽ biểu đồ cổ phiếu':
    if available:
        choice = st.sidebar.multiselect('Choose tickers (sidebar)', available[:50], default=available[:10])
        if not tickers_input and choice:
            tickers_input = ','.join(choice)
    else:
        st.sidebar.write('No symbol column detected or file not found; will scan files/folder.')
else:
    st.sidebar.info('Biểu đồ sẽ hiển thị tất cả mã tự động từ `stock_history.csv`.')

if mode == 'Vẽ biểu đồ cổ phiếu':
    st.caption('Đọc `stock_history.csv` và tự động vẽ biểu đồ cho tất cả mã cổ phiếu có trong file.')
    df_all = load_csv(data_path)
    if df_all is None:
        st.error(f'Could not read CSV: {data_path}')
    else:
        time_col, sym_col, close_col, vol_col = _normalize_stock_frame(df_all)
        if sym_col is None or close_col is None:
            st.error('File CSV cần có cột `Symbol` và `Close`.')
        else:
            all_symbols = sorted(df_all[sym_col].dropna().astype(str).unique().tolist())
            st.write(f'Tổng số mã: {len(all_symbols)}')

            date_min = pd.to_datetime(df_all[time_col]).min() if time_col else None
            date_max = pd.to_datetime(df_all[time_col]).max() if time_col else None
            if date_min is not None and date_max is not None:
                date_range = st.date_input('Khoảng ngày', value=(date_min.date(), date_max.date()))
                if isinstance(date_range, tuple) and len(date_range) == 2:
                    start_date, end_date = date_range
                else:
                    start_date, end_date = date_min.date(), date_max.date()
            else:
                start_date = end_date = None

            show_tables = st.checkbox('Hiển thị bảng dữ liệu bên dưới mỗi biểu đồ', value=False)
            max_rows_per_page = st.number_input('Số mã hiển thị tối đa', value=len(all_symbols), min_value=1)

            # Calculate 2026 return and MA20 status for filtering
            symbol_stats = {}
            y2026 = df_all[df_all[time_col].astype(str).str.startswith('2026')] if time_col else df_all
            for sym in all_symbols:
                g = y2026[y2026[sym_col].astype(str) == sym].copy()
                if not g.empty:
                    first = float(g.iloc[0][close_col]) if len(g) > 0 else 1
                    last = float(g.iloc[-1][close_col]) if len(g) > 0 else first
                    ret_2026 = (last / first - 1) * 100 if first > 0 else 0
                    ma20 = g[close_col].rolling(20).mean().iloc[-1] if len(g) >= 20 else None
                    below_ma20 = last < ma20 if pd.notna(ma20) else None
                else:
                    ret_2026 = 0
                    below_ma20 = None
                symbol_stats[sym] = {'return_2026': ret_2026, 'below_ma20': below_ma20}

            # Add filters
            st.markdown('---')
            st.subheader('Bộ lọc cổ phiếu')
            search_pattern = st.text_input('Tìm mã cổ phiếu (ví dụ: VN, VCB, ...)', value='')
            return_filter = st.selectbox('Lọc theo return 2026', ['Tất cả', 'Tăng (+)', 'Giảm (-)'])
            ma20_filter = st.selectbox('Lọc theo MA20 (phiên gần nhất)', ['Tất cả', 'Dưới MA20', 'Trên MA20'])

            # Apply filters
            filtered_symbols = []
            for sym in all_symbols:
                # Search filter
                if search_pattern and search_pattern.upper() not in sym.upper():
                    continue
                # Return filter
                if return_filter == 'Tăng (+)' and symbol_stats[sym]['return_2026'] <= 0:
                    continue
                if return_filter == 'Giảm (-)' and symbol_stats[sym]['return_2026'] >= 0:
                    continue
                # MA20 filter
                if ma20_filter != 'Tất cả':
                    below = symbol_stats[sym]['below_ma20']
                    if below is None:
                        continue
                    if ma20_filter == 'Dưới MA20' and not below:
                        continue
                    if ma20_filter == 'Trên MA20' and below:
                        continue
                filtered_symbols.append(sym)

            st.write(f'Mã sau khi lọc: {len(filtered_symbols)} / {len(all_symbols)}')

            symbols_to_show = all_symbols[: int(max_rows_per_page)]
            symbols_to_show = [s for s in symbols_to_show if s in filtered_symbols]
            st.info('Tất cả mã trong file sẽ được vẽ tự động, không cần chọn từng cổ phiếu.')

            for index in range(0, len(symbols_to_show), 2):
                cols = st.columns(2)
                pair = symbols_to_show[index:index + 2]
                for col, symbol in zip(cols, pair):
                    with col:
                        group = df_all[df_all[sym_col].astype(str) == str(symbol)].copy()
                        if group.empty:
                            continue
                        if time_col:
                            group[time_col] = pd.to_datetime(group[time_col])
                            if start_date and end_date:
                                group = group[(group[time_col] >= pd.to_datetime(start_date)) & (group[time_col] <= pd.to_datetime(end_date))]
                        if group.empty:
                            continue

                        st.subheader(symbol)
                        _plot_symbol_frame(group, time_col, close_col, vol_col, symbol)
                        if show_tables:
                            st.dataframe(group[[c for c in [time_col, sym_col, close_col, vol_col] if c and c in group.columns]])

if mode == 'Mô phỏng giao dịch' and run:
    st.info('Running simulation...')
    tickers = [t.strip() for t in tickers_input.split(',')] if tickers_input else None
    with st.spinner('Simulating...'):
        results = scan_and_simulate(data_path, tickers, buy_date.strftime('%Y-%m-%d'), hold_days, None, stop_loss if stop_loss>0 else None, take_profit if take_profit>0 else None, out_csv=None, verbose=False)
    if not results:
        st.warning('No results found')
    else:
        df = pd.DataFrame(results)
        st.success(f'Found {len(df)} result(s)')
        st.dataframe(df)
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button('Download CSV', data=csv, file_name='sim_results.csv', mime='text/csv')
elif mode == 'Lọc tín hiệu Livermore' and run:
    tickers = [t.strip() for t in tickers_input.split(',')] if tickers_input else None

    def load_frame(path):
        p = Path(path)
        if not p.exists():
            return None
        return pd.read_csv(p)

    p = Path(data_path)
    if not p.exists():
        st.error(f'Data path not found: {data_path}')
    else:
        all_signals = []
        frames = []

        if p.is_file():
            df_all = load_frame(p)
            if df_all is None:
                st.error('Could not read CSV')
            else:
                lc = {c.lower(): c for c in df_all.columns}
                sym_col = lc.get('symbol') or lc.get('ticker')
                if sym_col:
                    ticker_list = tickers or sorted(df_all[sym_col].dropna().unique().tolist())
                    for ticker in ticker_list:
                        group = df_all[df_all[sym_col] == ticker].copy()
                        signals = find_livermore_signals(group, ticker, min_rows=min_rows, window=window, vol_mult=vol_mult)
                        for sig in signals[: int(max_charts)]:
                            normalized, time_col, close_col, low_col, high_col, vol_col = normalize_history(group)
                            if normalized is None:
                                continue
                            segment = extract_signal_window(normalized, sig['signal_index'], time_col=time_col, pre_bars=int(pre_bars), post_bars=int(post_bars))
                            all_signals.append(sig)
                            frames.append((ticker, sig, segment, time_col, close_col, vol_col))
                else:
                    ticker = p.stem
                    signals = find_livermore_signals(df_all, ticker, min_rows=min_rows, window=window, vol_mult=vol_mult)
                    normalized, time_col, close_col, low_col, high_col, vol_col = normalize_history(df_all)
                    for sig in signals[: int(max_charts)]:
                        segment = extract_signal_window(normalized, sig['signal_index'], time_col=time_col, pre_bars=int(pre_bars), post_bars=int(post_bars))
                        all_signals.append(sig)
                        frames.append((ticker, sig, segment, time_col, close_col, vol_col))
        else:
            for f in sorted(p.iterdir()):
                if f.suffix.lower() != '.csv':
                    continue
                ticker = f.stem
                if tickers and ticker not in tickers:
                    continue
                try:
                    df = pd.read_csv(f)
                except Exception:
                    continue
                signals = find_livermore_signals(df, ticker, min_rows=min_rows, window=window, vol_mult=vol_mult)
                normalized, time_col, close_col, low_col, high_col, vol_col = normalize_history(df)
                for sig in signals[: int(max_charts)]:
                    segment = extract_signal_window(normalized, sig['signal_index'], time_col=time_col, pre_bars=int(pre_bars), post_bars=int(post_bars))
                    all_signals.append(sig)
                    frames.append((ticker, sig, segment, time_col, close_col, vol_col))

        if not frames:
            st.warning('No Livermore signals found')
        else:
            summary_df = pd.DataFrame(all_signals)
            st.success(f'Found {len(summary_df)} signal(s)')
            st.dataframe(summary_df)
            for ticker, sig, segment, time_col, close_col, vol_col in frames:
                st.subheader(f"{ticker} - {sig['signal_date']}")
                fig, ax1 = plt.subplots(figsize=(11, 4))
                if time_col and time_col in segment.columns:
                    x = pd.to_datetime(segment[time_col])
                else:
                    x = segment.index
                ax1.plot(x, segment[close_col].astype(float), linewidth=2, color='#0B5FFF', label='Close')
                signal_rows = segment[segment['is_signal'] == True]
                if not signal_rows.empty:
                    sx = pd.to_datetime(signal_rows[time_col]).iloc[0] if time_col and time_col in signal_rows.columns else signal_rows.index[0]
                    sy = float(signal_rows[close_col].iloc[0])
                    ax1.scatter([sx], [sy], color='#D7263D', s=70, zorder=5, label='Signal')
                ax1.set_ylabel('Price')
                ax1.grid(True, alpha=0.25)
                ax1.legend(loc='upper left')
                if vol_col and vol_col in segment.columns:
                    ax2 = ax1.twinx()
                    ax2.bar(x, segment[vol_col].astype(float), alpha=0.2, color='#333333', label='Volume')
                    ax2.set_ylabel('Volume')
                st.pyplot(fig, clear_figure=True)
                st.dataframe(segment)

