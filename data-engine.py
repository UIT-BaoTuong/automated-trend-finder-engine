import requests
import pandas as pd
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

def get_stock_history(symbol,from_date,to_date):
    from_date = int(from_date.timestamp())
    to_date = int(to_date.timestamp())

    url = f"https://iboard-api.ssi.com.vn/statistics/charts/history"
    params = {
        "resolution": "1D",
        "symbol": symbol,
        "from": from_date,
        "to": to_date
    }

    headers = {'User-Agent': 'Mozilla/5.0'}
    response = requests.get(url, params=params, headers=headers)
    print("Request URL:", response.url)

    if response.status_code == 200:
        data = response.json()
        if 'data' in data and 'c' in data['data'] and 't' in data['data']:
            df = pd.DataFrame({
                'Date': pd.to_datetime(data['data']['t'], unit='s'),
                'Symbol': symbol,
                'Close': data['data']['c'],
                'Volume': data['data']['v']
            })
            return df
    return None

def get_stocks():
    url1 = "https://iboard-query.ssi.com.vn/stock/exchange/hose?boardId=MAIN"
    url2 = "https://iboard-query.ssi.com.vn/stock/exchange/hnx?boardId=MAIN"
    url3 = "https://iboard-query.ssi.com.vn/stock/exchange/upcom?boardId=MAIN"
    headers = {'User-Agent': 'Mozilla/5.0'}
    response1 = requests.get(url1, headers=headers)
    response2 = requests.get(url2, headers=headers)
    response3 = requests.get(url3, headers=headers)

    if response1.status_code == 200 and response2.status_code == 200 and response3.status_code == 200:
        data1 = response1.json()
        data2 = response2.json()
        data3 = response3.json()
        stocks = []
        for stock in data1.get('data', []):
            stocks.append(stock['stockSymbol'])
        for stock in data2.get('data', []):
            stocks.append(stock['stockSymbol'])
        for stock in data3.get('data', []):
            stocks.append(stock['stockSymbol'])
        return stocks
    return []

stocks = get_stocks()
print(f"Total stocks retrieved: {len(stocks)}")
done  = 0
all_data = []
with ThreadPoolExecutor(max_workers=50) as executor:
    futures = {
    executor.submit(get_stock_history, stock, datetime(2024,1,1), datetime(2026,5,11)): stock
    for stock in stocks  
    }
    for future in as_completed(futures):
        history = future.result()
        print(history)
        all_data.append(history)


if all_data: 
    final_df = pd.concat(all_data, ignore_index=True)
    final_df.to_csv('stock_history.csv', index=False)
    print("Đã xuất dữ liệu ra file stock_history.csv")
else:
    print("Không có dữ liệu nào được lấy về")
