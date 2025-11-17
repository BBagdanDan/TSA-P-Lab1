import requests
import pandas as pd


start = "20240101"
end = "20250101"
valcode = "usd"

url = "https://bank.gov.ua/NBU_Exchange/exchange_site"
params = {
    "start": start,
    "end": end,
    "valcode": valcode,
    "sort": "exchangedate",
    "order": "asc",
    "json": ""
}

resp = requests.get(url, params=params)
resp.raise_for_status()
data = resp.json()


df = pd.DataFrame(data)
df["date"] = pd.to_datetime(df["exchangedate"], format="%d.%m.%Y")
df = df.sort_values("date").reset_index(drop=True)
df = df[["date", "cc", "rate"]]


df.to_excel("Oschadbank_USD_2024_2025.xlsx", index=False)

print("Файл створено: Oschadbank_USD_2024_2025.xlsx")
