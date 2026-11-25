"""Восстановление исходных CSV из закреплённых копий публикаций ЦБ и FRED."""
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

OUT = Path(__file__).resolve().parent
START = pd.Timestamp("2019-01-01")
CUTOFF = pd.Timestamp("2021-12-10")
CBR_COPY = ("https://raw.githubusercontent.com/dmlast/ruonia-forecast/"
            "91fb43eacbb5e9031b972f24284ea00a7fcb5822/data/raw/")
SOFR_COPY = ("https://raw.githubusercontent.com/kongkrit/MM-backtest/"
             "7fc46a6a83f87ee8f33ac521e5400c89095233f4/data/SOFR.csv")


def fetch(url):
    with urlopen(url, timeout=60) as response:
        return BytesIO(response.read())


def save(dates, published, values, name):
    table = pd.DataFrame(dict(date=pd.to_datetime(dates),
                              available=pd.to_datetime(published).dt.normalize(), value=values))
    mask = table.date.between(START, CUTOFF) & (table.available <= CUTOFF)
    table.loc[mask].sort_values("date").to_csv(OUT / (name + ".csv"), index=False)


def main():
    ru = pd.read_parquet(fetch(CBR_COPY + "ruonia_full_20140116_20250707.parquet"))
    save(ru.DATE, ru.updated, ru.ruonia, "ruonia")
    fx = pd.read_parquet(fetch(CBR_COPY + "usd_rub_20140116_20250707.parquet"))
    save(fx.DATE, fx.DATE, fx.usd_rub, "usd_rub")
    us = pd.read_csv(fetch(SOFR_COPY)).dropna(subset=["SOFR"]).sort_values("observation_date")
    # Для SOFR берём следующий день с наблюдением как консервативную дату доступности.
    save(us.observation_date, us.observation_date.shift(-1), us.SOFR, "sofr")


if __name__ == "__main__":
    main()
