import pandas as pd
import numpy as np
import yfinance as yf
import json
import commentjson
import argparse

from pathlib import Path

#^^ DEFAULT CONFIGS
DIRECTORY = Path.cwd()
PROGRAME_DIRECTORY = Path(__file__).resolve().parent

TRACKED_STOCKS_PATH = DIRECTORY / "configs" / "tracked_stocks.jsonc"
DATA_FOLDER = DIRECTORY / "data" / "raw"

DEFAULT_START_DATE = "2020-01-01"
DEFAULT_END_DATE = "2026-09-01"

#^^ UTILS
def check_dir(path):
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)


def get_stock_history(stock_ticker, start_date, end_date):
    ticker = yf.Ticker(stock_ticker)

    df = ticker.history(
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=False,
    )

    df = df.reset_index()

    return df

def get_share_outstanding(stock_ticker, start_date, end_date):
    df = None
    ticker = yf.Ticker(stock_ticker)

    shares_outstanding = ticker.get_shares_full(start=start_date, end=end_date)
    if shares_outstanding is not None and not shares_outstanding.empty:
        shares_outstanding.name = "Shares_Outstanding"
        df = shares_outstanding.reset_index()
        df.columns = ["Date", "Shares_Outstanding"]

    return df


def crawl(folder_name, ticker_list, start_date, end_date):
    # folder_path = f"{DATA_FOLDER}/{folder_name}"
    folder_path = Path(DATA_FOLDER, folder_name)
    # print(folder_path)
    
    check_dir(folder_path)

    for ticker in ticker_list:
        file_path = f"{folder_path}/{ticker}.csv"
        try:
            df = get_stock_history(ticker, start_date, end_date)
            df.to_csv(file_path, index=False)

            df_share = get_share_outstanding(ticker, start_date, end_date)
            df_share.to_csv(Path(folder_path, f"{ticker}_shares_outstanding.csv"), index=False)

        except Exception as e:
            print(f"Ticker Name: {ticker} --- Error: {e}")
    


def main_function(chosen_stocks_list, start_date, end_date, tracked_stocks_path):
    # if tracked_stocks_path is None:
    #     tracked_stocks_path = TRACKED_STOCKS_PATH
    
    with open(tracked_stocks_path, "r") as f:
        stock_options = commentjson.load(f)

    # for key in stock_options.keys():
    #     print(f"Ticket: {key}")
    #     print(stock_options.get(key, []))

    crawl(chosen_stocks_list, np.array(stock_options.get(chosen_stocks_list, [])), start_date, end_date)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crawl selected stock data.")
    parser.add_argument(
        "stocks_list",
        nargs="?",
        help="Key of the stock list to use, for example: 1stock",
    )
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", default=DEFAULT_END_DATE)
    parser.add_argument(
        "--tracked-stocks-path",
        default=TRACKED_STOCKS_PATH,
        help="Path to the tracked-stocks JSONC file.",
    )

    args = parser.parse_args()

    with open(args.tracked_stocks_path, "r") as f:
        stock_options = commentjson.load(f)

    if args.stocks_list is None:
        print("Available stock lists:")
        for key, stocks in stock_options.items():
            print(f"  {key}: {stocks}")

        print("\n")
        print(parser.format_usage(), end="")
        print("Run again with a list key, for example: python your_script.py 1stock")
    elif args.stocks_list not in stock_options:
        parser.error(
            f"Unknown list {args.stocks_list!r}. "
            f"Choose one of: {', '.join(stock_options)}"
        )
    else:
        main_function(
            chosen_stocks_list=args.stocks_list,
            start_date=args.start_date,
            end_date=args.end_date,
            tracked_stocks_path=args.tracked_stocks_path,
        )
