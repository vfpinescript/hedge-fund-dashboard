"""
Minimal Alpaca paper-trading client (stdlib + requests only).

Reads credentials from the project .env (ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY).
Paper endpoints only — this never touches a live-money account.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import requests

PAPER_BASE = "https://paper-api.alpaca.markets"
DATA_BASE = "https://data.alpaca.markets"


def _load_env() -> None:
    env = Path(__file__).resolve().parents[1] / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


class Alpaca:
    def __init__(self, key=None, secret=None,
                 key_env="ALPACA_API_KEY_ID", secret_env="ALPACA_API_SECRET_KEY"):
        _load_env()
        self.key = key or os.environ.get(key_env, "")
        self.secret = secret or os.environ.get(secret_env, "")
        if not self.key or not self.secret:
            raise RuntimeError(f"{key_env} / {secret_env} not set in .env")
        self.h = {"APCA-API-KEY-ID": self.key, "APCA-API-SECRET-KEY": self.secret}

    # ---- account / positions / orders ----
    def account(self) -> dict:
        return requests.get(f"{PAPER_BASE}/v2/account", headers=self.h, timeout=20).json()

    def clock(self) -> dict:
        return requests.get(f"{PAPER_BASE}/v2/clock", headers=self.h, timeout=20).json()

    def positions(self) -> list:
        return requests.get(f"{PAPER_BASE}/v2/positions", headers=self.h, timeout=20).json()

    def orders(self, status: str = "all", limit: int = 50) -> list:
        return requests.get(f"{PAPER_BASE}/v2/orders",
                            headers=self.h, params={"status": status, "limit": limit},
                            timeout=20).json()

    def submit_order(self, symbol: str, qty: float, side: str,
                     type_: str = "market", tif: str = "day",
                     limit_price: float | None = None,
                     client_order_id: str | None = None) -> dict:
        """side: 'buy'|'sell'. qty in shares/coins (fractional allowed).
        Crypto ('BTC/USD') must use time_in_force 'gtc'. tif='cls' = closing
        auction (market-on-close, whole shares only, before 15:50 ET)."""
        if "/" in symbol:
            tif = "gtc"
        body = {"symbol": symbol, "qty": str(qty), "side": side,
                "type": type_, "time_in_force": tif}
        if limit_price is not None:
            body["limit_price"] = str(round(limit_price, 2))
        if client_order_id:
            body["client_order_id"] = client_order_id
        return requests.post(f"{PAPER_BASE}/v2/orders", headers=self.h, json=body, timeout=20).json()

    def crypto_bars(self, symbols="BTC/USD,ETH/USD", days=400) -> dict:
        import datetime as dt
        start = (dt.datetime.utcnow() - dt.timedelta(days=days * 2)).strftime("%Y-%m-%d")
        r = requests.get(f"{DATA_BASE}/v1beta3/crypto/us/bars", headers=self.h,
                         params={"symbols": symbols, "timeframe": "1Day", "limit": 10000,
                                 "start": start}, timeout=30).json()
        return r.get("bars") or {}

    def cancel_order(self, order_id: str) -> int:
        return requests.delete(f"{PAPER_BASE}/v2/orders/{order_id}", headers=self.h, timeout=20).status_code

    def close_position(self, symbol: str) -> dict:
        return requests.delete(f"{PAPER_BASE}/v2/positions/{symbol}", headers=self.h, timeout=20).json()

    def asset(self, symbol: str) -> dict:
        return requests.get(f"{PAPER_BASE}/v2/assets/{symbol}", headers=self.h, timeout=20).json()

    # ---- market data ----
    def latest_trade(self, symbol: str) -> Optional[float]:
        r = requests.get(f"{DATA_BASE}/v2/stocks/{symbol}/trades/latest",
                         headers=self.h, timeout=20).json()
        try:
            return float(r["trade"]["p"])
        except Exception:
            return None

    def latest_quote(self, symbol: str) -> Optional[dict]:
        """Best bid/ask (IEX feed on the free tier)."""
        r = requests.get(f"{DATA_BASE}/v2/stocks/{symbol}/quotes/latest",
                         headers=self.h, timeout=20).json()
        try:
            q = r["quote"]
            bid, ask = float(q["bp"]), float(q["ap"])
            return {"bid": bid, "ask": ask} if bid > 0 and ask >= bid else None
        except Exception:
            return None

    def closed_orders(self, after: str, limit: int = 500) -> list:
        return requests.get(f"{PAPER_BASE}/v2/orders", headers=self.h,
                            params={"status": "closed", "limit": limit, "after": after,
                                    "direction": "asc"}, timeout=30).json()

    def portfolio_history(self, period: str = "1M", timeframe: str = "1D") -> dict:
        """Account equity curve: {timestamp:[epoch], equity:[...], profit_loss:[...]}."""
        return requests.get(f"{PAPER_BASE}/v2/account/portfolio/history",
                            headers=self.h, params={"period": period, "timeframe": timeframe},
                            timeout=20).json()

    def daily_bars(self, symbol: str, days: int = 400, adjustment: str = "all") -> "list[dict]":
        """Daily bars, oldest→newest. Uses IEX feed (free tier)."""
        import datetime as dt
        start = (dt.datetime.utcnow() - dt.timedelta(days=days * 2)).strftime("%Y-%m-%d")
        out, page = [], None
        while True:
            params = {"timeframe": "1Day", "start": start, "limit": 10000, "feed": "iex",
                      "adjustment": adjustment}
            if page:
                params["page_token"] = page
            r = requests.get(f"{DATA_BASE}/v2/stocks/{symbol}/bars",
                             headers=self.h, params=params, timeout=30).json()
            out.extend(r.get("bars") or [])
            page = r.get("next_page_token")
            if not page:
                break
        return out[-days:]


if __name__ == "__main__":
    a = Alpaca()
    acct = a.account()
    print("account:", acct.get("status"), "equity", acct.get("equity"), "cash", acct.get("cash"))
    print("clock:", a.clock())
