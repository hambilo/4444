#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MT5 QUANT STARSHIP â€“ EINSTEIN FULL STACK (V4.1-BUGFIX)
12 STRATEGIJA | 4 MIKRO-INDIKATORA | 2-STAGE ML | DYNAMIC TRAILING & BREAKEVEN
Enhanced with volatility filters, spread protection, and conflict prevention
BTCUSD temporarily commented out â€“ easy to re-enable
COMPLETE â€“ READY FOR LIVE / DEMO / BACKTEST
"""

import os, sys, time, math, signal, argparse, logging, gzip, pickle, traceback, json, random, csv
from datetime import datetime, timedelta, timezone, timezone
from collections import defaultdict, deque
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd

try:
    import MetaTrader5 as mt5
except ImportError:
    raise SystemExit("Nedostaje MetaTrader5 modul. Instaliraj: pip install MetaTrader5")

from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
from sklearn.cluster import KMeans
from scipy.stats import ks_2samp
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.ensemble import GradientBoostingClassifier

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None

from ta.trend import ADXIndicator

from ta.volatility import BollingerBands, KeltnerChannel
from ta.momentum   import RSIIndicator

# ================== RETRY DECORATOR ==================
def retry_on_failure(max_retries=3, delay=1, exceptions=(Exception,)):
    """Decorator za retry mehanizam na MT5 operacije"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    if attempt == max_retries - 1:
                        if logger:
                            logger.error(f"[RETRY] {func.__name__} failed after {max_retries} attempts: {e}")
                        raise
                    if logger:
                        logger.warning(f"[RETRY] {func.__name__} attempt {attempt + 1}/{max_retries} failed: {e}")
                    time.sleep(delay * (attempt + 1))
            return None
        return wrapper
    return decorator


# ================== CONFIG ==================
BASE_CONFIG = {
    "general": {
        "symbols": ["EURUSD","GBPUSD","USDJPY","XAUUSD",#"BTCUSD",
                    "AUDUSD"],
        "timeframes": ["M1","M5","M15", "H1"],
        "lookback_bars": 1700,
        "poll_interval_seconds": 10,
        "min_bars_start": 300
    },
    "risk": {
        "account_risk_percent_per_trade": 0.005,
        "max_parallel_trades": 30,
        "max_symbol_trades": 5,
        "sl_atr_multiplier": 1.8,
        "tp_atr_multiplier": 2.5,
        "breakeven_atr_threshold": 0.8,
        "trail_atr_multiplier": 0.8,
        "daily_loss_limit_pct": 999.0,
        "max_drawdown_pct": 30.0,
        "max_consecutive_losses": 20,
        "equity_kill_switch": False,
        "volatility_atr_spike_factor": 3.5,
        "cooldown_seconds_strategy": 30,
        "cooldown_seconds_symbol": 15,
        "partial_scale": {
            "enabled": True,
            "levels": [1.8, 3.0],
            "scale_percents": [0.5, 0.5]
        },
        "disable_daily_loss_limit": True,
        "soft_profit_target_enabled": False,
        "soft_profit_target_usd": 100.0,
        "soft_profit_risk_scale": 0.4,
        "volatility_filter_pct": 1.9,
        "symbol_trade_cooldown_minutes": 1
    },
    "deal_filters": {
        "max_spread_points": 60,
        "max_spread_pct_of_avg": 50,
        "allowed_hours": list(range(0,24)),
        "disable_friday_hour_after": 21,
        "pause_minutes_before_midnight": 3
    },
    "ml": {
        "enabled": True,
        "retrain_every_trades": 20,
        "min_samples_before_train": 250,
        "model_path": "ml_model.pkl.gz",
        "scaler_path": "ml_scaler.pkl.gz",
        "features": ["rsi","atr","volatility","ema_fast","ema_slow","bb_width","keltner_diff","session_hour","ha_trend"]
    },
    "logging": {
        "level": "INFO",
        "stdout": True,
        "log_dir": "logs",
        "journal_csv": "trade_journal.csv",
        "performance_csv": "performance_metrics.csv",
        "ml_report_json": "ml_monitor.json"
    },
    "strategies": {
        "enabled": [
            "TrendFollowing","MeanReversion","BreakoutBox","VolatilityExpansion","MultiTimeframe",
            "TrendPullBack","RSIFailureSwing","LondonBreakout","BollingerSqueeze",
            "WeeklyPivotBounce","VWAPMeanReversion","KeltnerBBConfluence"
        ],
        "weights": {
            "TrendFollowing": 0.8,"MeanReversion": 0.9,"BreakoutBox": 1.0,"VolatilityExpansion": 1.0,"MultiTimeframe": 1.1,
            "TrendPullBack": 1.0,"RSIFailureSwing": 0.9,"LondonBreakout": 1.0,"BollingerSqueeze": 1.1,
            "WeeklyPivotBounce": 0.9,"VWAPMeanReversion": 1.0,"KeltnerBBConfluence": 1.0
        },
        "max_signals_per_cycle": 12
    },
    "news": {
        "enabled": False,
        "min_impact_required": "high",
        "blackout_minutes_before": 25,
        "blackout_minutes_after": 10
    }
}

# Globalne varijable
logger = None
config = None

# ================== ENV Overrides ==================
def apply_env_overrides(cfg: dict):
    if "RISK_PER_TRADE" in os.environ:
        cfg["risk"]["account_risk_percent_per_trade"] = float(os.environ["RISK_PER_TRADE"])

# ================== Logging ==================
def setup_logger(cfg):
    global logger
    os.makedirs(cfg["logging"]["log_dir"], exist_ok=True)
    logger = logging.getLogger("STARSHIP")
    if logger.handlers:
        return logger
    lvl = getattr(logging, cfg["logging"]["level"].upper(), logging.INFO)
    logger.setLevel(lvl)
    fmt = logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s")
    fh = logging.FileHandler(os.path.join(cfg["logging"]["log_dir"], f"run_{datetime.now(timezone.utc).strftime('%Y%m%d')}.log"), encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    if cfg["logging"]["stdout"]:
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    return logger

# ================== Helpers ==================
PIP_FACTORS = {
    "XAUUSD":0.1,"BTCUSD":1.0,"EURUSD":0.0001,"GBPUSD":0.0001,
    "AUDUSD":0.0001,"NZDUSD":0.0001,"USDJPY":0.01,"USDCHF":0.0001,"USDCAD":0.0001
}

def pip_factor(symbol): 
    return PIP_FACTORS.get(symbol,0.0001)

def kelly_position_size(balance, win_rate, avg_win, avg_loss, base_risk=0.005, vol_factor=1.0):
    if avg_loss == 0:
        return base_risk
    kelly_f = (win_rate * avg_win - (1 - win_rate) * avg_loss) / avg_loss
    kelly_f = max(0, min(kelly_f, base_risk * 2))
    vol_adj = min(1.5, 1.0 / (vol_factor + 1e-5))
    return max(0.001, kelly_f * vol_adj)

def timeframe_to_mt5(tf):
    mapping={
        "M1":mt5.TIMEFRAME_M1,"M5":mt5.TIMEFRAME_M5,"M15":mt5.TIMEFRAME_M15,
        "M30":mt5.TIMEFRAME_M30,"H1":mt5.TIMEFRAME_H1,"H4":mt5.TIMEFRAME_H4,"D1":mt5.TIMEFRAME_D1
    }
    return mapping[tf]

def safe_nan(v, default=0):
    if v is None: return default
    if isinstance(v,float) and (math.isnan(v) or math.isinf(v)):
        return default
    return v

# âś… BUGFIX: calculate_sl_tp â€“ direction sign
def calculate_sl_tp(symbol, direction, entry_price, atr, config):
    if not atr or atr <= 0 or not entry_price or entry_price <= 0:
        logger.error(f"[SLTP] Invalid ATR or entry_price for {symbol}")
        return None, None

    sl_distance = atr * config["risk"]["sl_atr_multiplier"]
    tp_distance = atr * config["risk"]["tp_atr_multiplier"]

    if direction == "BUY":
        sl_price = entry_price - sl_distance
        tp_price = entry_price + tp_distance
    else:
        sl_price = entry_price + sl_distance
        tp_price = entry_price - tp_distance

    return sl_price, tp_price

def get_pip_value(symbol):
    """VraÄ‡a pip vrijednost za dati simbol"""
    pip_values = {
        "XAUUSD": 10.0,
        "BTCUSD": 1.0,
        "EURUSD": 10.0,
        "GBPUSD": 10.0,
        "USDJPY": 1000.0,
        "AUDUSD": 10.0,
        "NZDUSD": 10.0,
        "USDCHF": 10.0,
        "USDCAD": 10.0
    }
    return pip_values.get(symbol, 10.0)

# âś… BUGFIX: advanced_position_size â€“ prava kalkulacija
def advanced_position_size(balance, risk_pct, sl_distance_pips, symbol=None,
                          volatility_factor=1.0, confidence=0.5, kelly_factor=None):
    """VraÄ‡a zaokruĹľeni lot sa simbol-specifiÄŤnim limitima."""
    try:
        if sl_distance_pips is None or sl_distance_pips <= 0:
            logger.warning(f"[POS_SIZE] SL distance missing for {symbol}")
            return 0.01
        
        pip_value = get_pip_value(symbol)
        pip_factor_value = pip_factor(symbol)
        
        # Provjeri pip_factor_value da ne bude 0
        if pip_factor_value <= 0:
            logger.error(f"[POS_SIZE] Invalid pip_factor for {symbol}: {pip_factor_value}")
            return 0.01
        
        sl_distance_pips = sl_distance_pips / pip_factor_value
        # OgraniÄŤi volatility factor
        volatility_factor = min(3.0, volatility_factor or 1.0)

        # DefiniĹˇi minimalni lot
        min_lot = 0.01
        
        # Prvo definiĹˇi symbol_max_lots
        symbol_max_lots = {
            "XAUUSD": 0.1,
            "BTCUSD": 0.01,
            "DEFAULT": 0.05
        }
        max_lot = symbol_max_lots.get(symbol, symbol_max_lots["DEFAULT"])

        # Tek sad ograniÄŤi max lot prema riziku
        if sl_distance_pips * pip_value <= 0:
            logger.error(f"[POS_SIZE] Invalid calculation: sl_pips={sl_distance_pips}, pip_val={pip_value}")
            return 0.01
        
        max_risk_lot = (balance * 0.01) / (sl_distance_pips * pip_value)
        max_lot = min(max_lot, max_risk_lot)
        
        risk_amount = balance * risk_pct
        denominator = sl_distance_pips * pip_value
        if denominator <= 0:
            logger.error(f"[POS_SIZE] Division by zero prevented: sl_pips={sl_distance_pips}, pip_val={pip_value}")
            return 0.01
        lot_size = risk_amount / denominator
        
        vol_adj = 1.0 / max(0.5, volatility_factor or 1.0)
        conf_adj = 0.5 + max(0.0, min(1.0, confidence)) * 0.5
        kelly_adj = 1.0
        
        if kelly_factor is not None:
            kelly_adj = max(0.1, min(2.0, kelly_factor))
        
        final_lot = lot_size * vol_adj * conf_adj * kelly_adj
        final_lot = max(min_lot, min(final_lot, max_lot))
        
        logger.info(f"[POS_SIZE] {symbol} | balance={balance:.2f} | risk_pct={risk_pct} | sl_pips={sl_distance_pips:.2f} | pip_value={pip_value:.2f} | final_lot={final_lot:.4f}")
        
        return round(final_lot, 2)
        
    except Exception as e:
        logger.error(f"[POS_SIZE] Exception {e} â€“ returning min lot")
        return 0.01

# ================== News Manager ==================
class NewsManager:
    def __init__(self, cfg, path=None):
        self.cfg = cfg
        self.path = path
        self.events = []

    def in_blackout(self, symbol, now_utc=None):
        return False, None

def check_news_blackout(news_manager, symbol):
    if news_manager:
        return news_manager.in_blackout(symbol)
    return False, None

# ================== MT5 Connector ==================
class MT5Connector:
    def __init__(self, max_retries=5, retry_delay=3):
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def initialize(self):
        login = MT5_CREDENTIALS["login"]
        password = MT5_CREDENTIALS["password"]
        server = MT5_CREDENTIALS["server"]
        for i in range(self.max_retries):
            ok = mt5.initialize(login=login, password=password, server=server)
            if ok:
                logger.info(f"MT5 konekcija spremna (server={server}, login={login}).")
                return True
            logger.warning(f"MT5 init fail {i+1}/{self.max_retries}")
            time.sleep(self.retry_delay)
        return False

    def shutdown(self):
        mt5.shutdown()
        logger.info("MT5 shutdown.")

    def get_rates(self, symbol, timeframe, count=1000):
        for attempt in range(2):
            try:
                rates = mt5.copy_rates_from_pos(symbol, timeframe_to_mt5(timeframe), 0, count)
                if rates is None:
                    if attempt == 0:
                        time.sleep(0.3)
                        continue
                    logger.warning(f"[MT5] No rates for {symbol} {timeframe}")
                    return None
                df = pd.DataFrame(rates)
                if df.empty:
                    return df
                df['time'] = pd.to_datetime(df['time'], unit='s')
                return df
            except Exception as e:
                if attempt == 0:
                    logger.warning(f"[MT5] get_rates attempt 1/2 failed for {symbol}: {e}")
                    time.sleep(0.3)
                else:
                    logger.error(f"[MT5] get_rates failed for {symbol} {timeframe}: {e}")
                    return None
        return None

    def account_info(self):
        try:
            return mt5.account_info()
        except:
            return None

    def symbol_spread_points(self, symbol):
        info = mt5.symbol_info(symbol)
        if not info:
            return None
        tick = mt5.symbol_info_tick(symbol)
        if not tick:
            return None
        return (tick.ask - tick.bid) / info.point if info.point else None

    def get_current_price(self, symbol, direction="ask"):
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return None
        return tick.ask if direction == "ask" else tick.bid

    @retry_on_failure(max_retries=2, delay=0.3)
    def modify_position(self, ticket, sl_price=None, tp_price=None):
        pos = mt5.positions_get(ticket=ticket)
        if not pos:
            return False
        pos = pos[0]
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": ticket,
            "sl": sl_price if sl_price is not None else pos.sl,
            "tp": tp_price if tp_price is not None else pos.tp
        }
        result = mt5.order_send(request)
        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            logger.debug(f"[MODIFY] Pozicija {ticket} modifikovana: SL={sl_price} TP={tp_price}")
            return True
        else:
            logger.warning(f"[MODIFY] NeuspeĹˇna modifikacija pozicije {ticket}: {result.comment if result else 'Unknown error'}")
            return False

    def positions(self):
        """
        VraÄ‡a sve otvorene pozicije
        """
        try:
            positions = mt5.positions_get()
            if positions is None:
                return []
            return positions
        except Exception as e:
            logger.error(f"[MT5] GreĹˇka pri dohvatanju pozicija: {e}")
            return []

    @retry_on_failure(max_retries=3, delay=0.5)
    def send_order(self, symbol, direction, volume, sl_price=None, tp_price=None, comment=""):
        import re
        # 1. sanitiziraj komentar
        comment = re.sub(r'[^a-zA-Z0-9_]', '', str(comment))[:25]
        logger.info(f"[SEND_ORDER] {direction} {symbol} vol={volume} SL={sl_price} TP={tp_price}")
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            logger.warning(f"[SEND_ORDER] No tick for {symbol}")
            return None
        sym_info = mt5.symbol_info(symbol)
        if sym_info is None:
            logger.warning(f"[SEND_ORDER] No symbol info for {symbol}")
            return None
        point = sym_info.point
        min_vol = sym_info.volume_min
        max_vol = sym_info.volume_max
        vol_step = sym_info.volume_step
        
        # 2. provjeri volume
        volume = round(volume / vol_step) * vol_step
        volume = max(min_vol, min(volume, max_vol))
        if volume < min_vol or volume > max_vol:
            logger.warning(f"[SEND_ORDER] Volume {volume} outside limits [{min_vol}, {max_vol}]")
            return None
        
        price = tick.ask if direction == "BUY" else tick.bid
        o_type = mt5.ORDER_TYPE_BUY if direction == "BUY" else mt5.ORDER_TYPE_SELL
        
        # 3. provjeri SL/TP udaljenost - ISPRAVKA
        # Koristi trade_stops_level umjesto stop_level
        if hasattr(sym_info, 'trade_stops_level') and sym_info.trade_stops_level:
            min_stop_distance = sym_info.trade_stops_level * point
        elif hasattr(sym_info, 'stops_level') and sym_info.stops_level:
            min_stop_distance = sym_info.stops_level * point
        else:
            min_stop_distance = 10 * point  # Default 10 pips
        
        if sl_price is not None and min_stop_distance > 0:
            sl_diff = abs(sl_price - price)
            if sl_diff < min_stop_distance:
                logger.warning(f"[SEND_ORDER] SL too close to price ({sl_diff:.5f} < {min_stop_distance:.5f})")
                # Podesi SL na minimalnu udaljenost
                if direction == "BUY":
                    sl_price = price - min_stop_distance - (5 * point)
                else:
                    sl_price = price + min_stop_distance + (5 * point)
                logger.info(f"[SEND_ORDER] Adjusted SL to {sl_price}")
                
        if tp_price is not None and min_stop_distance > 0:
            tp_diff = abs(tp_price - price)
            if tp_diff < min_stop_distance:
                logger.warning(f"[SEND_ORDER] TP too close to price ({tp_diff:.5f} < {min_stop_distance:.5f})")
                # Podesi TP na minimalnu udaljenost
                if direction == "BUY":
                    tp_price = price + min_stop_distance + (5 * point)
                else:
                    tp_price = price - min_stop_distance - (5 * point)
                logger.info(f"[SEND_ORDER] Adjusted TP to {tp_price}")
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": volume,
            "type": o_type,
            "price": price,
            "sl": sl_price or 0.0,
            "tp": tp_price or 0.0,
            "deviation": 40,
            "magic": 987654321,
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC
        }
        
        result = mt5.order_send(request)
        if result is None:
            last_err = mt5.last_error()
            logger.error(f"[SEND_ORDER] order_send returned None | symbol={symbol} | last_error={last_err}")
            return None
        
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.warning(f"[SEND_ORDER] Order failed | symbol={symbol} | retcode={result.retcode} | comment='{result.comment}' | volume={volume}")
        else:
            logger.info(f"[SEND_ORDER] Order success | symbol={symbol} | {direction} | volume={volume} | price={price:.5f} | retcode={result.retcode}")
        return result

# ================== Data Feed ==================
class DataFeed:
    def __init__(self, mt5c, cfg):
        self.mt5 = mt5c
        self.cfg = cfg
        self.data = {}

    def bootstrap(self):
        for s in self.cfg["general"]["symbols"]:
            for tf in self.cfg["general"]["timeframes"]:
                df = self.mt5.get_rates(s, tf, self.cfg["general"]["lookback_bars"])
                if df is not None:
                    self.data[(s, tf)] = df
        logger.info("Bootstrap feed OK.")

    def update_all(self):
        for (s, tf) in list(self.data.keys()):
            df_new = self.mt5.get_rates(s, tf, self.cfg["general"]["lookback_bars"])
            if df_new is not None and not df_new.empty:
                self.data[(s, tf)] = df_new
        return self.data

IncrementalDataFeed = DataFeed

# ================== Indicator Engine ==================
class IndicatorEngine:
    def __init__(self, cfg):
        self.cfg = cfg
        self.cache = {}

    def get_last(self, symbol, timeframe, indicator):
        key = (symbol, timeframe)
        if key not in self.cache:
            return None
        indicator_data = self.cache[key].get(indicator)
        if indicator_data is None or len(indicator_data) == 0:
            return None
        try:
            last_values = indicator_data.dropna()
            if len(last_values) == 0:
                return None
            return float(last_values.iloc[-1])
        except:
            return None

    def micro_indicators(self, symbol, tf, bars_dict):
        return self.advanced_micro_indicators(symbol, tf, bars_dict)

    def update(self, bars):
        for (sym, tf), df in bars.items():
            if df is None or df.empty:
                continue
            ind = {}
            c = df['close']
            h = df['high']
            l = df['low']
            o = df['open']

            # ATR
            tr = pd.concat([(h-l), (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
            atr = tr.rolling(14).mean()
            ind['atr'] = atr

            # EMAs
            ind['ema_fast'] = c.ewm(span=12, min_periods=12).mean()
            ind['ema_slow'] = c.ewm(span=26, min_periods=26).mean()

            # RSI
            delta = c.diff()
            gain = (delta.where(delta > 0, 0)).rolling(14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
            rs = gain / loss.replace(0, np.nan)
            rsi = 100 - (100 / (1 + rs))
            ind['rsi'] = rsi

            # Bollinger Bands
            ma20 = c.rolling(20).mean()
            std20 = c.rolling(20).std()
            ind['bb_upper'] = ma20 + 2 * std20
            ind['bb_lower'] = ma20 - 2 * std20
            ind['bb_width'] = (ind['bb_upper'] - ind['bb_lower']) / ma20

            # Keltner
            kelt_mid = c.ewm(span=20).mean()
            kelt_width = atr * 1.5
            ind['keltner_upper'] = kelt_mid + kelt_width
            ind['keltner_lower'] = kelt_mid - kelt_width
            ind['keltner_diff'] = (ind['keltner_upper'] - ind['keltner_lower']) / kelt_mid

            # Other indicators
            ind['volatility'] = c.pct_change().rolling(30).std()
            ind['session_hour'] = pd.Series(df['time'].dt.hour, index=df.index)

            # VWAP
            typical = (h + l + c) / 3
            vwap = (typical * df['tick_volume']).cumsum() / df['tick_volume'].cumsum()
            ind['vwap'] = vwap

            # Weekly pivot
            weekly_high = h.rolling(5*24).max()
            weekly_low = l.rolling(5*24).min()
            weekly_close = c.rolling(5*24).mean()
            ind['weekly_pp'] = (weekly_high + weekly_low + weekly_close) / 3

            # Average spread
            if len(c) >= 20:
                ind['avg_spread'] = c.rolling(20).apply(lambda x: (x.max() - x.min()) / 20)
            else:
                ind['avg_spread'] = pd.Series([0.0001] * len(c), index=c.index)

            self.cache[(sym, tf)] = ind

    # Zamijenite postojeÄ‡u advanced_micro_indicators metodu sa ovom ispravkom
# Ova metoda je unutar klase IndicatorEngine

    def advanced_micro_indicators(self, symbol, tf, bars_dict):
        """
        RaÄŤuna mikro-indikatore sa potpunom type-safety provjerom.
        Uvijek vraÄ‡a: dict sa 7 kljuÄŤeva, nikad None.
        """
        default = {
            "mmi": 0.0,
            "rvp": 0.0,
            "tick_mom": 0.5,
            "vol_regime": 1.0,
            "ibs": 0.5,
            "uVol": 1.0,
            "svi": 1.0
        }

        try:
            df = bars_dict.get((symbol, tf))
            if df is None or df.empty or len(df) < 5:
                return default

            # KRITIÄŚNO: Osiguraj da su svi OHLC podaci numeriÄŤki
            for col in ['close', 'open', 'high', 'low', 'tick_volume']:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
            c = float(df['close'].iloc[-1])
            o = float(df['open'].iloc[-1])
            h = float(df['high'].iloc[-1])
            l = float(df['low'].iloc[-1])

            # MMI
            hl = h - l
            mmi = (c - o) / (hl + 1e-9) if hl != 0 else 0.0

            # RVP
            if 'tick_volume' in df.columns and len(df) >= 20:
                vol = float(df['tick_volume'].iloc[-1])
                vol_mean = float(df['tick_volume'].rolling(20, min_periods=1).mean().iloc[-1])
                vol_std = float(df['tick_volume'].rolling(20, min_periods=1).std().iloc[-1])
                rvp = (vol - vol_mean) / (vol_std + 1e-9) if vol_std > 0 else 0.0
            else:
                rvp = 0.0

            # Tick momentum - ISPRAVKA SA EKSPLICITNOM KONVERZIJOM
            if len(df) >= 5:
                # Konvertuj close diff u numeriÄŤki prije poreÄ‘enja
                close_series = pd.to_numeric(df['close'], errors='coerce')
                close_diff = close_series.diff()
                positive_moves = (close_diff > 0).astype(float)
                tick_mom = float(positive_moves.tail(5).mean())
            else:
                tick_mom = 0.5

            # Volume regime
            if 'tick_volume' in df.columns and len(df) >= 50:
                vol_50 = float(df['tick_volume'].rolling(50, min_periods=1).mean().iloc[-1])
                vol_20 = float(df['tick_volume'].rolling(20, min_periods=1).mean().iloc[-1])
                vol_regime = vol_20 / (vol_50 + 1e-9) if vol_50 > 0 else 1.0
            else:
                vol_regime = 1.0

            # IBS
            ibs = (c - l) / (hl + 1e-9) if hl != 0 else 0.5

            # Ultra Volume
            if 'tick_volume' in df.columns and len(df) >= 10:
                vol_10 = float(df['tick_volume'].rolling(10, min_periods=1).mean().iloc[-1])
                current_vol = float(df['tick_volume'].iloc[-1])
                uVol = current_vol / (vol_10 + 1e-9) if vol_10 > 0 else 1.0
            else:
                uVol = 1.0

            # SVI
            if len(df) >= 20:
                high_series = pd.to_numeric(df['high'], errors='coerce')
                low_series = pd.to_numeric(df['low'], errors='coerce')
                hl_diff = high_series - low_series
                hl_20 = float(hl_diff.rolling(20, min_periods=1).mean().iloc[-1])
                svi = hl / (hl_20 + 1e-9) if hl_20 > 0 else 1.0
            else:
                svi = 1.0

            # Finalni return sa NaN provjerom
            result = {
                "mmi": float(mmi) if not pd.isna(mmi) else 0.0,
                "rvp": float(rvp) if not pd.isna(rvp) else 0.0,
                "tick_mom": float(tick_mom) if not pd.isna(tick_mom) else 0.5,
                "vol_regime": float(vol_regime) if not pd.isna(vol_regime) else 1.0,
                "ibs": float(ibs) if not pd.isna(ibs) else 0.5,
                "uVol": float(uVol) if not pd.isna(uVol) else 1.0,
                "svi": float(svi) if not pd.isna(svi) else 1.0
            }
            
            return result

        except Exception as e:
            logger.error(f"[MICRO] Error for {symbol} {tf}: {e}")
            return default
# ================== Strategy Engine ==================
class SimpleStrategyEngine:
    def __init__(self, cfg, ind_engine):
        self.cfg = cfg
        self.ind = ind_engine
        self.strategy_cooldowns = defaultdict(float)
        self.symbol_cooldowns = defaultdict(float)
        self.symbol_last_trade_time = defaultdict(float)

    def is_in_cooldown(self, strategy, symbol):
        now = time.time()
        if now < self.strategy_cooldowns[strategy]:
            return True
        if now < self.symbol_cooldowns[symbol]:
            return True
        if now - self.symbol_last_trade_time[symbol] < self.cfg["risk"]["symbol_trade_cooldown_minutes"] * 60:
            return True
        return False

    def set_cooldown(self, strategy, symbol):
        now = time.time()
        self.strategy_cooldowns[strategy] = now + self.cfg["risk"]["cooldown_seconds_strategy"]
        self.symbol_cooldowns[symbol] = now + self.cfg["risk"]["cooldown_seconds_symbol"]
        self.symbol_last_trade_time[symbol] = now

        # ---------- zajedniÄŤki helper ----------
    def _pack_signal(self, symbol, tf, direction, confidence, close, atr, strategy_name, micro, ml_manager):
        """Helper funkcija za pakovanje signala"""
        inds = {
        "rsi": self.ind.get_last(symbol, tf, "rsi") or 50,
        "atr": atr,
        "volatility": self.ind.get_last(symbol, tf, "volatility") or 0,
        "ema_fast": self.ind.get_last(symbol, tf, "ema_fast") or 0,
        "ema_slow": self.ind.get_last(symbol, tf, "ema_slow") or 0,
        "bb_width": self.ind.get_last(symbol, tf, "bb_width") or 0,
        "keltner_diff": self.ind.get_last(symbol, tf, "keltner_diff") or 0,
        "session_hour": datetime.now(timezone.utc).hour,
        "ha_trend": 0
        }
        ml_conf = ml_manager.predict(inds, micro, bars_dict=None) if ml_manager else 0.5
        final_weight = 0.6 * confidence + 0.4 * ml_conf
        return {
            "strategy": strategy_name,
            "symbol": symbol,
            "direction": direction,
            "confidence": confidence,
            "entry_price": close,
            "atr": atr,
            "timeframe": tf,
            "final_weight": final_weight
        }

    # âś… OVO TI FALI â€“ DODAJ SAD:
    def generate_signals(self, symbol, bars_dict, ml_manager=None, mt5_connector=None):
        signals = []
        if not self.entry_confluence_check(symbol, bars_dict, ml_manager):
            return []
        if self.volatility_filter(symbol, "M15", bars_dict):
            return []
        if mt5_connector and self.spread_filter(symbol, "M15", bars_dict, mt5_connector):
            return []
        for strategy_name in self.cfg["strategies"]["enabled"]:
            if self.is_in_cooldown(strategy_name, symbol):
                continue
            signal = getattr(self, f"_{strategy_name.lower()}")(symbol, bars_dict, ml_manager)
            if signal:
                signals.append(signal)
                self.set_cooldown(strategy_name, symbol)
        return signals

    def entry_confluence_check(self, symbol, bars_dict, ml_manager=None):
        df_m15 = bars_dict.get((symbol, "M15"))
        if df_m15 is None or len(df_m15) < 50:
            return False
        try:
            adx = ADXIndicator(df_m15['high'], df_m15['low'], df_m15['close'], window=14).adx().iloc[-1]
        except:
            adx = 25
        ema_fast = df_m15['close'].ewm(span=12).mean().iloc[-1]
        ema_slow = df_m15['close'].ewm(span=26).mean().iloc[-1]
        trend_score = 1 if (adx > 25 and ema_fast > ema_slow) else (0 if (adx > 25 and ema_fast < ema_slow) else 0.5)
        atr = self.ind.get_last(symbol, "M15", "atr")
        if atr is None or atr == 0:
            return False
        recent_change = (df_m15['close'].iloc[-1] - df_m15['close'].iloc[-5]) / atr
        vol_score = 1 if abs(recent_change) < 2 else 0
        micro = self.ind.micro_indicators(symbol, "M15", bars_dict)
        micro_score = (micro.get("tick_mom", 0.5) + micro.get("vol_regime", 1.0) + micro.get("uVol", 1.0)) / 3
        inds = {f: self.ind.get_last(symbol, "M15", f) or 0 for f in self.cfg["ml"]["features"]}
        ml_conf = ml_manager.predict(inds, micro, bars_dict) if ml_manager else 0.5
        total_conf = (trend_score * 0.3 + vol_score * 0.2 + micro_score * 0.2 + ml_conf * 0.3)
        if total_conf < 0.50:
            logger.debug(f"[ENTRY_FILTER] PreskoÄŤi {symbol} â€“ niska confluence ({total_conf:.2f})")
            return False
        
        # H1 trend alignment
        df_h1 = bars_dict.get((symbol, "H1"))
        if df_h1 is not None and len(df_h1) > 5:
            h1_direction = 1 if df_h1['close'].iloc[-1] > df_h1['close'].iloc[-5] else -1
            m15_direction = 1 if df_m15['close'].iloc[-1] > df_m15['close'].iloc[-5] else -1
            if h1_direction != m15_direction:
                logger.debug(f"[H1_FILTER] {symbol} â€“ H1 i M15 nisu uskladeni")
                return False
        
        return True

    def volatility_filter(self, symbol, tf, bars_dict):
        df = bars_dict.get((symbol, tf))
        if df is None or df.empty or len(df) < 6:
            return False
        close = df['close'].iloc[-1]
        last_5_candles = df['close'].iloc[-6:-1]
        if len(last_5_candles) == 0:
            return False
        price_change_pct = (close - last_5_candles.iloc[0]) / last_5_candles.iloc[0] * 100
        if abs(price_change_pct) > self.cfg["risk"]["volatility_filter_pct"]:
            logger.debug(f"[VOLATILITY_FILTER] PreskoÄŤi {symbol} â€“ price change {price_change_pct:.2f}%")
            return True
        return False

    def spread_filter(self, symbol, tf, bars_dict, mt5_connector):
        try:
            tick = mt5.symbol_info_tick(symbol)
            if tick is None:
                logger.warning(f"[SPREAD_FILTER] No tick data for {symbol} â€“ defaulting to skip trade")
                return True
            
            current_spread = tick.ask - tick.bid
            if current_spread <= 0:
                logger.warning(f"[SPREAD_FILTER] Invalid spread for {symbol}: {current_spread}")
                return True
            
            avg_spread = self.ind.get_last(symbol, tf, "avg_spread")
            
            if avg_spread is None or avg_spread <= 0:
                symbol_info = mt5.symbol_info(symbol)
                if symbol_info and hasattr(symbol_info, 'spread'):
                    avg_spread = symbol_info.spread * symbol_info.point
                else:
                    avg_spread = current_spread
            
            max_spread_pct = self.cfg["deal_filters"].get("max_spread_pct_of_avg", 200)
            spread_threshold = avg_spread * (max_spread_pct / 100.0)
            
            max_spread_points = self.cfg["deal_filters"].get("max_spread_points", 50)
            symbol_info = mt5.symbol_info(symbol)
            if symbol_info and symbol_info.point:
                max_spread_absolute = max_spread_points * symbol_info.point
                if current_spread > max_spread_absolute:
                    return True
            
            if current_spread > spread_threshold:
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"[SPREAD_FILTER] Exception for {symbol}: {e}")
            return True

    # -------------- MeanReversion --------------
    def _meanreversion(self, symbol, bars_dict, ml_manager=None):
        primary_tf = "M15"
        df = bars_dict.get((symbol, primary_tf))
        if df is None or df.empty or len(df) < 50:
            return None
        bb_upper = self.ind.get_last(symbol, primary_tf, "bb_upper")
        bb_lower = self.ind.get_last(symbol, primary_tf, "bb_lower")
        rsi = self.ind.get_last(symbol, primary_tf, "rsi")
        atr = self.ind.get_last(symbol, primary_tf, "atr")
        close = df['close'].iloc[-1]
        if None in [bb_upper, bb_lower, rsi, atr]:
            return None
        micro = self.ind.micro_indicators(symbol, primary_tf, bars_dict)
        if not (micro.get("ibs", 0.75) < 1.0 and micro.get("uVol", 1) > 0.5 and micro.get("svi", 1) > 0.8):
            return None
        if close <= bb_lower and rsi < 35:
            direction = "BUY"; confidence = 0.65
        elif close >= bb_upper and rsi > 65:
            direction = "SELL"; confidence = 0.65
        else:
            return None
        return self._pack_signal(symbol, primary_tf, direction, confidence, close, atr, "MeanReversion", micro, ml_manager)
    # -------------- BreakoutBox --------------
    def _breakoutbox(self, symbol, bars_dict, ml_manager=None):
        primary_tf = "M15"
        df = bars_dict.get((symbol, primary_tf))
        if df is None or df.empty or len(df) < 50:
            return None
        asia_start, asia_end = 22, 6
        now_hour = datetime.now(timezone.utc).hour
        if not (asia_end <= now_hour <= 10):
            return None
        df['hour'] = df['time'].dt.hour
        asia_bars = df[(df['hour'] >= asia_start) | (df['hour'] <= asia_end)]
        if len(asia_bars) < 10:
            return None
        asia_high, asia_low = asia_bars['high'].max(), asia_bars['low'].min()
        close, atr = df['close'].iloc[-1], self.ind.get_last(symbol, primary_tf, "atr")
        if atr is None:
            return None
        micro = self.ind.micro_indicators(symbol, primary_tf, bars_dict)
        if not (micro.get("ibs", 0.3) < 0.7 and micro.get("uVol", 1) > 1.0 and micro.get("svi", 1) > 1.2):
            return None
        if close > asia_high + 0.1 * atr:
            direction = "BUY"; confidence = 0.65
        elif close < asia_low - 0.1 * atr:
            direction = "SELL"; confidence = 0.65
        else:
            return None
        return self._pack_signal(symbol, primary_tf, direction, confidence, close, atr, "BreakoutBox", micro, ml_manager)
    

    # -------------- VolatilityExpansion --------------
    def _volatilityexpansion(self, symbol, bars_dict, ml_manager=None):
        primary_tf = "M15"
        df = bars_dict.get((symbol, primary_tf))
        if df is None or df.empty or len(df) < 50:
            return None
        atr = self.ind.get_last(symbol, primary_tf, "atr")
        volatility = self.ind.get_last(symbol, primary_tf, "volatility") or 0
        close = df['close'].iloc[-1]
        if atr is None:
            return None
        atr_20 = (df['close'].rolling(20).max() - df['close'].rolling(20).min()) / 20
        atr_20_val = atr_20.iloc[-1] if not pd.isna(atr_20.iloc[-1]) else None
        if not atr_20_val:
            return None
        spike = atr / atr_20_val if atr_20_val else 0
        if spike < self.cfg["risk"]["volatility_atr_spike_factor"]:
            return None
        ema_fast = self.ind.get_last(symbol, primary_tf, "ema_fast")
        ema_slow = self.ind.get_last(symbol, primary_tf, "ema_slow")
        if ema_fast is None or ema_slow is None:
            return None
        micro = self.ind.micro_indicators(symbol, primary_tf, bars_dict)
        if not (micro.get("ibs", 0.1) < 0.9 and micro.get("uVol", 1) > 1.5 and micro.get("svi", 1) > 1.3):
            return None
        if ema_fast > ema_slow * 1.001:
            direction = "BUY"
            confidence = 0.65
        elif ema_fast < ema_slow * 0.999:
            direction = "SELL"
            confidence = 0.65
        else:
            return None
        inds = {
            "rsi": self.ind.get_last(symbol, primary_tf, "rsi") or 50,
            "atr": atr,
            "volatility": volatility,
            "ema_fast": ema_fast,
            "ema_slow": ema_slow,
            "bb_width": self.ind.get_last(symbol, primary_tf, "bb_width") or 0,
            "keltner_diff": self.ind.get_last(symbol, primary_tf, "keltner_diff") or 0,
            "session_hour": datetime.now(timezone.utc).hour,
            "ha_trend": 0
        }
        ml_conf = ml_manager.predict(inds, micro, bars_dict) if ml_manager else 0.5
        final_weight = 0.6 * confidence + 0.4 * ml_conf
        return {
            "strategy": "VolatilityExpansion",
            "symbol": symbol,
            "direction": direction,
            "confidence": confidence,
            "entry_price": close,
            "atr": atr,
            "timeframe": primary_tf,
            "final_weight": final_weight
        }

    # -------------- MultiTimeframe --------------
    def _multitimeframe(self, symbol, bars_dict, ml_manager=None):
        df_h1 = bars_dict.get((symbol, "H1"))
        df_m15 = bars_dict.get((symbol, "M15"))
        if df_h1 is None or df_h1.empty or df_m15 is None or df_m15.empty:
            return None
        ema_fast_h1 = self.ind.get_last(symbol, "H1", "ema_fast")
        ema_slow_h1 = self.ind.get_last(symbol, "H1", "ema_slow")
        ema_fast_m15 = self.ind.get_last(symbol, "M15", "ema_fast")
        ema_slow_m15 = self.ind.get_last(symbol, "M15", "ema_slow")
        atr_m15 = self.ind.get_last(symbol, "M15", "atr")
        close_m15 = df_m15['close'].iloc[-1]
        if None in [ema_fast_h1, ema_slow_h1, ema_fast_m15, ema_slow_m15, atr_m15]:
            return None
        micro = self.ind.micro_indicators(symbol, "M15", bars_dict)
        if not (micro.get("ibs", 0.25) < 0.75 and micro.get("uVol", 1) > 0.5 and micro.get("svi", 1) > 0.7):
            return None
        if ema_fast_h1 > ema_slow_h1 * 1.001 and ema_fast_m15 > ema_slow_m15 * 1.001:
            direction = "BUY"
            confidence = 0.7
        elif ema_fast_h1 < ema_slow_h1 * 0.999 and ema_fast_m15 < ema_slow_m15 * 0.999:
            direction = "SELL"
            confidence = 0.7
        else:
            return None
        inds = {
            "rsi": self.ind.get_last(symbol, "M15", "rsi") or 50,
            "atr": atr_m15,
            "volatility": self.ind.get_last(symbol, "M15", "volatility") or 0,
            "ema_fast": ema_fast_m15,
            "ema_slow": ema_slow_m15,
            "bb_width": self.ind.get_last(symbol, "M15", "bb_width") or 0,
            "keltner_diff": self.ind.get_last(symbol, "M15", "keltner_diff") or 0,
            "session_hour": datetime.now(timezone.utc).hour,
            "ha_trend": 0
        }
        ml_conf = ml_manager.predict(inds, micro, bars_dict) if ml_manager else 0.5
        final_weight = 0.6 * confidence + 0.4 * ml_conf
        return {
            "strategy": "MultiTimeframe",
            "symbol": symbol,
            "direction": direction,
            "confidence": confidence,
            "entry_price": close_m15,
            "atr": atr_m15,
            "timeframe": "M15",
            "final_weight": final_weight
        }

    # -------------- TrendPullBack --------------
    def _trendpullback(self, symbol, bars_dict, ml_manager=None):
        primary_tf = "M15"
        df = bars_dict.get((symbol, primary_tf))
        if df is None or df.empty or len(df) < 50:
            return None
        ema20 = df['close'].ewm(span=20).mean().iloc[-1]
        rsi = self.ind.get_last(symbol, primary_tf, "rsi") or 50
        atr = self.ind.get_last(symbol, primary_tf, "atr")
        close = df['close'].iloc[-1]
        if atr is None:
            return None
        micro = self.ind.micro_indicators(symbol, primary_tf, bars_dict)
        if not (micro.get("ibs", 0.3) < 0.65 and micro.get("uVol", 1) > 0.4 and micro.get("svi", 1) > 0.7):
            return None
        if abs(close - ema20) < 0.2 * atr and 40 < rsi < 60:
            direction = "BUY" if close > ema20 else "SELL"
            confidence = 0.65
        else:
            return None
        inds = {
            "rsi": rsi,
            "atr": atr,
            "volatility": self.ind.get_last(symbol, primary_tf, "volatility") or 0,
            "ema_fast": ema20,
            "ema_slow": ema20,
            "bb_width": self.ind.get_last(symbol, primary_tf, "bb_width") or 0,
            "keltner_diff": self.ind.get_last(symbol, primary_tf, "keltner_diff") or 0,
            "session_hour": datetime.now(timezone.utc).hour,
            "ha_trend": 0
        }
        ml_conf = ml_manager.predict(inds, micro, bars_dict) if ml_manager else 0.5
        final_weight = 0.6 * confidence + 0.4 * ml_conf
        return {
            "strategy": "TrendPullBack",
            "symbol": symbol,
            "direction": direction,
            "confidence": confidence,
            "entry_price": close,
            "atr": atr,
            "timeframe": primary_tf,
            "final_weight": final_weight
        }

    # -------------- RSIFailureSwing --------------
    def _rsifailureswing(self, symbol, bars_dict, ml_manager=None):
        primary_tf = "M15"
        df = bars_dict.get((symbol, primary_tf))
        if df is None or df.empty or len(df) < 50:
            return None
        rsi = self.ind.get_last(symbol, primary_tf, "rsi")
        atr = self.ind.get_last(symbol, primary_tf, "atr")
        close = df['close'].iloc[-1]
        if rsi is None or atr is None:
            return None
        micro = self.ind.micro_indicators(symbol, primary_tf, bars_dict)
        if not (micro.get("ibs", 0.2) < 0.8 and micro.get("uVol", 1) > 0.6 and micro.get("svi", 1) > 0.8):
            return None
        if rsi > 70:                      # overbought â€“ sell
            direction = "SELL"
            confidence = 0.6
        elif rsi < 30:                    # oversold â€“ buy
            direction = "BUY"
            confidence = 0.6
        else:
            return None
        inds = {
            "rsi": rsi,
            "atr": atr,
            "volatility": self.ind.get_last(symbol, primary_tf, "volatility") or 0,
            "ema_fast": self.ind.get_last(symbol, primary_tf, "ema_fast") or 0,
            "ema_slow": self.ind.get_last(symbol, primary_tf, "ema_slow") or 0,
            "bb_width": self.ind.get_last(symbol, primary_tf, "bb_width") or 0,
            "keltner_diff": self.ind.get_last(symbol, primary_tf, "keltner_diff") or 0,
            "session_hour": datetime.now(timezone.utc).hour,
            "ha_trend": 0
        }
        ml_conf = ml_manager.predict(inds, micro, bars_dict) if ml_manager else 0.5
        final_weight = 0.6 * confidence + 0.4 * ml_conf
        return {
            "strategy": "RSIFailureSwing",
            "symbol": symbol,
            "direction": direction,
            "confidence": confidence,
            "entry_price": close,
            "atr": atr,
            "timeframe": primary_tf,
            "final_weight": final_weight
        }
    # -------------- LondonBreakout --------------
    def _londonbreakout(self, symbol, bars_dict, ml_manager=None):
        primary_tf = "M15"
        df = bars_dict.get((symbol, primary_tf))
        if df is None or df.empty or len(df) < 50:
            return None
        asia_start = 22
        asia_end = 6
        now_hour = datetime.now(timezone.utc).hour
        if not (now_hour >= 7 and now_hour <= 11):
            return None
        df['hour'] = df['time'].dt.hour
        asia_bars = df[(df['hour'] >= asia_start) | (df['hour'] <= asia_end)]
        if len(asia_bars) < 10:
            return None
        asia_high = asia_bars['high'].max()
        asia_low = asia_bars['low'].min()
        close = df['close'].iloc[-1]
        atr = self.ind.get_last(symbol, primary_tf, "atr")
        if atr is None:
            return None
        micro = self.ind.micro_indicators(symbol, primary_tf, bars_dict)
        if not (micro.get("ibs", 0.25) < 0.75 and micro.get("uVol", 1) > 0.8 and micro.get("svi", 1) > 1.0):
            return None
        if close > asia_high + 0.1 * atr:
            direction = "BUY"
            confidence = 0.65
        elif close < asia_low - 0.1 * atr:
            direction = "SELL"
            confidence = 0.65
        else:
            return None
        inds = {
            "rsi": self.ind.get_last(symbol, primary_tf, "rsi") or 50,
            "atr": atr,
            "volatility": self.ind.get_last(symbol, primary_tf, "volatility") or 0,
            "ema_fast": self.ind.get_last(symbol, primary_tf, "ema_fast") or 0,
            "ema_slow": self.ind.get_last(symbol, primary_tf, "ema_slow") or 0,
            "bb_width": self.ind.get_last(symbol, primary_tf, "bb_width") or 0,
            "keltner_diff": self.ind.get_last(symbol, primary_tf, "keltner_diff") or 0,
            "session_hour": now_hour,
            "ha_trend": 0
        }
        ml_conf = ml_manager.predict(inds, micro, bars_dict) if ml_manager else 0.5
        final_weight = 0.6 * confidence + 0.4 * ml_conf
        return {
            "strategy": "LondonBreakout",
            "symbol": symbol,
            "direction": direction,
            "confidence": confidence,
            "entry_price": close,
            "atr": atr,
            "timeframe": primary_tf,
            "final_weight": final_weight
        }

    # -------------- BollingerSqueeze --------------
    def _bollingersqueeze(self, symbol, bars_dict, ml_manager=None):
        primary_tf = "M15"
        df = bars_dict.get((symbol, primary_tf))
        if df is None or df.empty or len(df) < 50:
            return None
        bb_width = self.ind.get_last(symbol, primary_tf, "bb_width")
        atr = self.ind.get_last(symbol, primary_tf, "atr")
        close = df['close'].iloc[-1]
        if bb_width is None or atr is None:
            return None
        micro = self.ind.micro_indicators(symbol, primary_tf, bars_dict)
        if not (micro.get("ibs", 0.4) < 0.6 and micro.get("uVol", 1) > 0.2 and micro.get("svi", 1) > 0.4):
            return None
        if bb_width < 0.02:                # squeeze â€“ ÄŤekamo proboj
            ema_fast = self.ind.get_last(symbol, primary_tf, "ema_fast")
            ema_slow = self.ind.get_last(symbol, primary_tf, "ema_slow")
            if ema_fast is None or ema_slow is None:
                return None
            if ema_fast > ema_slow * 1.001:
                direction = "BUY"
                confidence = 0.65
            elif ema_fast < ema_slow * 0.999:
                direction = "SELL"
                confidence = 0.65
            else:
                return None
        else:
            return None
        inds = {
            "rsi": self.ind.get_last(symbol, primary_tf, "rsi") or 50,
            "atr": atr,
            "volatility": self.ind.get_last(symbol, primary_tf, "volatility") or 0,
            "ema_fast": self.ind.get_last(symbol, primary_tf, "ema_fast") or 0,
            "ema_slow": self.ind.get_last(symbol, primary_tf, "ema_slow") or 0,
            "bb_width": bb_width,
            "keltner_diff": self.ind.get_last(symbol, primary_tf, "keltner_diff") or 0,
            "session_hour": datetime.now(timezone.utc).hour,
            "ha_trend": 0
        }
        ml_conf = ml_manager.predict(inds, micro, bars_dict) if ml_manager else 0.5
        final_weight = 0.6 * confidence + 0.4 * ml_conf
        return {
            "strategy": "BollingerSqueeze",
            "symbol": symbol,
            "direction": direction,
            "confidence": confidence,
            "entry_price": close,
            "atr": atr,
            "timeframe": primary_tf,
            "final_weight": final_weight
        }
    # -------------- WeeklyPivotBounce --------------
    def _weeklypivotbounce(self, symbol, bars_dict, ml_manager=None):
        primary_tf = "M15"
        df = bars_dict.get((symbol, primary_tf))
        if df is None or df.empty or len(df) < 50:
            return None
        weekly_pp = self.ind.get_last(symbol, primary_tf, "weekly_pp")
        atr = self.ind.get_last(symbol, primary_tf, "atr")
        close = df['close'].iloc[-1]
        if weekly_pp is None or atr is None:
            return None
        micro = self.ind.micro_indicators(symbol, primary_tf, bars_dict)
        if not (micro.get("ibs", 0.15) < 0.85 and micro.get("uVol", 1) > 0.7 and micro.get("svi", 1) > 0.9):
            return None
        if abs(close - weekly_pp) < 30 * pip_factor(symbol):
            direction = "BUY" if close > weekly_pp else "SELL"
            confidence = 0.65
        else:
            return None
        inds = {
            "rsi": self.ind.get_last(symbol, primary_tf, "rsi") or 50,
            "atr": atr,
            "volatility": self.ind.get_last(symbol, primary_tf, "volatility") or 0,
            "ema_fast": self.ind.get_last(symbol, primary_tf, "ema_fast") or 0,
            "ema_slow": self.ind.get_last(symbol, primary_tf, "ema_slow") or 0,
            "bb_width": self.ind.get_last(symbol, primary_tf, "bb_width") or 0,
            "keltner_diff": self.ind.get_last(symbol, primary_tf, "keltner_diff") or 0,
            "session_hour": datetime.now(timezone.utc).hour,
            "ha_trend": 0
        }
        ml_conf = ml_manager.predict(inds, micro, bars_dict) if ml_manager else 0.5
        final_weight = 0.6 * confidence + 0.4 * ml_conf
        return {
            "strategy": "WeeklyPivotBounce",
            "symbol": symbol,
            "direction": direction,
            "confidence": confidence,
            "entry_price": close,
            "atr": atr,
            "timeframe": primary_tf,
            "final_weight": final_weight
        }

    # -------------- VWAPMeanReversion --------------
    def _vwapmeanreversion(self, symbol, bars_dict, ml_manager=None):
        primary_tf = "M15"
        df = bars_dict.get((symbol, primary_tf))
        if df is None or df.empty or len(df) < 50:
            return None
        vwap = self.ind.get_last(symbol, primary_tf, "vwap")
        atr = self.ind.get_last(symbol, primary_tf, "atr")
        close = df['close'].iloc[-1]
        if vwap is None or atr is None:
            return None
        micro = self.ind.micro_indicators(symbol, primary_tf, bars_dict)
        if not (micro.get("ibs", 0.7) < 1.0 and micro.get("uVol", 1) > 0.6 and micro.get("svi", 1) > 0.8):
            return None
        if abs(close - vwap) < 0.5 * atr:
            direction = "BUY" if close > vwap else "SELL"
            confidence = 0.65
        else:
            return None
        inds = {
            "rsi": self.ind.get_last(symbol, primary_tf, "rsi") or 50,
            "atr": atr,
            "volatility": self.ind.get_last(symbol, primary_tf, "volatility") or 0,
            "ema_fast": self.ind.get_last(symbol, primary_tf, "ema_fast") or 0,
            "ema_slow": self.ind.get_last(symbol, primary_tf, "ema_slow") or 0,
            "bb_width": self.ind.get_last(symbol, primary_tf, "bb_width") or 0,
            "keltner_diff": self.ind.get_last(symbol, primary_tf, "keltner_diff") or 0,
            "session_hour": datetime.now(timezone.utc).hour,
            "ha_trend": 0
        }
        ml_conf = ml_manager.predict(inds, micro, bars_dict) if ml_manager else 0.5
        final_weight = 0.6 * confidence + 0.4 * ml_conf
        return {
            "strategy": "VWAPMeanReversion",
            "symbol": symbol,
            "direction": direction,
            "confidence": confidence,
            "entry_price": close,
            "atr": atr,
            "timeframe": primary_tf,
            "final_weight": final_weight
        }

    # -------------- KeltnerBBConfluence --------------
    def _keltnerbbconfluence(self, symbol, bars_dict, ml_manager=None):
        primary_tf = "M15"
        df = bars_dict.get((symbol, primary_tf))
        if df is None or df.empty or len(df) < 50:
            return None
        bb_upper = self.ind.get_last(symbol, primary_tf, "bb_upper")
        bb_lower = self.ind.get_last(symbol, primary_tf, "bb_lower")
        keltner_upper = self.ind.get_last(symbol, primary_tf, "keltner_upper")
        keltner_lower = self.ind.get_last(symbol, primary_tf, "keltner_lower")
        atr = self.ind.get_last(symbol, primary_tf, "atr")
        close = df['close'].iloc[-1]
        if None in [bb_upper, bb_lower, keltner_upper, keltner_lower, atr]:
            return None
        micro = self.ind.micro_indicators(symbol, primary_tf, bars_dict)
        if not (micro.get("ibs", 0.75) < 0.9 and micro.get("uVol", 1) > 0.8 and micro.get("svi", 1) > 1.0):
            return None
        if abs(close - bb_upper) < 0.3 * atr and abs(close - keltner_upper) < 0.3 * atr:
            direction = "SELL"
            confidence = 0.65
        elif abs(close - bb_lower) < 0.3 * atr and abs(close - keltner_lower) < 0.3 * atr:
            direction = "BUY"
            confidence = 0.65
        else:
            return None
        inds = {
            "rsi": self.ind.get_last(symbol, primary_tf, "rsi") or 50,
            "atr": atr,
            "volatility": self.ind.get_last(symbol, primary_tf, "volatility") or 0,
            "ema_fast": self.ind.get_last(symbol, primary_tf, "ema_fast") or 0,
            "ema_slow": self.ind.get_last(symbol, primary_tf, "ema_slow") or 0,
            "bb_width": self.ind.get_last(symbol, primary_tf, "bb_width") or 0,
            "keltner_diff": self.ind.get_last(symbol, primary_tf, "keltner_diff") or 0,
            "session_hour": datetime.now(timezone.utc).hour,
            "ha_trend": 0
        }
        ml_conf = ml_manager.predict(inds, micro, bars_dict) if ml_manager else 0.5
        final_weight = 0.6 * confidence + 0.4 * ml_conf
        return {
            "strategy": "KeltnerBBConfluence",
            "symbol": symbol,
            "direction": direction,
            "confidence": confidence,
            "entry_price": close,
            "atr": atr,
            "timeframe": primary_tf,
            "final_weight": final_weight
        }

    # âś… BUGFIX: uklonjen 'symbol' parametar iz update_strategy_weights
    def update_strategy_weights(self):
        journal_path = self.cfg["logging"]["journal_csv"]
        if not os.path.exists(journal_path):
            return
        try:
            df = pd.read_csv(journal_path, on_bad_lines='skip', engine='python')
            if df.empty or "strategy" not in df.columns or "profit" not in df.columns:
                return
            reversal_strategies = ["MeanReversion", "WeeklyPivotBounce", "BollingerSqueeze", "KeltnerBBConfluence"]
            for strategy in df["strategy"].unique():
                strategy_trades = df[df["strategy"] == strategy]
                if len(strategy_trades) < 20:
                    continue
                recent_trades = strategy_trades.tail(100)
                profits = recent_trades["profit"].dropna()
                if profits.empty:
                    continue
                wins = profits[profits > 0]
                losses = profits[profits < 0]
                if len(losses) == 0:
                    profit_factor = 2.0
                elif len(wins) == 0:
                    profit_factor = 0.1
                else:
                    profit_factor = abs(wins.sum()) / abs(losses.sum())
                win_rate = len(wins) / len(profits)
                win_rate_bonus = 0.8 + (win_rate * 0.4)
                adjusted_pf = profit_factor * win_rate_bonus
                new_weight = max(0.2, min(2.5, adjusted_pf))
                current_weight = self.cfg["strategies"]["weights"].get(strategy, 1.0)
                smoothed_weight = current_weight * 0.7 + new_weight * 0.3
                self.cfg["strategies"]["weights"][strategy] = round(smoothed_weight, 2)
                logger.info(f"[WEIGHT] {strategy} â†’ {smoothed_weight:.2f} (PF: {profit_factor:.2f}, WR: {win_rate:.1%})")
        except Exception as e:
            logger.error(f"[WEIGHT_UPDATE] GreĹˇka u update_strategy_weights: {e}")

    def _trendfollowing(self, symbol, bars_dict, ml_manager=None):
        """TrendFollowing strategija - prati jaki trend sa EMA crossover"""
        primary_tf = "M15"
        df = bars_dict.get((symbol, primary_tf))
        if df is None or df.empty or len(df) < 50:
            return None
        
        ema_fast = self.ind.get_last(symbol, primary_tf, "ema_fast")
        ema_slow = self.ind.get_last(symbol, primary_tf, "ema_slow")
        atr = self.ind.get_last(symbol, primary_tf, "atr")
        close = df['close'].iloc[-1]
        
        if None in [ema_fast, ema_slow, atr]:
            return None
        
        # Proveri ADX za potvrdu trenda
        try:
            adx = ADXIndicator(df['high'], df['low'], df['close'], window=14).adx().iloc[-1]
        except:
            adx = 25
        
        if adx < 25:  # Nema dovoljno jak trend
            return None
        
        micro = self.ind.micro_indicators(symbol, primary_tf, bars_dict)
        if not (micro.get("tick_mom", 0.5) > 0.4 and micro.get("vol_regime", 1.0) > 0.8):
            return None
        
        # Trend following signali
        if ema_fast > ema_slow * 1.002 and adx > 25:
            direction = "BUY"
            confidence = 0.7 if adx > 35 else 0.6
        elif ema_fast < ema_slow * 0.998 and adx > 25:
            direction = "SELL"
            confidence = 0.7 if adx > 35 else 0.6
        else:
            return None
        
        return self._pack_signal(symbol, primary_tf, direction, confidence, close, atr, "TrendFollowing", micro, ml_manager)
# ================== Enhanced Position Manager ==================
class SimplePositionManager:
    def __init__(self, cfg, mt5_connector):
        self.cfg = cfg
        self.mt5 = mt5_connector
        self.positions = {}
        self.symbol_position_count = defaultdict(int)
        self.total_position_count = 0
        self.trade_journal = []
        self.daily_pnl = 0.0
        self.position_highs = {}
        self.position_lows = {}
        self.breakeven_triggered = set()

    def has_open_direction(self, symbol):
        for pos in self.positions.values():
            if pos["symbol"] == symbol:
                return pos["direction"]
        return None

    def update_positions(self):
        try:
            mt5_positions = self.mt5.positions()
            current_tickets = set()
            for pos in mt5_positions:
                ticket = pos.ticket
                current_tickets.add(ticket)
                if ticket not in self.positions:
                    self.positions[ticket] = {
                        "ticket": ticket,
                        "symbol": pos.symbol,
                        "direction": "BUY" if pos.type == 0 else "SELL",
                        "volume": pos.volume,
                        "open_price": pos.price_open,
                        "open_time": datetime.fromtimestamp(pos.time),
                        "sl": pos.sl,
                        "tp": pos.tp,
                        "profit": pos.profit,
                        "atr": None
                    }
                    self.symbol_position_count[pos.symbol] += 1
                    self.total_position_count += 1
                    if pos.type == 0:
                        self.position_highs[ticket] = pos.profit
                    else:
                        self.position_lows[ticket] = pos.profit
                else:
                    self.positions[ticket]["profit"] = pos.profit
                    self.positions[ticket]["sl"] = pos.sl
                    self.positions[ticket]["tp"] = pos.tp
                    if pos.type == 0:
                        self.position_highs[ticket] = max(self.position_highs.get(ticket, pos.profit), pos.profit)
                    else:
                        self.position_lows[ticket] = min(self.position_lows.get(ticket, pos.profit), pos.profit)
            closed_tickets = set(self.positions.keys()) - current_tickets
            for ticket in closed_tickets:
                pos_info = self.positions.pop(ticket)
                self.symbol_position_count[pos_info["symbol"]] -= 1
                self.total_position_count -= 1
                self.daily_pnl += pos_info["profit"]
                self.position_highs.pop(ticket, None)
                self.position_lows.pop(ticket, None)
                self.breakeven_triggered.discard(ticket)
                self.trade_journal.append({
                    "ticket": ticket,
                    "symbol": pos_info["symbol"],
                    "direction": pos_info["direction"],
                    "volume": pos_info["volume"],
                    "open_price": pos_info["open_price"],
                    "close_time": datetime.now(timezone.utc),
                    "profit": pos_info["profit"],
                    "status": "closed"
                })
        except Exception as e:
            logger.error(f"[POS_MGR] GreĹˇka aĹľuriranja pozicija: {e}")

    def can_open_position(self, symbol):
        if self.total_position_count >= self.cfg["risk"]["max_parallel_trades"]:
            return False, "Max parallel trades reached"
        if self.symbol_position_count[symbol] >= self.cfg["risk"]["max_symbol_trades"]:
            return False, f"Max trades for {symbol} reached"
        return True, "OK"

    def open_position(self, signal, account_balance, current_data=None):
        symbol = signal["symbol"]
        direction = signal["direction"]
        can_open, reason = self.can_open_position(symbol)
        if not can_open:
            logger.warning(f"[POS_MGR] Ne mogu da otvorim {symbol} {direction}: {reason}")
            return None
        existing_dir = self.has_open_direction(symbol)
        if existing_dir and existing_dir != direction:
            logger.warning(f"[POS_MGR] Konfliktan smjer za {symbol} ({existing_dir} vs {direction}) â€“ preskaÄŤem.")
            return None
        try:
            atr = signal.get("atr", 0.001)
            if atr <= 0 or atr is None:
                logger.error(f"[POS_MGR] Invalid ATR={atr} for {symbol}, aborting")
                return None
            sl_distance_pips = atr / pip_factor(symbol)
            base_risk_pct = self.cfg["risk"]["account_risk_percent_per_trade"]
            volume = advanced_position_size(
                account_balance,
                base_risk_pct,
                sl_distance_pips,
                symbol=symbol,
                volatility_factor=atr / 0.001,
                confidence=signal.get("confidence", 0.5),
                kelly_factor=None
            )
            volume = max(0.01, min(volume, 1.0))
            entry_price = signal["entry_price"]
            sl_price, tp_price = calculate_sl_tp(symbol, direction, entry_price, atr, self.cfg)
            comment = f"{signal['strategy'][:10]}"
            result = self.mt5.send_order(symbol, direction, volume, sl_price, tp_price, comment)
            if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                logger.info(f"[POS_MGR] Otvorio {direction} {symbol} vol={volume} @ {entry_price}")
                ticket = getattr(result, 'order', 0)
                if ticket in self.positions:
                    self.positions[ticket]["atr"] = atr
                self.trade_journal.append({
                    "ticket": ticket,
                    "symbol": symbol,
                    "direction": direction,
                    "volume": volume,
                    "open_price": entry_price,
                    "sl": sl_price,
                    "tp": tp_price,
                    "open_time": datetime.now(timezone.utc),
                    "strategy": signal["strategy"],
                    "confidence": signal.get("confidence", 0.5),
                    "status": "opened"
                })
                return result
            else:
                logger.warning(f"[POS_MGR] NeuspeĹˇan order za {symbol}")
                return None
        except Exception as e:
            logger.error(f"[POS_MGR] GreĹˇka otvaranja pozicije za {symbol}: {e}")
            return None

    # âś… BUGFIX: smart_breakeven â€“ provera indicator_engine
    def smart_breakeven(self, current_prices, indicator_engine=None):
        if indicator_engine is None:
            logger.warning("[SMART_BREAKEVEN] IndicatorEngine nije dostupan â€“ preskaÄŤem.")
            return
        for ticket, pos_info in self.positions.items():
            if ticket in self.breakeven_triggered:
                continue
            symbol = pos_info["symbol"]
            direction = pos_info["direction"]
            open_price = pos_info["open_price"]
            atr = pos_info.get("atr") or indicator_engine.get_last(symbol, "M15", "atr")
            if not atr:
                continue
            current_price = current_prices.get(symbol)
            if not current_price:
                continue
            rsi = indicator_engine.get_last(symbol, "M15", "rsi")
            bb_width = indicator_engine.get_last(symbol, "M15", "bb_width")
            base_threshold = self.cfg["risk"]["breakeven_atr_threshold"]
            if bb_width and bb_width > 0.02:
                threshold = base_threshold * 0.8
            else:
                threshold = base_threshold * 1.2
            if direction == "BUY" and rsi and rsi > 70:
                threshold *= 0.7
            elif direction == "SELL" and rsi and rsi < 30:
                threshold *= 0.7
            new_sl = None
            if direction == "BUY" and current_price >= open_price + threshold * atr:
                new_sl = open_price + 0.1 * atr
            elif direction == "SELL" and current_price <= open_price - threshold * atr:
                new_sl = open_price - 0.1 * atr
            if new_sl:
                if self.mt5.modify_position(ticket, sl_price=new_sl):
                    self.breakeven_triggered.add(ticket)
                    logger.info(f"[SMART_BREAKEVEN] {symbol} {direction} â†’ SL={new_sl:.5f}")

    # âś… BUGFIX: check_trailing_stop â€“ dinamiÄŤki ATR trailing
    def check_trailing_stop(self, current_prices, indicator_engine=None):
        try:
            for ticket, pos_info in self.positions.items():
                symbol = pos_info["symbol"]
                direction = pos_info["direction"]
                current_sl = pos_info["sl"]
                atr = pos_info.get("atr")
                if not atr and indicator_engine:
                    atr = indicator_engine.get_last(symbol, "M15", "atr")
                if not atr:
                    continue
                current_price = current_prices.get(symbol)
                if not current_price:
                    continue
                trail_distance = atr * self.cfg["risk"]["trail_atr_multiplier"]
                new_sl = None
                should_update = False
                if direction == "BUY":
                    potential_sl = current_price - trail_distance
                    if current_sl == 0 or potential_sl > current_sl:
                        new_sl = potential_sl
                        should_update = True
                else:
                    potential_sl = current_price + trail_distance
                    if current_sl == 0 or potential_sl < current_sl:
                        new_sl = potential_sl
                        should_update = True
                if should_update and new_sl:
                    if self.mt5.modify_position(ticket, sl_price=new_sl):
                        logger.debug(f"[TRAILING] AĹľuriran SL za {symbol} {direction}: {current_sl:.5f} â†’ {new_sl:.5f}")
        except Exception as e:
            logger.error(f"[TRAILING] GreĹˇka: {e}")

    # âś… BUGFIX: check_partial_scale â€“ kompletna implementacija
    def close_partial_position(self, ticket, close_volume_pct=0.5):
        pos = mt5.positions_get(ticket=ticket)
        if not pos:
            return False
        pos = pos[0]
        volume_to_close = round(pos.volume * close_volume_pct, 2)
        if volume_to_close < 0.01:
            return False
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "position": ticket,
            "volume": volume_to_close,
            "type": mt5.ORDER_TYPE_SELL if pos.type == mt5.POSITION_TYPE_BUY else mt5.ORDER_TYPE_BUY,
            "price": mt5.symbol_info_tick(pos.symbol).bid if pos.type == mt5.POSITION_TYPE_BUY else mt5.symbol_info_tick(pos.symbol).ask,
            "deviation": 20,
            "magic": 987654321,
            "comment": "partial_scale"
        }
        result = mt5.order_send(request)
        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            logger.info(f"[PARTIAL] Zatvoreno {volume_to_close} od {pos.symbol} (ticket {ticket})")
            return True
        else:
            logger.warning(f"[PARTIAL] NeuspeĹˇno zatvaranje dela pozicije {ticket}")
            return False

    def check_partial_scale(self, current_prices):
        if not self.cfg["risk"]["partial_scale"]["enabled"]:
            return
        try:
            levels = self.cfg["risk"]["partial_scale"]["levels"]
            scale_percents = self.cfg["risk"]["partial_scale"]["scale_percents"]
            for ticket, pos_info in self.positions.items():
                symbol = pos_info["symbol"]
                direction = pos_info["direction"]
                open_price = pos_info["open_price"]
                atr = pos_info.get("atr", 0.001)
                if atr is None or atr <= 0:
                    continue
                current_price = current_prices.get(symbol)
                if not current_price:
                    continue
                if direction == "BUY":
                    profit_atr = (current_price - open_price) / atr
                else:
                    profit_atr = (open_price - current_price) / atr
                for i, level in enumerate(levels):
                    if profit_atr >= level:
                        scale_pct = scale_percents[i] if i < len(scale_percents) else 0.5
                        self.close_partial_position(ticket, scale_pct)
                        logger.info(f"[PARTIAL] Profit {profit_atr:.1f}ATR za {symbol} â€“ scale {scale_pct*100}%")
                        break
        except Exception as e:
            logger.error(f"[PARTIAL] GreĹˇka: {e}")

    def get_total_portfolio_exposure(self):
        return sum(pos["volume"] for pos in self.positions.values())

    def get_symbol_exposure(self, symbol):
        return sum(pos["volume"] for pos in self.positions.values() if pos["symbol"] == symbol)

    def get_daily_performance_summary(self):
        closed_today = [t for t in self.trade_journal if t.get("close_time") and t["close_time"].date() == datetime.now(timezone.utc).date()]
        if not closed_today:
            return {"trades": 0, "profit": 0.0, "win_rate": 0.0, "avg_profit": 0.0}
        total_profit = sum(t.get("profit", 0) for t in closed_today)
        winning_trades = len([t for t in closed_today if t.get("profit", 0) > 0])
        win_rate = (winning_trades / len(closed_today)) * 100 if closed_today else 0
        return {
            "trades": len(closed_today),
            "profit": total_profit,
            "win_rate": win_rate,
            "avg_profit": total_profit / len(closed_today) if closed_today else 0
        }

    def save_trade_journal(self):
        try:
            if not self.trade_journal:
                return
            journal_path = self.cfg["logging"]["journal_csv"]
            fieldnames = ["ticket", "symbol", "direction", "volume", "open_price", "sl", "tp", "open_time", "close_time", "profit", "strategy", "confidence", "status"]
            file_exists = os.path.exists(journal_path)
            with open(journal_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                if not file_exists:
                    writer.writeheader()
                for trade in self.trade_journal:
                    trade_data = trade.copy()
                    for field in fieldnames:
                        if field not in trade_data:
                            trade_data[field] = ""
                    writer.writerow(trade_data)
            self.trade_journal = []
        except Exception as e:
            logger.error(f"[JOURNAL] GreĹˇka snimanja: {e}")

EnhancedPositionManager = SimplePositionManager
# ================== ML EINSTEIN MODULE ==================
class MLManager:
    def __init__(self, cfg: dict):
        self.cfg = cfg["ml"]
        self.features = self.cfg["features"]
        self.model_path = self.cfg["model_path"]
        self.scaler_path = self.cfg["scaler_path"]
        self.model = None
        self.scaler = StandardScaler()
        self.X, self.y = [], []
        self.last_save = time.time()
        self.gbrt = None
        self.ind = None                 # âžś dodato
        self._load_or_init_model()

    def _load_or_init_model(self):
        if os.path.exists(self.model_path) and os.path.exists(self.scaler_path):
            try:
                with gzip.open(self.model_path, "rb") as f:
                    self.model = pickle.load(f)
                with gzip.open(self.scaler_path, "rb") as f:
                    self.scaler = pickle.load(f)
                logger.info("[ML] Model i skaler uÄŤitani.")
            except Exception as e:
                logger.warning(f"[ML] GreĹˇka uÄŤitavanja: {e} â†’ kreiram novi.")
                self._build_new_model()
        else:
            self._build_new_model()

    def _build_new_model(self):
        if CatBoostClassifier is not None:
            self.model = CatBoostClassifier(iterations=100, learning_rate=0.1, depth=6, verbose=False)
            logger.info("[ML] Kreiran novi CatBoost model.")
        else:
            self.model = SGDClassifier(loss='log_loss', max_iter=1000, tol=1e-3)
            logger.info("[ML] CatBoost nije dostupan, koristi se SGDClassifier.")
        # âžś GBRT inicijalizacija
        self.gbrt = GradientBoostingClassifier(n_estimators=40, max_depth=3, random_state=42)

    def collect_sample(self, symbol: str, indicators: dict, outcome: int):
        vec = [safe_nan(indicators.get(f, 0)) for f in self.features]
        self.X.append(vec)
        self.y.append(outcome)
        
        # OgraniÄŤi memoriju - drĹľi samo poslednjih 10000 uzoraka
        MAX_SAMPLES = 10000
        if len(self.X) > MAX_SAMPLES:
            self.X = self.X[-MAX_SAMPLES:]
            self.y = self.y[-MAX_SAMPLES:]
        
        logger.debug(f"[ML] Sample {symbol} â†’ {outcome} (Total: {len(self.X)})")

    def predict(self, indicators: dict, micro: dict = None, bars_dict=None) -> float:
        if self.model is None or len(self.X) < self.cfg["min_samples_before_train"]:
            return 0.5
        indicators = self.enhanced_ml_features(indicators, micro, bars_dict)
        vec = [safe_nan(indicators.get(f, 0)) for f in self.features]
        vec = self.scaler.transform([vec])
        try:
            proba = self.model.predict_proba(vec)[0, 1]
        except:
            proba = float(self.model.predict(vec)[0])
        gbrt_score = 0.5
        try:
            if micro and self.gbrt is not None and len(self.X) > 50:
                gbrt_vec = [micro.get("ibs", 0.5), micro.get("uVol", 1), micro.get("svi", 1)]
                self.gbrt.fit(self.scaler.transform(self.X[-200:]), self.y[-200:])
                gbrt_score = self.gbrt.predict_proba([gbrt_vec])[0, 1]
        except:
            pass
        final_proba = 0.7 * proba + 0.3 * gbrt_score
        return float(final_proba)

    def enhanced_ml_features(self, base_indicators, micro, bars_dict):
        features = base_indicators.copy()
        if not bars_dict:
            return features
        symbol = list(bars_dict.keys())[0][0] if bars_dict else None
        df = bars_dict.get((symbol, "M15"))
        if df is None or df.empty:
            return features
        # --- direktno raÄŤunanje bez self.ind ---
        c = df['close'].to_numpy(np.float64)
        low20 = np.nanmin(df['low'].rolling(20).to_numpy(np.float64))
        high20 = np.nanmax(df['high'].rolling(20).to_numpy(np.float64))
        bb_width = (np.nanstd(c[-20:]) * 2) / np.nanmean(c[-20:]) if len(c) >= 20 else 0.02
        delta = np.diff(c)
        gain = np.where(delta > 0, delta, 0.0)
        loss = np.where(delta < 0, -delta, 0.0)
        roll_gain = pd.Series(gain).rolling(14).mean().iloc[-1] if len(gain) >= 14 else 1e-9
        roll_loss = pd.Series(loss).rolling(14).mean().iloc[-1] if len(loss) >= 14 else 1e-9
        rs = roll_gain / (roll_loss + 1e-9)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        atr50 = (np.nanmax(df['high'].rolling(50).to_numpy(np.float64)) - np.nanmin(df['low'].rolling(50).to_numpy(np.float64))) / 50
        features["price_position"] = (c[-1] - low20) / (high20 - low20 + 1e-9)
        features["momentum_div"] = (rsi - 50.0) / 50.0
        features["vol_breakout"] = (base_indicators.get("atr", 0.001) / (atr50 + 1e-9)) if atr50 else 1.0
        now = datetime.now(timezone.utc)
        features["time_of_day"] = np.sin(2 * np.pi * now.hour / 24)
        features["day_of_week"] = np.sin(2 * np.pi * now.weekday() / 7)
        vol50 = pd.Series(df.get('tick_volume', df.get('volume', pd.Series(0))).rolling(50).mean()).iloc[-1] + 1e-9
        features["session_strength"] = df.get('tick_volume', df.get('volume', pd.Series(0))).iloc[-1] / vol50
        if micro:
            features["micro_confluence"] = (
                (1 if micro.get("ibs", 0.5) < 0.3 or micro.get("ibs", 0.5) > 0.7 else 0) +
                (1 if micro.get("uVol", 1) > 1.5 else 0) +
                (1 if micro.get("svi", 1) > 1.2 else 0)
            ) / 3.0
        else:
            features["micro_confluence"] = 0.5
        return features

    def train(self):
        """
        Trenira ML model sa cross-validation i robusnim metrikama.
        Implementira zaĹˇtite protiv overfitting-a i data leakage-a.
        """
        if len(self.y) < self.cfg["min_samples_before_train"]:
            logger.debug(f"[ML] Nedovoljno uzoraka za trening: {len(self.y)}/{self.cfg['min_samples_before_train']}")
            return
        
        try:
            from sklearn.model_selection import train_test_split, cross_val_score
            from sklearn.metrics import classification_report, confusion_matrix
            from sklearn.utils.class_weight import compute_class_weight
            
            # Konvertuj podatke i oÄŤisti NaN vrednosti
            X, y = np.array(self.X), np.array(self.y)
            
            # Ukloni NaN/inf vrednosti
            finite_mask = np.all(np.isfinite(X), axis=1)
            X, y = X[finite_mask], y[finite_mask]
            
            if len(X) < self.cfg["min_samples_before_train"]:
                logger.warning(f"[ML] PreviĹˇe NaN vrednosti, ostalo samo {len(X)} validnih uzoraka")
                return
            
            # Proveri class balance
            unique_classes, class_counts = np.unique(y, return_counts=True)
            if len(unique_classes) < 2:
                logger.warning("[ML] Samo jedna klasa u podacima â€“ ne mogu da treniram")
                return
            
            minority_ratio = min(class_counts) / len(y)
            if minority_ratio < 0.1:
                logger.warning(f"[ML] Nebalansirane klase: {class_counts} â€“ koristim class weights")
                class_weights = compute_class_weight('balanced', classes=unique_classes, y=y)
                sample_weights = np.array([class_weights[int(label)] for label in y])
            else:
                sample_weights = None
            
            # Time-aware split (zadnjih 20% za test)
            split_idx = int(len(X) * 0.8)
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]
            
            if sample_weights is not None:
                train_weights = sample_weights[:split_idx]
            else:
                train_weights = None
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Cross-validation na training setu
            cv_scores = cross_val_score(self.model, X_train_scaled, y_train, 
                                       cv=min(5, len(X_train)//10), scoring='accuracy')
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()
            
            # Treniranje modela
            if hasattr(self.model, 'fit') and 'sample_weight' in self.model.fit.__code__.co_varnames:
                self.model.fit(X_train_scaled, y_train, sample_weight=train_weights)
            else:
                self.model.fit(X_train_scaled, y_train)
            
            # Out-of-sample validacija
            test_preds = self.model.predict(X_test_scaled)
            test_acc = accuracy_score(y_test, test_preds)
            
            # Probabilistic predictions ako je dostupno
            if hasattr(self.model, 'predict_proba'):
                test_proba = self.model.predict_proba(X_test_scaled)
                confidence_scores = np.max(test_proba, axis=1)
                avg_confidence = np.mean(confidence_scores)
            else:
                avg_confidence = 0.5
            
            # Dodatne metrike
            report = classification_report(y_test, test_preds, output_dict=True, zero_division=0)
            precision = report['weighted avg']['precision']
            recall = report['weighted avg']['recall']
            f1_score = report['weighted avg']['f1-score']
            
            # Log detaljne rezultate
            logger.info(f"[ML] CV Accuracy: {cv_mean:.3f} Â± {cv_std:.3f}")
            logger.info(f"[ML] Test Accuracy: {test_acc:.3f} | Precision: {precision:.3f} | Recall: {recall:.3f} | F1: {f1_score:.3f}")
            logger.info(f"[ML] Avg Confidence: {avg_confidence:.3f} | Samples: Train={len(X_train)}, Test={len(X_test)}")
            logger.info(f"[ML] Class Distribution: {dict(zip(unique_classes, class_counts))}")
            
            # Model quality checks
            quality_checks = {
                'min_accuracy': 0.55,
                'min_cv_score': 0.52,
                'max_cv_std': 0.15,
                'min_confidence': 0.6,
                'min_f1': 0.5
            }
            
            failed_checks = []
            if test_acc < quality_checks['min_accuracy']:
                failed_checks.append(f"Test accuracy {test_acc:.3f} < {quality_checks['min_accuracy']}")
            if cv_mean < quality_checks['min_cv_score']:
                failed_checks.append(f"CV score {cv_mean:.3f} < {quality_checks['min_cv_score']}")
            if cv_std > quality_checks['max_cv_std']:
                failed_checks.append(f"CV std {cv_std:.3f} > {quality_checks['max_cv_std']}")
            if avg_confidence < quality_checks['min_confidence']:
                failed_checks.append(f"Confidence {avg_confidence:.3f} < {quality_checks['min_confidence']}")
            if f1_score < quality_checks['min_f1']:
                failed_checks.append(f"F1 score {f1_score:.3f} < {quality_checks['min_f1']}")
            
            if failed_checks:
                logger.warning(f"[ML] Model quality issues: {'; '.join(failed_checks)}")
                logger.warning("[ML] Model deaktiviran due to poor performance")
                self.model = None
                return
            
            # Model je proĹˇao sve provere
            logger.info("[ML] Model successfully trained and validated")
            self._save_model()
            
            # SaÄŤuvaj ML report
            ml_report = {
                'timestamp': datetime.now(timezone.utc).isoformat(),
                'test_accuracy': float(test_acc),
                'cv_mean': float(cv_mean),
                'cv_std': float(cv_std),
                'precision': float(precision),
                'recall': float(recall),
                'f1_score': float(f1_score),
                'avg_confidence': float(avg_confidence),
                'train_samples': int(len(X_train)),
                'test_samples': int(len(X_test)),
                'class_distribution': dict(zip([int(k) for k in unique_classes], [int(v) for v in class_counts])),
                'quality_passed': True
            }
            
            # SaÄŤuvaj u JSON fajl
            try:
                ml_report_path = self.cfg.get('ml_report_json', 'ml_monitor.json')
                with open(ml_report_path, 'w') as f:
                    json.dump(ml_report, f, indent=2)
                logger.info("[ML] ML report saved successfully")
            except Exception as e:
                logger.error(f"[ML] Failed to save ML report: {e}")
            
        except Exception as e:
            logger.error(f"[ML] Training failed: {e}")
            logger.error(f"[ML] Traceback: {traceback.format_exc()}")
            self.model = None

    def _save_model(self):
        """Snima model i scaler na disk"""
        try:
            with gzip.open(self.model_path, "wb") as f:
                pickle.dump(self.model, f)
            with gzip.open(self.scaler_path, "wb") as f:
                pickle.dump(self.scaler, f)
            logger.info("[ML] Model i scaler saÄŤuvani.")
        except Exception as e:
            logger.error(f"[ML] GreĹˇka snimanja modela: {e}")

    def periodic_save(self, interval_sec=3600):
        """PeriodiÄŤko snimanje modela"""
        if time.time() - self.last_save > interval_sec:
            self._save_model()
            self.last_save = time.time()
# ================== Risk Manager ==================
class SimpleRiskManager:
    def __init__(self, cfg):
        self.cfg = cfg
        self.daily_pnl = 0.0
        self.consecutive_losses = 0
        self.last_reset_date = datetime.now(timezone.utc).date()

    def can_trade(self, account_info):
        current_date = datetime.now(timezone.utc).date()
        if current_date != self.last_reset_date:
            self.daily_pnl = 0.0
            self.consecutive_losses = 0
            self.last_reset_date = current_date
        if self.consecutive_losses >= self.cfg["risk"]["max_consecutive_losses"]:
            return False, "Max consecutive losses exceeded"
        return True, "OK"

    def update_trade_result(self, profit):
        self.daily_pnl += profit
        if profit < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0

# ================== Helper Classes ==================
class ModelSaveManager:
    def __init__(self, save_interval_hours):
        self.save_interval_hours = save_interval_hours
        self.last_save = time.time()

    def should_save(self):
        return time.time() - self.last_save > (self.save_interval_hours * 3600)

    def mark_saved(self):
        self.last_save = time.time()

class GracefulShutdown:
    def __init__(self):
        self.shutdown_requested = False
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, sig, frame):
        logger.info("Shutdown signal received")
        self.shutdown_requested = True

    def cleanup(self, position_manager, mt5_connector):
        logger.info("Performing cleanup...")
        if position_manager:
            position_manager.save_trade_journal()
        if mt5_connector:
            mt5_connector.shutdown()

# ================== Main Function ==================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["live", "backtest"], default="live")
    parser.add_argument("--einstein", action="store_true", help="Enable Einstein ML")
    parser.add_argument("--news-file", help="Path to news file")
    args = parser.parse_args()

    config = BASE_CONFIG.copy()
    apply_env_overrides(config)
    logger = setup_logger(config)

    logger.info("=== MT5 QUANT STARSHIP V4.1-BUGFIX â€“ 12 STRATEGIJA + EDGE READY ===")
    logger.info(f"Mode: {args.mode}")
    logger.info(f"Einstein ML: {args.einstein}")

    mt5_connector = MT5Connector()
    if not mt5_connector.initialize():
        logger.error("MT5 konekcija neuspeĹˇna!")
        return

    position_manager = None
    shutdown_handler = None

    try:
        news_manager = NewsManager(config, args.news_file) if config["news"]["enabled"] and args.news_file else None
        data_feed = DataFeed(mt5_connector, config)
        data_feed.bootstrap()
        indicator_engine = IndicatorEngine(config)
        strategy_engine = SimpleStrategyEngine(config, indicator_engine)
        position_manager = SimplePositionManager(config, mt5_connector)
        risk_manager = SimpleRiskManager(config)
        ml_manager = MLManager(config) if args.einstein else None
        model_saver = ModelSaveManager(6)
        shutdown_handler = GracefulShutdown()

        logger.info("Pokretanje glavne petlje...")
        cycle_count = 0

        MAX_RUNTIME_HOURS = 24  # Maksimalno vrijeme rada
        start_time = time.time()

        while True:
            if shutdown_handler.shutdown_requested:
                logger.info("[MAIN] Shutdown signal received, exiting loop")
                break
    
            # Provjeri timeout
            if (time.time() - start_time) > (MAX_RUNTIME_HOURS * 3600):
                logger.info(f"[MAIN] Max runtime of {MAX_RUNTIME_HOURS} hours reached, stopping")
                break
        
            cycle_start = time.time()
            cycle_count += 1

            bars_dict = data_feed.update_all()
            if not bars_dict:
                logger.warning("Nema podataka, preskaÄŤem ciklus")
                time.sleep(config["general"]["poll_interval_seconds"])
                continue

            indicator_engine.update(bars_dict)
            position_manager.update_positions()

            account_info = mt5_connector.account_info()
            if not account_info:
                logger.warning("Ne mogu da dobijem account info")
                time.sleep(config["general"]["poll_interval_seconds"])
                continue

            can_trade, risk_reason = risk_manager.can_trade(account_info)
            if not can_trade:
                logger.warning(f"Risk limit: {risk_reason}")
                time.sleep(config["general"]["poll_interval_seconds"])
                continue

            current_prices = {}
            for symbol in config["general"]["symbols"]:
                df = bars_dict.get((symbol, "M15"))
                if df is not None and not df.empty:
                    current_prices[symbol] = df['close'].iloc[-1]

            position_manager.smart_breakeven(current_prices, indicator_engine)
            position_manager.check_trailing_stop(current_prices, indicator_engine)
            if config["risk"]["partial_scale"]["enabled"]:
                position_manager.check_partial_scale(current_prices)

            all_signals = []
            for symbol in config["general"]["symbols"]:
                df = bars_dict.get((symbol, "M15"))
                if df is not None and not df.empty:
                    if news_manager:
                        in_blackout, news_event = check_news_blackout(news_manager, symbol)
                        if in_blackout:
                            continue
                    signals = strategy_engine.generate_signals(symbol, bars_dict, ml_manager, mt5_connector)
                    all_signals.extend(signals)

            all_signals.sort(key=lambda s: s.get("final_weight", 0), reverse=True)
            max_signals = min(config["strategies"]["max_signals_per_cycle"], len(all_signals))
            all_signals = all_signals[:max_signals]

            for signal in all_signals:
                spread = mt5_connector.symbol_spread_points(signal["symbol"])
                if spread and spread > config["deal_filters"]["max_spread_points"]:
                    continue
                current_data = bars_dict.get((signal["symbol"], "M15"))
                result = position_manager.open_position(signal, account_info.balance, current_data)
                if result:
                    logger.info(f"[SIGNAL] Processed {signal['strategy']} for {signal['symbol']} confidence={signal.get('confidence', 0.5):.2f}")

            if ml_manager:
                for trade in position_manager.trade_journal:
                    if trade["status"] == "closed":
                        inds = {f: indicator_engine.get_last(trade["symbol"], "M15", f) or 0 for f in config["ml"]["features"]}
                        outcome = 1 if trade["profit"] > 0 else 0
                        ml_manager.collect_sample(trade["symbol"], inds, outcome)

            if ml_manager and cycle_count % 25 == 0:
                ml_manager.train()
                ml_manager.periodic_save()

            if cycle_count % 10 == 0:
                position_manager.save_trade_journal()

            if cycle_count % 50 == 0:
                strategy_engine.update_strategy_weights()

            if cycle_count % 6 == 0:
                open_positions = len(position_manager.positions)
                daily_pnl = position_manager.daily_pnl
                avg_conf = np.mean([s.get('confidence', 0.5) for s in all_signals]) if all_signals else 0
                breakeven_count = len(position_manager.breakeven_triggered)
                total_exposure = position_manager.get_total_portfolio_exposure()
                perf = position_manager.get_daily_performance_summary()
                ml_info = f" | ML: {'ON' if ml_manager else 'OFF'}"
                logger.info(f"[STATUS] Ciklus {cycle_count} | Pozicije: {open_positions} | Balance: {account_info.balance:.2f} | Equity: {account_info.equity:.2f} | Daily PnL: {daily_pnl:.2f} | Signali: {len(all_signals)} | Avg Conf: {avg_conf:.2f} | Breakeven: {breakeven_count} | Exposure: {total_exposure:.2f} | Day Trades: {perf['trades']} | Win Rate: {perf['win_rate']:.1f}%{ml_info}")

            if cycle_count % 360 == 0:
                logger.info("=== HOURLY PERFORMANCE REPORT ===")
                perf = position_manager.get_daily_performance_summary()
                risk_pct = (position_manager.daily_pnl / account_info.balance) * 100 if account_info.balance > 0 else 0
                logger.info(f"Daily Trades: {perf['trades']} | Total P&L: {perf['profit']:.2f} | Win Rate: {perf['win_rate']:.1f}% | Avg P&L: {perf['avg_profit']:.2f} | Risk: {risk_pct:.2f}% | Exposure: {position_manager.get_total_portfolio_exposure():.2f} lots")
                if ml_manager:
                    logger.info(f"ML Samples: {len(ml_manager.X)} | Model: {'Trained' if ml_manager.model else 'Not Trained'}")

            cycle_time = time.time() - cycle_start
            sleep_time = max(0, config["general"]["poll_interval_seconds"] - cycle_time)
            time.sleep(sleep_time)

    except KeyboardInterrupt:
        logger.info("Prekidanje rada (Ctrl+C)")
        shutdown_handler.shutdown_requested = True
    except Exception as e:
        logger.error(f"[MAIN] GreĹˇka u glavnoj petlji: {e}")
        logger.error(f"[MAIN] Traceback: {traceback.format_exc()}")
        time.sleep(5)
    finally:
        logger.info("=== STARTING SHUTDOWN PROCEDURE ===")
        try:
            if position_manager:
                open_pos = len(position_manager.positions)
                daily_pnl = position_manager.daily_pnl
                perf = position_manager.get_daily_performance_summary()
                logger.info(f"FINAL STATUS: Open Positions: {open_pos} | Daily P&L: {daily_pnl:.2f} | Day Trades: {perf['trades']} | Win Rate: {perf['win_rate']:.1f}%")
                position_manager.save_trade_journal()
                logger.info("Trade journal saved")
                if position_manager.positions:
                    logger.info("OPEN POSITIONS:")
                    for ticket, pos in position_manager.positions.items():
                        logger.info(f"  - {pos['symbol']} {pos['direction']} {pos['volume']} @ {pos['open_price']:.5f} | P&L: {pos['profit']:.2f}")
            if ml_manager:
                ml_manager._save_model()
                logger.info(f"ML model saved with {len(ml_manager.X)} samples")
            acc_info = mt5_connector.account_info()
            if acc_info:
                logger.info(f"ACCOUNT STATUS: Balance: {acc_info.balance:.2f} | Equity: {acc_info.equity:.2f} | Margin: {acc_info.margin:.2f} | Free Margin: {acc_info.margin_free:.2f}")
        except Exception as e:
            logger.error(f"[SHUTDOWN] GreĹˇka tokom shutdown-a: {e}")
        if shutdown_handler:
            shutdown_handler.cleanup(position_manager, mt5_connector)
        logger.info("=== MT5 QUANT STARSHIP V4.1-BUGFIX SUCCESSFULLY STOPPED ===")
        logger.info(f"Session ended at: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC")
        if position_manager:
            perf = position_manager.get_daily_performance_summary()
            if perf['trades'] > 0:
                logger.info("=== SESSION PERFORMANCE SUMMARY ===")
                logger.info(f"Total Trades: {perf['trades']} | Total P&L: {perf['profit']:.2f} | Win Rate: {perf['win_rate']:.1f}% | Avg P&L per Trade: {perf['avg_profit']:.2f}")
                logger.info("==========================================")

if __name__ == "__main__":
    main()


