""" Tool_Finance - Diagnostic fondamental, CapEx et valorisation DCF.

    Architecture modulaire :
      - fonctions de récupération et de normalisation des données financières
      - analyse historique des investissements et des flux de trésorerie
      - diagnostic indicatif du profil CapEx
      - valorisation DCF indépendante
      - rapport Matplotlib réutilisable dans TradingInPython ou en standalone.

    Important :
      - les montants CapEx sont normalisés en valeurs positives pour l'affichage
      - ils sont soustraits dans les calculs de FCF
      - Maintenance CapEx ~= amortissements et Growth CapEx ~= max(CapEx - D&A, 0)
        sont des proxys analytiques, pas des données publiées par l'entreprise
      - les règles de diagnostic sont indicatives et doivent être calibrées par secteur.
"""

import math
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

run_standalone = (__name__ == "__main__")

if run_standalone:
    import sys
    from pathlib import Path

    script_dir = Path(__file__).resolve().parent
    base_dir = script_dir.parent
    if str(base_dir) not in sys.path:
        sys.path.append(str(base_dir))
    from user_scripts.api import UserScriptAPI

import settings.default as settings
from user_scripts.api import api
from styles.watermark import Watermark

# ------------------------------------------------------------------------------
# Paramétrage général
# ------------------------------------------------------------------------------

FORECAST_YEARS = 5
TERMINAL_GROWTH_RATE = 0.02
DEFAULT_GROWTH_RATE = 0.05
MAX_GROWTH_RATE = 0.15
MIN_GROWTH_RATE = -0.10
DEFAULT_TAX_RATE = 0.25
DEFAULT_COST_OF_EQUITY = 0.08
DEFAULT_COST_OF_DEBT = 0.04

# Seuils du diagnostic CapEx : valeurs indicatives à ajuster selon le secteur.
GROWTH_REVENUE_THRESHOLD = 0.05
HIGH_CAPEX_REVENUE_THRESHOLD = 0.05
UNDERINVESTMENT_CAPEX_DA_THRESHOLD = 0.75
CAPEX_CFO_PRESSURE_THRESHOLD = 0.80

HISTORY_YEARS_DISPLAY = 5

_THEME = {
    True: {  # DARK
        "BG": "#0F1117",
        "PANEL": "#16191F",
        "PANEL_ALT": "#1F232B",
        "BORDER": "#303744",
        "TEXT": "#F4F7FB",
        "MUTED": "#858E9E",
        "GREEN": "#00E676",
        "RED": "#FF4D67",
        "ORANGE": "#FFB020",
        "BLUE": "#4DA3FF",
        "HEADER": "#195BBE",
        "HEADER_TEXT": "#DCE8FF",
    },
    False: {  # LIGHT
        "BG": "#FFFFFF",
        "PANEL": "#FAFAFA",
        "PANEL_ALT": "#F3F3F3",
        "BORDER": "#C8CDD5",
        "TEXT": "#343A46",
        "MUTED": "#858E9E",
        "GREEN": "#26B6A3",
        "RED": "#D83C49",
        "ORANGE": "#D98A00",
        "BLUE": "#3578C8",
        "HEADER": "#AEC8FF",
        "HEADER_TEXT": "#414D66",
    },
}

# ------------------------------------------------------------------------------
# Utilitaires de données financières
# ------------------------------------------------------------------------------

def _normalize_label(value: object) -> str:
    """Normalise un libellé de ligne pour tolérer les variantes Yahoo Finance."""
    return "".join(character.lower() for character in str(value) if character.isalnum())


def _statement_series(
    statement: pd.DataFrame,
    candidates: tuple[str, ...] | list[str],
    absolute: bool = False,
) -> pd.Series:
    """Récupère une ligne d'un état financier sans dépendre de sa casse exacte."""
    if statement is None or statement.empty:
        return pd.Series(dtype=float)

    rows = {_normalize_label(index): index for index in statement.index}
    selected = None
    for candidate in candidates:
        key = _normalize_label(candidate)
        if key in rows:
            selected = rows[key]
            break

    if selected is None:
        return pd.Series(dtype=float)

    values = statement.loc[selected]
    if isinstance(values, pd.DataFrame):
        values = values.iloc[0]

    values = pd.to_numeric(values, errors="coerce")
    try:
        dates = pd.to_datetime(values.index, errors="coerce")
        values.index = dates
        values = values.loc[~values.index.isna()]
    except (TypeError, ValueError):
        pass

    values = values[~values.index.duplicated(keep="last")].sort_index()
    if absolute:
        values = values.abs()
    return values.astype(float)


def _last_value(series: pd.Series, default: float = 0.0) -> float:
    """Dernière valeur disponible d'une série chronologique."""
    if series is None or series.empty:
        return float(default)
    clean = pd.to_numeric(series, errors="coerce").dropna()
    return float(clean.iloc[-1]) if not clean.empty else float(default)


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Division alignée les dénominateurs nuls ou négatifs donnent NaN."""
    aligned_num, aligned_den = numerator.align(denominator, join="outer")
    aligned_den = aligned_den.where(aligned_den > 0)
    return aligned_num / aligned_den


def _format_period(period: object) -> str:
    try:
        return pd.Timestamp(period).strftime("%Y")
    except (TypeError, ValueError):
        return str(period)

# -----------------------------------------------------------------------------

def _estimate_tax_rate(financials: pd.DataFrame, override: float | None = None) -> tuple[float, str]:
    """Estime le taux d'impôt effectif récent ou utilise le taux par défaut."""
    if override is not None:
        value = float(override)
        if not 0 <= value < 1:
            raise ValueError("tax_rate doit être compris entre 0 et 1.")
        return value, "paramètre utilisateur"

    tax = _statement_series(financials, ("Tax Provision", "Income Tax Expense"), absolute=True)
    pretax = _statement_series(financials, ("Pretax Income", "Income Before Tax"), absolute=True)
    if not tax.empty and not pretax.empty:
        ratio = _safe_ratio(tax, pretax).dropna()
        ratio = ratio[(ratio >= 0) & (ratio <= 0.50)]
        if not ratio.empty:
            return float(ratio.iloc[-1]), "taux effectif récent estimé"

    return DEFAULT_TAX_RATE, "taux forfaitaire par défaut"

# -----------------------------------------------------------------------------

def _get_info(stock: yfinance.Ticker) -> dict:
    """Récupère les métadonnées sans faire échouer toute l'analyse."""
    try:
        info = stock.get_info()
        return info if isinstance(info, dict) else {}
    except Exception:
        try:
            info = stock.info
            return info if isinstance(info, dict) else {}
        except Exception:
            return {}

# -----------------------------------------------------------------------------

def fetch_company_data(ticker: str) -> dict:
    """Récupère les états financiers, le bilan et les métadonnées du titre."""
    stock = yfinance.Ticker(ticker)

    try:
        financials = stock.financials.copy()
    except Exception:
        financials = pd.DataFrame()
    try:
        cashflow = stock.cashflow.copy()
    except Exception:
        cashflow = pd.DataFrame()
    try:
        balance = stock.balance_sheet.copy()
    except Exception:
        balance = pd.DataFrame()

    info = _get_info(stock)

    try:
        history = stock.history(period="5d", auto_adjust=False)
        close = pd.to_numeric(history.get("Close", pd.Series(dtype=float)), errors="coerce").dropna()
        current_price = float(close.iloc[-1]) if not close.empty else 0.0
    except Exception:
        current_price = 0.0

    if current_price <= 0:
        current_price = float(info.get("currentPrice") or info.get("regularMarketPrice") or 0.0)

    name = info.get("shortName") or info.get("longName") or ticker
    shares = float(info.get("sharesOutstanding") or 0.0)
    market_cap = float(info.get("marketCap") or 0.0)
    currency = str(info.get("currency") or "")

    if shares <= 0 and market_cap > 0 and current_price > 0:
        shares = market_cap / current_price

    if financials.empty and cashflow.empty and balance.empty:
        raise ValueError("Aucun état financier exploitable n'est disponible pour ce ticker.")

    return {
        "ticker_obj": stock,
        "ticker": ticker,
        "name": name,
        "currency": currency,
        "financials": financials,
        "cashflow": cashflow,
        "balance": balance,
        "info": info,
        "current_price": current_price,
        "shares_outstanding": shares,
        "market_cap": market_cap,
    }

# ------------------------------------------------------------------------------
# Construction de l'historique FCF et CapEx
# ------------------------------------------------------------------------------

def build_historical_financials(
    financials: pd.DataFrame,
    cashflow: pd.DataFrame,
    balance: pd.DataFrame,
    tax_rate: float,
) -> tuple[pd.DataFrame, str, list[str]]:
    """Construit un historique annuel homogène et calcule le FCF utilisé par le DCF.

    Priorité au FCFF reconstitué : EBIT après impôt + D&A - CapEx - variation du BFR.
    Si les postes nécessaires ne sont pas disponibles, repli sur CFO - CapEx, puis
    sur le FCF publié par Yahoo Finance.
    """
    warnings: list[str] = []

    revenue = _statement_series(financials, ("Total Revenue", "Operating Revenue"))
    ebit = _statement_series(financials, ("EBIT", "Operating Income"))
    capex = _statement_series(cashflow, ("Capital Expenditure", "Capital Expenditures"), absolute=True)
    depreciation = _statement_series(
        cashflow,
        ("Depreciation And Amortization", "Depreciation", "Depreciation Depletion And Amortization"),
        absolute=True,
    )
    operating_cash_flow = _statement_series(
        cashflow,
        ("Operating Cash Flow", "Total Cash From Operating Activities", "Cash Flow From Continuing Operating Activities"),
    )
    reported_fcf = _statement_series(cashflow, ("Free Cash Flow", "Free Cash Flow From Continuing Operations"))

    current_assets = _statement_series(balance, ("Total Current Assets",))
    current_liabilities = _statement_series(balance, ("Total Current Liabilities",))

    working_capital = pd.Series(dtype=float)
    delta_wc = pd.Series(dtype=float)
    if not current_assets.empty and not current_liabilities.empty:
        working_capital = current_assets.subtract(current_liabilities, fill_value=np.nan).dropna().sort_index()
        if not working_capital.empty:
            delta_wc = working_capital.diff()
            delta_wc.iloc[0] = 0.0
    else:
        warnings.append("BFR non disponible : sa variation est supposée nulle dans le FCFF reconstitué.")

    series = {
        "Revenue": revenue,
        "EBIT": ebit,
        "Operating Cash Flow": operating_cash_flow,
        "CapEx": capex,
        "D&A": depreciation,
        "Reported FCF": reported_fcf,
        "Working Capital": working_capital,
        "Change in Working Capital": delta_wc,
    }
    history = pd.concat(series, axis=1).sort_index()
    if history.empty:
        raise ValueError("Impossible de construire un historique financier à partir des données Yahoo Finance.")

    history["CapEx"] = history["CapEx"].abs()
    history["D&A"] = history["D&A"].abs()

    if not ebit.empty and not capex.empty and not depreciation.empty:
        history["FCF DCF"] = (
            history["EBIT"] * (1.0 - tax_rate)
            + history["D&A"]
            - history["CapEx"]
            - history["Change in Working Capital"].fillna(0.0)
        )
        fcf_method = "FCFF reconstitué : EBIT après impôt + D&A - CapEx - variation du BFR"
    elif not operating_cash_flow.empty and not capex.empty:
        history["FCF DCF"] = history["Operating Cash Flow"] - history["CapEx"]
        fcf_method = "FCF simplifié : cash-flow opérationnel - CapEx (proxy, non désendetté)"
        warnings.append("EBIT ou D&A indisponible : le DCF utilise CFO - CapEx, proxy moins adapté au WACC.")
    elif not reported_fcf.empty:
        history["FCF DCF"] = history["Reported FCF"]
        fcf_method = "FCF publié par Yahoo Finance (méthode exacte non vérifiée)"
        warnings.append("FCF publié utilisé faute de postes suffisants pour reconstituer le FCFF.")
    else:
        history["FCF DCF"] = np.nan
        fcf_method = "Indisponible"
        warnings.append("FCF impossible à reconstituer : EBIT, CFO ou FCF publié absent.")

    history = history.replace([np.inf, -np.inf], np.nan)
    history = history.loc[~history.index.duplicated(keep="last")].sort_index()
    return history, fcf_method, warnings

# -----------------------------------------------------------------------------

def calculate_capex_metrics(history: pd.DataFrame) -> pd.DataFrame:
    """Calcule les ratios d'intensité et de financement des investissements."""
    metrics = history.copy()

    metrics["CapEx / Revenue"] = _safe_ratio(metrics["CapEx"], metrics["Revenue"])
    metrics["CapEx / D&A"] = _safe_ratio(metrics["CapEx"], metrics["D&A"])
    metrics["CapEx / Operating Cash Flow"] = _safe_ratio(
        metrics["CapEx"], metrics["Operating Cash Flow"]
    )

    # Estimation pédagogique uniquement : D&A est utilisé comme proxy de maintenance.
    # Si D&A manque, les deux proxys restent NaN au lieu de classer tout le CapEx
    # comme investissement de croissance.
    metrics["Maintenance CapEx proxy"] = np.minimum(metrics["CapEx"], metrics["D&A"])
    metrics["Growth CapEx proxy"] = (
        metrics["CapEx"] - metrics["Maintenance CapEx proxy"]
    ).clip(lower=0.0)

    return metrics

# ------------------------------------------------------------------------------
# Diagnostic du profil d'investissement
# ------------------------------------------------------------------------------

def _cagr(series: pd.Series) -> float | None:
    """CAGR entre première et dernière valeur positive, selon le nombre d'années écoulées."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    clean = clean[clean > 0]
    if len(clean) < 2:
        return None
    start_date = pd.Timestamp(clean.index[0])
    end_date = pd.Timestamp(clean.index[-1])
    years = max((end_date - start_date).days / 365.25, 0.0)
    if years <= 0:
        years = float(len(clean) - 1)
    if years <= 0:
        return None
    return float((clean.iloc[-1] / clean.iloc[0]) ** (1.0 / years) - 1.0)

# -----------------------------------------------------------------------------

def diagnose_capex_profile(metrics: pd.DataFrame, total_debt: float = 0.0, market_cap: float = 0.0) -> dict:
    """Attribue un profil indicatif à partir des trois derniers exercices disponibles."""
    data = metrics.dropna(subset=["CapEx"], how="all").tail(3)
    if data.empty:
        return {
            "profile": "DONNÉES INSUFFISANTES",
            "description": "Les données CapEx ne permettent pas d'établir un diagnostic.",
            "signals": [],
            "revenue_cagr": None,
            "fcf_cagr": None,
        }

    latest = data.iloc[-1]
    revenue_cagr = _cagr(metrics["Revenue"])
    fcf_cagr = _cagr(metrics["FCF DCF"])

    capex_revenue = float(latest["CapEx / Revenue"]) if pd.notna(latest["CapEx / Revenue"]) else None
    capex_da = float(latest["CapEx / D&A"]) if pd.notna(latest["CapEx / D&A"]) else None
    capex_cfo = (
        float(latest["CapEx / Operating Cash Flow"])
        if pd.notna(latest["CapEx / Operating Cash Flow"])
        else None
    )
    latest_fcf = float(latest["FCF DCF"]) if pd.notna(latest["FCF DCF"]) else None
    latest_cfo = float(latest["Operating Cash Flow"]) if pd.notna(latest["Operating Cash Flow"]) else None

    recent_underinvestment = False
    last_two = data.tail(2)
    if len(last_two) == 2 and last_two["CapEx / D&A"].notna().all():
        recent_underinvestment = bool((last_two["CapEx / D&A"] < UNDERINVESTMENT_CAPEX_DA_THRESHOLD).all())

    debt_to_capital = None
    if total_debt >= 0 and market_cap > 0:
        debt_to_capital = total_debt / (total_debt + market_cap) if total_debt + market_cap > 0 else None

    signals: list[str] = []
    financial_pressure = (
        (latest_fcf is not None and latest_fcf <= 0)
        or (latest_cfo is not None and latest_cfo <= 0)
        or (capex_cfo is not None and capex_cfo >= 1.0)
        or (
            capex_cfo is not None
            and capex_cfo >= CAPEX_CFO_PRESSURE_THRESHOLD
            and debt_to_capital is not None
            and debt_to_capital >= 0.35
        )
    )

    growth_profile = (
        revenue_cagr is not None
        and revenue_cagr >= GROWTH_REVENUE_THRESHOLD
        and capex_revenue is not None
        and capex_revenue >= HIGH_CAPEX_REVENUE_THRESHOLD
        and latest_fcf is not None
        and latest_fcf > 0
        and (fcf_cagr is None or fcf_cagr >= 0)
    )

    if financial_pressure:
        profile = "PRESSION SUR LA TRÉSORERIE"
        description = (
            "Les investissements absorbent une part élevée des ressources disponibles, "
            "ou le cash-flow/FCF est négatif. Vérifier le financement, la dette et le rendement des projets."
        )
        if latest_fcf is not None and latest_fcf <= 0:
            signals.append("FCF DCF nul ou négatif sur le dernier exercice")
        if capex_cfo is not None and capex_cfo >= CAPEX_CFO_PRESSURE_THRESHOLD:
            signals.append(f"CapEx / cash-flow opérationnel élevé ({capex_cfo:.0%})")
        if debt_to_capital is not None and debt_to_capital >= 0.35:
            signals.append(f"Dette / capitalisation : {debt_to_capital:.0%}")
    elif growth_profile:
        profile = "INVESTISSEMENTS DE CROISSANCE"
        description = (
            "Le chiffre d'affaires progresse et l'effort d'investissement est significatif. "
            "Le FCF reste positif : les investissements peuvent soutenir l'expansion, à confirmer dans le temps."
        )
        signals.append(f"Croissance annualisée du chiffre d'affaires : {revenue_cagr:.1%}")
        signals.append(f"CapEx / chiffre d'affaires : {capex_revenue:.1%}")
        if fcf_cagr is not None:
            signals.append(f"Croissance annualisée du FCF : {fcf_cagr:.1%}")
    elif recent_underinvestment:
        profile = "SOUS-INVESTISSEMENT POTENTIEL"
        description = (
            "Le CapEx reste inférieur aux amortissements sur plusieurs exercices. "
            "Cela peut signaler un renouvellement insuffisant, mais aussi refléter un modèle moins capitalistique."
        )
        signals.append(
            f"CapEx / D&A inférieur à {UNDERINVESTMENT_CAPEX_DA_THRESHOLD:.0%} sur les deux derniers exercices"
        )
        signals.append("Comparer avec l'âge des actifs, les capacités et les concurrents du secteur")
    else:
        profile = "MATURITÉ / INVESTISSEMENTS DE MAINTIEN"
        description = (
            "Les données ne montrent pas simultanément une forte expansion et une pression financière. "
            "Les investissements semblent plutôt accompagner le maintien ou l'évolution de l'activité."
        )
        if capex_da is not None:
            signals.append(f"CapEx / D&A : {capex_da:.1%}")
        if capex_revenue is not None:
            signals.append(f"CapEx / chiffre d'affaires : {capex_revenue:.1%}")
        if revenue_cagr is not None:
            signals.append(f"Croissance annualisée du chiffre d'affaires : {revenue_cagr:.1%}")

    return {
        "profile": profile,
        "description": description,
        "signals": signals,
        "revenue_cagr": revenue_cagr,
        "fcf_cagr": fcf_cagr,
        "capex_revenue": capex_revenue,
        "capex_da": capex_da,
        "capex_cfo": capex_cfo,
        "latest_fcf": latest_fcf,
        "debt_to_capital": debt_to_capital,
    }

def analyze_capex(
    history: pd.DataFrame,
    total_debt: float = 0.0,
    market_cap: float = 0.0,
) -> tuple[pd.DataFrame, dict]:
    """Module autonome d'analyse CapEx : ratios historiques et diagnostic de profil."""
    metrics = calculate_capex_metrics(history)
    profile = diagnose_capex_profile(metrics, total_debt=total_debt, market_cap=market_cap)
    return metrics, profile

# ------------------------------------------------------------------------------
# Valorisation DCF
# ------------------------------------------------------------------------------

def calculate_wacc(
    info: dict,
    balance: pd.DataFrame,
    tax_rate: float,
    cost_of_equity: float = DEFAULT_COST_OF_EQUITY,
    cost_of_debt: float = DEFAULT_COST_OF_DEBT,
) -> dict:
    """Calcule un WACC simplifié avec poids de marché lorsque disponibles."""
    market_cap = float(info.get("marketCap") or 0.0)
    debt_series = _statement_series(
        balance,
        ("Total Debt", "Long Term Debt", "Long Term Debt And Capital Lease Obligation"),
        absolute=True,
    )
    total_debt = _last_value(debt_series, 0.0)

    if market_cap <= 0:
        book_equity = _statement_series(balance, ("Stockholders Equity", "Total Stockholder Equity"))
        market_cap = max(_last_value(book_equity, 0.0), 0.0)

    total_capital = market_cap + total_debt
    if total_capital <= 0:
        wacc = cost_of_equity
        equity_weight = 1.0
        debt_weight = 0.0
        method = "coût des capitaux propres utilisé faute de capitalisation/dette"
    else:
        equity_weight = market_cap / total_capital
        debt_weight = total_debt / total_capital
        wacc = (
            equity_weight * cost_of_equity
            + debt_weight * cost_of_debt * (1.0 - tax_rate)
        )
        method = "pondération capitalisation boursière / dette"

    return {
        "wacc": float(wacc),
        "cost_of_equity": float(cost_of_equity),
        "cost_of_debt": float(cost_of_debt),
        "equity_weight": float(equity_weight),
        "debt_weight": float(debt_weight),
        "total_debt": float(total_debt),
        "market_cap_for_weights": float(market_cap),
        "method": method,
    }

# -----------------------------------------------------------------------------

def calculate_dcf_valuation(
    history: pd.DataFrame,
    info: dict,
    balance: pd.DataFrame,
    shares_outstanding: float,
    current_price: float,
    tax_rate: float,
    forecast_years: int = FORECAST_YEARS,
    terminal_growth_rate: float = TERMINAL_GROWTH_RATE,
    growth_rate_override: float | None = None,
) -> dict:
    """Calcule la valeur d'entreprise et la juste valeur par action."""
    fcf_series = pd.to_numeric(history.get("FCF DCF", pd.Series(dtype=float)), errors="coerce").dropna()
    if fcf_series.empty:
        return {"valid": False, "reason": "Aucun FCF exploitable pour le DCF."}

    last_fcf = float(fcf_series.iloc[-1])
    if last_fcf <= 0:
        return {
            "valid": False,
            "reason": "Le dernier FCF est nul ou négatif : une projection DCF perpétuelle serait peu pertinente.",
            "last_fcf": last_fcf,
        }

    if growth_rate_override is not None:
        growth_rate = float(growth_rate_override)
        if not MIN_GROWTH_RATE <= growth_rate <= MAX_GROWTH_RATE:
            return {
                "valid": False,
                "reason": f"Le taux de croissance doit être compris entre {MIN_GROWTH_RATE:.0%} et {MAX_GROWTH_RATE:.0%}.",
            }
        growth_method = "paramètre utilisateur"
    else:
        historical_growth = _cagr(fcf_series)
        if historical_growth is None:
            growth_rate = DEFAULT_GROWTH_RATE
            growth_method = "taux par défaut : historique positif insuffisant"
        else:
            growth_rate = min(max(historical_growth, MIN_GROWTH_RATE), MAX_GROWTH_RATE)
            growth_method = "CAGR historique des FCF positifs, plafonné"

    wacc_data = calculate_wacc(info, balance, tax_rate)
    wacc = wacc_data["wacc"]
    if wacc <= terminal_growth_rate:
        return {
            "valid": False,
            "reason": (
                f"WACC ({wacc:.2%}) inférieur ou égal au taux terminal "
                f"({terminal_growth_rate:.2%}) : valeur terminale non calculable."
            ),
            "wacc_data": wacc_data,
            "growth_rate": growth_rate,
        }

    projected_fcf = [last_fcf * (1.0 + growth_rate) ** year for year in range(1, forecast_years + 1)]
    terminal_value = projected_fcf[-1] * (1.0 + terminal_growth_rate) / (wacc - terminal_growth_rate)
    discount_factors = [(1.0 + wacc) ** (-year) for year in range(1, forecast_years + 1)]
    pv_fcf = float(sum(value * factor for value, factor in zip(projected_fcf, discount_factors)))
    pv_terminal = float(terminal_value * discount_factors[-1])
    enterprise_value = pv_fcf + pv_terminal

    cash_series = _statement_series(
        balance,
        ("Cash And Cash Equivalents", "Cash", "Cash Cash Equivalents And Short Term Investments"),
        absolute=True,
    )
    cash = _last_value(cash_series, 0.0)
    debt = wacc_data["total_debt"]
    equity_value = enterprise_value + cash - debt
    estimated_price = equity_value / shares_outstanding if shares_outstanding > 0 else 0.0
    upside = (estimated_price / current_price - 1.0) if current_price > 0 else None

    return {
        "valid": True,
        "growth_rate": growth_rate,
        "growth_method": growth_method,
        "wacc": wacc,
        "wacc_data": wacc_data,
        "terminal_growth_rate": terminal_growth_rate,
        "forecast_years": forecast_years,
        "last_fcf": last_fcf,
        "projected_fcf": projected_fcf,
        "terminal_value": float(terminal_value),
        "pv_fcf": pv_fcf,
        "pv_terminal": pv_terminal,
        "enterprise_value": float(enterprise_value),
        "cash": cash,
        "debt": debt,
        "equity_value": float(equity_value),
        "shares_outstanding": float(shares_outstanding),
        "estimated_price_per_share": float(estimated_price),
        "current_market_price": float(current_price),
        "discount_premium": float(upside) if upside is not None else None,
    }

# ------------------------------------------------------------------------------
# Orchestration de l'analyse
# ------------------------------------------------------------------------------

def analyze_company(
    ticker: str,
    tax_rate: float | None = None,
    forecast_years: int = FORECAST_YEARS,
    terminal_growth_rate: float = TERMINAL_GROWTH_RATE,
    growth_rate_override: float | None = None,
) -> dict:
    """Point d'entrée métier : récupération, historique, diagnostic CapEx et DCF."""
    company = fetch_company_data(ticker)
    effective_tax_rate, tax_method = _estimate_tax_rate(company["financials"], tax_rate)

    history, fcf_method, warnings = build_historical_financials(
        company["financials"],
        company["cashflow"],
        company["balance"],
        effective_tax_rate,
    )
    wacc_data = calculate_wacc(company["info"], company["balance"], effective_tax_rate)
    metrics, profile = analyze_capex(
        history,
        total_debt=wacc_data["total_debt"],
        market_cap=company["market_cap"],
    )
    dcf = calculate_dcf_valuation(
        history=history,
        info=company["info"],
        balance=company["balance"],
        shares_outstanding=company["shares_outstanding"],
        current_price=company["current_price"],
        tax_rate=effective_tax_rate,
        forecast_years=forecast_years,
        terminal_growth_rate=terminal_growth_rate,
        growth_rate_override=growth_rate_override,
    )

    if company["current_price"] <= 0:
        warnings.append("Cours actuel indisponible : l'upside par action ne peut pas être calculé correctement.")
    if company["shares_outstanding"] <= 0:
        warnings.append("Nombre d'actions indisponible : la juste valeur par action ne peut pas être calculée.")
    if not metrics["CapEx"].notna().any():
        warnings.append("CapEx indisponible : le diagnostic des investissements est limité.")

    return {
        **{key: company[key] for key in (
            "ticker", "name", "currency", "current_price", "shares_outstanding", "market_cap"
        )},
        "date": datetime.now().strftime("%Y-%m-%d"),
        "tax_rate": effective_tax_rate,
        "tax_method": tax_method,
        "history": history,
        "metrics": metrics,
        "fcf_method": fcf_method,
        "capex_profile": profile,
        "dcf": dcf,
        "warnings": warnings,
    }

# ------------------------------------------------------------------------------
# Restitution console
# ------------------------------------------------------------------------------

def _money_m(value: object, currency: str = "") -> str:
    try:
        if pd.isna(value):
            return "—"
        suffix = f" {currency}" if currency else ""
        return f"{float(value) / 1e6:,.1f} M{suffix}".replace(",", " ")
    except (TypeError, ValueError):
        return "—"

# -----------------------------------------------------------------------------

def print_analysis_summary(result: dict) -> None:
    """Affiche une synthèse lisible dans la console."""
    currency = result.get("currency", "")
    metrics = result["metrics"]
    profile = result["capex_profile"]
    dcf = result["dcf"]

    separator = "-" * 88
    print("\n" + separator)
    print(f"DIAGNOSTIC FONDAMENTAL - {result['name']} ({result['ticker']})")
    print(f"Date : {result['date']} | Devise : {currency or 'non renseignée'}")
    print(separator)
    print(f"Cours actuel : {result['current_price']:.2f} {currency}".rstrip())
    print(f"Taux d'impôt utilisé : {result['tax_rate']:.2%} ({result['tax_method']})")
    print(f"Méthode FCF : {result['fcf_method']}")

    print("\n--- ANALYSE CAPEX ---")
    print(f"Profil : {profile['profile']}")
    print(profile["description"])
    for signal in profile.get("signals", []):
        print(f"  • {signal}")

    display = metrics.tail(HISTORY_YEARS_DISPLAY)
    if not display.empty:
        print("\nHistorique des investissements (montants en millions) :")
        for period, row in display.iterrows():
            print(
                f"{_format_period(period)} | CA {_money_m(row.get('Revenue'), currency):>16} "
                f"| CapEx {_money_m(row.get('CapEx'), currency):>16} "
                f"| D&A {_money_m(row.get('D&A'), currency):>16} "
                f"| FCF {_money_m(row.get('FCF DCF'), currency):>16}"
            )
            capex_revenue = row.get("CapEx / Revenue")
            capex_da = row.get("CapEx / D&A")
            capex_cfo = row.get("CapEx / Operating Cash Flow")
            print(
                f"     Ratios : CapEx/CA {capex_revenue:.1%}" if pd.notna(capex_revenue) else "     Ratios : CapEx/CA —",
                end="",
            )
            print(
                f" | CapEx/D&A {capex_da:.1%}" if pd.notna(capex_da) else " | CapEx/D&A —",
                end="",
            )
            print(
                f" | CapEx/CFO {capex_cfo:.1%}" if pd.notna(capex_cfo) else " | CapEx/CFO —"
            )

    print("\n--- VALORISATION DCF ---")
    if not dcf.get("valid"):
        print(f"DCF non calculé : {dcf.get('reason', 'raison inconnue')}")
    else:
        print(f"Croissance FCF : {dcf['growth_rate']:.2%} ({dcf['growth_method']})")
        print(f"WACC : {dcf['wacc']:.2%} | Croissance terminale : {dcf['terminal_growth_rate']:.2%}")
        for year, value in enumerate(dcf["projected_fcf"], start=1):
            print(f"Année {year} : {_money_m(value, currency)}")
        print(f"Valeur d'entreprise : {_money_m(dcf['enterprise_value'], currency)}")
        print(f"Valeur des capitaux propres : {_money_m(dcf['equity_value'], currency)}")
        print(f"Juste valeur estimée : {dcf['estimated_price_per_share']:.2f} {currency}".rstrip())
        print(f"Cours de marché : {dcf['current_market_price']:.2f} {currency}".rstrip())
        if dcf["discount_premium"] is not None:
            label = "potentiel de hausse" if dcf["discount_premium"] >= 0 else "risque de baisse"
            print(f"Écart DCF / marché : {dcf['discount_premium']:+.1%} ({label})")

    if result["warnings"]:
        print("\n--- AVERTISSEMENTS / LIMITES DES DONNÉES ---")
        for warning in result["warnings"]:
            print(f"  ! {warning}")

    print(separator)

# ------------------------------------------------------------------------------
# Rapport Matplotlib
# ------------------------------------------------------------------------------

def show_financial_report(result: dict) -> Figure:
    """Construit un rapport graphique CapEx/FCF, sans tableau historique."""
    from matplotlib.ticker import FuncFormatter

    dark_mode = bool(settings.MODE.dark)
    T = _THEME[dark_mode]

    width_px = 1480
    height_px = 880
    fig = Figure(figsize=(width_px / 100, height_px / 100), dpi=110, facecolor=T["BG"])
    try:
        Watermark.apply(fig)
    except Exception:
        pass

    # Axe principal utilisé pour les panneaux, titres et annotations.
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width_px)
    ax.set_ylim(height_px, 0)
    ax.axis("off")

    def panel(x: float, y: float, w: float, h: float, fill: str | None = None,
              edge: str | None = None) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0,rounding_size=12",
                fc=fill or T["PANEL"],
                ec=edge or T["BORDER"],
                lw=0.9,
                zorder=0,
            )
        )

    def text(x: float, y: float, value: str, size: float = 9,
             color: str | None = None, weight: str = "normal",
             ha: str = "left", va: str = "center") -> None:
        ax.text(x, y, value, fontsize=size, color=color or T["TEXT"],
                fontweight=weight, ha=ha, va=va)

    def fmt_m(value: object) -> str:
        try:
            if pd.isna(value):
                return "—"
            return f"{float(value) / 1e6:,.1f} M".replace(",", " ")
        except (TypeError, ValueError):
            return "—"

    def fmt_pct(value: object) -> str:
        try:
            return f"{float(value):.1%}" if pd.notna(value) else "—"
        except (TypeError, ValueError):
            return "—"

    def plot_axes(x: float, y: float, w: float, h: float,
                  left: float = 54, right: float = 18,
                  top: float = 48, bottom: float = 38):
        """Crée un axe Matplotlib dans un panneau défini en coordonnées pixel."""
        plot_x = x + left
        plot_y = y + top
        plot_w = max(w - left - right, 30)
        plot_h = max(h - top - bottom, 30)
        return fig.add_axes([
            plot_x / width_px,
            1.0 - (plot_y + plot_h) / height_px,
            plot_w / width_px,
            plot_h / height_px,
        ])

    def style_axis(axis, y_grid: bool = True) -> None:
        axis.set_facecolor(T["PANEL"])
        axis.tick_params(axis="both", colors=T["MUTED"], labelsize=7, length=2)
        for spine in axis.spines.values():
            spine.set_color(T["BORDER"])
            spine.set_linewidth(0.65)
        if y_grid:
            axis.grid(axis="y", color=T["BORDER"], alpha=0.55, linewidth=0.55)
        axis.set_axisbelow(True)

    def add_empty_message(axis, message: str = "Données indisponibles pour cet indicateur") -> None:
        axis.text(0.5, 0.5, message, transform=axis.transAxes,
                  ha="center", va="center", color=T["MUTED"], fontsize=8)
        axis.set_xticks([])
        axis.set_yticks([])

    currency = result.get("currency", "")
    unit_label = f"millions {currency}" if currency else "millions"
    metrics = result["metrics"].tail(HISTORY_YEARS_DISPLAY).copy()
    profile = result["capex_profile"]
    dcf = result["dcf"]
    ticker_name = f"{result['name']} ({result['ticker']})"
    labels = [_format_period(period) for period in metrics.index]
    x_values = np.arange(len(metrics))

    def values(key: str) -> np.ndarray:
        if key not in metrics.columns:
            return np.full(len(metrics), np.nan, dtype=float)
        return pd.to_numeric(metrics[key], errors="coerce").to_numpy(dtype=float)

    # ------------------------------------------------------------------
    # En-tête et synthèse
    # ------------------------------------------------------------------
    text(32, 34, "Diagnostic fondamental - CapEx & Free Cash Flow", 17, T["TEXT"], "bold")
    text(32, 62,
         f"{ticker_name}   ·   Analyse du {result['date']}   ·   Devise : {currency or 'N/D'}",
         9, T["MUTED"])

    profile_color = T["RED"] if profile["profile"] == "PRESSION SUR LA TRÉSORERIE" else (
        T["GREEN"] if profile["profile"] == "INVESTISSEMENTS DE CROISSANCE" else T["ORANGE"]
    )
    profile_w = min(390, max(250, 12 + len(profile["profile"]) * 8.0))
    ax.add_patch(FancyBboxPatch((width_px - 32 - profile_w, 22), profile_w, 34,
                                boxstyle="round,pad=0,rounding_size=16",
                                fc=profile_color, ec="none", alpha=0.16))
    text(width_px - 32 - profile_w / 2, 39, profile["profile"],
         9, profile_color, "bold", "center")

    panel(32, 88, width_px - 64, 92)
    text(52, 110, "LECTURE DES INVESTISSEMENTS", 8, T["MUTED"], "bold")
    text(52, 137, profile["description"], 9.2, T["TEXT"])
    signals = profile.get("signals", [])
    signal_text = "   ·   ".join(signals[:3]) if signals else (
        "Pas assez de données pour isoler un signal dominant."
    )
    text(52, 160, signal_text, 8, T["MUTED"])

    kpi_y, kpi_h, gap = 194, 84, 14
    kpi_w = (width_px - 64 - 2 * gap) / 3
    kpis = [
        ("COURS ACTUEL", f"{result['current_price']:.2f} {currency}".rstrip(), T["BLUE"]),
        ("JUSTE VALEUR DCF",
         f"{dcf['estimated_price_per_share']:.2f} {currency}".rstrip()
         if dcf.get("valid") else "Non calculée",
         T["GREEN"] if dcf.get("valid") else T["MUTED"]),
        ("ÉCART DCF / MARCHÉ",
         fmt_pct(dcf.get("discount_premium")) if dcf.get("valid") else "—",
         T["GREEN"] if dcf.get("valid") and dcf.get("discount_premium", 0) >= 0 else T["RED"]),
    ]
    for index, (label, value, color) in enumerate(kpis):
        x = 32 + index * (kpi_w + gap)
        panel(x, kpi_y, kpi_w, kpi_h)
        text(x + 18, kpi_y + 22, label, 8, T["MUTED"], "bold")
        text(x + 18, kpi_y + 55, value, 16, color, "bold")

    # ------------------------------------------------------------------
    # Graphique 1 : CapEx et D&A en montants absolus
    # ------------------------------------------------------------------
    top_y, top_h = 294, 220
    half_gap = 14
    half_w = (width_px - 64 - half_gap) / 2
    left_x = 32
    right_x = left_x + half_w + half_gap

    panel(left_x, top_y, half_w, top_h)
    text(left_x + 18, top_y + 23, "1. INVESTISSEMENTS ET AMORTISSEMENTS", 8.7, T["TEXT"], "bold")
    text(left_x + half_w - 18, top_y + 23, unit_label, 7, T["MUTED"], ha="right")
    chart1 = plot_axes(left_x, top_y, half_w, top_h)
    style_axis(chart1)
    capex = values("CapEx") / 1e6
    da = values("D&A") / 1e6
    plotted1 = False
    bar_width = 0.34
    if np.isfinite(capex).any():
        chart1.bar(x_values - bar_width / 2, capex, width=bar_width,
                   color=T["BLUE"], label="CapEx", zorder=3)
        plotted1 = True
    if np.isfinite(da).any():
        chart1.bar(x_values + bar_width / 2, da, width=bar_width,
                   color=T["ORANGE"], label="D&A", zorder=3)
        plotted1 = True
    if plotted1:
        chart1.set_xticks(x_values, labels)
        chart1.set_ylabel(unit_label, color=T["MUTED"], fontsize=7)
        chart1.legend(loc="upper left", frameon=False, fontsize=7,
                      labelcolor=T["TEXT"], ncol=2)
    else:
        add_empty_message(chart1)

    # ------------------------------------------------------------------
    # Graphique 2 : ratios avec deux échelles clairement distinctes
    # ------------------------------------------------------------------
    panel(right_x, top_y, half_w, top_h)
    text(right_x + 18, top_y + 23, "2. INTENSITÉ DES INVESTISSEMENTS", 8.7, T["TEXT"], "bold")
    text(right_x + half_w - 18, top_y + 23, "% à gauche · multiple à droite", 7, T["MUTED"], ha="right")
    chart2 = plot_axes(right_x, top_y, half_w, top_h, left=55, right=53)
    style_axis(chart2)
    capex_revenue = values("CapEx / Revenue") * 100.0
    capex_da = values("CapEx / D&A")
    plotted2 = False
    line_handles = []
    line_labels = []
    if np.isfinite(capex_revenue).any():
        line, = chart2.plot(x_values, capex_revenue, color=T["BLUE"], marker="o",
                            markersize=4, linewidth=1.8, label="CapEx / CA")
        line_handles.append(line)
        line_labels.append("CapEx / CA")
        plotted2 = True
    if np.isfinite(capex_da).any():
        chart2_right = chart2.twinx()
        chart2_right.set_facecolor("none")
        chart2_right.tick_params(axis="y", colors=T["MUTED"], labelsize=7, length=2)
        chart2_right.spines["right"].set_color(T["BORDER"])
        chart2_right.spines["right"].set_linewidth(0.65)
        chart2_right.spines["top"].set_visible(False)
        chart2_right.spines["left"].set_visible(False)
        line, = chart2_right.plot(x_values, capex_da, color=T["ORANGE"], marker="s",
                                  markersize=3.7, linewidth=1.8, label="CapEx / D&A")
        line_handles.append(line)
        line_labels.append("CapEx / D&A")
        chart2_right.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1f}x"))
        chart2_right.set_ylabel("CapEx / D&A", color=T["ORANGE"], fontsize=7)
        plotted2 = True
    if plotted2:
        chart2.set_xticks(x_values, labels)
        chart2.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}%"))
        chart2.set_ylabel("CapEx / CA", color=T["BLUE"], fontsize=7)
        if line_handles:
            chart2.legend(line_handles, line_labels, loc="upper left", frameon=False,
                          fontsize=7, labelcolor=T["TEXT"], ncol=2)
    else:
        add_empty_message(chart2)

    # ------------------------------------------------------------------
    # Graphique 3 : cash-flow opérationnel, CapEx et FCF DCF
    # ------------------------------------------------------------------
    bottom_y, bottom_h = 530, 260
    chart3_x, chart3_w = 32, 900
    panel(chart3_x, bottom_y, chart3_w, bottom_h)
    text(chart3_x + 18, bottom_y + 23, "3. TRÉSORERIE OPÉRATIONNELLE, CAPEX ET FREE CASH FLOW",
         8.7, T["TEXT"], "bold")
    text(chart3_x + chart3_w - 18, bottom_y + 23, unit_label, 7, T["MUTED"], ha="right")
    chart3 = plot_axes(chart3_x, bottom_y, chart3_w, bottom_h,
                       left=62, right=20, top=49, bottom=42)
    style_axis(chart3)

    cfo = values("Operating Cash Flow") / 1e6
    capex_m = values("CapEx") / 1e6
    fcf = values("FCF DCF") / 1e6
    chart3_series = [
        ("Cash-flow opérationnel", cfo, T["BLUE"]),
        ("CapEx", capex_m, T["ORANGE"]),
        ("FCF utilisé pour le DCF", fcf, T["GREEN"]),
    ]
    available_series = [item for item in chart3_series if np.isfinite(item[1]).any()]
    if available_series:
        group_width = 0.78
        single_width = group_width / len(available_series)
        offsets = (np.arange(len(available_series)) - (len(available_series) - 1) / 2) * single_width
        for offset, (series_label, series_values, color) in zip(offsets, available_series):
            chart3.bar(x_values + offset, series_values, width=single_width * 0.92,
                       color=color, label=series_label, zorder=3)
        chart3.axhline(0, color=T["MUTED"], linewidth=0.7, alpha=0.8)
        chart3.set_xticks(x_values, labels)
        chart3.set_ylabel(unit_label, color=T["MUTED"], fontsize=7)
        chart3.legend(loc="upper left", frameon=False, fontsize=7,
                      labelcolor=T["TEXT"], ncol=3)
    else:
        add_empty_message(chart3)

    # ------------------------------------------------------------------
    # Valorisation DCF à côté du graphique de trésorerie
    # ------------------------------------------------------------------
    dcf_x, dcf_y, dcf_w, dcf_h = 946, bottom_y, width_px - 978, bottom_h
    panel(dcf_x, dcf_y, dcf_w, dcf_h)
    text(dcf_x + 18, dcf_y + 23, "VALORISATION DCF", 8.7, T["TEXT"], "bold")
    if dcf.get("valid"):
        dcf_rows = [
            ("Croissance FCF", fmt_pct(dcf.get("growth_rate"))),
            ("WACC", fmt_pct(dcf.get("wacc"))),
            ("Croissance terminale", fmt_pct(dcf.get("terminal_growth_rate"))),
            ("Valeur terminale actualisée", fmt_m(dcf.get("pv_terminal"))),
            ("Valeur d'entreprise", fmt_m(dcf.get("enterprise_value"))),
            ("Trésorerie", fmt_m(dcf.get("cash"))),
            ("Dette", fmt_m(dcf.get("debt"))),
            ("Valeur des capitaux propres", fmt_m(dcf.get("equity_value"))),
        ]
        for i, (label, value) in enumerate(dcf_rows):
            y = dcf_y + 55 + i * 19
            text(dcf_x + 18, y, label, 7.3, T["MUTED"])
            text(dcf_x + dcf_w - 18, y, value, 7.5, T["TEXT"], "bold", "right")

        forecast = dcf.get("projected_fcf", [])
        if forecast:
            text(dcf_x + 18, dcf_y + dcf_h - 35, "FCF PROJETÉ", 7.2, T["MUTED"], "bold")
            usable_w = dcf_w - 145
            step = usable_w / max(len(forecast), 1)
            for i, value in enumerate(forecast):
                text(dcf_x + 140 + step * (i + 0.5), dcf_y + dcf_h - 35,
                     fmt_m(value), 7.1, T["TEXT"], "bold", "center")
    else:
        reason = str(dcf.get("reason", "Calcul impossible"))
        text(dcf_x + 18, dcf_y + 65, "DCF NON CALCULÉ", 10, T["ORANGE"], "bold")
        wrapped = [reason[i:i + 55] for i in range(0, len(reason), 55)]
        for i, line in enumerate(wrapped[:6]):
            text(dcf_x + 18, dcf_y + 95 + i * 18, line, 7.8, T["TEXT"])

    # Notes méthodologiques : unités et limites des proxys explicites.
    text(32, 814, f"FCF retenu pour le DCF : {result['fcf_method']}", 7.1, T["MUTED"])
    text(32, 833,
         "CapEx est présenté en valeur positive. Maintenance CapEx ≈ D&A et Growth CapEx ≈ max(CapEx - D&A, 0) : proxys indicatifs, non publiés par l'entreprise.",
         7.1, T["MUTED"])
    text(32, 852,
         "Le ratio CapEx / D&A est affiché en multiple (×) sur un axe distinct les montants des graphiques sont exprimés en millions de la devise de cotation.",
         7.1, T["MUTED"])

    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    return fig

# ------------------------------------------------------------------------------
# Affichage standalone / TradingInPython
# ------------------------------------------------------------------------------

def _show_standalone_figure(fig: Figure, title: str) -> None:
    """Ouvre le rapport dans une fenêtre Tkinter avec barres de défilement."""
    import tkinter as tk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    root = tk.Tk()
    root.title(title)

    fig_w_px = int(fig.get_figwidth() * fig.dpi)
    fig_h_px = int(fig.get_figheight() * fig.dpi)
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    win_w = min(fig_w_px + 24, screen_w - 80)
    win_h = min(fig_h_px + 45, screen_h - 100)
    root.geometry(f"{win_w}x{win_h}")

    outer = tk.Frame(root)
    outer.pack(fill="both", expand=True)
    x_scroll = tk.Scrollbar(outer, orient="horizontal")
    x_scroll.pack(side="bottom", fill="x")
    y_scroll = tk.Scrollbar(outer, orient="vertical")
    y_scroll.pack(side="right", fill="y")
    scroll_area = tk.Canvas(
        outer,
        xscrollcommand=x_scroll.set,
        yscrollcommand=y_scroll.set,
        highlightthickness=0,
    )
    scroll_area.pack(side="left", fill="both", expand=True)
    x_scroll.config(command=scroll_area.xview)
    y_scroll.config(command=scroll_area.yview)

    inner = tk.Frame(scroll_area)
    scroll_area.create_window((0, 0), window=inner, anchor="nw")
    canvas = FigureCanvasTkAgg(fig, master=inner)
    canvas.draw()
    canvas.get_tk_widget().pack()

    inner.bind("<Configure>", lambda event: scroll_area.configure(scrollregion=scroll_area.bbox("all")))
    scroll_area.bind_all("<MouseWheel>", lambda event: scroll_area.yview_scroll(int(-1 * (event.delta / 120)), "units"))
    root.mainloop()

# -----------------------------------------------------------------------------

def main() -> None:
    """Point d'entrée compatible avec l'exécution intégrée et autonome."""
    print("--- Analyse fondamentale : DCF + CapEx ---")
    if not api.check_parameters(["ticker"]):
        raise SystemExit(1)

    ticker = api.ticker
    print(f"\nRécupération des données pour {ticker}...")
    try:
        result = analyze_company(ticker)
    except Exception as error:
        print(f"Erreur pendant l'analyse de {ticker} : {error}")
        raise

    print_analysis_summary(result)
    fig = show_financial_report(result)

    if not run_standalone:
        api.show_figure(fig, "table", "Diagnostic DCF + CapEx")
    else:
        _show_standalone_figure(fig, f"Diagnostic DCF + CapEx - {result['ticker']}")

# -----------------------------------------------------------------------------

if run_standalone:
    api_context = {
        "ticker": "SAF.PA",
    }
    api = UserScriptAPI()
    api.update(**api_context)
    main()
