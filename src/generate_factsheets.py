"""
generate_factsheets.py — Build one markdown factsheet per fund from the
mf_analytics MySQL warehouse (see the sibling mutual_fund_analytics project).

Each factsheet aggregates: fund master attributes, latest NAV + 52-week range,
trailing returns / risk stats from scheme performance, and top portfolio
holdings. Output: data/factsheets/<amfi_code>.md

Usage:
    python src/generate_factsheets.py
Env (optional): DB_USER, DB_PASSWORD, DB_HOST, DB_PORT (defaults: root@localhost)
"""

import os
import sys
from pathlib import Path
from urllib.parse import quote_plus

import pandas as pd
from sqlalchemy import create_engine, text

ROOT = Path(__file__).parent.parent
OUT = ROOT / "data" / "factsheets"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def get_engine():
    user = os.environ.get("DB_USER", "root")
    pwd = os.environ.get("DB_PASSWORD", "")
    host = os.environ.get("DB_HOST", "localhost")
    port = os.environ.get("DB_PORT", "3306")
    return create_engine(
        f"mysql+pymysql://{quote_plus(user)}:{quote_plus(pwd)}@{host}:{port}"
        f"/mf_analytics?charset=utf8mb4"
    )


FUNDS_SQL = """
    SELECT f.fund_key, f.fund_id, f.fund_name, f.amc_name, f.category,
           f.sub_category, f.plan_type, f.risk_grade, f.fund_manager,
           f.expense_ratio, f.exit_load_percent, f.min_sip_amount,
           f.min_investment, f.inception_date, b.benchmark_name
    FROM dim_fund f
    LEFT JOIN dim_benchmark b ON b.benchmark_key = f.benchmark_key
    WHERE f.is_current = 1 AND f.fund_id <> 'ALL'
"""

NAV_SQL = """
    SELECT fn.fund_key,
           MAX(d.full_date)                                        AS latest_date,
           SUBSTRING_INDEX(GROUP_CONCAT(fn.nav_value ORDER BY d.full_date DESC), ',', 1) AS latest_nav,
           MAX(fn.nav_value)                                       AS high_52w,
           MIN(fn.nav_value)                                       AS low_52w
    FROM fact_nav fn
    JOIN dim_date d ON d.date_key = fn.date_key
    WHERE d.full_date >= (SELECT DATE_SUB(MAX(full_date), INTERVAL 365 DAY)
                          FROM dim_date dd JOIN fact_nav f2 ON f2.date_key = dd.date_key)
    GROUP BY fn.fund_key
"""

PERF_SQL = """
    SELECT amfi_code AS fund_id, return_1yr_pct, return_3yr_pct, return_5yr_pct,
           alpha, beta, sharpe_ratio, sortino_ratio,
           std_dev_ann_pct, max_drawdown_pct, aum_crore, morningstar_rating
    FROM stg_scheme_performance
"""

HOLDINGS_SQL = """
    SELECT h.fund_key, h.security_name, h.sector, h.weightage_pct
    FROM fact_holdings h
    JOIN (SELECT fund_key, MAX(date_key) AS dk FROM fact_holdings GROUP BY fund_key) m
      ON m.fund_key = h.fund_key AND m.dk = h.date_key
    ORDER BY h.fund_key, h.weightage_pct DESC
"""


def fmt(v, suffix="", nd=2):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "N/A"
    try:
        return f"{float(v):.{nd}f}{suffix}"
    except (TypeError, ValueError):
        return str(v)


def main() -> int:
    eng = get_engine()
    with eng.connect() as conn:
        funds = pd.read_sql(text(FUNDS_SQL), conn)
        nav = pd.read_sql(text(NAV_SQL), conn)
        perf = pd.read_sql(text(PERF_SQL), conn)
        holdings = pd.read_sql(text(HOLDINGS_SQL), conn)

    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    for _, f in funds.iterrows():
        nv = nav[nav["fund_key"] == f["fund_key"]]
        pf = perf[perf["fund_id"].astype(str) == str(f["fund_id"])]
        hl = holdings[holdings["fund_key"] == f["fund_key"]].head(10)

        lines = [
            f"# {f['fund_name']}",
            "",
            f"**AMFI code:** {f['fund_id']} · **AMC:** {f['amc_name']} · "
            f"**Category:** {f['category']} / {f['sub_category']} · **Plan:** {f['plan_type']}",
            "",
            "## Key facts",
            f"- Benchmark: {f['benchmark_name'] or 'N/A'}",
            f"- Fund manager: {f['fund_manager'] or 'N/A'}",
            f"- Riskometer: {f['risk_grade'] or 'N/A'}",
            f"- Expense ratio (TER): {fmt(f['expense_ratio'], '%')}",
            f"- Exit load: {fmt(f['exit_load_percent'], '%')}",
            f"- Minimum SIP: Rs. {fmt(f['min_sip_amount'], nd=0)} · Minimum lumpsum: Rs. {fmt(f['min_investment'], nd=0)}",
            f"- Inception date: {f['inception_date'] or 'N/A'}",
        ]

        if not nv.empty:
            r = nv.iloc[0]
            lines += [
                "",
                "## NAV",
                f"- Latest NAV: Rs. {fmt(r['latest_nav'], nd=4)} (as of {r['latest_date']})",
                f"- 52-week high / low: Rs. {fmt(r['high_52w'], nd=2)} / Rs. {fmt(r['low_52w'], nd=2)}",
            ]

        if not pf.empty:
            p = pf.iloc[0]
            lines += [
                "",
                "## Performance & risk",
                f"- Trailing returns: 1Y {fmt(p['return_1yr_pct'], '%')} · "
                f"3Y {fmt(p['return_3yr_pct'], '%')} · 5Y {fmt(p['return_5yr_pct'], '%')}",
                f"- Alpha: {fmt(p['alpha'])} · Beta: {fmt(p['beta'])}",
                f"- Sharpe: {fmt(p['sharpe_ratio'])} · Sortino: {fmt(p['sortino_ratio'])}",
                f"- Annualised volatility: {fmt(p['std_dev_ann_pct'], '%')} · "
                f"Max drawdown: {fmt(p['max_drawdown_pct'], '%')}",
                f"- AUM: Rs. {fmt(p['aum_crore'], ' crore', nd=0)} · "
                f"Morningstar rating: {fmt(p['morningstar_rating'], nd=0)}/5",
            ]

        if not hl.empty:
            lines += ["", "## Top holdings"]
            for _, h in hl.iterrows():
                lines.append(f"- {h['security_name']} ({h['sector'] or 'N/A'}): "
                             f"{fmt(h['weightage_pct'], '%')}")

        (OUT / f"{f['fund_id']}.md").write_text("\n".join(lines), encoding="utf-8")
        n += 1

    print(f"wrote {n} factsheets -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
