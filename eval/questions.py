"""
Retrieval eval set: 20 questions, each with the fund_id(s) whose factsheet
contains the answer. Used by src/evaluate.py to compute hit-rate@k.

Kept as code (not JSON) so expected answers can carry comments.
"""

# (question, set of acceptable source fund_ids)
QUESTIONS = [
    # direct single-fund lookups across different AMCs and sections
    ("What is the expense ratio of SBI Bluechip Fund Regular Growth?", {"119551"}),
    ("Who is the fund manager of Axis Small Cap Fund?", {"119095"}),
    ("What is the latest NAV of HDFC Top 100 Fund Regular Plan?", {"100016", "125497"}),
    ("What is the 52 week high of Kotak Flexicap Fund?", {"120843"}),
    ("What benchmark does UTI Nifty 50 Index Fund track?", {"102885"}),
    ("What is the minimum SIP amount for Mirae Asset Large Cap Fund?", {"148567"}),
    ("What are the top holdings of Nippon India Small Cap Fund?", {"118634"}),
    ("What is the Sharpe ratio of ICICI Pru Value Discovery Fund?", {"120506"}),
    ("What is the exit load on DSP Midcap Fund?", {"149323"}),
    ("What is the AUM of ABSL Frontline Equity Fund in crores?", {"101206"}),
    ("What is the maximum drawdown of SBI Small Cap Fund Regular?", {"119598", "119599"}),
    ("When was HDFC Mid-Cap Opportunities Fund launched?", {"100033", "125498"}),
    ("What is the riskometer grade of Nippon India Gilt Securities Fund?", {"118636"}),
    ("What is the 5 year return of Kotak Emerging Equity Fund?", {"120842"}),
    ("What Morningstar rating does Axis Bluechip Fund Regular have?", {"119092", "119093"}),
    ("What is the annualised volatility of DSP Top 100 Equity Fund?", {"149322"}),
    ("What is the beta of ICICI Pru Midcap Fund?", {"120505"}),
    ("What is the 3 year return of UTI Flexi Cap Fund?", {"102887"}),
    ("What sectors are in Mirae Asset Tax Saver Fund's top holdings?", {"148569"}),
    ("What is the minimum lumpsum investment for Kotak Liquid Fund?", {"120844"}),
]
