# SpendDNA

A Python tool that analyses six months of bank transactions: it cleans the data, categorises spending, assigns a spending personality, flags unusual transactions, and generates a PDF report.

![Sample report page](docs/page1_preview.png)

## Features

- Cleans messy data: mixed date formats, currency text, duplicates, missing values
- Rule-based categorisation into 9 categories
- Monthly, weekday and payment-mode spending patterns
- Five spending archetypes (Saver, Foodie, Shopaholic, Commitment-Bound Planner, Weekend Spender)
- Anomaly detection using per-category robust z-scores plus an IQR rule
- One-call PDF report generation

## Quick start

```bash
git clone https://github.com/<your-username>/SpendDNA.git
cd SpendDNA
pip install -r requirements.txt
python run.py
```

This writes `SpendDNA_Report.pdf` in the current folder.

## Using your own data

Your file needs these columns: `date`, `description`, `amount`, `type` (Debit/Credit), `payment_mode`. Edit the column mapping in `run.py`, then:

```python
import pandas as pd
from spenddna import make_report
raw = pd.read_csv("my_transactions.csv")
make_report(raw, "SpendDNA_Report.pdf")
```

## How it works

1. **Clean**: parse dates, strip currency text, remove duplicates and missing amounts
2. **Categorise**: keyword rules in `RULES` (add your own merchants there)
3. **Analyse**: category shares, monthly trend, weekday and weekend split
4. **Archetype**: heuristic scores from savings rate, category shares and volatility
5. **Anomalies**: robust z-score per category, global IQR, large-amount rule

## Project structure
