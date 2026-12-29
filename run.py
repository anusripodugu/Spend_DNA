import zipfile, glob, pandas as pd
from spenddna import make_report

zipfile.ZipFile("your_transactions.zip").extractall("data")
files = glob.glob("data/**/*.csv", recursive=True) + glob.glob("data/**/*.xlsx", recursive=True)
raw = pd.concat([pd.read_csv(p) if p.endswith(".csv") else pd.read_excel(p) for p in files])

raw = raw.rename(columns={"Txn Date": "date", "Narration": "description",
                          "Amount": "amount", "Dr/Cr": "type", "Mode": "payment_mode"})
raw["type"] = raw["type"].replace({"DR": "Debit", "CR": "Credit", "Dr": "Debit", "Cr": "Credit"})
if "payment_mode" not in raw: raw["payment_mode"] = "Unknown"

make_report(raw, "SpendDNA_Report.pdf")
