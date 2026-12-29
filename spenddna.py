
import re, numpy as np, pandas as pd

RULES = {
 "Food & Dining": ["swiggy","zomato","restaurant","cafe","dominos","mcdonald"],
 "Groceries": ["bigbasket","dmart","blinkit","grocery","reliance fresh"],
 "Transport": ["uber","ola","petrol","metro","irctc","fuel"],
 "Shopping": ["amazon","flipkart","myntra","ajio"],
 "Bills & Utilities": ["electricity","airtel","jio","broadband","water bill","gas"],
 "Entertainment": ["netflix","spotify","bookmyshow","hotstar","steam"],
 "Health": ["pharmacy","apollo","clinic","gym"],
 "Rent & EMI": ["rent","emi","loan"],
 "Income": ["salary","freelance","refund","interest"],
}

def generate_data(seed=42):
    rng = np.random.default_rng(seed)
    merchants = {
     "Swiggy":(250,120),"Zomato":(300,150),"Dominos Pizza":(450,150),"Cafe Coffee Day":(220,80),
     "BigBasket":(900,300),"DMart":(1500,500),"Blinkit":(400,150),
     "Uber":(260,100),"Ola":(220,90),"Petrol Pump":(1200,300),"Metro Card":(500,100),
     "Amazon":(1400,900),"Flipkart":(1800,1000),"Myntra":(1600,700),
     "Netflix":(649,0),"Spotify":(119,0),"BookMyShow":(700,250),
     "Apollo Pharmacy":(600,300),"Gym Membership":(1500,0)}
    days = pd.date_range("2026-06-01","2026-11-30")
    rows=[]
    for d in days:
        for _ in range(rng.poisson(2.2 if d.weekday()>=5 else 1.6)):
            m=rng.choice(list(merchants)); mu,sd=merchants[m]
            if m in("Netflix","Spotify","Gym Membership"): continue
            rows.append((d,m,max(30,rng.normal(mu,sd)),"Debit"))
    for mth in pd.period_range("2026-06","2026-11",freq="M"):
        s=mth.start_time
        rows+= [(s+pd.Timedelta(days=0),"Salary Credit",95000,"Credit"),
                (s+pd.Timedelta(days=1),"House Rent",15000,"Debit"),
                (s+pd.Timedelta(days=4),"Netflix",649,"Debit"),(s+pd.Timedelta(days=4),"Spotify",119,"Debit"),
                (s+pd.Timedelta(days=9),"Gym Membership",1500,"Debit"),
                (s+pd.Timedelta(days=14),"Airtel Broadband",999,"Debit"),
                (s+pd.Timedelta(days=17),"Electricity Bill",float(rng.integers(900,1800)),"Debit"),
                (s+pd.Timedelta(days=20),"Car Loan EMI",8500,"Debit")]
    rows+=[(pd.Timestamp("2026-08-14"),"Amazon",48999,"Debit"),
           (pd.Timestamp("2026-10-03"),"Unknown Merchant XYZ",27500,"Debit"),
           (pd.Timestamp("2026-09-21"),"Zomato",6200,"Debit"),
           (pd.Timestamp("2026-11-12"),"Apollo Pharmacy",18400,"Debit")]
    df=pd.DataFrame(rows,columns=["date","description","amount","type"])
    df["payment_mode"]=rng.choice(["UPI","Card","NetBanking","Cash"],len(df),p=[.6,.25,.1,.05])
    # inject dirt
    df["amount"]=df["amount"].round(2).astype(object)
    idx=rng.choice(len(df),25,replace=False)
    df.loc[idx[:10],"amount"]=df.loc[idx[:10],"amount"].map(lambda x:f"Rs. {x:,.2f}")
    df.loc[idx[10:15],"amount"]=np.nan
    df["description"]=df["description"].astype(object)
    df.loc[idx[15:20],"description"]=df.loc[idx[15:20],"description"].str.upper()+"  "
    df["date"]=df["date"].dt.strftime("%Y-%m-%d").astype(object)
    df.loc[idx[20:],"date"]=pd.to_datetime(df.loc[idx[20:],"date"]).dt.strftime("%d/%m/%Y")
    dup=df.sample(12,random_state=1); df=pd.concat([df,dup]).sample(frac=1,random_state=3).reset_index(drop=True)
    return df

def clean(df):
    log={"raw_rows":len(df)}
    d=df.copy()
    d["date"]=pd.to_datetime(d["date"],format="mixed",dayfirst=False,errors="coerce")
    d["amount"]=pd.to_numeric(d["amount"].astype(str).str.replace(r"[^\d.\-]","",regex=True),errors="coerce")
    log["missing_amount"]=int(d["amount"].isna().sum()); log["bad_dates"]=int(d["date"].isna().sum())
    d["description"]=d["description"].str.strip().str.title()
    log["duplicates"]=int(d.duplicated().sum())
    d=d.drop_duplicates().dropna(subset=["amount","date"]).reset_index(drop=True)
    log["clean_rows"]=len(d); return d,log

def categorise(desc):
    s=desc.lower()
    for c,k in RULES.items():
        if any(w in s for w in k): return c
    return "Other"

def enrich(d):
    d=d.copy(); d["category"]=d["description"].map(categorise)
    d["month"]=d["date"].dt.to_period("M").astype(str)
    d["weekday"]=d["date"].dt.day_name(); d["is_weekend"]=d["date"].dt.weekday>=5
    return d

def archetype(exp,income):
    tot=exp.amount.sum(); sh=exp.groupby("category").amount.sum()/tot
    disc=sh.reindex(["Food & Dining","Shopping","Entertainment"]).fillna(0).sum()
    fixed=sh.reindex(["Rent & EMI","Bills & Utilities"]).fillna(0).sum()
    sr=1-tot/income; wk=exp[exp.is_weekend].amount.sum()/tot
    cv=exp.groupby("month").amount.sum().pipe(lambda s:s.std()/s.mean())
    scores={"The Saver":max(0,sr)*2+(1-disc),
            "The Foodie":sh.get("Food & Dining",0)*4+sh.get("Groceries",0),
            "The Shopaholic":sh.get("Shopping",0)*4,
            "The Commitment-Bound Planner":fixed*2.5+(1-cv),
            "The Weekend Spender":wk*2.5+cv}
    return max(scores,key=scores.get),scores,dict(savings_rate=sr,discretionary=disc,fixed=fixed,weekend=wk,cv=cv)

def anomalies(exp):
    e=exp.copy(); g=e.groupby("category").amount
    med=g.transform("median"); mad=g.transform(lambda x:(x-x.median()).abs().median()).replace(0,np.nan)
    e["robust_z"]=0.6745*(e.amount-med)/mad
    st=e.groupby("description").amount.agg(["count","mean","std"])
    rec=st[(st["count"]>=5)&(st["std"].fillna(0)/st["mean"]<0.1)].index
    e["recurring"]=e.description.isin(rec)
    q1,q3=e.amount.quantile([.25,.75]); e["global_iqr_flag"]=e.amount>q3+3*(q3-q1)
    e["flag"]=(~e.recurring)&(((e.robust_z.abs()>6)&(e.amount>2000))|e.global_iqr_flag|(e.robust_z.isna()&(e.amount>10000)))
    return e[e.flag].sort_values("amount",ascending=False)


def make_report(raw, out_pdf="SpendDNA_Report.pdf", source_note="", chart_dir="charts"):
    import os, matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    os.makedirs(chart_dir, exist_ok=True)
    d, log = clean(raw); d = enrich(d)
    exp = d[d.type == "Debit"]; income = d[d.category == "Income"].amount.sum()
    if income <= 0: raise ValueError("No income rows found; add income keywords to RULES['Income'].")
    arch, scores, m = archetype(exp, income); an = anomalies(exp)
    tot = exp.amount.sum()
    cat = exp.groupby("category").amount.agg(["sum", "count", "mean"]).sort_values("sum", ascending=False)
    mon = exp.groupby("month").amount.sum()
    order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    wd = exp.groupby("weekday").amount.sum().reindex(order).fillna(0)
    pm = exp.groupby("payment_mode").amount.sum() if "payment_mode" in exp else pd.Series(dtype=float)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    cat["sum"].plot.pie(ax=ax[0], autopct="%1.0f%%", textprops={"fontsize": 7}, ylabel="")
    ax[0].set_title("Spend by category"); mon.plot.bar(ax=ax[1], color="#3b6fb6"); ax[1].set_title("Monthly spend")
    plt.tight_layout(); plt.savefig(f"{chart_dir}/a.png", dpi=130); plt.close()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    wd.plot.bar(ax=ax[0], color="#e08a2c"); ax[0].set_title("Spend by weekday")
    ax[1].scatter(exp.date, exp.amount, s=8, alpha=.5)
    if len(an): ax[1].scatter(an.date, an.amount, c="r", s=40, label="Anomaly"); ax[1].legend()
    ax[1].set_yscale("log"); ax[1].set_title("Transactions and anomalies (log)")
    plt.tight_layout(); plt.savefig(f"{chart_dir}/b.png", dpi=130); plt.close()

    ss = getSampleStyleSheet(); B = ss["BodyText"]; P = lambda s: Paragraph(s, B)
    def T(rows, w=None):
        t = Table(rows, colWidths=w, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#3b6fb6")),
            ("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.4,colors.grey),("FONTSIZE",(0,0),(-1,-1),8.5)]))
        return t
    top_pm = f" The most used payment mode is {pm.idxmax()} ({pm.max()/tot:.0%})." if len(pm) else ""
    S = [Paragraph("SpendDNA: Personal Finance Analytics Report", ss["Title"]),
         P(f"Period: {d.date.min():%d %b %Y} to {d.date.max():%d %b %Y}. {source_note}"),
         Paragraph("1. Data Cleaning", ss["Heading1"]),
         T([["Check","Count"]] + [[k.replace("_"," ").title(), str(v)] for k, v in log.items()], [8*cm, 4*cm]),
         Paragraph("2. Spending Patterns", ss["Heading1"]),
         P(f"Income: INR {income:,.0f}. Expenses: INR {tot:,.0f}. Savings rate: {m['savings_rate']:.1%}. "
           f"Average monthly spend: INR {mon.mean():,.0f}. Peak month: {mon.idxmax()} (INR {mon.max():,.0f}). "
           f"Weekends make up {m['weekend']:.1%} of spend; fixed commitments {m['fixed']:.1%}; discretionary {m['discretionary']:.1%}.{top_pm}"),
         T([["Category","Total (INR)","Share","Txns","Avg (INR)"]] +
           [[c, f"{r['sum']:,.0f}", f"{r['sum']/tot:.1%}", int(r['count']), f"{r['mean']:,.0f}"] for c, r in cat.iterrows()],
           [4.5*cm,3*cm,2.5*cm,2*cm,3*cm]),
         Spacer(1,6), Image(f"{chart_dir}/a.png", 16*cm, 6.2*cm), Image(f"{chart_dir}/b.png", 16*cm, 6.2*cm),
         Paragraph("3. Spending Personality", ss["Heading1"]),
         P(f"Archetype: <b>{arch}</b>."),
         T([["Archetype","Score"]] + [[k, f"{v:.2f}"] for k, v in sorted(scores.items(), key=lambda x: -x[1])], [9*cm,3*cm]),
         Paragraph("4. Unusual Transactions", ss["Heading1"])]
    if len(an):
        S.append(T([["Date","Merchant","Amount (INR)","Category","Robust z"]] +
            [[r.date.strftime("%d %b %Y"), r.description, f"{r.amount:,.0f}", r.category,
              "n/a" if r.robust_z != r.robust_z else f"{r.robust_z:.1f}"] for r in an.itertuples()],
            [3*cm,4.5*cm,3*cm,3*cm,2.5*cm]))
    else:
        S.append(P("No anomalies detected."))
    tips = []
    if m["savings_rate"] < 0.1: tips.append("Savings rate is below 10%; review the largest discretionary categories.")
    top = cat.index[0]; tips.append(f"{top} is the largest expense category ({cat['sum'].iloc[0]/tot:.0%} of spend).")
    if len(an): tips.append(f"Review the {len(an)} flagged transaction(s) for fraud or planned one-offs.")
    S += [Paragraph("5. Recommendations", ss["Heading1"]), P("<br/>".join("- " + t for t in tips))]
    SimpleDocTemplate(out_pdf, pagesize=A4, leftMargin=1.8*cm, rightMargin=1.8*cm,
                      topMargin=1.6*cm, bottomMargin=1.6*cm).build(S)
    return d, an, arch
