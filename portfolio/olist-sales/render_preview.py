"""Render a standalone preview from the same SQL outputs as the Power BI report."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent
def read(name):
    with (ROOT / "data" / name).open() as stream:
        return list(csv.DictReader(stream))


def render():
    m = read("monthly.csv")
    category = sorted(read("category_mom.csv"), key=lambda r: abs(int(r["delta_cents"])), reverse=True)[:8]
    category.sort(key=lambda r: int(r["delta_cents"]), reverse=True)
    july, august = (int(row["sales_cents"])/100 for row in m[-2:])
    aov = august/int(m[-1]["orders"])
    fig = plt.figure(figsize=(15, 8), facecolor="#F5F7F9")
    ink, muted, teal, rust = "#162D39", "#526675", "#067A75", "#AB4E3A"
    fig.text(.065,.925,"Olist | Monthly sales review",fontsize=30,weight="bold",color=ink)
    fig.text(.066,.878,"August 2018 vs. July 2018 · Delivered merchandise value · BRL",fontsize=13,color=muted)
    kpis = [("AUGUST SALES",f"R$ {august:,.2f}"),("SALES VS. JULY",f"{august/july-1:+.2%}"),
            ("DELIVERED ORDERS",f"{int(m[-1]['orders']):,}"),("SALES PER ORDER",f"R$ {aov:,.2f}")]
    for i,(label,value) in enumerate(kpis):
        p=.065+i*.23
        fig.text(p,.796,label,fontsize=10,weight="bold",color=muted)
        fig.text(p,.744,value,fontsize=21,weight="bold",color=teal if i!=1 else rust)
    left=fig.add_axes([.065,.225,.44,.42],facecolor="white")
    right=fig.add_axes([.68,.225,.275,.42],facecolor="white")
    left.set_title("Monthly sales · R$ thousands",loc="left",pad=16,weight="bold",color=ink)
    rate=[int(x["sales_cents"])/100000 for x in m]
    left.plot(range(len(m)),rate,color=teal,linewidth=2.8,marker="o",markersize=3.5)
    left.fill_between(range(len(m)),rate,color="#e7f1ef")
    left.set_xticks([0,4,8,12,16,19],[m[i]["month"] for i in [0,4,8,12,16,19]],fontsize=9)
    left.set_ylim(0,max(rate)*1.12)
    y=list(range(len(category)))
    delta=[int(x["delta_cents"])/100000 for x in category]
    right.set_title("Largest category movements · R$ thousands",loc="right",pad=16,weight="bold",color=ink)
    right.barh(y,delta,color=[teal if v>0 else rust for v in delta],height=.62)
    right.set_yticks(y,[x["category"].replace("_"," ").title() for x in category],fontsize=10)
    right.axvline(0,color=muted,linewidth=.8)
    right.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:+.0f}" if v else "0"))
    for ax,axis in ((left,"y"),(right,"x")):
        ax.grid(axis=axis,color="#DDE5EA",linewidth=.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,colors=muted,pad=7)
        for spine in ax.spines.values(): spine.set_visible(False)
    fig.text(.065,.138,"Review Watches & Gifts first",fontsize=15,weight="bold",color=ink)
    fig.text(.065,.098,"It contributed the largest decline (R$25,397.73). More orders overall did not offset lower sales per order.",fontsize=11,color=muted)
    fig.text(.065,.043,"Source: Olist Brazilian E-Commerce Public Dataset · SQL-derived aggregates · Preview of dashboard analysis",fontsize=9,color=muted)
    fig.savefig(ROOT / "Olist_Dashboard_Preview.png",dpi=120,facecolor=fig.get_facecolor())


if __name__ == "__main__":
    render()
