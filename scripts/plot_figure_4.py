"""Plot Fig. 4 from the paired observations and the returns analysis.

Run python . followed by python scripts/25_biochar_only_returns.py first.
The six panels use the published calculations. Output fonts and margins may
vary with the local Matplotlib installation.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "tables"
INK, MUTED = "#283340", "#617082"
TEAL, BLUE, GOLD = "#91C8CB", "#98B9DB", "#F6D78C"
ROSE, PGREEN = "#DA9998", "#D9E7C9"
ROLE = {"Soil C & N": TEAL}
MIN_PT, TICK = 12.5, 13


def minus(text):
    return text.replace("-", "−")


def zero_line(ax, dimension):
    line = ax.axvline if dimension == "x" else ax.axhline
    line(0, color=MUTED, ls="--", lw=1.0)


def fin(ax, xlabel=None, ylabel=None, lab=14.5):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.xaxis.label.set_size(lab)
    ax.yaxis.label.set_size(lab)
    ax.tick_params(labelsize=TICK)
    ax.spines[["top", "right"]].set_visible(False)


def dotci(ax, x, y, lo, hi, color, ms=9, horizontal=True):
    if not horizontal:
        raise ValueError("All intervals in this figure are horizontal.")
    d = np.array([np.asarray(y) - lo, hi - np.asarray(y)])
    if d.ndim == 1:
        d = d[:, None]
    ax.errorbar(y, x, xerr=d, fmt="o", color=INK, lw=1.3, capsize=3,
                mfc=color, mec=INK, mew=.8, ms=ms)


def h_marker(label, color, marker="o"):
    return Line2D([], [], marker=marker, markerfacecolor=color,
                  markeredgecolor=INK, label=label, linestyle="none", markersize=9)


def legend_strip(fig, spec, handles, ncol, size):
    ax = fig.add_subplot(spec)
    ax.axis("off")
    ax.legend(handles=handles, loc="center", ncol=ncol, frameon=False,
              fontsize=size, columnspacing=.7, handletextpad=.35)


def panel_a(fig,spec):
    ax=fig.add_subplot(spec)
    d=pd.read_csv(TAB/'Allocation_yield_pairs.csv')
    t=d.loc[d.subset_414 & d.Treatment.eq('B')]   # biochar is the only input added to the control
    x=100*t.bL
    y=100*t.bH*t.low/t.high
    ax.plot([.15,1100],[.15,1100],ls='--',color=MUTED,lw=1.2)
    for win,c in [(True,TEAL),(False,BLUE)]:
        m=t.low_wins_tonne==win
        ax.scatter(x[m],y[m],s=31,facecolor=c,alpha=.8,edgecolor=INK,lw=.48)
    ax.set_xscale('log');ax.set_yscale('log')
    for dim in ('x','y'):
        getattr(ax,'set_'+dim+'lim')(.15,1100)
        getattr(ax,'set_'+dim+'ticks')([.2,1,10,100,1000],['0.2','1','10','100','1,000'])
    ax.text(.035,.94,'Higher rate favoured',ha='left',va='top',transform=ax.transAxes,fontsize=TICK,color=INK)
    ax.text(.97,.035,'Lower rate favoured',ha='right',va='bottom',transform=ax.transAxes,fontsize=TICK,color=INK)
    fin(ax,'Lower rate: gain (% of control)','Higher rate: scaled gain (%)')

def panel_b(fig,spec):
    """A common response axis compares how often spreading helps and by how much."""
    gs = spec.subgridspec(2, 1, hspace=.16, height_ratios=[1, 1])
    data = pd.read_csv(TAB/'Returns_land.csv')
    x = 100 * data.q.to_numpy()
    top = fig.add_subplot(gs[0])
    bottom = fig.add_subplot(gs[1], sharex=top)
    for ax, y, lo, hi, base, color in [
            (top, 100*data.share, 100*data.lo, 100*data.hi, 50, TEAL),
            (bottom, data.mean_pp, data.mean_lo, data.mean_hi, 0, BLUE)]:
        ax.fill_between(x, lo.to_numpy(), hi.to_numpy(), color=color, alpha=.50, lw=0)
        ax.axhline(base, color=MUTED, ls='--', lw=1.15)
        ax.plot(x, y.to_numpy(), color=INK, lw=1.85)
        ax.axvline(60, color=MUTED, ls=':', lw=1.1, zorder=0)
        j = np.flatnonzero(data.q.to_numpy() == .60)[0]
        ax.scatter([x[j]], [y.iloc[j]], s=62, facecolor=GOLD, edgecolor=INK, zorder=4)
        # The two labels refer to the same response scenario on a common x axis.
        label = (f"{y.iloc[j]:.1f}% of pairs" if ax is top else minus(f"{y.iloc[j]:+.2f} pp"))
        ax.text(.038, .87, label, transform=ax.transAxes, fontsize=14,
                ha='left', va='top', color=INK,
                bbox=dict(boxstyle="round,pad=.25", facecolor=GOLD, edgecolor='none', alpha=.35))
        ax.set_xlim(-.5, 101)
    top.set_ylim(0, 79)
    top.set_yticks([0, 25, 50, 75])
    bottom.set_ylim(-10, 6.4)
    bottom.set_yticks([-8, -4, 0, 4])
    bottom.set_xticks([0, 20, 40, 60, 80, 100])
    fin(top, None, 'Spreading\nfavoured (%)', lab=14.5)
    top.tick_params(axis='x', labelbottom=False)
    fin(bottom, 'Gain on extra land (% of first-field gain)', 'Mean harvest\ndifference (pp)', lab=14.5)
    for ax in (top, bottom):
        ax.yaxis.set_label_coords(-.132, .5)

def panel_c(fig,spec):
    """Observed share favouring the lower rate, with the share expected if gains were proportional to the rate."""
    gs=spec.subgridspec(2,1,height_ratios=[.085,1],hspace=.02)
    legend_strip(fig,gs[0],[h_marker('Observed',TEAL),h_marker('Expected if gains were proportional','white','D')],ncol=2,size=MIN_PT)
    ax=fig.add_subplot(gs[1])
    t=pd.read_csv(TAB/'Returns_yield_checks.csv').set_index(['group','subset'])
    b=pd.read_csv(TAB/'Returns_benchmark.csv').iloc[0]
    rows=[('Primary','Biochar only','Biochar only',b.share),('Added inputs','Other input also added','Other input added',None),
          ('Robustness','Exact doubling','Rate doubled',b.doubling),
          ('Mean gain (%)','≤5','Mean gain ≤5%',b['mean gain ≤5']),('Mean gain (%)','>5–15','Mean gain >5–15%',b['mean gain >5–15']),
          ('Mean gain (%)','>15','Mean gain >15%',b['mean gain >15']),
          ('Duration','≤1 year','Trials ≤1 year',None),('Duration','>1 year','Trials >1 year',None),
          ('Setting','Field in title','Field in title',None)]
    ax.axvline(50,color=MUTED,lw=1.1,ls='--',zorder=0)
    n=len(rows)
    for i,(g,k,_,e) in enumerate(rows):
        r=t.loc[(g,k)]; y=n-1-i
        dotci(ax,y,r.share*100,r.lo*100,r.hi*100,ROSE if i==0 else (BLUE if i==1 else TEAL),ms=10,horizontal=True)
        if e is not None:
            ax.plot([100*e],[y],ls='none',marker='D',ms=8.5,mfc='white',mec=INK,mew=1.2,zorder=6)
        ax.text(98,y,f'{int(r.lower)}/{int(r.pairs)}',va='center',ha='left',fontsize=MIN_PT,color=INK)
    ax.set_yticks(range(n-1,-1,-1),[r[2] for r in rows]);ax.set_ylim(-.6,n-.4)
    ax.set_xlim(24,116);ax.set_xticks([30,50,70,90])
    fin(ax,'Lower rate favoured (%)',None)

def panel_d(fig,spec):
    ax=fig.add_subplot(spec)
    a=pd.read_csv(TAB/'Returns_three_outcomes.csv')
    counts=pd.crosstab(a.area_majority,a.tonne_majority).loc[['high','low'],['high','low']].values
    from matplotlib.colors import ListedColormap
    ax.imshow(counts,cmap=ListedColormap([PGREEN,GOLD,TEAL]),vmin=0,vmax=counts.max(),aspect='auto')
    for i in range(2):
        for j in range(2):
            ax.text(j,i,str(counts[i,j]),ha='center',va='center',color=INK,fontsize=21)
    ax.set_xticks([0,1],['Higher','Lower']);ax.set_yticks([0,1],['Higher','Lower'])
    ax.axvline(.5,color='white',lw=2);ax.axhline(.5,color='white',lw=2)
    fin(ax,'Majority choice per tonne','Choice per hectare')

def panel_e(fig,spec):
    ax=fig.add_subplot(spec)
    a=pd.read_csv(TAB/'Returns_loss.csv')
    a=a[(a['sample']=='Biochar only') & (a.design=='Interior anchor')].set_index('method')
    order=['Always high','Always low','Covariates','Persistence','Mundlak BLUP','TRACE']
    names={'Always high':'Always higher rate','Always low':'Always lower rate','Covariates':'Covariate-only'}
    for i,m in enumerate(order):
        y=len(order)-1-i; v=a.loc[m,'mean_loss']
        ax.barh(y,v,height=.62,color={'TRACE':ROSE,'Always high':GOLD}.get(m,BLUE),edgecolor=INK,lw=.7)
        ax.text(v+.12,y,'%.2f'%v,va='center',color=INK,fontsize=MIN_PT)
    ax.set_yticks(range(len(order)-1,-1,-1),[names.get(m,m) for m in order])
    ax.set_xlim(0,8.6);ax.set_xticks([0,2,4,6,8])
    fin(ax,'Yield loss vs better rate (% of reference output)',None)

def panel_f(fig, spec):
    """Elasticity of the concentration gain per tonne."""
    T = pd.read_csv(TAB / "Returns_SOC_subsets.csv")
    ax = fig.add_subplot(spec)
    zero_line(ax, "x")
    y = np.arange(len(T))[::-1]
    # Jackknife band of primary estimate
    r0 = T.iloc[0]
    ax.axvspan(r0.jk_min, r0.jk_max, color=GOLD, alpha=0.22, zorder=0, gid="continuous")
    dotci(ax, y, T.beta.values, T.lo.values, T.hi.values, ROLE["Soil C & N"], horizontal=True, ms=9.0)
    for yi, pct in zip(y, T.pct_2x.values):
        ax.text(0.14, yi, minus(f"{pct:+.0f}%"), va="center", ha="left", fontsize=MIN_PT, color=INK)
    ax.set_yticks(y, ["All records" if "ladders" in s else s.replace("ha⁻¹", "ha$^{-1}$") for s in T.subset.values])
    ax.set_xlim(-0.98, 0.36); ax.set_xticks([-0.8, -0.4, 0, 0.2])
    ax.set_ylim(-0.6, len(T) - 0.4)
    fin(ax, "Elasticity of SOC gain per tonne", None)



def main():
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(15, 14.6), layout="constrained")
    fig.get_layout_engine().set(w_pad=.08, h_pad=.12, wspace=.05, hspace=.06)
    grid = fig.add_gridspec(3, 2, height_ratios=[5, 4.4, 3.8])
    anchors = []
    for i, draw in enumerate((panel_a, panel_b, panel_c, panel_d, panel_e, panel_f)):
        n = len(fig.axes)
        draw(fig, grid[i // 2, i % 2])
        anchors.append(fig.axes[n:])
    fig.canvas.draw()
    fig.set_layout_engine("none")
    for label, axes in zip("abcdef", anchors):
        pos = axes[0].get_position()
        fig.text(pos.x0 - .017, pos.y1 + .004, label, size=17, ha="right", va="bottom")
    fig.savefig(out / "Figure_4.pdf", bbox_inches="tight", metadata={"Author": "CHONG LIU"})
    fig.savefig(out / "Figure_4.png", dpi=400, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
