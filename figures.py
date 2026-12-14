"""Publication figures from the held-out predictions."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

LABELS = ["Модуль Юнга, ГПа", "Коэффициент Пуассона в плоскости",
          "Коэффициент Пуассона по толщине"]
COLORS = ["#174E73", "#A84119"]
TARGETS = ["E_GPa","nu_in","nu_out"]


def draw(data, df, out):
    folder = out.parent / "figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":11,"axes.spines.right":False,"axes.spines.top":False,
                         "axes.labelcolor":"#20252a","axes.axisbelow":True})
    def finish(fig, filename):
        fig.savefig(folder/filename, dpi=185, bbox_inches="tight",pad_inches=.09)
        plt.close(fig)
    def format_y(ax):
        ax.yaxis.set_major_formatter(FuncFormatter(lambda n,_:f"{n:g}".replace(".",",")))
        ax.grid(axis="y",alpha=.32)
    forest = df[df.model=="Random Forest"]
    for k,target in enumerate(TARGETS):
        fig,axes = plt.subplots(1,2,figsize=(8.3,3.55),sharey=True,layout="constrained")
        for ax, w, color in zip(axes,[15,30],COLORS):
            sub = forest[(forest.target==target)&(forest.glass_wt_pct==w)].sort_values("angle_deg")
            sd = data[data.glass_wt_pct==w].groupby("angle_deg")[target].std()
            ax.errorbar(sub.angle_deg,sub.observed,yerr=sd.values,fmt="o-",color=color,
                        capsize=3,label="Опыт ± s", lw=1.6,ms=5)
            ax.plot(sub.angle_deg,sub.predicted, "s--",color="#333333",ms=4,lw=1.4,label="Исходный лес")
            for name,style,ink,title in [("RF angles","^:","#8b4699","Лес с функциями угла"),
                                          ("Orthotropic","D-.","#00806a","Формула (1)")]:
                part=df[(df.model==name)&(df.target==target)&(df.glass_wt_pct==w)].sort_values("angle_deg")
                if not part.empty:
                    ax.plot(part.angle_deg, part.predicted,style,color=ink,label=title,ms=4,lw=1.5)
            ax.set(xticks=range(0,91,15),xlabel="Угол вырезки, °",title=f"{w} % стекловолокна")
            format_y(ax)
        axes[0].set_ylabel(["E, ГПа","ν в плоскости","ν по толщине"][k])
        fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=4,frameon=False,fontsize=10)
        finish(fig,target+".png")
    em = forest[forest.target=="E_GPa"]
    m=pd.read_csv(out/"metrics.csv").query("target == 'E_GPa'").pivot(index="model",columns="scope",values="MAE")
    keys=["Random Forest","RF angles","Gradient Boosting","XGBoost","CatBoost","Interpolation","Orthotropic"]
    fig,ax=plt.subplots(figsize=(8.4,4.4),layout="constrained")
    y=np.arange(len(keys))
    for off,key,ink,label in zip([-.19,.19],["interior","edges"],COLORS,["Внутри, 15–75°","Края, 0° и 90°"]):
        v=m.loc[keys,key]
        bars=ax.barh(y+off,v,.35,color=ink,label=label)
        ax.bar_label(bars,labels=[f"{n:.3f}".replace(".",",") for n in v],padding=4,fontsize=10)
    ax.set_yticks(y,["Исходный лес","Лес с функциями угла","Gradient Boosting","XGBoost",
                     "CatBoost","По соседним углам","Формула (1)"])
    ax.invert_yaxis()
    ax.set(xlim=(0,.485),xlabel="Средняя абсолютная ошибка модуля Юнга, ГПа")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda n,_:f"{n:g}".replace(".",",")))
    ax.grid(axis="x",alpha=.32)
    ax.legend(loc="lower right",frameon=False)
    finish(fig,"ranges.png")
    fig,axes = plt.subplots(1,2,figsize=(8.5,3.65),layout="constrained")
    axes[0].plot([3.5,7.6],[3.5,7.6],":",color="0.35",lw=1.4)
    axes[1].axhline(0,color="0.35",lw=1)
    for w,col,m in zip([15,30],COLORS,["o","^"]):
        g = em[em.glass_wt_pct==w]
        axes[0].scatter(g.observed,g.predicted,c=col,s=42,marker=m,label=f"{w} %",alpha=.88)
        axes[1].scatter(g.angle_deg,g.error,c=col,s=42,marker=m)
    axes[0].legend(frameon=False)
    axes[0].set(xlabel="Опыт, ГПа",ylabel="Прогноз леса, ГПа",xlim=(3.5,7.6),ylim=(3.5,7.6))
    axes[1].set(xlabel="Угол вырезки, °",ylabel="Прогноз минус опыт, ГПа",xticks=range(0,91,15))
    for ax in axes:format_y(ax)
    finish(fig,"errors.png")
    depth=pd.read_csv(out/"depth.csv").query("target == 'E_GPa'")
    fig,ax=plt.subplots(figsize=(7.8,3.1),layout="constrained")
    for field,col,label in zip(["train_rmse","validation_rmse"],COLORS,["Обучение","Внутренняя проверка"]):
        ax.plot(depth.depth,depth[field],"o-",color=col,label=label,lw=2)
    ax.set(xlabel="Предельная глубина дерева",ylabel="RMSE, ГПа",xticks=depth.depth)
    format_y(ax)
    ax.legend(frameon=False)
    finish(fig,"depth.png")
