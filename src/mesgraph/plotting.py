# plot perbandingan metric antar method, dipakai di notebook 02-05

import matplotlib.pyplot as plt
import seaborn as sns

from .experiment import save_figure


# bar chart mean ± std (lintas seed dan fold) per method, satu panel per task
def plot_metric(
    df, metric="f1_macro", order=None, height=3.4, aspect=1.4, save_as=None
):
    order = order or list(dict.fromkeys(df["method"]))
    g = sns.catplot(
        data=df,
        x="method",
        y=metric,
        col="task",
        kind="bar",
        order=order,
        errorbar="sd",
        col_wrap=2,
        height=height,
        aspect=aspect,
        sharey=False,
        color="#4c72b0",
    )
    g.set_xticklabels(rotation=45, ha="right")
    g.set_titles("{col_name}")
    g.fig.suptitle(metric, y=1.02)

    if save_as:
        save_figure(g.fig, save_as)
    plt.show()
