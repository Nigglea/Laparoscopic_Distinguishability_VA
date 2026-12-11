import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from tool import figstyle

# ================= CONFIG =================
umap_csv = "umap_MFCC_paper.csv"        # generado por 04_umap_embedding.py
out_name = "umap_MFCC_paper_v2"
marker_size = 6

figstyle.set_style(8)
df = pd.read_csv(umap_csv)
cm = 1 / 2.54
fig, ax = plt.subplots(figsize=(figstyle.FIG_W_CM * cm, figstyle.FIG_H_CM * cm), dpi=600)

handles = []
for lab in figstyle.ORDER:
    d = df[df["label"] == lab]
    ax.scatter(d["UMAP1"], d["UMAP2"], s=marker_size, color=figstyle.COLORS[lab], linewidths=0, rasterized=True)
    handles.append(Line2D([], [], marker="o", linestyle="none", markersize=4,
                          markerfacecolor=figstyle.COLORS[lab], markeredgewidth=0, label=figstyle.NAMES[lab]))

ax.set_xticks([])
ax.set_yticks([])
ax.set_xlabel("UMAP projection 1")
ax.set_ylabel("UMAP projection 2")
ax.margins(0.03)   # autoscale ajustado a los datos
for s in ax.spines.values():
    s.set_linewidth(0.5)

figstyle.add_legend(ax, handles)
fig.subplots_adjust(**figstyle.MARGINS)
fig.savefig(f"{out_name}.png")
fig.savefig(f"{out_name}.pdf")
print("Guardado:", out_name)
