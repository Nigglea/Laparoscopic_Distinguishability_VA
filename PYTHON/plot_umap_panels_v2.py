import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from tool import figstyle

# ================= CONFIG =================
umap_csv = "umap_MFCC_paper.csv"        # mismo embedding global de la Fig. 7
out_name = "fig8_umap_panels"
marker_size = 6
grey = "#ececec"
fig_h_cm = 12.0                         # alto total de la figura (2 filas), mas ancha que alta

# paneles en orden de lectura: (titulo, acciones resaltadas, zoom a esas acciones)
panels = [
    ("(a) Spatial motion and tool actuation",
     ["in", "out", "approach", "retract",
      "grasp-open-free", "grasp-close-free", "cut-open-free", "cut-close-free"], False),
    ("(b) Gestures",
     ["palp", "coag", "grasp-open", "grasp-close", "cut-foam", "cut-teflon", "cut-string"], False),
    ("(c) Grasping", ["grasp-open-free", "grasp-close-free", "grasp-open", "grasp-close"], True),
    ("(d) Cutting", ["cut-open-free", "cut-close-free", "cut-foam", "cut-teflon", "cut-string"], True),
]

figstyle.set_style(8)
df = pd.read_csv(umap_csv)
cm = 1 / 2.54

fig, axes = plt.subplots(2, 2, figsize=(figstyle.FIG_W_CM * cm, fig_h_cm * cm), dpi=600)
for i, (ax, (title, labs, zoom)) in enumerate(zip(axes.flat, panels)):
    rest = df[~df["label"].isin(labs)]
    ax.scatter(rest["UMAP1"], rest["UMAP2"], s=marker_size * 0.6, color=grey, linewidths=0, rasterized=True)

    handles = []
    for lab in [l for l in figstyle.ORDER if l in labs]:
        d = df[df["label"] == lab]
        ax.scatter(d["UMAP1"], d["UMAP2"], s=marker_size, color=figstyle.COLORS[lab],
                   linewidths=0, rasterized=True)
        handles.append(Line2D([], [], marker="o", linestyle="none", markersize=4,
                              markerfacecolor=figstyle.COLORS[lab], markeredgewidth=0,
                              label=figstyle.NAMES[lab]))

    if zoom:
        sel = df[df["label"].isin(labs)]
        pad_x = 0.05 * (sel["UMAP1"].max() - sel["UMAP1"].min())
        pad_y = 0.05 * (sel["UMAP2"].max() - sel["UMAP2"].min())
        ax.set_xlim(sel["UMAP1"].min() - pad_x, sel["UMAP1"].max() + pad_x)
        ax.set_ylim(sel["UMAP2"].min() - pad_y, sel["UMAP2"].max() + pad_y)
    else:
        ax.margins(0.03)

    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("UMAP projection 1")
    if i % 2 == 0:
        ax.set_ylabel("UMAP projection 2")   # solo en la columna izquierda
    for s in ax.spines.values():
        s.set_linewidth(0.5)
    ncol = -(-len(handles) // figstyle.MAX_ROWS)       # maximo 3 etiquetas por columna
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=ncol,
              frameon=False, handletextpad=0.3, columnspacing=1.0, labelspacing=0.3, borderaxespad=0)

fig.subplots_adjust(left=0.04, right=0.99, top=0.94, bottom=0.15, wspace=0.04, hspace=0.68)
fig.savefig(f"{out_name}.png")
fig.savefig(f"{out_name}.pdf")
plt.close(fig)
print("Guardado:", out_name)
