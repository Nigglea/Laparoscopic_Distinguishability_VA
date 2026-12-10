import matplotlib.pyplot as plt

# orden y colores por dominio de interaccion (como en la Tabla I)
# colores elegidos para maximizar la distancia perceptual (CIEDE2000 >= 22 entre todos los pares y con el fondo gris)
GROUPS = {
    "Spatial motion": {
        "in": "#1d7bc3", "out": "#00c5fd", "approach": "#514991", "retract": "#baabfe"},
    "Tool actuation": {
        "grasp-open-free": "#485827", "grasp-close-free": "#719726",
        "cut-open-free": "#1b857f", "cut-close-free": "#48cba6"},
    "Gestures": {
        "palp": "#b58317", "coag": "#ce4a47", "grasp-open": "#e580b0", "grasp-close": "#e6a88d",
        "cut-foam": "#7f4211", "cut-teflon": "#9d0f64", "cut-string": "#252525"},
}
COLORS = {lab: c for g in GROUPS.values() for lab, c in g.items()}
ORDER = list(COLORS)
NAMES = {"in": "In", "out": "Out", "approach": "Approach", "retract": "Retract",
         "grasp-open-free": "Grasp open free", "grasp-close-free": "Grasp close free",
         "cut-open-free": "Cut open free", "cut-close-free": "Cut close free",
         "palp": "Palp", "coag": "Coag", "grasp-open": "Grasp open", "grasp-close": "Grasp close",
         "cut-foam": "Cut foam", "cut-teflon": "Cut teflon", "cut-string": "Cut string"}


def set_style(font_size=8):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"],
                         "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "font.size": font_size})


# ================= DISENO COMUN DE FIGURAS UMAP =================
FIG_W_CM, FIG_H_CM = 18.2, 9.0     # mismo tamano para las Figs. 7, 8 y 9
MAX_ROWS = 3                       # maximo de etiquetas por columna de leyenda
MARGINS = dict(left=0.04, right=0.99, top=0.92, bottom=0.27, wspace=0.04)


def add_legend(ax, handles):
    import math
    ncol = math.ceil(len(handles) / MAX_ROWS)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=ncol,
              frameon=False, handletextpad=0.3, columnspacing=1.0, labelspacing=0.3, borderaxespad=0)
