
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


RAIZ = Path(__file__).resolve().parents[2]
PASTA = RAIZ / "resultados/coordenadas_cromaticas"

fig, ax = plt.subplots(figsize=(8, 7))

for laser, cor in [
    ("azul", "blue"),
    ("verde", "green")
]:
    df = pd.read_csv(
        PASTA / laser / "coordenadas_rgb_por_imagem.csv"
    ).sort_values("camadas")

    ax.plot(
        df["r_global"],
        df["g_global"],
        "o--",
        color=cor,
        label=f"Laser {laser}",
        markersize=6
    )

    for _, linha in df.iterrows():
        ax.annotate(
            f'n={int(linha["camadas"])}',
            (linha["r_global"], linha["g_global"]),
            xytext=(7, 7),
            textcoords="offset points",
            fontsize=9,
            color=cor
        )

ax.set_xlabel("Coordenada cromática r")
ax.set_ylabel("Coordenada cromática g")
ax.set_title("Diagrama das coordenadas cromáticas RGB")

ax.set_xlim(0, 0.14)
ax.set_ylim(0, 1)

ax.grid(alpha=0.3)
ax.legend()

fig.tight_layout()

fig.savefig(
    PASTA / "diagrama_g_por_r.png",
    dpi=300
)

plt.show()