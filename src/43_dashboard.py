"""FIRECOMMANDER | Step 43. Interactive dashboard: prediction -> zone risk -> crews.

    .venv/Scripts/python.exe -m streamlit run src/43_dashboard.py

Needs the Step 40 reference models and the Step 41 outputs.
Shows clean development tiles only; eval.zarr is not opened.
"""
import importlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from matplotlib.colors import ListedColormap

final = importlib.import_module("37_final_eval")
alloc = importlib.import_module("41_allocation")

NAME, SEEDS = "v5b_n6000", final.SEEDS
RESULTS = alloc.OUT / f"{NAME}_seeds{'-'.join(map(str, SEEDS))}"
ZONE_NAMES = [f"{row}{col}" for row in "ABCD" for col in range(1, 5)]
FIRE, UNKNOWN = "#d03b3b", "#9ec5f4"
STRATEGIES = {
    "U-Net prediction": "U-Net tahmini",
    "today's fire + 2 px margin": "Bugünkü yangın + 2 px",
    "persistence (today's fire)": "Bugünkü yangın",
    "random zones": "Rastgele bölgeler",
    "oracle (true next-day fire)": "Kusursuz bilgi",
}


@st.cache_resource(show_spinner="Modeller yükleniyor...")
def load_models():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return alloc.load_models(NAME, SEEDS, device), device


@st.cache_data
def load_index():
    with np.load(RESULTS / "dev_allocations.npz") as f:
        tiles, fire = f["tile"], f["fire"]
    with np.load(RESULTS / "calibration.npz") as f:
        calibration = f["x"], f["y"]
    return tiles, fire.sum(1), calibration, pd.read_csv(RESULTS / "comparison.csv")


@st.cache_data(show_spinner="Karo okunuyor...")
def load_tile(tile):
    models, device = load_models()
    x, truth, valid = final.load("train", np.array([tile]))
    score = alloc.predict(models, x, device)[0]
    calibration = load_index()[2]
    elevation = x[0, final.data.INPUT_CHANNELS.index("elevation")].numpy()
    return elevation, x[0, 0].numpy(), np.interp(score, *calibration), truth[0], valid[0]


def draw(ax, title, image, crews=None, **style):
    shown = ax.imshow(image, interpolation="nearest", **style)
    ax.set_title(title, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    for line in range(16, 64, 16):
        ax.axhline(line - 0.5, color="#8a8a86", lw=0.6)
        ax.axvline(line - 0.5, color="#8a8a86", lw=0.6)
    if crews is not None:
        for zone, count in enumerate(crews):
            if count:
                row, col = divmod(zone, 4)
                ax.text(col * 16 + 7.5, row * 16 + 7.5, str(count), ha="center", va="center",
                        fontsize=11, fontweight="bold", color="white",
                        bbox=dict(boxstyle="circle,pad=0.3", fc="#104281", ec="white", lw=1.5))
    return shown


def overlay(ax, mask, color):
    ax.imshow(np.ma.masked_where(~mask, mask), cmap=ListedColormap([color]), interpolation="nearest")


def main():
    st.set_page_config(page_title="FIRECOMMANDER", layout="wide")
    st.title("FIRECOMMANDER")
    st.caption("Ertesi gün yangın yayılımı tahmini ve ekip dağıtımı (NDWS karoları, 64×64 km)")

    if not (RESULTS / "calibration.npz").exists():
        st.error("Sonuç dosyaları yok. Önce `python src/41_allocation.py` çalıştırın.")
        st.stop()
    tiles, next_fire, _, comparison = load_index()

    if "tile" not in st.session_state:
        st.session_state.tile = int(tiles[np.argsort(next_fire)[int(len(tiles) * 0.9)]])
    with st.sidebar:
        if st.button("Rastgele karo", width="stretch"):
            st.session_state.tile = int(np.random.default_rng().choice(tiles))
        tile = st.selectbox("Karo", [int(t) for t in tiles], key="tile")
        total = st.slider("Ekip sayısı", 1, 20, alloc.CREWS)
        reveal = st.toggle("Ertesi gün gerçekte ne oldu?", value=False)
        st.caption(f"Her bölgeye en fazla {alloc.CAPACITY} ekip. Ekip faydaları "
                   "(0,50 / 0,25 / 0,10) varsayımdır, ölçülmüş söndürme etkisi değildir.")

    elevation, today, probability, truth, valid = load_tile(tile)
    risk = alloc.zone_sum(probability[None])
    crews = alloc.allocate(risk, total)[0]

    figure, axes = plt.subplots(1, 3, figsize=(11, 4.2), layout="constrained")
    draw(axes[0], "Bugün: yangın (kırmızı) ve yükselti", elevation, cmap="Greys")
    overlay(axes[0], today == 1, FIRE)
    overlay(axes[0], today == -1, UNKNOWN)
    shown = draw(axes[1], "Tahmin: ertesi gün yangın olasılığı ve ekipler", probability, crews,
                 cmap="Oranges", vmin=0, vmax=max(0.3, float(probability.max())))
    figure.colorbar(shown, ax=axes[1], shrink=0.8)
    if reveal:
        draw(axes[2], "Ertesi gün: gerçek yangın", elevation, crews, cmap="Greys")
        overlay(axes[2], truth & valid, FIRE)
        overlay(axes[2], ~valid, UNKNOWN)
    else:
        axes[2].axis("off")
        axes[2].text(0.5, 0.5, "Gerçek sonuç gizli", ha="center", va="center", color="#52514e")
    st.pyplot(figure)
    plt.close(figure)
    st.caption("Açık mavi: uydu verisi olmayan piksel. Daire içindeki sayı: o bölgeye atanan ekip. "
               "Bölgeler satır A–D (üstten), sütun 1–4 (soldan).")

    fire = alloc.zone_sum((truth & valid)[None].astype(float))
    table = pd.DataFrame({"Bölge": ZONE_NAMES, "Beklenen yangın pikseli": risk[0].round(1), "Ekip": crews})
    if reveal:
        table["Gerçek yangın pikseli"] = fire[0].astype(int)
        if fire.sum() == 0:
            st.info("Bu karoda ertesi gün yangın gözlenmedi.")
        else:
            nearby = torch.nn.functional.max_pool2d(
                torch.from_numpy((today == 1).astype(np.float32))[None, None], 5, 1, 2)[0].numpy()
            best = (fire * alloc.CUMULATIVE[alloc.allocate(fire, total)]).sum()
            simple = alloc.allocate(alloc.zone_sum(nearby), total)
            left, middle, right = st.columns(3)
            left.metric("U-Net dağıtımı",
                        f"%{100 * (fire[0] * alloc.CUMULATIVE[crews]).sum() / best:.0f}")
            middle.metric("Basit yöntem",
                          f"%{100 * (fire * alloc.CUMULATIVE[simple]).sum() / best:.0f}")
            right.metric("Kapsanan yangın",
                         f"%{100 * fire[0][crews > 0].sum() / fire.sum():.0f}")
            st.caption("İlk iki değer: kusursuz bilgiyle yapılan dağıtıma oran. Basit yöntem: bugünkü yangın "
                       "ve 2 piksellik çevresi. Kapsanan yangın: ekip giden bölgelerdeki gerçek yangının payı.")
    st.subheader("Bölgeler")
    st.dataframe(table.sort_values("Beklenen yangın pikseli", ascending=False),
                 hide_index=True, width="stretch")

    st.subheader("Genel başarı (tüm geliştirme karoları)")
    overall = comparison.pivot(index="Strategy", columns="Crews", values="OfOracle")
    overall = overall.loc[list(STRATEGIES)].rename(index=STRATEGIES)
    overall.columns = [f"{c} ekip" for c in overall.columns]
    overall.index.name = "Yöntem"
    st.dataframe((overall * 100).round(1), width="stretch")
    st.caption(f"Kusursuz dağıtıma oran (%), ertesi gün yangın olan {int(comparison['Tiles'].iloc[0])} karo.")


main()
