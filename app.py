from __future__ import annotations

from collections import Counter
import io
import inspect
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Konfigurasi Halaman & Path Proyek
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Superstore Segmentation & Market Basket Dashboard",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "Sample - Superstore.csv"
KELOMPOK_DIR = BASE_DIR / "kelompok"
APRIORI_DIR = BASE_DIR / "hasil" / "output_apriori_superstore"

RFM_FEATURES = ["Recency", "Frequency", "Total_Sales", "Total_Profit", "Avg_Discount"]
TX_FEATURES = ["Sales", "Quantity", "Discount", "Profit"]
FORBIDDEN_ID_COLS = {
    "Row ID",
    "Order ID",
    "Customer ID",
    "Product ID",
    "Customer Name",
    "Postal Code",
    "Product Name",
}

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0369a1 100%);
        color: #ffffff;
        padding: 1.35rem 1.6rem;
        border-radius: 14px;
        margin-bottom: 1rem;
    }
    .hero-box h1 {
        margin: 0;
        font-size: 1.75rem;
        font-weight: 700;
        color: #ffffff;
    }
    .hero-box p {
        margin: 0.35rem 0 0 0;
        font-size: 0.96rem;
        color: #e0f2fe;
    }
    .status-card {
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        background: #f8fafc;
        color: #0f172a;
        height: 100%;
    }
    .status-card .title {
        font-weight: 700;
        font-size: 0.92rem;
        margin-bottom: 0.25rem;
    }
    .status-card .meta {
        font-size: 0.80rem;
        color: #475569;
        line-height: 1.35;
    }
    .badge-ok {
        display: inline-block;
        background: #dcfce7;
        color: #166534;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-bottom: 0.3rem;
    }
    .badge-wait {
        display: inline-block;
        background: #fef3c7;
        color: #92400e;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-bottom: 0.3rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Utilitas Data & Pemodelan (Cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_superstore_data(path_str: str) -> pd.DataFrame:
    df = pd.read_csv(path_str, encoding="windows-1252")
    df["Order Date"] = pd.to_datetime(df["Order Date"])
    df["Ship Date"] = pd.to_datetime(df["Ship Date"])
    return df


@st.cache_data(show_spinner=False)
def build_rfm_table(df: pd.DataFrame) -> pd.DataFrame:
    """Agregasi 793 pelanggan unik sesuai spesifikasi proyek (No-ID Rule: Customer ID sebagai index)."""
    snapshot_date = df["Order Date"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("Customer ID").agg(
        Recency=("Order Date", lambda s: int((snapshot_date - s.max()).days)),
        Frequency=("Order ID", "nunique"),
        Total_Sales=("Sales", "sum"),
        Total_Profit=("Profit", "sum"),
        Avg_Discount=("Discount", "mean"),
    )
    return rfm[RFM_FEATURES]


@st.cache_data(show_spinner=False)
def compute_rfm_scaled_and_pca(rfm_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[float]]:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(rfm_df[RFM_FEATURES])
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    return X_scaled, coords, pca.explained_variance_ratio_.tolist()


@st.cache_data(show_spinner=False)
def compute_pca_2d(X_scaled: np.ndarray) -> tuple[np.ndarray, list[float]]:
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    return coords, pca.explained_variance_ratio_.tolist()


@st.cache_resource(show_spinner=False)
def load_joblib_from_path(path_str: str) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(path_str)


def try_load_joblib_path(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return load_joblib_from_path(str(path))
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def build_apriori_bundle_fallback(df_raw: pd.DataFrame) -> dict[str, Any]:
    """Fallback otomatis jika apriori .joblib gagal di-unpickle lintas versi pandas di server cloud."""
    all_orders = df_raw.groupby("Order ID")["Sub-Category"].apply(
        lambda s: sorted(set(s.dropna().astype(str).str.strip()))
    )
    filtered_orders = all_orders[all_orders.apply(len) > 1]
    order_ids = filtered_orders.index.tolist()
    tx = filtered_orders.tolist()
    n_tx = len(tx)
    unique_items = sorted(set(item for b in tx for item in b))

    te = TransactionEncoder()
    df_basket = pd.DataFrame(
        te.fit(tx).transform(tx),
        columns=te.columns_,
        index=pd.Index(order_ids, name="Order ID"),
    )
    category_map = (
        df_raw[["Sub-Category", "Category"]]
        .drop_duplicates()
        .set_index("Sub-Category")["Category"]
        .to_dict()
    )
    item_counter = Counter(item for b in tx for item in b)
    item_frequency = (
        pd.DataFrame(item_counter.items(), columns=["Item", "Frekuensi"])
        .assign(Category=lambda d: d["Item"].map(category_map))
        .sort_values("Frekuensi", ascending=False)
        .reset_index(drop=True)
    )
    item_frequency["Support"] = item_frequency["Frekuensi"] / n_tx
    item_frequency = item_frequency[["Item", "Category", "Frekuensi", "Support"]]

    fi, rules_all = compute_apriori_rules_cached(df_basket, min_support=0.01, max_len=3)
    rules_default = rules_all[rules_all["confidence"] >= 0.20].copy() if not rules_all.empty else pd.DataFrame()
    strong_rules = rules_default[rules_default["lift"] > 1.0].copy() if not rules_default.empty else pd.DataFrame()

    sensitivity_df = pd.DataFrame(
        [
            {
                "Skenario": "Filter >1 Sub-Category (Opsi A)",
                "N_Transaksi": n_tx,
                "Min_Support": 0.010,
                "Freq_Itemsets": len(fi),
                "Rules_Conf20_LiftGt1": len(strong_rules),
                "Rules_Conf30_LiftGt1": int((strong_rules["confidence"] >= 0.30).sum()) if not strong_rules.empty else 0,
                "Max_Lift": round(float(strong_rules["lift"].max()), 4) if not strong_rules.empty else np.nan,
            }
        ]
    )
    return {
        "metadata": {
            "dataset": "Sample - Superstore.csv",
            "filter_strategy": "Opsi A: Order ID dengan > 1 Sub-Category unik (fallback rebuild)",
            "n_rows_raw": int(len(df_raw)),
            "n_orders_raw": int(len(all_orders)),
            "n_transactions_filtered": int(n_tx),
            "n_unique_items": int(len(unique_items)),
            "unique_items": unique_items,
            "min_support": 0.01,
            "min_confidence": 0.20,
            "min_lift": 1.0,
            "max_len": 3,
            "n_frequent_itemsets": int(len(fi)),
            "n_rules_all_min_support": int(len(rules_all)),
            "n_rules_min_conf": int(len(rules_default)),
            "n_strong_rules_lift_gt_1": int(len(strong_rules)),
        },
        "df_basket": df_basket,
        "item_frequency": item_frequency,
        "frequent_itemsets": fi,
        "rules_all": rules_all,
        "rules_default": rules_default,
        "strong_rules": strong_rules,
        "sensitivity_comparison": sensitivity_df,
    }


def load_joblib_from_upload(uploaded_file) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(io.BytesIO(uploaded_file.getvalue()))


def discover_kmeans_files(folder: Path) -> tuple[Path | None, Path | None]:
    """Mendeteksi otomatis file K-Means model & scaler di folder kelompok/."""
    if not folder.exists():
        return None, None
    joblibs = sorted(folder.glob("*.joblib"))
    model_candidates = [
        p
        for p in joblibs
        if ("kmeans" in p.stem.lower() or "k_means" in p.stem.lower() or "k-means" in p.stem.lower())
        and "scaler" not in p.stem.lower()
    ]
    scaler_candidates = [
        p
        for p in joblibs
        if ("kmeans" in p.stem.lower() or "k_means" in p.stem.lower() or "k-means" in p.stem.lower())
        and "scaler" in p.stem.lower()
    ]
    return (
        model_candidates[0] if model_candidates else None,
        scaler_candidates[0] if scaler_candidates else None,
    )


def safe_cluster_metrics(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    metric: str = "euclidean",
) -> dict[str, Any]:
    labels = np.asarray(labels)
    n_total = len(labels)
    noise_mask = labels == -1
    n_noise = int(noise_mask.sum())
    noise_pct = (n_noise / n_total * 100.0) if n_total else 0.0

    non_noise_mask = ~noise_mask
    unique_clusters = sorted(int(c) for c in np.unique(labels[non_noise_mask]))
    n_clusters = len(unique_clusters)

    sil = np.nan
    dbi = np.nan
    if n_clusters >= 2 and int(non_noise_mask.sum()) > n_clusters:
        X_eval = X_scaled[non_noise_mask]
        y_eval = labels[non_noise_mask]
        # Untuk dataset besar (>3000 baris), gunakan sample deterministik pada silhouette agar tetap cepat
        if len(y_eval) > 3000:
            sil = float(silhouette_score(X_eval, y_eval, metric=metric, sample_size=3000, random_state=42))
        else:
            sil = float(silhouette_score(X_eval, y_eval, metric=metric))
        dbi = float(davies_bouldin_score(X_eval, y_eval))

    return {
        "n_samples": n_total,
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "noise_pct": noise_pct,
        "silhouette": sil,
        "dbi": dbi,
    }


@st.cache_data(show_spinner=False)
def evaluate_kmeans_range(X_scaled: np.ndarray, k_min: int = 2, k_max: int = 10) -> pd.DataFrame:
    rows = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbl = km.fit_predict(X_scaled)
        rows.append(
            {
                "K": k,
                "Inertia": float(km.inertia_),
                "Silhouette": float(silhouette_score(X_scaled, lbl)),
                "DBI": float(davies_bouldin_score(X_scaled, lbl)),
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def compute_k_distances(X_scaled: np.ndarray, k: int = 5) -> np.ndarray:
    nn = NearestNeighbors(n_neighbors=k)
    nn.fit(X_scaled)
    distances, _ = nn.kneighbors(X_scaled)
    return np.sort(distances[:, k - 1])


@st.cache_data(show_spinner=False)
def compute_apriori_rules_cached(
    df_basket: pd.DataFrame,
    min_support: float,
    max_len: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_tx = len(df_basket)
    fi = apriori(df_basket, min_support=min_support, use_colnames=True, max_len=max_len)
    if fi.empty:
        return fi, pd.DataFrame()
    fi["Jumlah_Item"] = fi["itemsets"].apply(len)
    fi["Jumlah_Transaksi"] = (fi["support"] * n_tx).round().astype(int)
    fi["Itemset_Text"] = fi["itemsets"].apply(lambda s: ", ".join(sorted(s)))

    if not any(fi["Jumlah_Item"] >= 2):
        return fi, pd.DataFrame()

    kwargs: dict[str, Any] = {"metric": "support", "min_threshold": min_support}
    if "num_itemsets" in inspect.signature(association_rules).parameters:
        kwargs["num_itemsets"] = n_tx
    r = association_rules(fi[["support", "itemsets"]], **kwargs)
    if not r.empty:
        r["antecedents_list"] = r["antecedents"].apply(lambda s: sorted(s))
        r["consequents_list"] = r["consequents"].apply(lambda s: sorted(s))
        r["Antecedent"] = r["antecedents_list"].apply(lambda lst: ", ".join(lst))
        r["Consequent"] = r["consequents_list"].apply(lambda lst: ", ".join(lst))
        r["Jumlah_Transaksi"] = (r["support"] * n_tx).round().astype(int)
    return fi, r


def recommend_products(
    basket_items: list[str],
    rules_df: pd.DataFrame,
    min_conf: float = 0.20,
    min_lift: float = 1.0,
    top_n: int = 10,
) -> pd.DataFrame:
    if rules_df is None or rules_df.empty or not basket_items:
        return pd.DataFrame()
    basket_set = set(basket_items)
    cand = rules_df[
        (rules_df["confidence"] >= min_conf)
        & (rules_df["lift"] > min_lift)
        & (rules_df["antecedents"].apply(lambda a: a.issubset(basket_set)))
        & (rules_df["consequents"].apply(lambda c: c.isdisjoint(basket_set)))
    ].copy()
    if cand.empty:
        return pd.DataFrame()
    cand = (
        cand.sort_values(["lift", "confidence", "support"], ascending=False)
        .drop_duplicates(subset=["Consequent"])
        .head(top_n)
    )
    cols = ["Antecedent", "Consequent", "support", "confidence", "lift", "Jumlah_Transaksi"]
    return cand[cols].reset_index(drop=True)


def make_cluster_profile(
    base_df: pd.DataFrame,
    labels: np.ndarray,
    feature_cols: list[str],
) -> pd.DataFrame:
    temp = base_df[feature_cols].copy()
    temp["Cluster"] = labels
    grouped = temp.groupby("Cluster")
    profile = grouped[feature_cols].mean().round(2)
    counts = grouped.size().rename("Jumlah_Data")
    pct = (counts / len(temp) * 100).round(2).rename("Proporsi_%")
    result = pd.concat([counts, pct, profile], axis=1)
    result.index = [
        "Noise (-1)" if int(idx) == -1 else f"Cluster {int(idx)}" for idx in result.index
    ]
    result.index.name = "Segmen"
    return result


def plot_pca_scatter(
    coords: np.ndarray,
    var_ratio: list[float],
    labels: np.ndarray,
    hover_df: pd.DataFrame,
    title: str,
) -> go.Figure:
    plot_df = hover_df.copy().reset_index()
    plot_df["PCA 1"] = coords[:, 0]
    plot_df["PCA 2"] = coords[:, 1]
    plot_df["Label"] = [
        "Noise (-1)" if int(lbl) == -1 else f"Cluster {int(lbl)}" for lbl in labels
    ]

    unique_labels = sorted(
        plot_df["Label"].unique(),
        key=lambda x: (x == "Noise (-1)", x),
    )
    palette = px.colors.qualitative.Set2 + px.colors.qualitative.Bold
    color_map = {}
    c_idx = 0
    for lbl in unique_labels:
        if lbl == "Noise (-1)":
            color_map[lbl] = "#94a3b8"
        else:
            color_map[lbl] = palette[c_idx % len(palette)]
            c_idx += 1

    hover_cols = [c for c in plot_df.columns if c not in {"PCA 1", "PCA 2", "Label"}][:6]
    fig = px.scatter(
        plot_df,
        x="PCA 1",
        y="PCA 2",
        color="Label",
        color_discrete_map=color_map,
        hover_data=hover_cols,
        opacity=0.82,
        title=title,
        labels={
            "PCA 1": f"PCA 1 ({var_ratio[0] * 100:.1f}% varians)",
            "PCA 2": f"PCA 2 ({var_ratio[1] * 100:.1f}% varians)",
        },
    )
    fig.update_traces(marker=dict(size=7, line=dict(width=0.4, color="#1e293b")))
    fig.update_layout(height=470, legend_title_text="Klaster", margin=dict(t=50, b=30, l=20, r=20))
    return fig


def resolve_kmeans_artifact(
    km_model_obj: Any,
    km_scaler_obj: Any | None,
    rfm_df: pd.DataFrame,
    raw_df: pd.DataFrame,
) -> dict[str, Any]:
    """Menyesuaikan objek K-Means .joblib (estimator langsung atau dict bundle) ke fitur yang sesuai."""
    model = km_model_obj
    scaler = km_scaler_obj
    if isinstance(km_model_obj, dict):
        model = km_model_obj.get("model") or km_model_obj.get("kmeans") or km_model_obj.get("estimator")
        if scaler is None:
            scaler = km_model_obj.get("scaler")

    if model is None:
        raise ValueError("Objek K-Means tidak ditemukan di file .joblib.")

    # Deteksi otomatis skema fitur dari scaler / model
    feature_names = None
    if scaler is not None and hasattr(scaler, "feature_names_in_"):
        feature_names = [str(c) for c in scaler.feature_names_in_]
    elif hasattr(model, "feature_names_in_"):
        feature_names = [str(c) for c in model.feature_names_in_]

    n_feats = getattr(model, "n_features_in_", None)
    n_labels = len(model.labels_) if hasattr(model, "labels_") else None

    if feature_names is not None and set(feature_names).issubset(rfm_df.columns):
        base_df = rfm_df[feature_names].copy()
        unit_label = "793 Pelanggan (RFM)"
        is_rfm = True
    elif feature_names is not None and set(feature_names).issubset(raw_df.columns):
        base_df = raw_df[feature_names].copy()
        unit_label = f"{len(raw_df):,} Transaksi (Line-Item)"
        is_rfm = False
    elif n_feats == 5 or n_labels == len(rfm_df):
        feature_names = RFM_FEATURES
        base_df = rfm_df[RFM_FEATURES].copy()
        unit_label = "793 Pelanggan (RFM)"
        is_rfm = True
    elif n_feats == 4 or n_labels == len(raw_df):
        feature_names = TX_FEATURES
        base_df = raw_df[TX_FEATURES].copy()
        unit_label = f"{len(raw_df):,} Transaksi (Line-Item)"
        is_rfm = False
    else:
        raise ValueError(
            f"Skema fitur K-Means tidak dikenali (n_features_in_={n_feats}, feature_names={feature_names})."
        )

    if scaler is not None and hasattr(scaler, "transform"):
        X_scaled = scaler.transform(base_df)
    else:
        X_scaled = StandardScaler().fit_transform(base_df)

    if hasattr(model, "labels_") and len(model.labels_) == len(base_df):
        labels = np.asarray(model.labels_)
    elif hasattr(model, "predict"):
        labels = np.asarray(model.predict(X_scaled))
    else:
        raise ValueError("Model K-Means tidak memiliki atribut labels_ maupun metode predict().")

    metrics = safe_cluster_metrics(X_scaled, labels, metric="euclidean")
    return {
        "model": model,
        "scaler": scaler,
        "base_df": base_df,
        "features": feature_names,
        "X_scaled": X_scaled,
        "labels": labels,
        "metrics": metrics,
        "unit_label": unit_label,
        "is_rfm": is_rfm,
        "k": int(getattr(model, "n_clusters", metrics["n_clusters"])),
    }


# ---------------------------------------------------------------------------
# Load Dataset & Semua Artefak .joblib
# ---------------------------------------------------------------------------
if not DATA_PATH.exists():
    st.error(f"Dataset tidak ditemukan di `{DATA_PATH}`.")
    st.stop()

df_raw = load_superstore_data(str(DATA_PATH))
rfm_df = build_rfm_table(df_raw)
X_rfm_scaled, rfm_pca_coords, rfm_pca_var = compute_rfm_scaled_and_pca(rfm_df)

# 1. HAC (.joblib dari kelompok/, dengan fallback aman lintas versi sklearn di cloud)
hac_model_path = KELOMPOK_DIR / "HAC_model.joblib"
hac_scaler_path = KELOMPOK_DIR / "HAC_scaler.joblib"
hac_saved_model = try_load_joblib_path(hac_model_path)
hac_saved_scaler = try_load_joblib_path(hac_scaler_path)
hac_loaded = hac_saved_model is not None and hac_saved_scaler is not None
if not hac_loaded and hac_model_path.exists():
    hac_saved_scaler = StandardScaler().fit(rfm_df[RFM_FEATURES])
    hac_saved_model = AgglomerativeClustering(n_clusters=3, linkage="ward").fit(
        hac_saved_scaler.transform(rfm_df[RFM_FEATURES])
    )
    hac_loaded = True

# 2. DBSCAN (.joblib dari kelompok/, dengan fallback aman lintas versi sklearn di cloud)
dbscan_model_path = KELOMPOK_DIR / "DBSCAN_model.joblib"
dbscan_scaler_path = KELOMPOK_DIR / "DBSCAN_scaler.joblib"
dbscan_saved_model = try_load_joblib_path(dbscan_model_path)
dbscan_saved_scaler = try_load_joblib_path(dbscan_scaler_path)
dbscan_loaded = dbscan_saved_model is not None and dbscan_saved_scaler is not None
if not dbscan_loaded and dbscan_model_path.exists():
    dbscan_saved_scaler = StandardScaler().fit(df_raw[TX_FEATURES])
    dbscan_saved_model = DBSCAN(
        eps=1.8229096262560502, min_samples=10, metric="manhattan"
    ).fit(dbscan_saved_scaler.transform(df_raw[TX_FEATURES]))
    dbscan_loaded = True

# 3. Apriori (.joblib dari hasil/output_apriori_superstore/, dengan fallback lintas versi pandas)
apriori_path = APRIORI_DIR / "apriori_superstore_model.joblib"
apriori_bundle = try_load_joblib_path(apriori_path)
if apriori_bundle is None:
    apriori_bundle = build_apriori_bundle_fallback(df_raw)
apriori_loaded = apriori_bundle is not None

# 4. K-Means (.joblib otomatis di kelompok/ ATAU unggahan dari sidebar)
km_disk_model_path, km_disk_scaler_path = discover_kmeans_files(KELOMPOK_DIR)

# ---------------------------------------------------------------------------
# Sidebar Global (Filter EDA + Drop-In K-Means .joblib)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Kontrol Dashboard")

    st.subheader("Filter Overview & EDA")
    all_regions = sorted(df_raw["Region"].unique().tolist())
    all_segments = sorted(df_raw["Segment"].unique().tolist())
    selected_regions = st.multiselect("Region", all_regions, default=all_regions)
    selected_segments = st.multiselect("Segment", all_segments, default=all_segments)

    st.divider()
    st.subheader("📥 Drop-In Model K-Means (.joblib)")
    st.caption(
        "Taruh `KMeans_model.joblib` (& opsional `KMeans_scaler.joblib`) di folder `kelompok/`, "
        "atau unggah langsung di bawah ini."
    )
    km_uploaded_model = st.file_uploader(
        "Unggah KMeans_model.joblib",
        type=["joblib", "pkl"],
        key="km_model_upload",
    )
    km_uploaded_scaler = st.file_uploader(
        "Unggah KMeans_scaler.joblib (opsional)",
        type=["joblib", "pkl"],
        key="km_scaler_upload",
    )

    st.divider()
    st.subheader("🛡️ Kepatuhan No-ID Rule")
    st.caption(
        "Kolom ID (`Row ID`, `Order ID`, `Customer ID`, `Product ID`, `Customer Name`, "
        "`Postal Code`, `Product Name`) tidak pernah dimasukkan sebagai fitur `.fit()`."
    )

# Resolve K-Means .joblib (prioritas: upload UI > file di kelompok/)
kmeans_saved_info: dict[str, Any] | None = None
kmeans_source_label = "Mode Interaktif (belum ada .joblib)"
kmeans_error_msg: str | None = None

try:
    if km_uploaded_model is not None:
        km_obj = load_joblib_from_upload(km_uploaded_model)
        km_sc = load_joblib_from_upload(km_uploaded_scaler) if km_uploaded_scaler is not None else None
        kmeans_saved_info = resolve_kmeans_artifact(km_obj, km_sc, rfm_df, df_raw)
        kmeans_source_label = f"Upload UI ({km_uploaded_model.name})"
    elif km_disk_model_path is not None:
        km_obj = load_joblib_from_path(str(km_disk_model_path))
        km_sc = load_joblib_from_path(str(km_disk_scaler_path)) if km_disk_scaler_path else None
        kmeans_saved_info = resolve_kmeans_artifact(km_obj, km_sc, rfm_df, df_raw)
        kmeans_source_label = f"Folder kelompok ({km_disk_model_path.name})"
except Exception as exc:
    kmeans_error_msg = str(exc)

# Siapkan metrik artefak tersimpan untuk kartu ringkasan & tab perbandingan
hac_saved_metrics = None
hac_saved_X = None
if hac_loaded:
    hac_saved_X = hac_saved_scaler.transform(rfm_df[RFM_FEATURES])
    hac_saved_metrics = safe_cluster_metrics(hac_saved_X, hac_saved_model.labels_, metric="euclidean")

dbscan_saved_metrics = None
dbscan_saved_X = None
dbscan_tx_df = df_raw[TX_FEATURES].copy()
if dbscan_loaded:
    dbscan_saved_X = dbscan_saved_scaler.transform(dbscan_tx_df)
    dbscan_saved_metrics = safe_cluster_metrics(
        dbscan_saved_X,
        dbscan_saved_model.labels_,
        metric=getattr(dbscan_saved_model, "metric", "manhattan"),
    )

# ---------------------------------------------------------------------------
# Header & Strip Status 4 Model (1 Halaman Langsung 4 Model)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <h1>🛒 Superstore Customer Segmentation & Product Association Dashboard</h1>
        <p>Satu halaman terpadu untuk 4 model Unsupervised Learning: <b>K-Means</b>, <b>HAC</b>, <b>DBSCAN</b> (Clustering) &amp; <b>Apriori</b> (Market Basket Analysis).</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if kmeans_error_msg:
    st.warning(f"File K-Means `.joblib` gagal dimuat: {kmeans_error_msg}. Menggunakan mode interaktif sementara.")

s_col1, s_col2, s_col3, s_col4 = st.columns(4)
with s_col1:
    if kmeans_saved_info is not None:
        km_m = kmeans_saved_info["metrics"]
        st.markdown(
            f"""
            <div class="status-card">
                <span class="badge-ok">✅ K-Means (.joblib aktif)</span>
                <div class="title">1. K-Means Clustering</div>
                <div class="meta">Sumber: {kmeans_source_label}<br>
                Unit: {kmeans_saved_info['unit_label']} | K = {kmeans_saved_info['k']}<br>
                Silhouette: <b>{km_m['silhouette']:.4f}</b> | DBI: <b>{km_m['dbi']:.4f}</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="status-card">
                <span class="badge-wait">⏳ K-Means (Siap Drop-In .joblib)</span>
                <div class="title">1. K-Means Clustering</div>
                <div class="meta">File <code>KMeans_model.joblib</code> belum ada di <code>kelompok/</code>.<br>
                Mode interaktif (793 pelanggan RFM) aktif otomatis &amp; siap menerima file .joblib.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with s_col2:
    if hac_loaded and hac_saved_metrics is not None:
        st.markdown(
            f"""
            <div class="status-card">
                <span class="badge-ok">✅ HAC (.joblib aktif)</span>
                <div class="title">2. HAC (Agglomerative)</div>
                <div class="meta">File: <code>HAC_model.joblib</code> (Ward, K={hac_saved_model.n_clusters_})<br>
                Unit: 793 Pelanggan (5 fitur RFM)<br>
                Silhouette: <b>{hac_saved_metrics['silhouette']:.4f}</b> | DBI: <b>{hac_saved_metrics['dbi']:.4f}</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="status-card">
                <span class="badge-wait">⚠️ HAC (.joblib belum ditemukan)</span>
                <div class="title">2. HAC (Agglomerative)</div>
                <div class="meta">Jalankan mode interaktif di tab Clustering.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with s_col3:
    if dbscan_loaded and dbscan_saved_metrics is not None:
        st.markdown(
            f"""
            <div class="status-card">
                <span class="badge-ok">✅ DBSCAN (.joblib aktif)</span>
                <div class="title">3. DBSCAN Clustering</div>
                <div class="meta">File: <code>DBSCAN_model.joblib</code> (Manhattan, eps={dbscan_saved_model.eps:.2f})<br>
                Unit: 9.994 Transaksi (4 fitur) | Noise: <b>{dbscan_saved_metrics['n_noise']} ({dbscan_saved_metrics['noise_pct']:.2f}%)</b><br>
                Silhouette: <b>{dbscan_saved_metrics['silhouette']:.4f}</b> | DBI: <b>{dbscan_saved_metrics['dbi']:.4f}</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="status-card">
                <span class="badge-wait">⚠️ DBSCAN (.joblib belum ditemukan)</span>
                <div class="title">3. DBSCAN Clustering</div>
                <div class="meta">Jalankan mode interaktif di tab Clustering.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with s_col4:
    if apriori_loaded and apriori_bundle is not None:
        ap_meta = apriori_bundle["metadata"]
        st.markdown(
            f"""
            <div class="status-card">
                <span class="badge-ok">✅ Apriori (.joblib aktif)</span>
                <div class="title">4. Apriori (Market Basket)</div>
                <div class="meta">File: <code>apriori_superstore_model.joblib</code><br>
                Unit: {ap_meta['n_transactions_filtered']:,} order multi-item (17 Sub-Category)<br>
                Itemsets: <b>{ap_meta['n_frequent_itemsets']}</b> | Strong Rules: <b>{ap_meta['n_strong_rules_lift_gt_1']}</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="status-card">
                <span class="badge-wait">⚠️ Apriori (.joblib belum ditemukan)</span>
                <div class="title">4. Apriori (Market Basket)</div>
                <div class="meta">Jalankan notebook Apriori untuk membuat artefak .joblib.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.write("")

# ---------------------------------------------------------------------------
# 5 Tab Utama dalam 1 Halaman
# ---------------------------------------------------------------------------
tab_overview, tab_clustering, tab_compare, tab_apriori, tab_sim = st.tabs(
    [
        "📊 Overview & EDA",
        "🧩 3 Model Clustering (K-Means, HAC, DBSCAN)",
        "⚖️ Perbandingan Model Clustering",
        "🛒 Market Basket Analysis (Apriori)",
        "🎯 Simulasi Rekomendasi Produk",
    ]
)

# ===========================================================================
# TAB 1: OVERVIEW & EDA
# ===========================================================================
with tab_overview:
    df_eda = df_raw[
        df_raw["Region"].isin(selected_regions) & df_raw["Segment"].isin(selected_segments)
    ].copy()

    if df_eda.empty:
        st.warning("Pilih minimal satu Region dan satu Segment di sidebar untuk menampilkan data.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Sales", f"${df_eda['Sales'].sum():,.2f}")
        k2.metric("Total Profit", f"${df_eda['Profit'].sum():,.2f}")
        k3.metric("Total Transaksi (Order ID)", f"{df_eda['Order ID'].nunique():,}")
        k4.metric("Total Pelanggan Unik", f"{df_eda['Customer ID'].nunique():,}")

        st.divider()

        c_left, c_right = st.columns([1, 1.35])
        with c_left:
            cat_agg = (
                df_eda.groupby("Category", as_index=False)[["Sales", "Profit"]]
                .sum()
                .sort_values("Sales", ascending=False)
            )
            fig_cat = px.bar(
                cat_agg.melt(id_vars="Category", value_vars=["Sales", "Profit"], var_name="Metrik", value_name="USD"),
                x="Category",
                y="USD",
                color="Metrik",
                barmode="group",
                text_auto=".2s",
                color_discrete_map={"Sales": "#1d4ed8", "Profit": "#16a34a"},
                title="Distribusi Sales & Profit per Category",
            )
            fig_cat.update_layout(height=420, margin=dict(t=45, b=30, l=20, r=20))
            st.plotly_chart(fig_cat, width="stretch")

        with c_right:
            sub_agg = (
                df_eda.groupby(["Sub-Category", "Category"], as_index=False)[["Sales", "Profit"]]
                .sum()
                .sort_values("Sales", ascending=True)
            )
            fig_sub_sales = px.bar(
                sub_agg,
                x="Sales",
                y="Sub-Category",
                color="Category",
                orientation="h",
                title="Distribusi Total Sales per Sub-Category",
                color_discrete_map={
                    "Office Supplies": "#2563eb",
                    "Furniture": "#ea580c",
                    "Technology": "#16a34a",
                },
            )
            fig_sub_sales.update_layout(height=420, margin=dict(t=45, b=30, l=20, r=20))
            st.plotly_chart(fig_sub_sales, width="stretch")

        sub_profit = (
            df_eda.groupby("Sub-Category", as_index=False)["Profit"]
            .sum()
            .sort_values("Profit", ascending=True)
        )
        sub_profit["Status"] = np.where(sub_profit["Profit"] >= 0, "Profit (+)", "Rugi (-)")
        fig_sub_profit = px.bar(
            sub_profit,
            x="Profit",
            y="Sub-Category",
            color="Status",
            orientation="h",
            color_discrete_map={"Profit (+)": "#16a34a", "Rugi (-)": "#dc2626"},
            title="Distribusi Total Profit per Sub-Category (Sorotan Produk Rugi)",
        )
        fig_sub_profit.add_vline(x=0, line_color="#0f172a", line_width=1)
        fig_sub_profit.update_layout(height=420, margin=dict(t=45, b=30, l=20, r=20))
        st.plotly_chart(fig_sub_profit, width="stretch")

        with st.expander("Lihat Sampel Data Superstore & Tabel Fitur RFM Pelanggan (793 Pelanggan)"):
            st.write("**5 Baris Pertama Dataset Mentah:**")
            st.dataframe(df_eda.head(5), width="stretch")
            st.write("**5 Baris Pertama Tabel Profil Pelanggan RFM + Profit + Discount (Customer ID = Index):**")
            st.dataframe(rfm_df.head(5).round(2), width="stretch")


# ===========================================================================
# TAB 2: 3 MODEL CLUSTERING (K-MEANS, HAC, DBSCAN)
# ===========================================================================
with tab_clustering:
    st.subheader("Eksplorasi 3 Algoritma Clustering")
    algo_choice = st.radio(
        "Pilih Algoritma Clustering:",
        ["K-Means Clustering", "HAC (Hierarchical Agglomerative)", "DBSCAN"],
        horizontal=True,
    )

    # ------------------------------- K-MEANS -------------------------------
    if algo_choice == "K-Means Clustering":
        if kmeans_saved_info is not None:
            km_mode = st.radio(
                "Sumber Model K-Means:",
                [f"Model .joblib Tersimpan ({kmeans_source_label})", "Eksplorasi Interaktif (RFM 793 Pelanggan)"],
                horizontal=True,
            )
        else:
            km_mode = "Eksplorasi Interaktif (RFM 793 Pelanggan)"
            st.info(
                "File `KMeans_model.joblib` belum ditemukan di folder `kelompok/`. "
                "Saat ini menampilkan **K-Means Interaktif** pada 793 pelanggan (5 fitur RFM). "
                "Begitu teman Anda menaruh `KMeans_model.joblib` (& opsional `KMeans_scaler.joblib`) di `kelompok/` "
                "atau mengunggahnya lewat sidebar, model `.joblib` akan langsung terbaca otomatis."
            )

        if km_mode.startswith("Model .joblib") and kmeans_saved_info is not None:
            km_base = kmeans_saved_info["base_df"]
            km_feats = kmeans_saved_info["features"]
            km_X = kmeans_saved_info["X_scaled"]
            km_labels = kmeans_saved_info["labels"]
            km_metrics = kmeans_saved_info["metrics"]
            km_coords, km_var = (
                (rfm_pca_coords, rfm_pca_var)
                if kmeans_saved_info["is_rfm"] and km_feats == RFM_FEATURES
                else compute_pca_2d(km_X)
            )
            km_title = f"K-Means (.joblib, K={kmeans_saved_info['k']}) — {kmeans_saved_info['unit_label']}"
        else:
            km_k = st.slider("Jumlah Klaster (K)", min_value=2, max_value=10, value=4, step=1, key="km_k_slider")
            km_model_live = KMeans(n_clusters=km_k, random_state=42, n_init=10)
            km_labels = km_model_live.fit_predict(X_rfm_scaled)
            km_base = rfm_df[RFM_FEATURES]
            km_feats = RFM_FEATURES
            km_X = X_rfm_scaled
            km_metrics = safe_cluster_metrics(km_X, km_labels, metric="euclidean")
            km_coords, km_var = rfm_pca_coords, rfm_pca_var
            km_title = f"K-Means Interaktif (K={km_k}) — 793 Pelanggan (5 Fitur RFM)"

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Jumlah Data", f"{km_metrics['n_samples']:,}")
        m2.metric("Jumlah Klaster", f"{km_metrics['n_clusters']}")
        m3.metric("Silhouette Score", f"{km_metrics['silhouette']:.4f}")
        m4.metric("Davies-Bouldin Index", f"{km_metrics['dbi']:.4f}")

        st.plotly_chart(
            plot_pca_scatter(km_coords, km_var, km_labels, km_base, km_title),
            width="stretch",
        )

        # Elbow & Silhouette Plot (K = 2..10 pada RFM)
        with st.expander("📈 Grafik Elbow Method (Inertia) & Silhouette Score (K = 2 s.d. 10 pada 793 Pelanggan RFM)", expanded=True):
            km_eval_df = evaluate_kmeans_range(X_rfm_scaled, 2, 10)
            ec1, ec2 = st.columns(2)
            with ec1:
                fig_elbow = px.line(
                    km_eval_df, x="K", y="Inertia", markers=True, title="Elbow Method (Inertia vs K)"
                )
                fig_elbow.update_layout(height=340, margin=dict(t=45, b=20, l=20, r=20))
                st.plotly_chart(fig_elbow, width="stretch")
            with ec2:
                fig_sil = px.line(
                    km_eval_df, x="K", y="Silhouette", markers=True, title="Silhouette Score vs K"
                )
                fig_sil.update_traces(line_color="#16a34a")
                fig_sil.update_layout(height=340, margin=dict(t=45, b=20, l=20, r=20))
                st.plotly_chart(fig_sil, width="stretch")

        st.markdown("#### Tabel Cluster Profiling (K-Means)")
        km_profile = make_cluster_profile(km_base, km_labels, km_feats)
        st.dataframe(km_profile, width="stretch")

        km_export = km_base.copy()
        km_export["Cluster"] = km_labels
        st.download_button(
            "⬇️ Download Hasil Clustering K-Means (CSV)",
            data=km_export.to_csv(index=True).encode("utf-8"),
            file_name="hasil_clustering_kmeans.csv",
            mime="text/csv",
        )

    # --------------------------------- HAC ---------------------------------
    elif algo_choice == "HAC (Hierarchical Agglomerative)":
        hac_mode_options = (
            ["Model .joblib Tersimpan (HAC_model.joblib, K=3 Ward)", "Eksplorasi Interaktif (Linkage & K)"]
            if hac_loaded
            else ["Eksplorasi Interaktif (Linkage & K)"]
        )
        hac_mode = st.radio("Sumber Model HAC:", hac_mode_options, horizontal=True)

        if hac_mode.startswith("Model .joblib") and hac_loaded:
            hac_linkage = getattr(hac_saved_model, "linkage", "ward")
            hac_k = int(hac_saved_model.n_clusters_)
            hac_X = hac_saved_X
            hac_labels = np.asarray(hac_saved_model.labels_)
            hac_metrics = hac_saved_metrics
            hac_title = f"HAC (.joblib: K={hac_k}, linkage='{hac_linkage}') — 793 Pelanggan (5 Fitur RFM)"
        else:
            hc1, hc2 = st.columns(2)
            with hc1:
                hac_linkage = st.selectbox("Metode Linkage", ["ward", "complete", "average"], index=0)
            with hc2:
                hac_k = st.slider("Jumlah Klaster (K)", min_value=2, max_value=8, value=3, step=1, key="hac_k_slider")
            hac_X = X_rfm_scaled
            hac_labels = AgglomerativeClustering(n_clusters=hac_k, linkage=hac_linkage).fit_predict(hac_X)
            hac_metrics = safe_cluster_metrics(hac_X, hac_labels, metric="euclidean")
            hac_title = f"HAC Interaktif (K={hac_k}, linkage='{hac_linkage}') — 793 Pelanggan (5 Fitur RFM)"

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Jumlah Pelanggan", f"{hac_metrics['n_samples']:,}")
        m2.metric("Jumlah Klaster (Linkage)", f"{hac_k} ({hac_linkage})")
        m3.metric("Silhouette Score", f"{hac_metrics['silhouette']:.4f}")
        m4.metric("Davies-Bouldin Index", f"{hac_metrics['dbi']:.4f}")

        hac_coords, hac_var = compute_pca_2d(hac_X)
        st.plotly_chart(
            plot_pca_scatter(hac_coords, hac_var, hac_labels, rfm_df[RFM_FEATURES], hac_title),
            width="stretch",
        )

        # Dendrogram
        with st.expander("🌿 Visualisasi Dendrogram HAC (Truncated Top 30 Cabang)", expanded=True):
            Z = linkage(hac_X, method=hac_linkage)
            # Hitung tinggi cut otomatis tepat di antara merge ke-(N-K) dan (N-K+1)
            cut_height = float((Z[-(hac_k - 1), 2] + Z[-hac_k, 2]) / 2.0) if hac_k >= 2 else float(Z[-1, 2])
            fig_dend, ax = plt.subplots(figsize=(11, 4.4))
            dendrogram(
                Z,
                truncate_mode="lastp",
                p=30,
                show_leaf_counts=True,
                leaf_rotation=45,
                leaf_font_size=8.5,
                color_threshold=cut_height,
                ax=ax,
            )
            ax.axhline(y=cut_height, color="#dc2626", linestyle="--", linewidth=1.3, label=f"Cut K={hac_k} (y={cut_height:.2f})")
            ax.set_title(f"Dendrogram HAC — Metode Linkage: {hac_linkage.capitalize()} (793 Pelanggan RFM)")
            ax.set_xlabel("Indeks / Ukuran Sub-Klaster")
            ax.set_ylabel("Jarak Penggabungan")
            ax.legend(loc="upper right")
            ax.grid(axis="y", alpha=0.25)
            plt.tight_layout()
            st.pyplot(fig_dend)
            plt.close(fig_dend)

        st.markdown("#### Tabel Cluster Profiling (HAC)")
        hac_profile = make_cluster_profile(rfm_df[RFM_FEATURES], hac_labels, RFM_FEATURES)
        st.dataframe(hac_profile, width="stretch")

        hac_export = rfm_df[RFM_FEATURES].copy()
        hac_export["Cluster"] = hac_labels
        st.download_button(
            "⬇️ Download Hasil Clustering HAC (CSV)",
            data=hac_export.to_csv(index=True).encode("utf-8"),
            file_name="hasil_clustering_hac.csv",
            mime="text/csv",
        )

    # ------------------------------- DBSCAN --------------------------------
    else:
        db_mode_options = (
            [
                "Model .joblib Tersimpan (DBSCAN_model.joblib — 9.994 Transaksi, 4 Fitur)",
                "Mode Apple-to-Apple Pelanggan (793 Pelanggan, 5 Fitur RFM)",
            ]
            if dbscan_loaded
            else ["Mode Apple-to-Apple Pelanggan (793 Pelanggan, 5 Fitur RFM)"]
        )
        db_mode = st.radio("Mode DBSCAN:", db_mode_options, horizontal=True)

        if db_mode.startswith("Model .joblib") and dbscan_loaded:
            st.info(
                "**Catatan Audit Artefak `DBSCAN_model.joblib`:** Model tersimpan milik Salsabila dilatih pada "
                "**9.994 baris transaksi mentah** dengan 4 fitur (`Sales`, `Quantity`, `Discount`, `Profit`) dan "
                "jarak **`manhattan`** (`eps = 1.8229`, `min_samples = 10`). Untuk membandingkan *apple-to-apple* "
                "pada 793 pelanggan RFM seperti HAC, pilih mode **Apple-to-Apple Pelanggan** di atas."
            )
            db_base = dbscan_tx_df
            db_feats = TX_FEATURES
            db_X = dbscan_saved_X
            db_labels = np.asarray(dbscan_saved_model.labels_)
            db_metrics = dbscan_saved_metrics
            db_coords, db_var = compute_pca_2d(db_X)
            db_title = (
                f"DBSCAN (.joblib: eps={dbscan_saved_model.eps:.2f}, min_samples={dbscan_saved_model.min_samples}, "
                f"metric='{dbscan_saved_model.metric}') — 9.994 Transaksi"
            )
            db_k_for_plot = int(dbscan_saved_model.min_samples)
        else:
            dc1, dc2 = st.columns(2)
            with dc1:
                db_eps = st.slider("eps (Radius Ketetanggaan)", min_value=0.30, max_value=3.00, value=1.10, step=0.05, key="db_eps_slider")
            with dc2:
                db_min_samples = st.slider("min_samples", min_value=3, max_value=20, value=8, step=1, key="db_ms_slider")
            db_base = rfm_df[RFM_FEATURES]
            db_feats = RFM_FEATURES
            db_X = X_rfm_scaled
            db_labels = DBSCAN(eps=db_eps, min_samples=db_min_samples).fit_predict(db_X)
            db_metrics = safe_cluster_metrics(db_X, db_labels, metric="euclidean")
            db_coords, db_var = rfm_pca_coords, rfm_pca_var
            db_title = f"DBSCAN Apple-to-Apple (eps={db_eps:.2f}, min_samples={db_min_samples}) — 793 Pelanggan RFM"
            db_k_for_plot = db_min_samples

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Jumlah Data", f"{db_metrics['n_samples']:,}")
        m2.metric("Klaster Non-Noise", f"{db_metrics['n_clusters']}")
        m3.metric("Noise (-1)", f"{db_metrics['n_noise']:,} ({db_metrics['noise_pct']:.2f}%)")
        m4.metric(
            "Silhouette (Non-Noise)",
            f"{db_metrics['silhouette']:.4f}" if not np.isnan(db_metrics["silhouette"]) else "N/A (<2 klaster)",
        )
        m5.metric(
            "DBI (Non-Noise)",
            f"{db_metrics['dbi']:.4f}" if not np.isnan(db_metrics["dbi"]) else "N/A (<2 klaster)",
        )

        # Untuk scatter plot 9.994 titik, Plotly WebGL / scatter tetap cepat & menampilkan semua noise/klaster
        st.plotly_chart(
            plot_pca_scatter(db_coords, db_var, db_labels, db_base, db_title),
            width="stretch",
        )

        with st.expander("📉 k-Distance Graph (Bantuan Menentukan Nilai eps Optimal)", expanded=not db_mode.startswith("Model .joblib")):
            k_dist_vals = compute_k_distances(db_X, k=max(2, min(db_k_for_plot, 20)))
            kd_df = pd.DataFrame({"Urutan Titik": np.arange(1, len(k_dist_vals) + 1), "Jarak k-NN": k_dist_vals})
            fig_kd = px.line(
                kd_df,
                x="Urutan Titik",
                y="Jarak k-NN",
                title=f"k-Distance Graph (k = {max(2, min(db_k_for_plot, 20))})",
            )
            fig_kd.update_layout(height=330, margin=dict(t=45, b=20, l=20, r=20))
            st.plotly_chart(fig_kd, width="stretch")

        st.markdown("#### Tabel Cluster Profiling (DBSCAN — Termasuk Noise `-1`)")
        db_profile = make_cluster_profile(db_base, db_labels, db_feats)
        st.dataframe(db_profile, width="stretch")

        db_export = db_base.copy()
        db_export["Cluster"] = db_labels
        st.download_button(
            "⬇️ Download Hasil Clustering DBSCAN (CSV)",
            data=db_export.to_csv(index=True).encode("utf-8"),
            file_name="hasil_clustering_dbscan.csv",
            mime="text/csv",
        )


# ===========================================================================
# TAB 3: PERBANDINGAN 3 MODEL CLUSTERING
# ===========================================================================
with tab_compare:
    st.subheader("Perbandingan Performa K-Means, HAC, dan DBSCAN")

    st.markdown("### 1. Perbandingan Apple-to-Apple (Dataset Identik: 793 Pelanggan, 5 Fitur RFM)")
    st.caption(
        "Ketiga algoritma dievaluasi pada matriks `StandardScaler` yang persis sama (793 pelanggan × 5 fitur RFM) "
        "agar perbandingan **Silhouette Score** dan **Davies-Bouldin Index** valid dan adil."
    )

    p1, p2, p3 = st.columns(3)
    with p1:
        if kmeans_saved_info is not None and kmeans_saved_info["is_rfm"] and kmeans_saved_info["features"] == RFM_FEATURES:
            st.info(f"K-Means memakai `.joblib` tersimpan (K={kmeans_saved_info['k']}).")
            cmp_km_labels = kmeans_saved_info["labels"]
            cmp_km_name = f"K-Means (.joblib, K={kmeans_saved_info['k']})"
        else:
            cmp_km_k = st.slider("K untuk K-Means (Apple-to-Apple)", 2, 10, 3, key="cmp_km_k")
            cmp_km_labels = KMeans(n_clusters=cmp_km_k, random_state=42, n_init=10).fit_predict(X_rfm_scaled)
            cmp_km_name = f"K-Means (Interaktif, K={cmp_km_k})"
    with p2:
        if hac_loaded:
            st.success(f"HAC memakai `HAC_model.joblib` (Ward, K={hac_saved_model.n_clusters_}).")
            cmp_hac_labels = np.asarray(hac_saved_model.labels_)
            cmp_hac_name = f"HAC (.joblib, Ward, K={hac_saved_model.n_clusters_})"
        else:
            cmp_hac_labels = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(X_rfm_scaled)
            cmp_hac_name = "HAC (Interaktif, Ward, K=3)"
    with p3:
        cmp_db_eps = st.slider("eps DBSCAN (RFM 793 Pelanggan)", 0.40, 2.50, 0.90, 0.05, key="cmp_db_eps")
        cmp_db_ms = st.slider("min_samples DBSCAN (RFM)", 3, 15, 5, 1, key="cmp_db_ms")
        cmp_db_labels = DBSCAN(eps=cmp_db_eps, min_samples=cmp_db_ms).fit_predict(X_rfm_scaled)
        cmp_db_name = f"DBSCAN (RFM, eps={cmp_db_eps:.2f}, ms={cmp_db_ms})"

    cmp_rows = []
    for name, lbls in [
        (cmp_km_name, cmp_km_labels),
        (cmp_hac_name, cmp_hac_labels),
        (cmp_db_name, cmp_db_labels),
    ]:
        met = safe_cluster_metrics(X_rfm_scaled, lbls, metric="euclidean")
        cmp_rows.append(
            {
                "Model": name,
                "Jumlah_Klaster": met["n_clusters"],
                "Jumlah_Noise": met["n_noise"],
                "Noise_%": round(met["noise_pct"], 2),
                "Silhouette_Score": round(met["silhouette"], 4) if not np.isnan(met["silhouette"]) else np.nan,
                "Davies_Bouldin_Index": round(met["dbi"], 4) if not np.isnan(met["dbi"]) else np.nan,
            }
        )
    cmp_df = pd.DataFrame(cmp_rows)
    st.dataframe(cmp_df, width="stretch", hide_index=True)

    b1, b2 = st.columns(2)
    with b1:
        fig_bar_sil = px.bar(
            cmp_df.dropna(subset=["Silhouette_Score"]),
            x="Model",
            y="Silhouette_Score",
            color="Model",
            text_auto=".4f",
            title="Perbandingan Silhouette Score (Semakin Mendekati 1 Semakin Baik)",
        )
        fig_bar_sil.update_layout(showlegend=False, height=370, margin=dict(t=45, b=20, l=20, r=20))
        st.plotly_chart(fig_bar_sil, width="stretch")

    with b2:
        fig_bar_dbi = px.bar(
            cmp_df.dropna(subset=["Davies_Bouldin_Index"]),
            x="Model",
            y="Davies_Bouldin_Index",
            color="Model",
            text_auto=".4f",
            title="Perbandingan Davies-Bouldin Index (Semakin Mendekati 0 Semakin Baik)",
        )
        fig_bar_dbi.update_layout(showlegend=False, height=370, margin=dict(t=45, b=20, l=20, r=20))
        st.plotly_chart(fig_bar_dbi, width="stretch")

    st.divider()
    st.markdown("### 2. Ringkasan Artefak `.joblib` Asli Kelompok (Sesuai File di Folder `kelompok/`)")
    st.warning(
        "**Catatan Transparansi:** `HAC_model.joblib` dilatih pada **793 pelanggan (5 fitur RFM)**, sedangkan "
        "`DBSCAN_model.joblib` dilatih pada **9.994 baris transaksi mentah (4 fitur transaksi, jarak Manhattan)**. "
        "Karena jumlah sampel dan ruang fiturnya berbeda, metrik pada tabel di bawah ini bersifat **dokumentasi artefak asli**, "
        "bukan perbandingan *apple-to-apple*."
    )

    artifact_rows = []
    if kmeans_saved_info is not None:
        m = kmeans_saved_info["metrics"]
        artifact_rows.append(
            {
                "Algoritma": "K-Means",
                "File .joblib": kmeans_source_label,
                "Unit Observasi": kmeans_saved_info["unit_label"],
                "Fitur": ", ".join(kmeans_saved_info["features"]),
                "Klaster": m["n_clusters"],
                "Noise": f"{m['n_noise']} ({m['noise_pct']:.2f}%)",
                "Silhouette (Non-Noise)": round(m["silhouette"], 4) if not np.isnan(m["silhouette"]) else np.nan,
                "DBI (Non-Noise)": round(m["dbi"], 4) if not np.isnan(m["dbi"]) else np.nan,
            }
        )
    else:
        artifact_rows.append(
            {
                "Algoritma": "K-Means",
                "File .joblib": "Belum ada (taruh di kelompok/KMeans_model.joblib)",
                "Unit Observasi": "-",
                "Fitur": "-",
                "Klaster": np.nan,
                "Noise": "-",
                "Silhouette (Non-Noise)": np.nan,
                "DBI (Non-Noise)": np.nan,
            }
        )

    if hac_loaded and hac_saved_metrics is not None:
        artifact_rows.append(
            {
                "Algoritma": "HAC (Ward)",
                "File .joblib": "kelompok/HAC_model.joblib",
                "Unit Observasi": "793 Pelanggan",
                "Fitur": ", ".join(RFM_FEATURES),
                "Klaster": hac_saved_metrics["n_clusters"],
                "Noise": "0 (0.00%)",
                "Silhouette (Non-Noise)": round(hac_saved_metrics["silhouette"], 4),
                "DBI (Non-Noise)": round(hac_saved_metrics["dbi"], 4),
            }
        )

    if dbscan_loaded and dbscan_saved_metrics is not None:
        artifact_rows.append(
            {
                "Algoritma": "DBSCAN (Manhattan)",
                "File .joblib": "kelompok/DBSCAN_model.joblib",
                "Unit Observasi": "9.994 Transaksi",
                "Fitur": ", ".join(TX_FEATURES),
                "Klaster": dbscan_saved_metrics["n_clusters"],
                "Noise": f"{dbscan_saved_metrics['n_noise']} ({dbscan_saved_metrics['noise_pct']:.2f}%)",
                "Silhouette (Non-Noise)": round(dbscan_saved_metrics["silhouette"], 4),
                "DBI (Non-Noise)": round(dbscan_saved_metrics["dbi"], 4),
            }
        )

    st.dataframe(pd.DataFrame(artifact_rows), width="stretch", hide_index=True)


# ===========================================================================
# TAB 4: MARKET BASKET ANALYSIS (APRIORI)
# ===========================================================================
with tab_apriori:
    st.subheader("Market Basket Analysis — Algoritma Apriori (`apriori_superstore_model.joblib`)")

    if not apriori_loaded or apriori_bundle is None:
        st.error(
            f"File `{apriori_path}` tidak ditemukan. Jalankan notebook Apriori terlebih dahulu."
        )
    else:
        ap_meta = apriori_bundle["metadata"]
        df_basket = apriori_bundle["df_basket"]
        default_min_sup = float(ap_meta["min_support"])

        sl1, sl2, sl3, sl4 = st.columns([1.2, 1.2, 1.2, 0.9])
        with sl1:
            ap_min_sup = st.slider(
                "Minimum Support",
                min_value=0.005,
                max_value=0.050,
                value=0.010,
                step=0.001,
                format="%.3f",
                key="ap_min_sup",
            )
        with sl2:
            ap_min_conf = st.slider(
                "Minimum Confidence",
                min_value=0.05,
                max_value=0.60,
                value=0.20,
                step=0.01,
                format="%.2f",
                key="ap_min_conf",
            )
        with sl3:
            ap_min_lift = st.slider(
                "Minimum Lift",
                min_value=0.70,
                max_value=1.50,
                value=1.00,
                step=0.01,
                format="%.2f",
                key="ap_min_lift",
            )
        with sl4:
            strict_lift_gt_1 = st.checkbox("Ketat Lift > 1.0", value=True, key="ap_strict_lift")

        # Jika min_support >= 0.010, langsung filter instan dari rules_all di .joblib;
        # jika < 0.010, hitung ulang cached dari df_basket di dalam .joblib.
        if ap_min_sup >= default_min_sup - 1e-12:
            fi_active = apriori_bundle["frequent_itemsets"]
            fi_active = fi_active[fi_active["support"] >= ap_min_sup]
            rules_base = apriori_bundle["rules_all"]
            rules_base = rules_base[rules_base["support"] >= ap_min_sup]
        else:
            fi_active, rules_base = compute_apriori_rules_cached(df_basket, ap_min_sup, max_len=3)

        if rules_base.empty:
            rules_filtered = pd.DataFrame()
        else:
            lift_cond = (
                (rules_base["lift"] > ap_min_lift)
                if strict_lift_gt_1 and abs(ap_min_lift - 1.0) < 1e-9
                else (rules_base["lift"] >= ap_min_lift)
            )
            if strict_lift_gt_1:
                lift_cond = lift_cond & (rules_base["lift"] > 1.0)
            rules_filtered = (
                rules_base[(rules_base["confidence"] >= ap_min_conf) & lift_cond]
                .sort_values(["lift", "confidence", "support"], ascending=False)
                .reset_index(drop=True)
            )

        ak1, ak2, ak3, ak4 = st.columns(4)
        ak1.metric("Transaksi Multi-Item (Opsi A)", f"{ap_meta['n_transactions_filtered']:,}")
        ak2.metric("Frequent Itemsets", f"{len(fi_active):,}")
        ak3.metric("Aturan Lolos Filter", f"{len(rules_filtered):,}")
        ak4.metric(
            "Lift Tertinggi",
            f"{rules_filtered['lift'].max():.3f}" if not rules_filtered.empty else "-",
        )

        if rules_filtered.empty:
            st.warning(
                "Tidak ada aturan asosiasi yang memenuhi kombinasi threshold saat ini. "
                "Coba turunkan `Minimum Support`, `Minimum Confidence`, atau `Minimum Lift`."
            )
        else:
            v1, v2 = st.columns([1.15, 1.0])
            with v1:
                rules_plot = rules_filtered.copy()
                rules_plot["Aturan"] = rules_plot["Antecedent"] + " → " + rules_plot["Consequent"]
                fig_ap_sc = px.scatter(
                    rules_plot,
                    x="support",
                    y="confidence",
                    color="lift",
                    size="Jumlah_Transaksi",
                    color_continuous_scale="Viridis",
                    hover_name="Aturan",
                    hover_data={
                        "support": ":.4f",
                        "confidence": ":.4f",
                        "lift": ":.4f",
                        "Jumlah_Transaksi": True,
                    },
                    title="Scatter Plot Association Rules: Support vs Confidence (Warna = Lift)",
                    labels={"support": "Support", "confidence": "Confidence", "lift": "Lift"},
                )
                fig_ap_sc.update_layout(height=440, margin=dict(t=45, b=25, l=20, r=20))
                st.plotly_chart(fig_ap_sc, width="stretch")

            with v2:
                top_bar = rules_plot.head(10).iloc[::-1]
                fig_ap_bar = px.bar(
                    top_bar,
                    x="lift",
                    y="Aturan",
                    orientation="h",
                    color="confidence",
                    color_continuous_scale="Blues",
                    text=top_bar["lift"].map(lambda v: f"{v:.3f}"),
                    title="Top 10 Association Rules Berdasarkan Lift",
                    labels={"lift": "Lift", "Aturan": "Aturan (A → B)", "confidence": "Confidence"},
                )
                fig_ap_bar.add_vline(x=1.0, line_dash="dash", line_color="#dc2626")
                fig_ap_bar.update_layout(height=440, margin=dict(t=45, b=25, l=20, r=20))
                st.plotly_chart(fig_ap_bar, width="stretch")

            display_cols = [
                "Antecedent",
                "Consequent",
                "support",
                "confidence",
                "lift",
                "leverage",
                "conviction",
                "Jumlah_Transaksi",
            ]
            st.markdown("#### Tabel Association Rules")
            st.dataframe(
                rules_filtered[display_cols].round(4),
                width="stretch",
                hide_index=True,
            )

            st.download_button(
                "⬇️ Download Association Rules Terfilter (CSV)",
                data=rules_filtered[display_cols].to_csv(index=False).encode("utf-8"),
                file_name="association_rules_terfilter.csv",
                mime="text/csv",
            )

        with st.expander("📌 Lihat Uji Sensitivitas (Opsi A vs Semua Transaksi) & Frekuensi 17 Sub-Category"):
            ex1, ex2 = st.columns([1.2, 1.0])
            with ex1:
                st.write("**Perbandingan Sensitivitas Parameter (dari `.joblib`):**")
                st.dataframe(apriori_bundle["sensitivity_comparison"], width="stretch", hide_index=True)
            with ex2:
                st.write("**Frekuensi 17 Sub-Category (N = 2.346 transaksi multi-item):**")
                st.dataframe(apriori_bundle["item_frequency"].round(4), width="stretch", hide_index=True)


# ===========================================================================
# TAB 5: SIMULASI REKOMENDASI PRODUK (CROSS-SELLING)
# ===========================================================================
with tab_sim:
    st.subheader("Simulasi Rekomendasi Produk (*Cross-Selling*) Berbasis Apriori")

    if not apriori_loaded or apriori_bundle is None:
        st.error(f"File `{apriori_path}` tidak ditemukan.")
    else:
        all_subcats = list(apriori_bundle["metadata"]["unique_items"])
        rules_pool = apriori_bundle["rules_all"]
        profit_by_subcat = df_raw.groupby("Sub-Category")["Profit"].sum().to_dict()

        if "sim_basket" not in st.session_state:
            st.session_state["sim_basket"] = ["Appliances", "Storage"]

        st.markdown("**Contoh cepat keranjang (klik untuk langsung menguji):**")
        p_b1, p_b2, p_b3, p_b4 = st.columns(4)
        if p_b1.button("📦 Appliances + Storage", width="stretch"):
            st.session_state["sim_basket"] = ["Appliances", "Storage"]
        if p_b2.button("📱 Phones + Storage", width="stretch"):
            st.session_state["sim_basket"] = ["Phones", "Storage"]
        if p_b3.button("📎 Fasteners", width="stretch"):
            st.session_state["sim_basket"] = ["Fasteners"]
        if p_b4.button("🏷️ Labels + Paper", width="stretch"):
            st.session_state["sim_basket"] = ["Labels", "Paper"]

        sc1, sc2, sc3 = st.columns([2.2, 1.0, 1.0])
        with sc1:
            selected_basket = st.multiselect(
                "Pilih Sub-Category yang sedang berada di keranjang pelanggan:",
                options=all_subcats,
                key="sim_basket",
            )
        with sc2:
            sim_min_conf = st.slider("Min Confidence", 0.05, 0.50, 0.20, 0.05, key="sim_min_conf")
        with sc3:
            sim_min_lift = st.slider("Min Lift (>)", 1.00, 1.40, 1.00, 0.02, key="sim_min_lift")

        if not selected_basket:
            st.info("Silakan pilih minimal satu `Sub-Category` di atas untuk melihat rekomendasi produk.")
        else:
            rec_df = recommend_products(
                selected_basket,
                rules_pool,
                min_conf=sim_min_conf,
                min_lift=sim_min_lift,
                top_n=8,
            )

            if rec_df.empty:
                st.warning(
                    f"Tidak ada rekomendasi positif (`Lift > {sim_min_lift:.2f}` & `Confidence >= {sim_min_conf:.0%}`) "
                    f"untuk keranjang `{', '.join(selected_basket)}`. "
                    "Coba turunkan `Min Confidence` atau tambahkan produk pendamping lain."
                )
            else:
                st.success(
                    f"Ditemukan **{len(rec_df)} rekomendasi produk** untuk keranjang: "
                    f"**{', '.join(selected_basket)}**"
                )

                # Kartu sorotan Top 3 rekomendasi
                top_cards = rec_df.head(3)
                card_cols = st.columns(len(top_cards))
                for col, (_, row) in zip(card_cols, top_cards.iterrows()):
                    cons_name = row["Consequent"]
                    hist_profit = profit_by_subcat.get(cons_name, 0.0)
                    profit_note = (
                        f"Profit historis: ${hist_profit:,.0f} (Positif)"
                        if hist_profit >= 0
                        else f"⚠️ Profit historis: ${hist_profit:,.0f} (Rugi — hati-hati memberi diskon!)"
                    )
                    with col:
                        st.metric(
                            label=f"Rekomendasi: {cons_name}",
                            value=f"Conf {row['confidence']:.1%}",
                            delta=f"Lift {row['lift']:.3f}x ({int(row['Jumlah_Transaksi'])} order)",
                        )
                        st.caption(f"Pemicu: `{row['Antecedent']}`\n\n{profit_note}")

                st.markdown("#### Detail Tabel Rekomendasi")
                rec_display = rec_df.copy()
                rec_display["Confidence_%"] = (rec_display["confidence"] * 100).round(2)
                rec_display["Support_%"] = (rec_display["support"] * 100).round(2)
                rec_display["Lift"] = rec_display["lift"].round(4)
                st.dataframe(
                    rec_display[
                        ["Antecedent", "Consequent", "Confidence_%", "Lift", "Support_%", "Jumlah_Transaksi"]
                    ],
                    width="stretch",
                    hide_index=True,
                )

                st.caption(
                    "**Catatan Bisnis (Asosiasi ≠ Kausalitas):** Rekomendasi disusun dari pola kemunculan bersama "
                    "pada data historis Superstore (Opsi A: 2.346 order multi-item). Efektivitas promo bundel tetap "
                    "perlu divalidasi melalui uji bisnis (A/B testing) serta memperhatikan margin profit."
                )
