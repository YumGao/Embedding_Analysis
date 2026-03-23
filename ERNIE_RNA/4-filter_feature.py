import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import h5py
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import seaborn as sns
import os
# === Step 1: Load the data ===
os.chdir("/home/nanoribo/RandomsetAna/embedding/")

def feature_filtering(df,rsd=0.6,tumi=120):
    df = df[df["len"]==130]
    print("Before filtering",df.shape)

    filtered_df = df[(df["r_squared"]>=rsd) & (df["total_UMI"]>=tumi) & (df["half_life"]<=25)]
    print("After filtering:",filtered_df.shape)
    filtered_ref_ids = filtered_df["ref_ids"].to_list()

    # Create a set for faster lookup
    filtered_set = set(filtered_ref_ids)
    return filtered_set 

# === Step 4: Add metadata columns to the same H5 file ===
h5_path = "./output/ernie_cls/ERNIE_cls_embeddings_130nt.h5"
# Load embeddings
with h5py.File(h5_path, "r") as h5f:
    embeddings = h5f["embeddings"][:]
    print(embeddings.shape)
    # 挤压维度，变成 (N, 768)
    embeddings = embeddings.squeeze(1)
    print(f"Squeezed embeddings shape: {embeddings.shape}")
    ref_ids = h5f["ref_ids"][:].astype(str)
    half_life = h5f["half_life"][:]
    half_life_bin = h5f["half_life_bin"][:].astype(str)



# build filter
feature_csv_path = "/home/nanoribo/NGSprocessing/CELL_IVT/feature/mRNA_halflife_highquaset_allparas.csv"
exclude_cols = ["sequence", "SS"]
df= pd.read_csv(feature_csv_path, usecols=lambda col: col not in exclude_cols)



filtered_set  = feature_filtering(df,rsd=0.6,tumi=120)
filtered_set  = feature_filtering(df,rsd=0.6,tumi=240)

# Create mask: True for entries in filtered_ref_ids
mask = np.array([r in filtered_set for r in ref_ids])
# Apply mask
filtered_embeddings = embeddings[mask]
filtered_ref_ids = ref_ids[mask]
filtered_half_life = half_life[mask]
print(f"Filtered {filtered_embeddings.shape[0]} samples out of {embeddings.shape[0]}")

# Bin half_life into 10 quantile-based bins (deciles)
half_life_bin_10 = pd.qcut(filtered_half_life, q=10, labels=[f'D{i+1}' for i in range(10)], duplicates='drop')
print(half_life_bin_10.value_counts().sort_index())


import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

def plot_pca(embeddings, half_life, title='2D PCA Visualization', cmap='viridis'):
    pca = PCA(n_components=2)
    embeddings_2d = pca.fit_transform(embeddings)

    plt.figure(figsize=(15, 12))
    sc = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1],
                     c=half_life, cmap=cmap, alpha=0.7, s=5)
    plt.colorbar(sc, label='Half-life')
    plt.title(title)
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_tsne(embeddings, half_life, title='2D t-SNE Visualization', cmap='viridis', perplexity=30, random_state=42):
    tsne = TSNE(n_components=2, random_state=random_state, perplexity=perplexity)
    embeddings_2d = tsne.fit_transform(embeddings)

    plt.figure(figsize=(15, 12))
    sc = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1],
                     c=half_life, cmap=cmap, alpha=0.7, s=5)
    plt.colorbar(sc, label='Half-life')
    plt.title(title)
    plt.xlabel('t-SNE Component 1')
    plt.ylabel('t-SNE Component 2')
    plt.grid(True)
    plt.tight_layout()
    plt.show()


plot_pca(filtered_embeddings, filtered_half_life, title='PCA of Filtered Embeddings')
plot_tsne(filtered_embeddings, filtered_half_life_bin, title='t-SNE of Filtered Embeddings')


def plot_pca_class(embeddings, class_labels, title='PCA Colored by Class', palette=None):
    pca = PCA(n_components=2)
    embeddings_2d = pca.fit_transform(embeddings)

    unique_classes = np.unique(class_labels)
    if palette is None:
        # Use default color cycle or viridis with distinct colors
        palette = plt.cm.get_cmap('Set2', len(unique_classes))

    plt.figure(figsize=(12, 10))

    for i, cls in enumerate(unique_classes):
        mask = class_labels == cls
        plt.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1],
                    label=cls, alpha=0.7, s=10,
                    color=palette(i))

    plt.legend(title='Half-life Bin')
    plt.title(title)
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
plot_pca_class(filtered_embeddings, filtered_half_life_bin)# build filter

plot_pca_class(filtered_embeddings, filtered_half_life_bin_10)