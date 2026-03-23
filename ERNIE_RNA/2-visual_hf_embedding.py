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
# Load selected IDs
with open('input/highquaset_len130_idsonly.txt') as f:
    selected_ids = [line.strip() for line in f]

# Load half-life metadata
meta_df = pd.read_csv('./input/mRNA_halflife_highquaset_withfeatures.csv',usecols=['ref_ids', 'half_life'])
# Keep the same order as in the embedding file
meta_df = (meta_df[meta_df['ref_ids'].isin(selected_ids)]
           .set_index('ref_ids')
           .loc[selected_ids]
           .reset_index())

assert meta_df["ref_ids"].to_list()==selected_ids

meta_df.columns
# 假设用4个区间（quartiles）
bins = np.quantile(meta_df['half_life'], [0, 0.25, 0.5, 0.75, 1.0])
print("Bins:", bins)

# 按区间分类
meta_df['half_life_bin'] = pd.cut(meta_df['half_life'], bins=bins, include_lowest=True,
                                  labels=['Q1', 'Q2', 'Q3', 'Q4'])
meta_df

# === Step 4: Add metadata columns to the same H5 file ===
h5_path = "./output/ernie_cls/ERNIE_cls_embeddings_130nt.h5"

with h5py.File(h5_path, "a") as h5f:
    for col in ["ref_ids", "half_life", "half_life_bin"]:
        data = meta_df[col].values

        # Remove existing dataset if it already exists
        if col in h5f:
            del h5f[col]

        # Convert string or categorical columns to fixed-length bytes
        if data.dtype == object or str(data.dtype).startswith("category"):
            data = np.array(data.astype(str), dtype="S")

        # Create dataset
        h5f.create_dataset(col, data=data)

print("Added ref_ids, half_life, and half_life_bin to H5 file successfully.")

