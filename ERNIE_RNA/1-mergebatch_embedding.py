import os
import numpy as np
import h5py
from tqdm import tqdm
os.chdir("/home/nanoribo/RandomsetAna/embedding/ERNIE-RNA")

batch_dir = "../output/ernie_cls/batch_130nt"
save_path = "../output/ernie_cls/ERNIE_cls_embeddings_130nt.h5"

# 获取文件总数
total_files = len([f for f in os.listdir(batch_dir) if f.endswith(".npy")])
print(f"Found {total_files} batch files.")

# 打开HDF5文件，设置初始shape、支持动态扩展
with h5py.File(save_path, "w") as h5f:
    # 初始化空的dataset，设置maxshape支持自动增长
    dset = h5f.create_dataset(
        "embeddings",
        shape=(0, 1, 768),
        maxshape=(None, 1, 768),
        dtype=np.float32,
        chunks=True  # 开启chunk优化写入速度
    )

    total_written = 0
    for i in tqdm(range(total_files), desc="Merging Batches"):
        file_name = f"highquaset_len130_seqonly_{i}.npy"
        file_path = os.path.join(batch_dir, file_name)

        if not os.path.exists(file_path):
            print(f"Warning: Missing file {file_name}, skipping.")
            continue

        arr = np.load(file_path)  # shape: (B, 1, 768)
        B = arr.shape[0]

        # 增加dataset的大小
        dset.resize(total_written + B, axis=0)
        dset[total_written : total_written + B] = arr
        total_written += B

    print(f"Final shape: {dset.shape}")
    print(f"Saved merged file: {file_path}")
