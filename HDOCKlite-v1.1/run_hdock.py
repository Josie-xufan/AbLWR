import os
import subprocess
from tqdm import tqdm
import pandas as pd
import numpy as np
import re
from tqdm import tqdm
import json
import random

valid_pattern = re.compile(r'^[ACDEFGHIKLMNPQRSTVWYX]+$')
def is_valid_sequence(seq):
    return bool(valid_pattern.match(seq))
def load_all_data():
    """
    Step1: data loading
    """
    Ab_Ag_Aff_data = pd.read_csv('../dataset/Ab_Ag_Pairs.csv')


    """
    Step2: prepare dbID_matrix, |Ag_seq|(4265) x |Ab_seq|(22691)
    """
    dbID_filepath = "../dataset/matrix_dbID.npy"
    if not os.path.exists(dbID_filepath):
        Ag_seq_set = sorted(list(set(Ab_Ag_Aff_data["Ag_seq"])))
        Ab_seq_set = sorted(list(set(Ab_Ag_Aff_data["Ab_seq"])))
        Ab_Ag_Aff_data["Ag_seq_idx"] = pd.Categorical(Ab_Ag_Aff_data["Ag_seq"], categories=Ag_seq_set).codes
        Ab_Ag_Aff_data["Ab_seq_idx"] = pd.Categorical(Ab_Ag_Aff_data["Ab_seq"], categories=Ab_seq_set).codes
        N_Ag = len(Ag_seq_set)
        N_Ab = len(Ab_seq_set)

        dbID_matrix = np.full((N_Ag, N_Ab), -1, dtype=np.int32)
        ag_indices = Ab_Ag_Aff_data["Ag_seq_idx"].to_numpy()
        ab_indices = Ab_Ag_Aff_data["Ab_seq_idx"].to_numpy()
        db_values  = Ab_Ag_Aff_data["dbID"].to_numpy(dtype=np.int32)
        dbID_matrix[ag_indices, ab_indices] = db_values
        np.save(dbID_filepath, dbID_matrix)
        print(f"Finished saving matrix_dbID.npy")            
    else:
        Ag_seq_set = sorted(list(set(Ab_Ag_Aff_data["Ag_seq"])))
        Ab_seq_set = sorted(list(set(Ab_Ag_Aff_data["Ab_seq"])))
        Ab_Ag_Aff_data["Ag_seq_idx"] = pd.Categorical(Ab_Ag_Aff_data["Ag_seq"], categories=Ag_seq_set).codes
        Ab_Ag_Aff_data["Ab_seq_idx"] = pd.Categorical(Ab_Ag_Aff_data["Ab_seq"], categories=Ab_seq_set).codes
        dbID_matrix = np.load(dbID_filepath)
        print(f"Load matrix_dbID.npy")

    return Ag_seq_set, Ab_seq_set, dbID_matrix, Ab_Ag_Aff_data


base_path = "dataset/AbAg_HDOCK_structure_smallset"
Ab_base_path = "dataset/antibody_structure"
Ag_base_path = "dataset/antigen_structure"
_, _, _, Ab_Ag_Aff_data = load_all_data()
K=5

# ======================== random split ========================== #
print(f"\033[31mLoading the sampled data and preparing for the test set...\033[0m")
data_sampling_path = "fold_0_data_sampling_split.json"
with open(data_sampling_path, "r") as f:
    data_sampling_dict = json.load(f)
test_sampling = data_sampling_dict.get("testset")


# # ======================== Ag-based / Ab-based-cluster0 / Ab-based-cluster05 ========================== #
# print(f"\033[31mLoading the sampled data and preparing for the test set...\033[0m")
# data_sampling_path = "hard_ab_split_data_AbAgsampling_split.json"
# with open(data_sampling_path, "r") as f:
#     data_sampling_dict = json.load(f)
# test_sampling = data_sampling_dict.get("testset")



INDEX_FILE = os.path.join(os.path.dirname(data_sampling_path),"test_hdock_samllset_fold0.npy")
if not os.path.exists(INDEX_FILE):
    print("📝 索引文件不存在，正在生成...")
    rng = np.random.RandomState(42)
    random_indices = rng.choice(len(test_sampling), size=50, replace=False)
    np.save(INDEX_FILE, random_indices)
    print(f"✅ 已生成并保存索引到: {INDEX_FILE}")
    print(f"   - 总数: {len(random_indices)}")
else:
    print(f"📂 正在加载已保存的索引: {INDEX_FILE}")
    random_indices = np.load(INDEX_FILE)
test_set = set(np.concatenate([test_sampling[i][0:K] for i in random_indices]).tolist())
print(f"\n✅ 测试集准备完成，共 {len(test_set)} 个样本")
Ab_Ag_Aff_data_selected = Ab_Ag_Aff_data[Ab_Ag_Aff_data["dbID"].isin(test_set)].reset_index(drop=True)
# ===================================================================================== 



# ====================================== 单线程工作 ======================================== #
for _, row in tqdm(Ab_Ag_Aff_data_selected.iterrows(), total=Ab_Ag_Aff_data_selected.shape[0]):
    dbID = row["dbID"]
    ag_idx = row["Ag_seq_idx"]
    ab_idx = row["Ab_seq_idx"]

    Ab_fpath = os.path.join(Ab_base_path, f"Ab_{ab_idx:05d}.pdb")
    Ag_fpath = os.path.join(Ag_base_path, f"Ag_{ag_idx:05d}.pdb")
    Ab_Ag_fpath = os.path.join(base_path, f"AbAg_{dbID:05d}")

    hdock_out_file = f"{Ab_Ag_fpath}_Hdock.out"
    top1_pdb_file = f"{Ab_Ag_fpath}_Complex.pdb"
    if os.path.exists(top1_pdb_file): continue

    hdock_command = f"./hdock {Ab_fpath} {Ag_fpath} -out Hdock.out"
    subprocess.run(hdock_command, shell=True, check=True)
    createpl_command = f"./createpl Hdock.out model_1.pdb -nmax 1 -complex -models"
    subprocess.run(createpl_command, shell=True, check=True)
    print(f"Running HDOCK for:\n  Antibody: {Ab_fpath}\n  Antigen: {Ag_fpath}\n  Output Directory: {Ab_Ag_fpath}")

    os.rename("Hdock.out", hdock_out_file)
    os.rename("model_1.pdb", top1_pdb_file)
# ====================================== 单线程工作 ======================================== #


