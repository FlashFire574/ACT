import os
import yaml
import pickle
import torch
import numpy as np
from copy import deepcopy
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from einops import rearrange
import act
from act.policy import ACTPolicy
from act.utils import set_seed, compute_dict_mean, detach_dict
from act.imitate_episodes import train_bc, forward_pass  # reuse existing functions

# --------------------------
# Load config
# --------------------------
config_path = os.path.join(os.path.dirname(act.__file__), "config/act_config.yaml")
with open(config_path, "r") as f:
    config_yaml = yaml.safe_load(f)

# --------------------------
# Set seeds and device
# --------------------------
set_seed(42)
device = torch.device(config_yaml.get("device", "cuda:0"))

# --------------------------
# Load dataset
# --------------------------
dataset_path = os.path.join(os.path.dirname(act.__file__), "data/processed/demo1.pkl")
with open(dataset_path, "rb") as f:
    data = pickle.load(f)

# Expecting data dict: {'images': ..., 'qpos': ..., 'actions': ...}
episode = data[0]  # first (and only) episode
images = torch.tensor(episode['images'], dtype=torch.float32, device=device) / 255.0
qpos   = torch.tensor(episode['states'], dtype=torch.float32, device=device)
actions = torch.tensor(episode['actions'], dtype=torch.float32, device=device)

dataset = TensorDataset(images, qpos, actions, torch.zeros(len(actions), dtype=torch.float32, device=device))  # last tensor is is_pad placeholder
batch_size = config_yaml['training']['batch_size']
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# --------------------------
# Policy setup
# --------------------------
policy_config = config_yaml['model'].copy()
policy_config.update({
    'lr': config_yaml['training']['learning_rate'],
    'num_queries': config_yaml['model']['num_queries'],
    'hidden_dim': config_yaml['model']['hidden_dim'],
})

policy = ACTPolicy(policy_config).to(device)

# --------------------------
# Checkpoint dir
# --------------------------
ckpt_dir = "./outputs/checkpoints"
os.makedirs(ckpt_dir, exist_ok=True)

# --------------------------
# Train
# --------------------------
train_info = train_bc(
    train_dataloader=dataloader,
    val_dataloader=dataloader,  # same for now
    config={
        'num_epochs': config_yaml['training']['num_epochs'],
        'ckpt_dir': ckpt_dir,
        'seed': 42,
        'policy_class': 'ACT',
        'policy_config': policy_config
    }
)

best_epoch, min_val_loss, best_state_dict = train_info
ckpt_path = os.path.join(ckpt_dir, f"policy_best.ckpt")
torch.save(best_state_dict, ckpt_path)
print(f"Training done. Best checkpoint saved: {ckpt_path}, val_loss={min_val_loss:.5f}")