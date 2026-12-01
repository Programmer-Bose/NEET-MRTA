"""
drl_trans_train_3b.py
---------------------
Transformer-based DRL planner of the Niching-Enhanced Evolutionary-Transformer
(NEET) framework for Multi-Robot Task Allocation.

For the tasks allocated to one robot, the planner jointly generates
    (i)  the task visiting sequence (Transformer encoder + attention decoder), and
    (ii) a per-leg transition velocity (Beta policy conditioned on the decoder
         context and the encoding of the selected destination task).

Training : actor-critic, task ~ Categorical, velocity ~ Beta (both sampled);
           joint log-probability = log p_task + log p_Beta (coefficient 1 for both).
Inference: tasks are sampled (best-of-K is selected by the caller) while the
           per-leg velocity is the deterministic mode of the Beta distribution,
           v~ = (gamma - 1) / (gamma + beta - 2).

Reward   : r = -(w_t * T_tour[s] + w_e * E_m[%]),  with the F450 energy model.
           Tour duration is computed in physical units, t = d / v [s].
Training instances are generated with seeds that never coincide with the
reserved evaluation seeds (23, 42, 71, 254, 321), so evaluation workspaces
are excluded from training.

Requires f450_energy2.py in the same directory.
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pandas as pd
from torch.distributions import Beta, Categorical
from tqdm import tqdm

from f450_energy2 import F450EnergyModel

# Seeds reserved for the evaluation workspaces (never used for training data)
RESERVED_EVAL_SEEDS = {23, 42, 71, 254, 321}


# ##############################################################################
# ACTOR  (Transformer encoder + attention decoder + Beta velocity head)
# ##############################################################################

class Actor(nn.Module):
    def __init__(
        self,
        embedding_dim=256,
        hidden_dim=256,
        input_feature_dim=3,        # (x, y, z) normalised to [0,1]^3
        min_speed=1.5,              # normalised speed bounds -> 15-45 m/s
        max_speed=4.5,
        n_heads=8,
        num_encoder_layers=3
    ):
        """
        Parameters
        ----------
        input_feature_dim : int
            3 -- [x, y, z]. Service time is not an input feature.
        min_speed, max_speed : float
            Normalised speed interval (multiplied by S_speed = 10 m/s -> [15, 45] m/s).
        """
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim    = hidden_dim
        self.min_speed     = min_speed
        self.max_speed     = max_speed

        # Feature embedding (two feed-forward layers)
        self.ff_layer  = nn.Linear(input_feature_dim, embedding_dim)
        self.ff_layer2 = nn.Linear(embedding_dim, embedding_dim)

        # Transformer encoder (multi-head self-attention)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # Decoder context projection: [global context || last visited] -> query
        self.project_context = nn.Linear(embedding_dim * 2, hidden_dim)

        # Additive (pointer) attention over encoder outputs
        self.attention = self._Attention(hidden_dim)

        # Velocity head conditioned on [decoder query || encoding of selected task]
        # -> (gamma, beta) parameters of the Beta distribution (per leg).
        self.velocity_head = nn.Sequential(
            nn.Linear(hidden_dim + embedding_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 2),
        )

    # ------------------------------------------------------------------
    class _Attention(nn.Module):
        def __init__(self, hidden_dim):
            super().__init__()
            self.W1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.W2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.v  = nn.Linear(hidden_dim, 1,          bias=False)

        def forward(self, query, encoder_outputs, mask):
            if query.dim() == 2:
                query = query.unsqueeze(1)

            # score shape: [Batch, Seq_Len]
            score = self.v(torch.tanh(self.W1(encoder_outputs) + self.W2(query))).squeeze(-1)

            # Masked (already visited / depot) nodes cannot be selected
            score[~mask.bool()] = -float('inf')
            return F.softmax(score, dim=-1)

    # ------------------------------------------------------------------
    def forward(self, tasks_data, deterministic_speed=False):
        """
        Parameters
        ----------
        tasks_data : [B, seq_len, 3]
            Coordinates [x, y, z]; index 0 is the robot depot.
        deterministic_speed : bool
            False (training): velocity sampled from the Beta distribution.
            True  (inference): velocity = mode of the Beta distribution.

        Returns
        -------
        tours           : [B, seq_len]    long   (starts at depot index 0)
        speeds          : [B, seq_len-1]  float  (one per task-to-task leg, normalised)
        log_probs_task  : [B, seq_len-1]
        log_probs_speed : [B, seq_len-1]
        encoder_outputs : [B, seq_len, embedding_dim]
        """
        batch_size, seq_len, _ = tasks_data.shape
        device = tasks_data.device

        # ---- Embedding + Transformer encoder -----------------------------
        embedded = F.relu(self.ff_layer(tasks_data))
        embedded = self.ff_layer2(embedded)                           # [B, seq, emb]
        encoder_outputs = self.transformer_encoder(embedded)

        global_context   = encoder_outputs.mean(dim=1)                # [B, emb]
        last_visited_emb = encoder_outputs[:, 0, :]                   # depot embedding

        # Depot is the already-visited start node
        mask = torch.ones(batch_size, seq_len, device=device, dtype=torch.bool)
        mask[:, 0] = False

        log_probs_task_batch  = []
        log_probs_speed_batch = []
        tours_batch  = [torch.zeros(batch_size, dtype=torch.long, device=device)]
        speeds_batch = []

        # |X_m| - 1 selections: exactly one per unvisited task (Algorithm 2)
        for _ in range(seq_len - 1):
            step_context = torch.cat([global_context, last_visited_emb], dim=-1)
            query = self.project_context(step_context).unsqueeze(1)

            attn_weights = self.attention(query, encoder_outputs, mask.clone())
            attn_weights = torch.clamp(attn_weights, min=1e-8)

            task_dist    = Categorical(attn_weights)
            selected_idx = task_dist.sample()                         # [B]

            # Encoder output of the selected destination task
            gather_idx   = selected_idx.unsqueeze(1).unsqueeze(2).expand(-1, 1, self.embedding_dim)
            selected_enc = torch.gather(encoder_outputs, 1, gather_idx).squeeze(1)

            # Velocity conditioned on routing context and destination
            vel_input  = torch.cat([query.squeeze(1), selected_enc], dim=1)
            vel_params = F.softplus(self.velocity_head(vel_input))
            alpha = vel_params[:, 0] + 1.0          # gamma_t
            beta  = vel_params[:, 1] + 1.0          # beta_t
            speed_dist = Beta(alpha, beta)

            if deterministic_speed:
                # Mode of Beta(gamma, beta): (gamma-1)/(gamma+beta-2)  (well defined, gamma,beta > 1)
                sampled_norm = (alpha - 1.0) / (alpha + beta - 2.0)
            else:
                sampled_norm = speed_dist.sample()

            chosen_speed = self.min_speed + (self.max_speed - self.min_speed) * sampled_norm

            log_probs_task_batch.append(task_dist.log_prob(selected_idx))
            log_probs_speed_batch.append(speed_dist.log_prob(sampled_norm))
            tours_batch.append(selected_idx)
            speeds_batch.append(chosen_speed)

            mask.scatter_(1, selected_idx.unsqueeze(-1), False)
            last_visited_emb = selected_enc

        tours           = torch.stack(tours_batch,           dim=1)
        speeds          = torch.stack(speeds_batch,          dim=1)
        log_probs_task  = torch.stack(log_probs_task_batch,  dim=1)
        log_probs_speed = torch.stack(log_probs_speed_batch, dim=1)

        return tours, speeds, log_probs_task, log_probs_speed, encoder_outputs


# ##############################################################################
# CRITIC
# ##############################################################################

class Critic(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, encoder_outputs):
        return self.fc(encoder_outputs.mean(dim=1)).squeeze(-1)


# ##############################################################################
# TRAINING
# ##############################################################################

def train_drl_ac(
    embedding_dim,
    hidden_dim,
    seq_len,
    total_instances,
    batch_size,
    lr,
    epochs,
    w_time=0.5,
    w_energy=0.5,
    load_model_path=None,
    save_model_path='Models/NEET_drl_planner.pth',
):
    """
    Actor-critic training of the Transformer DRL planner.

    seq_len = number of tasks + 1 (depot).
    Reward  = -(w_time * tour duration [s] + w_energy * battery used [%]);
    incomplete tours receive an additional -500 penalty.
    """
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    actor  = Actor(embedding_dim=embedding_dim, hidden_dim=hidden_dim, input_feature_dim=3).to(device)
    critic = Critic(hidden_dim).to(device)

    actor_optim  = optim.AdamW(actor.parameters(),  lr=lr)
    critic_optim = optim.AdamW(critic.parameters(), lr=lr)

    # ---- Checkpoint loading ---------------------------------------------
    if load_model_path and os.path.exists(load_model_path):
        print(f"Loading model from: {load_model_path}")
        checkpoint = torch.load(load_model_path, map_location=device, weights_only=True)
        actor.load_state_dict(checkpoint['actor_state_dict'])
        critic.load_state_dict(checkpoint['critic_state_dict'])
        if 'actor_optimizer_state_dict' in checkpoint:
            actor_optim.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        if 'critic_optimizer_state_dict' in checkpoint:
            critic_optim.load_state_dict(checkpoint['critic_optimizer_state_dict'])
        print("Model loaded successfully.")
    else:
        print("Starting training from scratch.")

    num_batches = (total_instances + batch_size - 1) // batch_size
    n_tasks     = seq_len - 1
    print(f"NEET DRL-planner training: {n_tasks} tasks, {num_batches} batches x {epochs} epoch(s).")

    history = []   # per-batch training curves (reward / losses / makespan / battery)

    for batch_idx in tqdm(range(num_batches)):

        # ---- Data generation: coordinates in [0, 1]^3 -----------------------
        # Seeds are offset so they never coincide with the reserved evaluation seeds.
        data_seed = 1_000_000 + batch_idx
        assert data_seed not in RESERVED_EVAL_SEEDS
        gen = torch.Generator(device=device)
        gen.manual_seed(data_seed)
        tasks_data = torch.rand(batch_size, seq_len, 3, device=device, generator=gen)

        for epoch_idx in range(epochs):

            tours, speeds, log_probs_task, log_probs_speed, encoder_outputs = actor(tasks_data)
            value = critic(encoder_outputs.detach())

            # ---- Tour coordinates in visit order, with return-to-depot ------
            coord_idx        = tours.unsqueeze(-1).expand(-1, -1, 3)
            tour_coords      = torch.gather(tasks_data, 1, coord_idx)
            depot_coords     = tour_coords[:, 0:1, :]
            completed_coords = torch.cat([tour_coords, depot_coords], dim=1)   # [B, seq+1, 3]

            # Return leg re-uses the last chosen speed
            aug_speeds = torch.cat([speeds, speeds[:, -1:]], dim=1)            # [B, seq]

            # ---- Tour duration [s] (t = d / v in physical units) ------------
            total_makespan = F450EnergyModel.travel_time_s(completed_coords, aug_speeds)

            # ---- Battery used E_m [%] (F450 energy model) ------------------
            _, soc_drop = F450EnergyModel.compute_batch(
                completed_coords, aug_speeds, torch.zeros_like(aug_speeds)
            )

            # ---- Tour completeness check -----------------------------------
            unique_tasks_visited = torch.tensor(
                [tours[i, 1:].unique().numel() for i in range(batch_size)], device=device
            )
            tour_completed = (unique_tasks_visited == n_tasks)

            # ---- Reward ----------------------------------------------------
            total_cost = (w_time * total_makespan) + (w_energy * soc_drop)
            rewards    = -total_cost
            rewards[~tour_completed] -= 500.0

            # ---- Advantage actor-critic update -----------------------------
            advantage       = rewards.detach() - value
            advantage       = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
            # Joint log-probability: coefficient 1 for both categorical and Beta terms
            total_log_probs = log_probs_task.sum(dim=1) + log_probs_speed.sum(dim=1)
            actor_loss      = (-total_log_probs * advantage.detach()).mean()
            critic_loss     = advantage.pow(2).mean()

            actor_optim.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), max_norm=1.0)
            actor_optim.step()

            critic_optim.zero_grad()
            critic_loss.backward()
            critic_optim.step()

        history.append({
            'batch': batch_idx + 1,
            'avg_reward': rewards.mean().item(),
            'avg_tour_duration_s': total_makespan.mean().item(),
            'avg_battery_used_pct': soc_drop.mean().item(),
            'actor_loss': actor_loss.item(),
            'critic_loss': critic_loss.item(),
        })

    # ---- Save checkpoint and training curves ---------------------------------
    print("Training complete.")
    save_dir = os.path.dirname(save_model_path) if os.path.dirname(save_model_path) else '.'
    os.makedirs(save_dir, exist_ok=True)
    torch.save({
        'actor_state_dict':            actor.state_dict(),
        'critic_state_dict':           critic.state_dict(),
        'actor_optimizer_state_dict':  actor_optim.state_dict(),
        'critic_optimizer_state_dict': critic_optim.state_dict(),
    }, save_model_path)
    pd.DataFrame(history).to_csv(save_model_path.replace('.pth', '_training_curve.csv'), index=False)
    print(f"Model saved to: {save_model_path}")


# ##############################################################################
# ENTRY POINT
# ##############################################################################

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Train the NEET Transformer DRL planner")
    parser.add_argument('--num_tasks',       type=int,   default=80,        help='Training sequence length (tasks)')
    parser.add_argument('--total_instances', type=int,   default=1024000,   help='Number of random training instances')
    parser.add_argument('--batch_size',      type=int,   default=256)
    parser.add_argument('--lr',              type=float, default=1e-4)
    parser.add_argument('--w_time',          type=float, default=0.5)
    parser.add_argument('--w_energy',        type=float, default=0.5)
    parser.add_argument('--load',            type=str,   default=None)
    parser.add_argument('--save',            type=str,   default=None)
    args = parser.parse_args()

    save_path = args.save or f'Models/NEET_drl_planner_N{args.num_tasks}.pth'

    train_drl_ac(
        embedding_dim    = 256,
        hidden_dim       = 256,
        seq_len          = args.num_tasks + 1,     # tasks + depot
        total_instances  = args.total_instances,
        batch_size       = args.batch_size,
        lr               = args.lr,
        epochs           = 1,
        w_time           = args.w_time,
        w_energy         = args.w_energy,
        load_model_path  = args.load,
        save_model_path  = save_path,
    )
