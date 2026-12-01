"""
ea_blof3_test.py
----------------
Niching-Enhanced Evolutionary-Transformer (NEET) framework for
Multi-Robot Task Allocation (MRTA).

Outer loop : niching-enhanced multi-objective Differential Evolution (DEMO)
             searching discrete robot-task allocations.
Inner loop : Transformer-based DRL planner producing, for every robot, the task
             sequence (with return to depot) and per-leg velocities.
Objectives : (1) makespan [s], (2) workload variance (of battery used [%]),
             (3) total battery used [%]  -- all minimised.
Constraint : battery used by robot m must not exceed its initial level, E_m <= B_m
             (handled by a penalty on the objectives).

Key mechanisms
--------------
* Discrete mutation : m = min(max(floor(g_r1 + F (g_r2 - g_r3)), lower), upper)
  followed by binomial crossover (always a valid robot index).
* Niching distance  : allocation disagreement (Hamming distance), i.e. the number of
  tasks assigned to different robots -- no artificial ordering on robot labels.
* Niching selection : each trial vector competes with the closest of w randomly
  sampled population members.
* Survivor truncation : non-dominated sorting + crowding distance.
* Final selection   : composite fitness over the first Pareto front (Eq. 33).

Note: robot indices are 0-based internally (0..M-1), equivalent to {1..M}.
"""

import random
import numpy as np
import os
import time
from collections import defaultdict
import matplotlib.pyplot as plt
import torch
import pandas as pd

from drl_trans_train_3b import Actor
from f450_energy2 import F450EnergyModel

# ##############################################################################
# --- 1. MULTI-OBJECTIVE CORE (dominance, fronts, crowding, composite fitness) ---
# ##############################################################################

def dominates(a, b):
    """True if objective vector a Pareto-dominates b (minimisation)."""
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def assign_fronts(objective_values):
    """Fast non-dominated sorting. Returns front index (0 = Pareto front) per solution."""
    n = len(objective_values)
    fronts = [None] * n
    domination_counts = [0] * n
    dominated_sets = [[] for _ in range(n)]
    current_front = []

    for i in range(n):
        for j in range(i + 1, n):
            if dominates(objective_values[i], objective_values[j]):
                dominated_sets[i].append(j)
                domination_counts[j] += 1
            elif dominates(objective_values[j], objective_values[i]):
                dominated_sets[j].append(i)
                domination_counts[i] += 1
        if domination_counts[i] == 0:
            fronts[i] = 0
            current_front.append(i)

    front_idx = 0
    while current_front:
        next_front = []
        for p in current_front:
            for q in dominated_sets[p]:
                domination_counts[q] -= 1
                if domination_counts[q] == 0:
                    fronts[q] = front_idx + 1
                    next_front.append(q)
        front_idx += 1
        current_front = next_front
    return fronts


def crowding_distance_per_objective(front_obj):
    """
    Crowding distance CD_l(g) for every objective l (array [n, L]).
    Boundary solutions of each objective receive infinity; interior solutions get the
    range-normalised gap between their two neighbours along objective l.
    """
    front_obj = np.asarray(front_obj, dtype=float)
    n, L = front_obj.shape
    cd = np.zeros((n, L))
    if n <= 2:
        cd[:] = np.inf
        return cd
    for l in range(L):
        order = np.argsort(front_obj[:, l])
        cd[order[0], l] = np.inf
        cd[order[-1], l] = np.inf
        rng = front_obj[order[-1], l] - front_obj[order[0], l]
        if rng <= 0:
            continue
        for k in range(1, n - 1):
            cd[order[k], l] = (front_obj[order[k + 1], l] - front_obj[order[k - 1], l]) / rng
    return cd


def truncate_population(population, results, size):
    """Survivor selection: non-dominated rank first, then larger total crowding distance."""
    obj = [r['objectives'] for r in results]
    fronts = assign_fronts(obj)
    total_cd = np.zeros(len(population))
    for f in set(fronts):
        idx = [i for i, x in enumerate(fronts) if x == f]
        cd = crowding_distance_per_objective([obj[i] for i in idx]).sum(axis=1)
        for k, i in enumerate(idx):
            total_cd[i] = cd[k]
    order = sorted(range(len(population)), key=lambda i: (fronts[i], -total_cd[i]))[:size]
    return [population[i] for i in order], [results[i] for i in order]


def select_best_by_composite_fitness(front_obj):
    """
    Composite fitness (Eq. 33) over the first Pareto front F1:
        f(g) = prod_l [ f_l(g) / max_h f_l(h) * exp(-CD_l(g) / s_l) ]
    s_l = median CD_l over F1. Infinite boundary crowding distances are capped at twice
    the largest finite value so that the product stays defined. Returns the index of
    the solution with the minimum composite fitness.
    """
    F = np.asarray(front_obj, dtype=float)
    cd = crowding_distance_per_objective(F)
    for l in range(cd.shape[1]):
        finite = cd[np.isfinite(cd[:, l]), l]
        cap = 2.0 * finite.max() if finite.size and finite.max() > 0 else 1.0
        cd[~np.isfinite(cd[:, l]), l] = cap
    s = np.median(cd, axis=0)
    s[s <= 0] = 1.0
    fmax = F.max(axis=0)
    fmax[fmax == 0] = 1.0
    fitness = np.prod((F / fmax) * np.exp(-cd / s), axis=1)
    return int(np.argmin(fitness))

# ##############################################################################
# --- 2. INDIVIDUAL REPRESENTATION & DISCRETE DE OPERATORS ---
# ##############################################################################

def generate_individual(num_tasks, num_robots):
    """Allocation vector g: task j -> robot index g_j in {0, ..., M-1}."""
    return [random.randint(0, num_robots - 1) for _ in range(num_tasks)]


def allocation_vector_to_list_of_lists(vector, num_robots):
    lol = [[] for _ in range(num_robots)]
    for task_id, robot_id in enumerate(vector):
        lol[robot_id].append(task_id)
    return lol


def allocation_distance(u, g):
    """Niching distance: number of tasks assigned to different robots (Hamming distance)."""
    return int(np.sum(np.asarray(u) != np.asarray(g)))


def de_generate_trial(x_i, x_r1, x_r2, x_r3, num_robots, F_factor=0.8, CR=0.2):
    """
    Discrete DE mutation + binomial crossover.
        mutant = min(max(floor(x_r1 + F (x_r2 - x_r3)), lower), upper)
    floor maps the continuous result to an integer, clipping guarantees a valid robot index.
    """
    x_i, x_r1, x_r2, x_r3 = (np.array(v) for v in (x_i, x_r1, x_r2, x_r3))
    mutant = np.clip(np.floor(x_r1 + F_factor * (x_r2 - x_r3)), 0, num_robots - 1)
    j_rand = random.randrange(len(x_i))
    trial = [mutant[j] if (random.random() < CR or j == j_rand) else x_i[j] for j in range(len(x_i))]
    return list(map(int, trial))

# ##############################################################################
# --- 3. LOW-LEVEL DRL PLANNER (BATCHED) ---
# ##############################################################################

class LowLevelPlanner:
    """
    Transformer-based DRL planner. For every robot sub-problem [depot, tasks...] it draws
    K candidate tours (sampled task order, deterministic Beta-mode velocities) and keeps
    the one with the lowest planner cost w_t * T[s] + w_e * E[%] (same as the training reward).
    """

    def __init__(self, model_path, device, w_time=0.5, w_energy=0.5):
        self.device = device
        self.w_time, self.w_energy = w_time, w_energy
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"DRL model not found at '{model_path}'")

        self.model = Actor(
            embedding_dim=256, hidden_dim=256, input_feature_dim=3,
            min_speed=1.5, max_speed=4.5
        ).to(self.device)

        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint['actor_state_dict'])
        self.model.eval()
        print("Transformer DRL planner loaded successfully.")

    def plan_batch(self, sub_problem_batch, num_solutions=10, chunk=4096):
        """
        Returns per-sub-problem lists: makespan [s], battery used [%], tour indices,
        per-leg speeds [m/s]. Sub-problems of equal length are batched together
        (no zero padding, so no phantom tasks are ever visited).
        """
        n = len(sub_problem_batch)
        if n == 0:
            return [], [], [], []
        out = [None] * n

        groups = defaultdict(list)
        for i, p in enumerate(sub_problem_batch):
            groups[len(p)].append(i)

        per_chunk = max(1, chunk // num_solutions)
        for _, idxs in groups.items():
            for s in range(0, len(idxs), per_chunk):
                sub_idx = idxs[s:s + per_chunk]
                b = len(sub_idx)
                batch = torch.tensor([sub_problem_batch[i] for i in sub_idx],
                                     dtype=torch.float32, device=self.device)
                expanded = batch.repeat_interleave(num_solutions, dim=0)

                with torch.no_grad():
                    # Inference: sampled task order, deterministic (Beta-mode) velocity
                    tours, speeds, _, _, _ = self.model(expanded, deterministic_speed=True)

                    coord_idx = tours.unsqueeze(-1).expand(-1, -1, 3)
                    tour_coords = torch.gather(expanded, 1, coord_idx)
                    completed = torch.cat([tour_coords, tour_coords[:, 0:1, :]], dim=1)  # return to depot
                    aug_speeds = torch.cat([speeds, speeds[:, -1:]], dim=1)

                    makespan = F450EnergyModel.travel_time_s(completed, aug_speeds)      # [s]
                    _, energy = F450EnergyModel.compute_batch(
                        completed, aug_speeds, torch.zeros_like(aug_speeds))             # [%]

                makespan = makespan.view(b, num_solutions)
                energy = energy.view(b, num_solutions)
                best = torch.argmin(self.w_time * makespan + self.w_energy * energy, dim=1)
                ar = torch.arange(b, device=self.device)

                best_mk = makespan[ar, best].tolist()
                best_en = energy[ar, best].tolist()
                best_tours = tours.view(b, num_solutions, -1)[ar, best].tolist()
                best_speeds = (aug_speeds * F450EnergyModel.SPEED_SCALE).view(b, num_solutions, -1)[ar, best].tolist()

                for k, i in enumerate(sub_idx):
                    out[i] = (best_mk[k], best_en[k], best_tours[k], best_speeds[k])

        return ([o[0] for o in out], [o[1] for o in out], [o[2] for o in out], [o[3] for o in out])

# ##############################################################################
# --- 4. BATCHED EVALUATION (3 OBJECTIVES + BATTERY CONSTRAINT) ---
# ##############################################################################

BATTERY_PENALTY = 100.0   # penalty per % of battery over-use (E_m > B_m)

def evaluate_population_batched(population, planner, tasks, robots, robot_batteries):
    """
    Evaluates allocation vectors. For each robot with assigned tasks the DRL planner
    gives tour duration and battery used. Robots without tasks contribute zero time and
    energy (empty task set). Objectives: (makespan, workload variance, total battery used).
    Battery constraint E_m <= B_m is enforced through a penalty on all objectives.
    """
    num_robots = len(robots)
    all_sub_problems, problem_map = [], []

    for ind_idx, vector in enumerate(population):
        lol = allocation_vector_to_list_of_lists(vector, num_robots)
        for r_id, t_seq in enumerate(lol):
            if len(t_seq) > 0:
                all_sub_problems.append([robots[r_id].tolist()] + [tasks[t].tolist() for t in t_seq])
                problem_map.append({'ind_idx': ind_idx, 'r_id': r_id})

    all_makespans, all_energies, all_tours, all_speeds = planner.plan_batch(all_sub_problems)

    results = [{'objectives': None, 'violation': 0.0, 'details': [{} for _ in range(num_robots)]}
               for _ in population]

    for i, mp in enumerate(problem_map):
        results[mp['ind_idx']]['details'][mp['r_id']] = {
            'makespan': all_makespans[i], 'energy': all_energies[i],
            'tour': all_tours[i], 'speeds': all_speeds[i]
        }

    for res in results:
        makespans = [d.get('makespan', 0.0) for d in res['details']]
        energies = [d.get('energy', 0.0) for d in res['details']]

        final_makespan = max(makespans)
        workload_variance = float(np.var(energies))
        total_energy = float(sum(energies))

        violation = sum(max(0.0, e - robot_batteries[r]) for r, e in enumerate(energies))
        pen = BATTERY_PENALTY * violation
        res['violation'] = violation
        res['objectives'] = (final_makespan + pen, workload_variance + pen, total_energy + pen)

    return results

# ##############################################################################
# --- 5. MAIN EVOLUTIONARY LOOP (NICHING-ENHANCED DEMO) ---
# ##############################################################################

def run_evolution(config, tasks, robots, planner):
    robot_batteries = [p['battery'] for p in config['ROBOT_PROPERTIES']]
    N, M, P = config["NUM_TASKS"], config["NUM_ROBOTS"], config["POP_SIZE"]
    w_niche = min(config["NICHE_SIZE"], P)

    t_start = time.time()
    population = [generate_individual(N, M) for _ in range(P)]
    results = evaluate_population_batched(population, planner, tasks, robots, robot_batteries)
    n_evals = P

    print(f"Running NEET (niching-enhanced DEMO + Transformer DRL planner) | "
          f"{config['GENERATIONS']} generations, population {P}, niche size w={w_niche}\n")

    history = []
    for gen in range(config["GENERATIONS"]):
        # ---- Discrete DE mutation + crossover --------------------------------
        trials = []
        for i in range(len(population)):
            r1, r2, r3 = random.sample([j for j in range(len(population)) if j != i], 3)
            trials.append(de_generate_trial(population[i], population[r1], population[r2],
                                            population[r3], M, config["F"], config["CR"]))
        trial_results = evaluate_population_batched(trials, planner, tasks, robots, robot_batteries)
        n_evals += len(trials)

        # ---- Niching-based selection -----------------------------------------
        # Each trial competes with the closest (allocation distance) of w random members.
        pop, res, extra_pop, extra_res = list(population), list(results), [], []
        for u, ru in zip(trials, trial_results):
            cand = random.sample(range(len(pop)), min(w_niche, len(pop)))
            c = min(cand, key=lambda j: allocation_distance(u, pop[j]))
            if dominates(ru['objectives'], res[c]['objectives']):
                pop[c], res[c] = u, ru                      # trial replaces its local competitor
            elif dominates(res[c]['objectives'], ru['objectives']):
                continue                                    # trial discarded
            else:
                extra_pop.append(u); extra_res.append(ru)   # non-dominated w.r.t. competitor: kept
        pop += extra_pop
        res += extra_res

        # ---- Remove duplicates, truncate by non-dominated rank + crowding ------
        uniq = {}
        for v, r in zip(pop, res):
            uniq.setdefault(tuple(v), (v, r))
        pop = [v for v, _ in uniq.values()]
        res = [r for _, r in uniq.values()]
        population, results = truncate_population(pop, res, P)

        # ---- Generation logging ---------------------------------------------
        objs = [r['objectives'] for r in results]
        fronts = assign_fronts(objs)
        best = [min(o[k] for o in objs) for k in range(3)]
        history.append({'generation': gen + 1, 'best_makespan_s': best[0],
                        'best_workload_variance': best[1], 'best_total_battery_pct': best[2],
                        'pareto_size': fronts.count(0)})
        if (gen + 1) % 5 == 0:
            print(f"Gen {gen+1:03d}/{config['GENERATIONS']} | Best Makespan: {best[0]:.2f}s | "
                  f"Best Variance: {best[1]:.5f} | Best Total Battery: {best[2]:.2f}% | "
                  f"|PF|={fronts.count(0)}")

    # ---- Final Pareto front (prefer battery-feasible solutions) -----------------
    objs = [r['objectives'] for r in results]
    fronts = assign_fronts(objs)
    pf = [i for i, f in enumerate(fronts) if f == 0]
    feasible = [i for i in pf if results[i]['violation'] <= 0]
    if feasible:
        pf = feasible

    pareto_pop = [population[i] for i in pf]
    pareto_obj = [results[i]['objectives'] for i in pf]
    pareto_details = [results[i]['details'] for i in pf]

    elapsed = time.time() - t_start
    print(f"\nNEET evolution complete. Found {len(pareto_pop)} Pareto-optimal solutions.")
    print(f"End-to-end optimisation time: {elapsed:.1f} s | fitness evaluations: {n_evals}")
    return pareto_pop, pareto_obj, pareto_details, history

# ##############################################################################
# --- 6. VISUALISATION & EXCEL LOGGING ---
# ##############################################################################

def save_pareto_to_excel(solutions, objectives, details, config, robot_properties, seed):
    """Saves the final Pareto solutions and per-robot metrics to an Excel file."""
    if not solutions:
        print("No solutions to save.")
        return
    num_robots = config.get("NUM_ROBOTS", len(robot_properties))
    filename = (f"results/NEET_pareto_T{config['NUM_TASKS']}_R{num_robots}_S{seed}"
                f"_{time.strftime('%Y%m%d_%H%M%S')}.xlsx")

    data = []
    for sol_idx, (sol, obj, detail_list) in enumerate(zip(solutions, objectives, details)):
        row = {'Solution_ID': sol_idx + 1, 'Makespan(s)': obj[0],
               'Workload_Variance': obj[1], 'Total_Battery_Used(%)': obj[2],
               'Allocation_Vector': str(sol)}
        lol = allocation_vector_to_list_of_lists(sol, num_robots)

        for r_id in range(num_robots):
            initial_battery = robot_properties[r_id]['battery']
            n_assigned = len(lol[r_id])
            if n_assigned > 0 and r_id < len(detail_list) and detail_list[r_id]:
                used = detail_list[r_id].get('energy', 0.0)
                speeds = detail_list[r_id].get('speeds', [])
                avg_speed = np.mean(speeds) if len(speeds) > 0 else 0.0
                exec_time = detail_list[r_id].get('makespan', 0.0)
            else:
                used, avg_speed, exec_time = 0.0, 0.0, 0.0

            row[f'R{r_id+1}_Tasks'] = n_assigned
            row[f'R{r_id+1}_TourTime(s)'] = round(exec_time, 2)
            row[f'R{r_id+1}_AvgSpeed(m/s)'] = round(avg_speed, 2)
            row[f'R{r_id+1}_InitBat(%)'] = round(initial_battery, 2)
            row[f'R{r_id+1}_RemBat(%)'] = round(initial_battery - used, 2)
        data.append(row)

    pd.DataFrame(data).to_excel(filename, index=False)
    print(f"Saved {len(solutions)} Pareto solutions to {filename}")


def plot_pareto_front_2d(objectives, num_tasks, num_robots):
    """2-D projections of the NEET Pareto front, saved to the results folder."""
    obj = np.array(objectives)
    makespan, variance, energy = obj[:, 0], obj[:, 1], obj[:, 2]

    def compromise(x, y):
        rx, ry = np.ptp(x), np.ptp(y)
        nx = (x - x.min()) / rx if rx > 0 else np.zeros_like(x)
        ny = (y - y.min()) / ry if ry > 0 else np.zeros_like(y)
        return np.argmin(nx**2 + ny**2)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    pairs = [(makespan, variance, 'Makespan (s)', 'Workload Variance', 'blue'),
             (makespan, energy, 'Makespan (s)', 'Total Battery Used (%)', 'green'),
             (variance, energy, 'Workload Variance', 'Total Battery Used (%)', 'red')]
    for ax, (x, y, xl, yl, c) in zip(axes, pairs):
        k = compromise(x, y)
        ax.scatter(x, y, c=c, alpha=0.7, edgecolors='k')
        ax.scatter(x[k], y[k], c='gold', marker='*', s=300, edgecolors='k')
        ax.set_title(f"NEET: {xl.split(' (')[0]} vs. {yl.split(' (')[0]} (T{num_tasks} R{num_robots})")
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(f"results/NEET_pareto_2D_T{num_tasks}_R{num_robots}_{time.strftime('%Y%m%d_%H%M%S')}.png", dpi=300)
    plt.close()


def plot_pareto_front_3d(objectives, num_tasks, num_robots):
    """3-D NEET Pareto front; the gold star marks the min-distance (normalised) compromise."""
    obj = np.array(objectives)
    makespan, variance, energy = obj[:, 0], obj[:, 1], obj[:, 2]
    norm = lambda a: (a - a.min()) / (np.ptp(a) or 1)
    best_idx = np.argmin(np.sqrt(norm(makespan)**2 + norm(variance)**2 + norm(energy)**2))

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    sc = ax.scatter(makespan, variance, energy, c=energy, cmap='viridis', s=60, alpha=0.6, edgecolors='w')
    ax.scatter(makespan[best_idx], variance[best_idx], energy[best_idx], c='gold', marker='*',
               s=400, edgecolors='black', linewidth=1.5)
    ax.set_xlabel('Makespan (s)', fontsize=12, labelpad=10)
    ax.set_ylabel('Workload Variance', fontsize=12, labelpad=10)
    ax.set_zlabel('Total Battery Used (%)', fontsize=12, labelpad=10)
    ax.set_title(f'NEET 3D Pareto Front (T{num_tasks} R{num_robots})', fontsize=14, pad=20)
    plt.colorbar(sc, ax=ax, shrink=0.5, aspect=10).set_label('Total Battery Used (%)')
    ax.view_init(elev=17, azim=34)
    plt.tight_layout()
    plt.savefig(f"results/NEET_pareto_3D_T{num_tasks}_R{num_robots}_{time.strftime('%Y%m%d_%H%M%S')}.png", dpi=300)
    plt.close()


def plot_convergence(history, num_tasks, num_robots, seed):
    """Best objective values and Pareto-front size versus generation."""
    df = pd.DataFrame(history)
    df.to_csv(f"results/NEET_convergence_T{num_tasks}_R{num_robots}_S{seed}.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, col, lab in zip(axes, ['best_makespan_s', 'best_workload_variance', 'best_total_battery_pct'],
                            ['Best Makespan (s)', 'Best Workload Variance', 'Best Total Battery Used (%)']):
        ax.plot(df['generation'], df[col]); ax.set_xlabel('Generation'); ax.set_ylabel(lab)
        ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(f"results/NEET_convergence_T{num_tasks}_R{num_robots}_S{seed}.png", dpi=300)
    plt.close()


def plot_optimal_paths(tasks, robots, allocation_vector, robot_details, save_path=None):
    """3-D robot trajectories (with direction arrows) of the selected NEET solution."""
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    num_robots = len(robots)
    tasks_np = tasks.numpy() if hasattr(tasks, 'numpy') else np.array(tasks)
    robots_np = robots.numpy() if hasattr(robots, 'numpy') else np.array(robots)

    ax.scatter(tasks_np[:, 0], tasks_np[:, 1], tasks_np[:, 2], c='black', marker='o', s=30, label='Tasks')
    for i, p in enumerate(tasks_np):
        ax.text(p[0], p[1], p[2] + 0.03, f'T{i+1}', fontsize=9, color='black', fontweight='bold')
    ax.scatter(robots_np[:, 0], robots_np[:, 1], robots_np[:, 2], c='red', marker='s', s=80, label='Depots')
    for i, p in enumerate(robots_np):
        ax.text(p[0], p[1], p[2] + 0.03, f'R{i+1}', fontsize=10, color='darkred', fontweight='bold')

    solution_lol = allocation_vector_to_list_of_lists(allocation_vector, num_robots)
    colors = plt.get_cmap('tab10')

    for r_id in range(num_robots):
        t_seq = solution_lol[r_id]
        if not t_seq or r_id >= len(robot_details) or not robot_details[r_id] or 'tour' not in robot_details[r_id]:
            continue
        tour_indices = robot_details[r_id]['tour']
        path = []
        for idx in tour_indices:
            if idx == 0:
                path.append(robots_np[r_id])
            elif (idx - 1) < len(t_seq):
                path.append(tasks_np[t_seq[idx - 1]])
        if len(path) > 0 and tour_indices[-1] != 0:
            path.append(robots_np[r_id])           # return leg to depot
        if len(path) > 1:
            path = np.array(path)
            color = colors(r_id % 10)
            ax.plot(path[:, 0], path[:, 1], path[:, 2], color=color, linewidth=2, alpha=0.6,
                    label=f'Robot {r_id+1} Path')
            for i in range(len(path) - 1):
                start, end = path[i], path[i + 1]
                mid, d = (start + end) / 2.0, end - start
                if np.linalg.norm(d) > 0:
                    ax.quiver(mid[0], mid[1], mid[2], d[0], d[1], d[2], length=0.08, color=color,
                              normalize=True, arrow_length_ratio=0.5, pivot='middle')

    ax.set_xlabel('X Coordinate'); ax.set_ylabel('Y Coordinate'); ax.set_zlabel('Z Coordinate (Height)')
    ax.set_title('NEET: Selected Multi-Robot 3D Trajectories')
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(dict(zip(labels, handles)).values(), dict(zip(labels, handles)).keys(),
              loc='center left', bbox_to_anchor=(1.05, 0.5))
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()

# ##############################################################################
# --- MAIN EXECUTION ---
# ##############################################################################

def generate_unified_instance(num_tasks, num_robots, seed=42):
    """Workspace in [0,1]^3 (scaled by S_space = 100 m/unit); robot depots on the ground (z = 0)."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    task_coords_np = np.random.rand(num_tasks, 3)
    task_coords_np[:, 2] = np.random.rand(num_tasks) * 0.6 + 0.4     # task altitudes in [0.4, 1.0]

    robot_coords_np = np.random.rand(num_robots, 3)
    robot_batteries_np = np.random.rand(num_robots) * 40 + 60        # initial battery B_m in [60, 100] %
    robot_properties = [{'battery': float(b)} for b in robot_batteries_np]

    tasks = torch.from_numpy(task_coords_np).float()
    robots = torch.from_numpy(robot_coords_np).float()
    robots[:, 2] = 0.0
    return tasks, robots, robot_properties


def print_robot_execution_details(allocation_vector, robot_details, robot_properties):
    """Prints per-robot task count, tour time, average speed and battery state."""
    num_robots = len(robot_properties)
    lol = allocation_vector_to_list_of_lists(allocation_vector, num_robots)

    print("\n--- Detailed Robot Execution Stats (NEET) ---")
    for r_id in range(num_robots):
        init_b, n_assigned = robot_properties[r_id]['battery'], len(lol[r_id])
        if n_assigned > 0 and r_id < len(robot_details) and robot_details[r_id]:
            used = robot_details[r_id].get('energy', 0.0)
            speeds = robot_details[r_id].get('speeds', [])
            avg_speed = np.mean(speeds) if len(speeds) > 0 else 0.0
            t_exec = robot_details[r_id].get('makespan', 0.0)
        else:
            used, avg_speed, t_exec = 0.0, 0.0, 0.0
        print(f"Robot {r_id + 1}:")
        print(f"  Tasks Assigned : {n_assigned}")
        print(f"  Tour Duration  : {t_exec:.2f} s")
        print(f"  Average Speed  : {avg_speed:.2f} m/s")
        print(f"  Initial Battery: {init_b:.2f}%")
        print(f"  Remaining Batt : {init_b - used:.2f}%\n")


if __name__ == '__main__':
    os.makedirs("results", exist_ok=True)

    BASE_CONFIG = {
        "POP_SIZE": 100,           # population size
        "GENERATIONS": 100,        # generations  -> 10,000 fitness evaluations per run
        "NICHE_SIZE": 10,          # w : randomly sampled members for niching competition
        "F": 0.8,                  # DE scale factor
        "CR": 0.2,                 # DE crossover rate
        "DEVICE": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    }

    # Experimental grid (trim the lists for quick tests)
    ROBOT_SCALES = [5, 10, 15, 20]
    TASK_SCALES = [50, 60, 70, 80, 90, 100]
    SEEDS = [23, 42, 71, 254, 321]          # independent evaluation seeds
    SAVE_PLOTS = True

    # One trained DRL planner per task scale (Models/NEET_drl_planner_N<tasks>.pth)
    model_path_for = lambda n: f"Models/NEET_drl_planner_N{n}.pth"
    planners = {}

    for seed in SEEDS:
        for num_robots in ROBOT_SCALES:
            for num_tasks in TASK_SCALES:
                print(f"\n{'='*60}")
                print(f"NEET EXPERIMENT: {num_robots} Robots, {num_tasks} Tasks, Seed: {seed}")
                print(f"{'='*60}")

                cfg = BASE_CONFIG.copy()
                cfg["NUM_ROBOTS"], cfg["NUM_TASKS"], cfg["SEED"] = num_robots, num_tasks, seed

                random.seed(seed)
                tasks, robots, robot_properties = generate_unified_instance(num_tasks, num_robots, seed=seed)
                cfg['ROBOT_PROPERTIES'] = robot_properties

                try:
                    if num_tasks not in planners:
                        planners[num_tasks] = LowLevelPlanner(model_path_for(num_tasks), cfg["DEVICE"])

                    pareto_pop, pareto_obj, pareto_details, history = run_evolution(
                        cfg, tasks, robots, planners[num_tasks])

                    if pareto_pop:
                        save_pareto_to_excel(pareto_pop, pareto_obj, pareto_details, cfg, robot_properties, seed)
                        plot_convergence(history, num_tasks, num_robots, seed)

                        # Final selection by composite fitness (Eq. 33)
                        k = select_best_by_composite_fitness(pareto_obj)
                        print(f"Selected solution: makespan={pareto_obj[k][0]:.2f}s | "
                              f"variance={pareto_obj[k][1]:.5f} | total battery={pareto_obj[k][2]:.2f}%")
                        print_robot_execution_details(pareto_pop[k], pareto_details[k], robot_properties)

                        if SAVE_PLOTS:
                            plot_pareto_front_2d(pareto_obj, num_tasks, num_robots)
                            if len(pareto_obj) > 3:
                                plot_pareto_front_3d(pareto_obj, num_tasks, num_robots)
                            plot_optimal_paths(tasks, robots, pareto_pop[k], pareto_details[k],
                                               save_path=f"results/NEET_paths_T{num_tasks}_R{num_robots}_S{seed}.png")
                    else:
                        print("No solutions found.")

                except FileNotFoundError as e:
                    print(f"\nERROR: {e}\nPlease verify the path to the trained .pth planner.")
                except Exception as e:
                    print(f"\nAn unexpected error occurred for T{num_tasks}_R{num_robots}_S{seed}: {e}")
