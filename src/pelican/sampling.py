"""RoboDojo task weights and gripper events. See docs/licenses/FastWAM.txt for the adapted event rules."""

from functools import lru_cache

import numpy as np
from torch.utils.data import Sampler

RECIPE = dict(
    seed=42,
    # DataLoader base seed recorded after initializing the original Base model.
    augmentation_seed=4020590655028578921,
    start_update=0,
    end_update=25000,
    global_batch=1152,
    tasks="weighted_23x3_12x1",
    task_weights={
        "arrange_largest_number": 1,
        "build_tower": 3,
        "classify_objects": 1,
        "cover_blocks": 3,
        "deposit_coin": 1,
        "dlc": 1,
        "fasten_screws": 3,
        "fill_egg_holder": 1,
        "fill_pen_holder": 3,
        "fold_clothes": 3,
        "hang_mugs": 3,
        "imitate_sorting_sequence": 1,
        "insert_key": 1,
        "insert_tubes": 3,
        "make_kong": 3,
        "make_toast": 3,
        "match_and_pick_from_conveyor": 3,
        "organize_table": 1,
        "pack_objects_into_box": 3,
        "play_Xylophone": 1,
        "play_stacking_toy": 1,
        "play_tic_tac_toe": 1,
        "plug_in_charger": 3,
        "pour_balls_into_vase": 3,
        "pour_liquid_into_cup": 3,
        "press_by_number": 3,
        "push_T": 1,
        "put_bottles_into_dustbin": 3,
        "sort_nesting_dolls_by_size": 3,
        "stack_blocks": 3,
        "stack_bowls": 3,
        "store_laptop_and_headphones": 3,
        "swap_T": 3,
        "swap_blocks": 3,
        "sweep_blocks": 3,
    },
    episodes="proportional_to_valid_windows",
    action_horizon=32,
    source_fps=25,
    action_offset=0,
    execute_prefix=32,
    gripper_columns=[9, 19],
    mixture=0.5,
    max_density_ratio=3.0,
    tail="each_padding_start_unchanged",
    event_rules=dict(
        min_amplitude=0.10,
        derivative_epsilon=0.002,
        merge_gap=3,
        plateau_frames=3,
        plateau_tolerance=0.025,
    ),
)


def gripper_core(grippers):
    """VPP2 sustained-command transitions, adapted to the two EE20 grip sources."""
    g = np.asarray(grippers, dtype=np.float64)
    if (
        g.ndim != 2
        or g.shape[1] != 2
        or len(g) < 2
        or not np.isfinite(g).all()
        or g.min() < -1e-6
        or g.max() > 1 + 1e-6
    ):
        raise ValueError("Expected raw, unnormalized [T,2] command grippers in [0,1]")
    g = np.clip(g, 0, 1)
    # RoboDojo has T-1 valid command targets; the final action row is never a label.
    core = np.zeros(len(g) - 1, dtype=bool)
    accepted = rejected = 0
    rules = RECIPE["event_rules"]
    for arm in range(2):
        filtered = np.median(
            np.lib.stride_tricks.sliding_window_view(np.pad(g[:, arm], 1, mode="edge"), 3), axis=1
        )
        delta = np.diff(filtered)
        groups = []
        for i in np.flatnonzero(np.abs(delta) >= rules["derivative_epsilon"]):
            sign = int(np.sign(delta[i]))
            if groups and sign == groups[-1][2] and i - groups[-1][1] <= rules["merge_gap"] + 1:
                groups[-1][1] = int(i)
            else:
                groups.append([int(i), int(i), sign])
        for first, last, _ in groups:
            lo, hi = first, last + 2
            if abs(filtered[hi - 1] - filtered[lo]) < rules["min_amplitude"]:
                continue
            count = rules["plateau_frames"]
            pre = filtered[max(0, lo - count + 1) : lo + 1]
            post = filtered[hi - 1 : min(len(g), hi - 1 + count)]
            stable = (
                len(pre) == count
                and len(post) == count
                and np.ptp(pre) <= rules["plateau_tolerance"]
                and np.ptp(post) <= rules["plateau_tolerance"]
            )
            if stable and hi <= len(core):
                core[lo:hi] = True
                accepted += 1
            else:
                rejected += 1
    return core, dict(accepted_events=accepted, rejected_or_boundary_events=rejected)


def full_density(core):
    """Continuous future32 core-fraction score, >=50% uniform floor, <=3x cap."""
    core = np.asarray(core, dtype=bool)
    if core.ndim != 1 or not len(core):
        raise ValueError("Expected a nonempty one-dimensional episode core mask")
    count = max(0, len(core) - 31)
    if not count:
        return np.ones(0), 0.0
    cumulative = np.r_[0, np.cumsum(core, dtype=np.int64)]
    scores = (cumulative[32:] - cumulative[:-32]) / 32
    if np.ptp(scores) == 0:
        return np.ones(count), 0.0
    delta = scores / scores.mean() - 1
    rho = min(RECIPE["mixture"], (RECIPE["max_density_ratio"] - 1) / delta.max())
    return 1 + rho * delta, float(rho)


class CoreIndex:
    def __init__(self, rows, offsets, core):
        self.rows = rows
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.core = np.asarray(core, dtype=bool)
        if (
            len(rows) == 0
            or self.offsets.shape != (len(rows) + 1,)
            or self.offsets[0] != 0
            or self.offsets[-1] != len(self.core)
            or np.any(np.diff(self.offsets) <= 0)
            or len({(r["task"], r["episode"]) for r in rows}) != len(rows)
        ):
            raise ValueError("Sampling index episode identities/offsets are invalid")
        self.tasks = sorted({r["task"] for r in rows})
        if self.tasks != sorted(RECIPE["task_weights"]):
            raise ValueError("This policy requires exactly the official35 tasks")
        self.task_probabilities = np.array(
            [RECIPE["task_weights"][t] for t in self.tasks], dtype=np.float64
        )
        self.task_probabilities /= self.task_probabilities.sum()
        self.task_rows = [
            np.array([i for i, r in enumerate(rows) if r["task"] == task]) for task in self.tasks
        ]
        self.task_ends = [np.cumsum(np.diff(self.offsets)[ids]) for ids in self.task_rows]
        self.task_totals = np.array([ends[-1] for ends in self.task_ends])
        self.cdfs = []
        self.rhos = []
        for i, row in enumerate(rows):
            lo, hi = self.offsets[i : i + 2]
            if hi - lo != row["windows"]:
                raise ValueError("Index length differs from episode window count")
            density, rho = full_density(self.core[lo:hi])
            cdf = np.cumsum(density)
            if len(cdf):
                if not np.isclose(cdf[-1], len(density), atol=1e-8):
                    raise ValueError("Critical weighting changed episode mass")
                cdf /= cdf[-1]
                cdf[-1] = 1.0
            self.cdfs.append(cdf)
            self.rhos.append(rho)

    def draw(self, update):
        if type(update) is not int or not RECIPE["start_update"] <= update < RECIPE["end_update"]:
            raise ValueError("Sampling update is outside the reference schedule")
        rng = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([RECIPE["seed"], 1345337155, update]))
        )
        task = rng.choice(len(self.tasks), RECIPE["global_batch"], p=self.task_probabilities)
        logical = rng.integers(0, self.task_totals[task])
        event_uniform = rng.random(RECIPE["global_batch"])
        result = np.empty(len(task), dtype=np.int64)
        for t in np.unique(task):
            positions = np.flatnonzero(task == t)
            local_rows = np.searchsorted(self.task_ends[t], logical[positions], side="right")
            episode_ids = self.task_rows[t][local_rows]
            previous = np.r_[0, self.task_ends[t][:-1]][local_rows]
            starts = logical[positions] - previous
            # First choose a window uniformly within the task. Reweight only
            # complete starts inside that chosen episode; each padding start
            # remains itself, preserving both episode and individual tail mass.
            for j, episode in enumerate(episode_ids):
                cdf = self.cdfs[episode]
                if starts[j] < len(cdf) and self.rhos[episode] > 0:
                    starts[j] = np.searchsorted(cdf, event_uniform[positions[j]], side="right")
            result[positions] = self.offsets[episode_ids] + starts
        return result


class WindowSampler(Sampler):
    """Slice one deterministic draw stream by global position, independent of rank count."""

    def __init__(self, index, rank, world_size, batch, updates, start=0):
        if not (0 <= rank < world_size and 0 <= start < updates and batch > 0):
            raise ValueError("Invalid rank, batch or step range")
        self.index, self.rank, self.world = index, rank, world_size
        self.local_count, self.batch = batch, batch * world_size
        self.start, self.end = start, updates

    @lru_cache(maxsize=3)
    def draw(self, reference):
        return self.index.draw(reference).reshape(48, 3, 8).transpose(1, 0, 2).reshape(-1)

    def global_slice(self, lo, n):
        out = []
        while n:
            ref, offset = divmod(lo, 1152)
            take = min(n, 1152 - offset)
            out.extend(self.draw(ref)[offset : offset + take].tolist())
            lo += take
            n -= take
        return out

    def seek(self, update):
        assert 0 <= update < self.end
        self.start = update

    def __iter__(self):
        for update in range(self.start, self.end):
            yield from self.global_slice(
                update * self.batch + self.rank * self.local_count, self.local_count
            )

    def __len__(self):
        return (self.end - self.start) * self.local_count
