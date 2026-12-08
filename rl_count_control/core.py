"""Final tabular TD implementation; frozen measured image transitions."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib
import math
import random
import statistics
from typing import Callable
from .data import GraphDataset

ACTIONS = ("add", "remove", "stop")


@dataclass(frozen=True)
class Task:
    task_id: str
    source_id: str
    goal: int


@dataclass(frozen=True)
class Observation:
    category: str
    scene: str
    count: int | None
    goal: int
    edits_remaining: int
    previous_additions: int

    def key(self, mode="count_goal"):
        if self.count is None:
            raise ValueError("Uncountable states must abort before policy selection")
        if mode == "count_goal":
            numerical = (self.count, self.goal)
        elif mode == "delta":
            numerical = (self.count - self.goal,)
        else:
            raise ValueError("Unknown observation encoding")
        # No source/node IDs, paths, split, human labels or future outputs.
        # Counts are an abstraction of image state, not a proven Markov state.
        return (self.category, self.scene, *numerical,
                self.edits_remaining, self.previous_additions)


class GraphEnv:
    """Latent image-node environment with count-only policy observations.

    Reward is a COUNTER PROXY: terminal exact-count bonus minus edit cost.
    No dense count-distance shaping, human labels or preservation reward.
    Human final count+quality must be evaluated independently, not inferred.
    """
    def __init__(self, data: GraphDataset, *, edit_cost=0.05, success_bonus=1.0):
        if (not math.isfinite(edit_cost) or edit_cost < 0
                or not math.isfinite(success_bonus) or success_bonus <= 0):
            raise ValueError("Invalid reward parameters")
        self.data, self.edit_cost, self.success_bonus = data, edit_cost, success_bonus
        self.task = None

    def reset(self, task: Task):
        source = self.data.sources[task.source_id]
        if task.goal not in source["goals"]:
            raise ValueError("Task goal was not frozen")
        self.task = task
        self.node_id = source["root_node"]
        self.path = [self.node_id]
        self.actions = []
        self.edits = 0
        self.total_reward = 0.0
        self.done = not self.usable()
        self.stop_reason = "counter_unavailable" if self.done else None
        return self.observation()

    def usable(self):
        n = self.data.nodes[self.node_id]
        return n["predicted_count"] is not None and not n.get("parse_error")

    def observation(self):
        n, s = self.data.nodes[self.node_id], self.data.sources[self.task.source_id]
        return Observation(s["category"], s["scene"], n["predicted_count"], self.task.goal,
                           self.data.max_edits - self.edits, n["additions"])

    def success(self):
        return self.usable() and self.data.nodes[self.node_id]["predicted_count"] == self.task.goal

    def step(self, action):
        if self.task is None or self.done:
            raise ValueError("Reset first; stepping after termination is forbidden")
        if action not in ACTIONS:
            raise ValueError("Unknown action")
        reward = 0.0
        self.actions.append(action)
        if action == "stop":
            self.done, self.stop_reason = True, "policy_stop"
        else:
            # Both alternatives are measured in the graph. Never substitute +/-1.
            self.node_id = self.data.nodes[self.node_id]["children"][action]
            self.path.append(self.node_id)
            self.edits += 1
            reward -= self.edit_cost
            if not self.usable():
                self.done, self.stop_reason = True, "counter_unavailable"
            elif self.edits == self.data.max_edits:
                self.done, self.stop_reason = True, "edit_budget_exhausted"
        if self.done and self.success():
            reward += self.success_bonus
        self.total_reward += reward
        return self.observation(), reward, self.done

    def result(self):
        if not self.done:
            raise ValueError("Episode has not terminated")
        return {"task_id": self.task.task_id, "source_id": self.task.source_id,
                "goal": self.task.goal, "node_ids": list(self.path), "actions": list(self.actions),
                "final_node_id": self.node_id, "final_predicted_count": self.observation().count,
                "proxy_count_success": self.success(), "human_count_success": None,
                "human_joint_success": None, "edit_calls_per_deployment": self.edits,
                "counter_calls_per_deployment": 1 + self.edits,
                "undiscounted_proxy_return": self.total_reward, "stop_reason": self.stop_reason}


@dataclass(frozen=True)
class LearnerConfig:
    algorithm: str = "q_learning"
    alpha: float = 0.3
    gamma: float = 1.0
    episodes: int = 10000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    mode: str = "count_goal"

    def __post_init__(self):
        if self.algorithm not in ("q_learning", "sarsa"):
            raise ValueError("Unknown algorithm")
        if not 0 < self.alpha <= 1 or not 0 <= self.gamma <= 1:
            raise ValueError("Invalid alpha/gamma")
        if type(self.episodes) is not int or self.episodes <= 0:
            raise ValueError("Positive episode count required")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("Invalid exploration schedule")
        if self.mode not in ("count_goal", "delta"):
            raise ValueError("Unknown observation encoding")

    def epsilon(self, episode):
        fraction = min(1.0, episode / max(1, self.episodes - 1))
        return self.epsilon_start + fraction * (self.epsilon_end - self.epsilon_start)


class QTable:
    def __init__(self, config: LearnerConfig):
        self.config = config
        self.q = {}

    def values(self, observation: Observation):
        return self.q.get(observation.key(self.config.mode), [0.0] * len(ACTIONS))

    def select(self, observation, rng, epsilon=0.0):
        if not 0 <= epsilon <= 1:
            raise ValueError("Invalid epsilon")
        if epsilon > 0 and rng.random() < epsilon:
            return rng.choice(ACTIONS)
        values = self.values(observation)
        best = max(values)
        # Uniform ties; no hidden add/remove/stop preference in initialization.
        return rng.choice([a for a, v in zip(ACTIONS, values) if v == best])

    def update(self, before, action, reward, after, done, next_action=None):
        if action not in ACTIONS or not math.isfinite(reward):
            raise ValueError("Invalid transition")
        continuation = 0.0
        if not done:
            if after is None:
                raise ValueError("Nonterminal transition requires successor observation")
            if self.config.algorithm == "sarsa":
                if next_action not in ACTIONS:
                    raise ValueError("SARSA requires the sampled successor action")
                continuation = self.values(after)[ACTIONS.index(next_action)]
            else:
                continuation = max(self.values(after))
        target = reward + self.config.gamma * continuation
        row = self.q.setdefault(before.key(self.config.mode), [0.0] * len(ACTIONS))
        i = ACTIONS.index(action)
        row[i] += self.config.alpha * (target - row[i])
        return target

    def snapshot(self):
        return {"config": asdict(self.config), "table": [
            {"state": list(s), "action_values": values} for s, values in sorted(self.q.items())]}

    @classmethod
    def restore(cls, snapshot):
        model = cls(LearnerConfig(**snapshot["config"]))
        expected_size = 6 if model.config.mode == "count_goal" else 5
        for row in snapshot["table"]:
            state, values = tuple(row["state"]), row["action_values"]
            if (len(state) != expected_size or state in model.q or len(values) != len(ACTIONS)
                    or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values)):
                raise ValueError("Malformed saved action values")
            if state[0] not in ("apple", "mug") or state[1] not in ("clean", "table"):
                raise ValueError("Malformed saved observation")
            if any(type(v) is not int for v in state[2:]):
                raise ValueError("Malformed saved numerical features")
            model.q[state] = list(values)
        return model


def rule(observation, rng):
    if observation.count is None:
        raise ValueError("Unusable observation must abort")
    if observation.count == observation.goal:
        return "stop"
    return "add" if observation.count < observation.goal else "remove"


def random_policy(observation, rng):
    return rng.choice(ACTIONS)


def task_rng(seed, task_id):
    token = hashlib.sha256(f"{seed}:{task_id}".encode()).hexdigest()
    return random.Random(int(token[:16], 16))


def evaluate(data, policy: Callable, split, seed, *, edit_cost=0.05):
    rows = []
    for task in data.tasks(split):
        env = GraphEnv(data, edit_cost=edit_cost)
        observation = env.reset(task)
        rng = task_rng(seed, task.task_id)
        model = getattr(policy, "__self__", None)
        unseen = 0 if isinstance(model, QTable) else None
        while not env.done:
            if unseen is not None:
                unseen += observation.key(model.config.mode) not in model.q
            observation, _, _ = env.step(policy(observation, rng))
        rows.append(env.result() | {"unseen_feature_decisions": unseen})
    return rows


def average(rows, field):
    return statistics.fmean(float(r[field]) for r in rows)


def train(data, config, seed, *, checkpoint_every=200, edit_cost=0.05):
    if type(checkpoint_every) is not int or checkpoint_every <= 0:
        raise ValueError("Positive checkpoint interval required")
    tasks = data.tasks("train")
    starts = random.Random(seed)
    behaviour = random.Random(seed + 100000)
    model = QTable(config)
    curve, interactions, training_edits = [], 0, 0
    for episode in range(config.episodes + 1):
        if episode % checkpoint_every == 0 or episode == config.episodes:
            # Checkpoints use TRAIN tasks only; evaluation cannot alter Q or RNGs.
            rows = evaluate(data, model.select, "train", seed + 200000, edit_cost=edit_cost)
            curve.append({"episode": episode, "virtual_training_transitions": interactions,
                          "virtual_training_edits": training_edits,
                          "train_greedy_proxy_success": average(rows, "proxy_count_success"),
                          "train_greedy_edits": average(rows, "edit_calls_per_deployment")})
        if episode == config.episodes:
            break
        env = GraphEnv(data, edit_cost=edit_cost)
        observation = env.reset(starts.choice(tasks))
        if env.done:
            continue
        epsilon = config.epsilon(episode)
        action = model.select(observation, behaviour, epsilon)
        while not env.done:
            after, reward, done = env.step(action)
            next_action = None if done else model.select(after, behaviour, epsilon)
            model.update(observation, action, reward, after, done, next_action)
            interactions += 1
            training_edits += action != "stop"
            observation, action = after, next_action
    return model, curve, {"virtual_training_transitions": interactions,
                          "virtual_training_edits": training_edits}


def grouped_bootstrap(rows, field, *, seed=20261206, samples=2000):
    """Source-group interval conditional on this tiny measured graph and seeds.

    Repeated goals/learners sharing a source are averaged BEFORE resampling.
    This does not account for all tool randomness or population generalization.
    """
    if not rows or samples < 2:
        raise ValueError("Rows and at least two bootstrap samples required")
    groups = {}
    for r in rows:
        groups.setdefault(r["source_id"], []).append(float(r[field]))
    means = [statistics.fmean(v) for v in groups.values()]
    rng = random.Random(seed)
    draws = sorted(statistics.fmean(rng.choices(means, k=len(means))) for _ in range(samples))
    return {"source_groups": len(means), "mean": statistics.fmean(means),
            "lower_95": draws[int(0.025 * (samples - 1))],
            "upper_95": draws[int(0.975 * (samples - 1))],
            "unit": "source group; goals and algorithm seeds averaged within group",
            "limitation": "Exploratory conditional interval; not independent image/goal trials or general accuracy",
            "warning": "Few groups or identical outcomes can produce a degenerate interval; this is not proof of population certainty"}
