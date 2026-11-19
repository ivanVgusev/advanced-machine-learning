import random
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from string import Template

import gymnasium as gym
import numpy as np
from tqdm import tqdm

ALPHA = 0.9
GAMMA = 0.0
EPSILON = 1.0
EPSILON_DECAY = 0.9995
MIN_EPSILON = 0.01
N_TRAIN_EPOCHS = 10_000
MAX_STEPS = 20
N_TEST_RUNS = 10_000
ROWS = 31 * 11 * 2
COLUMNS = 2

REPORT_PATH = Path("outputs/report.md")
REPORT_TEMPLATE_PATH = Path("lab3_report_template.md")

environment = gym.make("Blackjack-v1", natural=False, sab=False)


def make_report(values: Mapping[str, object]) -> None:
    template = Template(REPORT_TEMPLATE_PATH.read_text(encoding="utf-8"))
    report = template.substitute(values)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")


class qLearning:
    def __init__(
            self,
            n_columns,
            alpha=ALPHA,
            gamma=GAMMA,
            epsilon=EPSILON,
            epsilon_decay=EPSILON_DECAY,
            min_epsilon=MIN_EPSILON,
            n_train_epochs=N_TRAIN_EPOCHS,
            max_steps=MAX_STEPS,
            n_test_runs=N_TEST_RUNS
        ):
        self.alpha = alpha
        self.gamma = gamma

        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

        self.n_train_epochs = n_train_epochs
        self.max_steps = max_steps
        self.n_test_runs = n_test_runs

        self.n_columns = n_columns
        self.q_table = defaultdict(lambda: np.zeros(self.n_columns))

    def choose_action(self, state):
        """
        state: строка observations, то есть,
        комбинация условий, в которых находится бот
        """
        if random.uniform(0, 1) < self.epsilon:
            return environment.action_space.sample()
        return int(np.argmax(self.q_table[state]))

    def train(self, verbose=False):

        for epoch in tqdm(range(self.n_train_epochs), disable=not verbose):
            state, _ = environment.reset()
            done = False

            for step in range(self.max_steps):
                action = self.choose_action(state)

                next_state, reward, done, truncated, info = environment.step(action)

                old_value = self.q_table[state][action]
                next_max = np.max(self.q_table[next_state])

                self.q_table[state][action] = (1 - self.alpha) * old_value + \
                    self.alpha * (float(reward) + self.gamma * next_max)

                state = next_state

                if done or truncated:
                    break

            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    @staticmethod
    def metrics(n_wins, n_test_runs, n_draws, hits, steps):
        results = {}
        results["winning_ratio"] = n_wins / n_test_runs
        results["draw_ratio"] = n_draws / n_test_runs
        results["loosing_ratio"] = 1.0 - results["winning_ratio"] - results["draw_ratio"]
        results["hits_ratio"] = hits / steps

        return results

    def test(self):
        n_wins = 0
        n_draws = 0
        hits = 0
        steps = 0
        for run in range(self.n_test_runs):
            state, _ = environment.reset()
            done = False

            for step in range(self.max_steps):
                steps += 1

                action = self.choose_action(state)
                if action == 1:
                    hits += 1

                next_state, reward, done, truncated, info = environment.step(action)

                state = next_state

                if done or truncated:
                    if reward == 1:
                        n_wins += 1
                    elif reward == 0:
                        n_draws += 1
                    break

        result = self.metrics(n_wins, self.n_test_runs, n_draws, hits, steps)

        return result

if __name__ == "__main__":
    model = qLearning(n_columns=COLUMNS)
    model.train()
    results = model.test()
    make_report({
        "rows": ROWS,
        "columns": COLUMNS,
        "alpha": ALPHA,
        "gamma": GAMMA,
        "epsilon": EPSILON,
        "epsilon_decay": EPSILON_DECAY,
        "min_epsilon": MIN_EPSILON,
        "n_train_epochs": N_TRAIN_EPOCHS,
        "max_steps": MAX_STEPS,
        "n_test_runs": N_TEST_RUNS,
        "winning_ratio": f"{results['winning_ratio']:.4f}",
        "draw_ratio": f"{results['draw_ratio']:.4f}",
        "losing_ratio": f"{results['loosing_ratio']:.4f}",
        "hits_ratio": f"{results['hits_ratio']:.4f}",
    })
