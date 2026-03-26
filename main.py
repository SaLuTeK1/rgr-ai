from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gymnasium as gym


# =========================
# НАЛАШТУВАННЯ
# =========================
PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

ALPHA = 0.1
GAMMA = 0.9
EPSILON = 0.1

TRAIN_EPISODES = 5000
MAX_STEPS_PER_EPISODE = 100

TEST_EPISODES = 100
SUCCESS_THRESHOLD = 0.7
ROLLING_WINDOW = 100

ACTION_SYMBOLS = {
    0: "←",  # Left
    1: "↓",  # Down
    2: "→",  # Right
    3: "↑",  # Up
}


# =========================
# ДОПОМІЖНІ ФУНКЦІЇ
# =========================
def create_env(is_slippery: bool):
    return gym.make("FrozenLake-v1", map_name="4x4", is_slippery=is_slippery)


def epsilon_greedy_action(q_table: np.ndarray, state: int, epsilon: float, action_space_n: int) -> int:
    if np.random.random() < epsilon:
        return np.random.randint(action_space_n)
    return int(np.argmax(q_table[state]))


def moving_average(values, window=100):
    result = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        result.append(np.mean(values[start:i + 1]))
    return np.array(result)


def find_threshold_episode(rolling_values, threshold):
    for idx, value in enumerate(rolling_values):
        if value >= threshold:
            return idx + 1
    return None


def format_q_table(q_table: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame(
        q_table,
        columns=["Left", "Down", "Right", "Up"]
    )
    df.index.name = "State"
    return df


def build_policy(q_table: np.ndarray, desc: np.ndarray) -> np.ndarray:
    """
    Будує політику у вигляді стрілок.
    Для:
    - S: старт
    - F: звичайна клітинка -> стрілка
    - H: яма
    - G: ціль
    """
    policy = np.empty(desc.shape, dtype=object)

    for row in range(desc.shape[0]):
        for col in range(desc.shape[1]):
            cell = desc[row, col].decode("utf-8")
            state = row * desc.shape[1] + col

            if cell == "H":
                policy[row, col] = "H"
            elif cell == "G":
                policy[row, col] = "G"
            elif cell == "S":
                best_action = int(np.argmax(q_table[state]))
                policy[row, col] = "S/" + ACTION_SYMBOLS[best_action]
            else:
                best_action = int(np.argmax(q_table[state]))
                policy[row, col] = ACTION_SYMBOLS[best_action]

    return policy


def policy_to_string(policy: np.ndarray) -> str:
    lines = []
    for row in policy:
        lines.append("  ".join(row))
    return "\n".join(lines)


def save_q_table(q_table: np.ndarray, filename_prefix: str):
    df = format_q_table(q_table)
    csv_path = RESULTS_DIR / f"{filename_prefix}_q_table.csv"
    txt_path = RESULTS_DIR / f"{filename_prefix}_q_table.txt"

    df.to_csv(csv_path, encoding="utf-8-sig")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(df.to_string())

    return csv_path, txt_path, df


def save_policy(policy: np.ndarray, filename_prefix: str):
    txt_path = RESULTS_DIR / f"{filename_prefix}_policy.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(policy_to_string(policy))
    return txt_path


def save_training_rewards(rewards: list, filename_prefix: str):
    df = pd.DataFrame({
        "Episode": np.arange(1, len(rewards) + 1),
        "Reward": rewards
    })
    csv_path = RESULTS_DIR / f"{filename_prefix}_training_rewards.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return csv_path


def save_summary(summary_data: dict, filename_prefix: str):
    txt_path = RESULTS_DIR / f"{filename_prefix}_summary.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        for key, value in summary_data.items():
            f.write(f"{key}: {value}\n")
    return txt_path


def plot_rolling_average(rewards: list, filename_prefix: str, threshold: float = 0.7):
    rolling = moving_average(rewards, ROLLING_WINDOW)
    threshold_episode = find_threshold_episode(rolling, threshold)

    plt.figure(figsize=(12, 6))
    plt.plot(range(1, len(rolling) + 1), rolling, label=f"Rolling average (window={ROLLING_WINDOW})")
    plt.axhline(y=threshold, linestyle="--", label=f"Threshold = {threshold}")

    if threshold_episode is not None:
        plt.axvline(x=threshold_episode, linestyle="--", label=f"Reached at episode {threshold_episode}")
        plt.scatter([threshold_episode], [rolling[threshold_episode - 1]], s=50)

    plt.title(f"Rolling Average Reward - {filename_prefix}")
    plt.xlabel("Episode")
    plt.ylabel("Average reward")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_path = RESULTS_DIR / f"{filename_prefix}_rolling_average.png"
    plt.savefig(output_path, dpi=200)
    plt.close()

    return output_path, rolling, threshold_episode


def compare_q_tables(q1: np.ndarray, q2: np.ndarray):
    diff = q2 - q1
    df = pd.DataFrame(
        diff,
        columns=["Left_diff", "Down_diff", "Right_diff", "Up_diff"]
    )
    df.index.name = "State"

    csv_path = RESULTS_DIR / "comparison_q_table_difference.csv"
    txt_path = RESULTS_DIR / "comparison_q_table_difference.txt"

    df.to_csv(csv_path, encoding="utf-8-sig")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(df.to_string())

    return csv_path, txt_path, df


# =========================
# Q-LEARNING
# =========================
def train_q_learning(is_slippery: bool, alpha: float, gamma: float, epsilon: float,
                     episodes: int, max_steps: int):
    env = create_env(is_slippery=is_slippery)

    state_space_n = env.observation_space.n
    action_space_n = env.action_space.n

    q_table = np.zeros((state_space_n, action_space_n))
    episode_rewards = []
    episode_lengths = []

    for episode in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        steps = 0

        for _ in range(max_steps):
            action = epsilon_greedy_action(q_table, state, epsilon, action_space_n)
            next_state, reward, terminated, truncated, _ = env.step(action)

            best_next_q = np.max(q_table[next_state])

            q_table[state, action] = q_table[state, action] + alpha * (
                reward + gamma * best_next_q - q_table[state, action]
            )

            state = next_state
            total_reward += reward
            steps += 1

            if terminated or truncated:
                break

        episode_rewards.append(total_reward)
        episode_lengths.append(steps)

    desc = env.unwrapped.desc
    env.close()

    return q_table, episode_rewards, episode_lengths, desc


def test_agent(q_table: np.ndarray, is_slippery: bool, episodes: int, max_steps: int):
    env = create_env(is_slippery=is_slippery)

    success_count = 0
    lengths = []
    rewards = []

    for _ in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        steps = 0

        for _ in range(max_steps):
            action = int(np.argmax(q_table[state]))  # epsilon = 0
            next_state, reward, terminated, truncated, _ = env.step(action)

            state = next_state
            total_reward += reward
            steps += 1

            if terminated or truncated:
                break

        if total_reward > 0:
            success_count += 1

        lengths.append(steps)
        rewards.append(total_reward)

    env.close()

    success_rate = success_count / episodes
    avg_length = float(np.mean(lengths))

    return {
        "success_rate": success_rate,
        "average_episode_length": avg_length,
        "success_count": success_count,
        "episodes": episodes,
        "test_rewards": rewards,
        "test_lengths": lengths
    }


# =========================
# ОФОРМЛЕННЯ ОДНОГО ЕКСПЕРИМЕНТУ
# =========================
def run_experiment(is_slippery: bool, prefix: str):
    print(f"\n=== Експеримент: {prefix} ===")
    print(f"is_slippery = {is_slippery}")

    q_table, train_rewards, train_lengths, desc = train_q_learning(
        is_slippery=is_slippery,
        alpha=ALPHA,
        gamma=GAMMA,
        epsilon=EPSILON,
        episodes=TRAIN_EPISODES,
        max_steps=MAX_STEPS_PER_EPISODE
    )

    policy = build_policy(q_table, desc)
    test_results = test_agent(
        q_table=q_table,
        is_slippery=is_slippery,
        episodes=TEST_EPISODES,
        max_steps=MAX_STEPS_PER_EPISODE
    )

    q_csv, q_txt, q_df = save_q_table(q_table, prefix)
    policy_txt = save_policy(policy, prefix)
    rewards_csv = save_training_rewards(train_rewards, prefix)
    rolling_plot, rolling_values, threshold_episode = plot_rolling_average(
        train_rewards,
        prefix,
        threshold=SUCCESS_THRESHOLD
    )

    summary_data = {
        "Environment": "FrozenLake-v1 4x4",
        "is_slippery": is_slippery,
        "alpha": ALPHA,
        "gamma": GAMMA,
        "epsilon_train": EPSILON,
        "epsilon_test": 0,
        "train_episodes": TRAIN_EPISODES,
        "test_episodes": TEST_EPISODES,
        "success_rate": round(test_results["success_rate"], 4),
        "average_episode_length": round(test_results["average_episode_length"], 4),
        "threshold": SUCCESS_THRESHOLD,
        "threshold_reached_episode": threshold_episode if threshold_episode is not None else "Not reached"
    }
    summary_txt = save_summary(summary_data, prefix)

    print("\nQ-таблиця:")
    print(q_df.round(4).to_string())

    print("\nФінальна політика:")
    print(policy_to_string(policy))

    print("\nРезультати тестування (100 епізодів, ε=0):")
    print(f"Success rate: {test_results['success_rate']:.4f}")
    print(f"Average episode length: {test_results['average_episode_length']:.4f}")

    if threshold_episode is not None:
        print(f"Пороговий рівень {SUCCESS_THRESHOLD} досягнуто на епізоді: {threshold_episode}")
    else:
        print(f"Пороговий рівень {SUCCESS_THRESHOLD} не досягнуто")

    print("\nЗбережені файли:")
    print(q_csv)
    print(q_txt)
    print(policy_txt)
    print(rewards_csv)
    print(rolling_plot)
    print(summary_txt)

    return {
        "q_table": q_table,
        "policy": policy,
        "q_df": q_df,
        "test_results": test_results,
        "train_rewards": train_rewards,
        "train_lengths": train_lengths,
        "rolling_values": rolling_values,
        "threshold_episode": threshold_episode,
        "desc": desc
    }


# =========================
# ПОРІВНЯННЯ РЕЖИМІВ
# =========================
def save_comparison_report(base_result: dict, slippery_result: dict):
    comparison_txt = RESULTS_DIR / "comparison_report.txt"

    with open(comparison_txt, "w", encoding="utf-8") as f:
        f.write("Порівняння режимів FrozenLake 4x4\n\n")

        f.write("1. Без ковзання (is_slippery=False)\n")
        f.write(f"Success rate: {base_result['test_results']['success_rate']:.4f}\n")
        f.write(f"Average episode length: {base_result['test_results']['average_episode_length']:.4f}\n")
        f.write(f"Threshold reached episode: {base_result['threshold_episode']}\n\n")

        f.write("2. З ковзанням (is_slippery=True)\n")
        f.write(f"Success rate: {slippery_result['test_results']['success_rate']:.4f}\n")
        f.write(f"Average episode length: {slippery_result['test_results']['average_episode_length']:.4f}\n")
        f.write(f"Threshold reached episode: {slippery_result['threshold_episode']}\n\n")

        f.write("Політика без ковзання:\n")
        f.write(policy_to_string(base_result["policy"]))
        f.write("\n\n")

        f.write("Політика з ковзанням:\n")
        f.write(policy_to_string(slippery_result["policy"]))
        f.write("\n")

    return comparison_txt


def plot_comparison(base_rewards: list, slippery_rewards: list):
    base_rolling = moving_average(base_rewards, ROLLING_WINDOW)
    slippery_rolling = moving_average(slippery_rewards, ROLLING_WINDOW)

    plt.figure(figsize=(12, 6))
    plt.plot(range(1, len(base_rolling) + 1), base_rolling, label="is_slippery=False")
    plt.plot(range(1, len(slippery_rolling) + 1), slippery_rolling, label="is_slippery=True")
    plt.axhline(y=SUCCESS_THRESHOLD, linestyle="--", label=f"Threshold = {SUCCESS_THRESHOLD}")

    plt.title("Comparison of Rolling Average Rewards")
    plt.xlabel("Episode")
    plt.ylabel("Average reward")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_path = RESULTS_DIR / "comparison_rolling_average.png"
    plt.savefig(output_path, dpi=200)
    plt.close()

    return output_path


# =========================
# MAIN
# =========================
def main():
    print("=== Лабораторна №6 ===")
    print("Варіант 1")
    print("Q-learning для FrozenLake 4x4\n")

    # Основний експеримент: is_slippery=False
    base_result = run_experiment(is_slippery=False, prefix="frozenlake_nonslippery")

    # Додаткове завдання: is_slippery=True
    slippery_result = run_experiment(is_slippery=True, prefix="frozenlake_slippery")

    # Порівняння
    diff_csv, diff_txt, diff_df = compare_q_tables(
        base_result["q_table"],
        slippery_result["q_table"]
    )

    comparison_txt = save_comparison_report(base_result, slippery_result)
    comparison_plot = plot_comparison(
        base_result["train_rewards"],
        slippery_result["train_rewards"]
    )

    print("\n=== Порівняння режимів ===")
    print("\nРізниця Q-таблиць:")
    print(diff_df.round(4).to_string())

    print("\nЗбережені файли порівняння:")
    print(diff_csv)
    print(diff_txt)
    print(comparison_txt)
    print(comparison_plot)

    print("\nГотово. Усі результати дивіться в папці results/")


if __name__ == "__main__":
    main()