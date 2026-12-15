import json
import matplotlib.pyplot as plt

METRICS_FILE = "checkers_dqn_match_ready_metrics.json"


def plot_metrics(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    episodes = data["episodes"]

    plt.figure(figsize=(14, 8))

    # 🔹 Reward
    plt.subplot(2, 2, 1)
    plt.plot(episodes, data["avg_reward"])
    plt.title("Recompensa média")
    plt.xlabel("Episódios")

    # 🔹 Win rates
    plt.subplot(2, 2, 2)
    plt.plot(episodes, data["p1_win"], label="P1")
    plt.plot(episodes, data["p2_win"], label="P2")
    plt.plot(episodes, data["draw"], label="Empate")
    plt.legend()
    plt.title("Taxa de vitórias")

    # 🔹 Loss
    plt.subplot(2, 2, 3)
    plt.plot(episodes, data["avg_loss"])
    plt.title("Loss média")

    # 🔹 Exploração e duração
    plt.subplot(2, 2, 4)
    plt.plot(episodes, data["epsilon"], label="Epsilon")
    plt.plot(episodes, data["avg_steps"], label="Passos")
    plt.legend()
    plt.title("Exploração e duração")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_metrics(METRICS_FILE)