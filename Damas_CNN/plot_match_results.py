import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_results(path: str):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Ficheiro não encontrado: {p}")
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def normalize_winner(value):
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"q_learning", "q-learning", "ql", "q"}:
            return "Q-Learning"
        if v in {"dqn"}:
            return "DQN"
        if v in {"draw", "empate", "tie"}:
            return "Empate"
        return value
    if value == 1:
        return "Q-Learning"
    if value == -1:
        return "DQN"
    if value == 0:
        return "Empate"
    return str(value)


def extract_games(data):
    # aceita vários formatos razoáveis
    if isinstance(data, dict):
        if isinstance(data.get("games"), list):
            return data["games"]
        if isinstance(data.get("matches"), list):
            return data["matches"]
        if isinstance(data.get("details"), list):
            return data["details"]
    raise ValueError("Não consegui encontrar a lista de jogos no JSON. Esperava uma chave como 'games'.")


def extract_summary_counts(data, games):
    # tenta usar resumo do JSON; se não existir, calcula a partir dos jogos
    summary = data.get("summary", {}) if isinstance(data, dict) else {}

    q_wins = summary.get("q_learning_wins")
    dqn_wins = summary.get("dqn_wins")
    draws = summary.get("draws")

    if q_wins is None or dqn_wins is None or draws is None:
        q_wins = 0
        dqn_wins = 0
        draws = 0
        for g in games:
            w = normalize_winner(g.get("winner"))
            if w == "Q-Learning":
                q_wins += 1
            elif w == "DQN":
                dqn_wins += 1
            else:
                draws += 1
    return q_wins, dqn_wins, draws


def plot_results(data, save_path=None, show=True):
    games = extract_games(data)
    q_wins, dqn_wins, draws = extract_summary_counts(data, games)

    game_numbers = list(range(1, len(games) + 1))
    winners = [normalize_winner(g.get("winner")) for g in games]
    moves = [g.get("moves", g.get("move_count", 0)) for g in games]
    durations = [g.get("duration_seconds", g.get("duration", 0.0)) for g in games]
    starters = [g.get("starter_agent", g.get("starter", "")) for g in games]

    q_cum = []
    dqn_cum = []
    draw_cum = []
    q_total = dqn_total = draw_total = 0
    for w in winners:
        if w == "Q-Learning":
            q_total += 1
        elif w == "DQN":
            dqn_total += 1
        else:
            draw_total += 1
        q_cum.append(q_total)
        dqn_cum.append(dqn_total)
        draw_cum.append(draw_total)

    q_as_p1 = sum(1 for g in games if normalize_winner(g.get("winner")) == "Q-Learning" and g.get("p1_agent") == "Q-Learning")
    q_as_p2 = sum(1 for g in games if normalize_winner(g.get("winner")) == "Q-Learning" and g.get("p2_agent") == "Q-Learning")
    dqn_as_p1 = sum(1 for g in games if normalize_winner(g.get("winner")) == "DQN" and g.get("p1_agent") == "DQN")
    dqn_as_p2 = sum(1 for g in games if normalize_winner(g.get("winner")) == "DQN" and g.get("p2_agent") == "DQN")

    fig = plt.figure(figsize=(14, 10))

    ax1 = fig.add_subplot(2, 2, 1)
    ax1.bar(["Q-Learning", "DQN", "Empate"], [q_wins, dqn_wins, draws])
    ax1.set_title("Vitórias totais")
    ax1.set_ylabel("Número de partidas")

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.bar(["QL como P1", "QL como P2", "DQN como P1", "DQN como P2"],
            [q_as_p1, q_as_p2, dqn_as_p1, dqn_as_p2])
    ax2.set_title("Vitórias por lado")

    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(game_numbers, q_cum, label="Q-Learning")
    ax3.plot(game_numbers, dqn_cum, label="DQN")
    ax3.plot(game_numbers, draw_cum, label="Empate")
    ax3.set_title("Evolução acumulada dos resultados")
    ax3.set_xlabel("Partida")
    ax3.set_ylabel("Vitórias acumuladas")
    ax3.legend()

    ax4 = fig.add_subplot(2, 2, 4)
    ax4.plot(game_numbers, moves, label="Jogadas por partida")
    if any(durations):
        ax4_twin = ax4.twinx()
        ax4_twin.plot(game_numbers, durations, linestyle="--", label="Duração (s)")
        ax4_twin.set_ylabel("Segundos")
        lines1, labels1 = ax4.get_legend_handles_labels()
        lines2, labels2 = ax4_twin.get_legend_handles_labels()
        ax4.legend(lines1 + lines2, labels1 + labels2, loc="best")
    else:
        ax4.legend(loc="best")
    ax4.set_title("Jogadas e duração por partida")
    ax4.set_xlabel("Partida")
    ax4.set_ylabel("Jogadas")

    total_games = len(games)
    title = f"Análise do confronto ({total_games} partidas) | QL {q_wins} - DQN {dqn_wins} - Empates {draws}"
    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Gráfico guardado em: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def build_parser():
    parser = argparse.ArgumentParser(description="Gerar gráficos a partir do JSON de resultados do match Q-Learning vs DQN.")
    parser.add_argument("--input", required=True, help="Caminho para o ficheiro JSON gerado pelo match.py")
    parser.add_argument("--save", default=None, help="Guardar gráfico em PNG")
    parser.add_argument("--no-show", action="store_true", help="Não abrir a janela do gráfico")
    return parser


def main():
    args = build_parser().parse_args()
    data = load_results(args.input)
    plot_results(data, save_path=args.save, show=not args.no_show)


if __name__ == "__main__":
    main()
