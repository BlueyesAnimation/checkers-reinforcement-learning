import argparse
import json
import math
import os
import pickle
import random
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# ============================================================
# Checkers / Damas with self-play Q-learning + visualization
# Rebuilt to support:
# - training and evaluation
# - save/load of learned Q-table for later matches
# - common agent interface for external match scripts
# ============================================================

BOARD_SIZE = 8
EMPTY = 0
P1_MAN = 1
P1_KING = 2
P2_MAN = -1
P2_KING = -2

P1_FORWARD = [(-1, -1), (-1, 1)]
P2_FORWARD = [(1, -1), (1, 1)]
ALL_DIRS = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
MAX_NO_CAPTURE_STEPS = 80
DEFAULT_MODEL_PATH = "checkers_qlearning.pkl"
DEFAULT_METRICS_PATH = "checkers_qlearning_metrics.json"


@dataclass(frozen=True)
class Move:
    path: Tuple[Tuple[int, int], ...]
    captures: Tuple[Tuple[int, int], ...] = tuple()

    def is_capture(self) -> bool:
        return len(self.captures) > 0

    def start(self) -> Tuple[int, int]:
        return self.path[0]

    def end(self) -> Tuple[int, int]:
        return self.path[-1]

    def to_key(self) -> str:
        return f"{self.path}|{self.captures}"


class CheckersEnv:
    def __init__(self) -> None:
        self.board = [[EMPTY for _ in range(BOARD_SIZE)] for _ in range(BOARD_SIZE)]
        self.current_player = 1
        self.no_capture_steps = 0
        self.reset()

    def reset(self):
        self.board = [[EMPTY for _ in range(BOARD_SIZE)] for _ in range(BOARD_SIZE)]
        for r in range(3):
            for c in range(BOARD_SIZE):
                if (r + c) % 2 == 1:
                    self.board[r][c] = P2_MAN
        for r in range(5, 8):
            for c in range(BOARD_SIZE):
                if (r + c) % 2 == 1:
                    self.board[r][c] = P1_MAN
        self.current_player = 1
        self.no_capture_steps = 0
        return self.get_state_q()

    def clone_board(self):
        return [row[:] for row in self.board]

    def inside(self, r: int, c: int) -> bool:
        return 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE

    def piece_owner(self, piece: int) -> int:
        return 1 if piece > 0 else -1 if piece < 0 else 0

    def is_king(self, piece: int) -> bool:
        return abs(piece) == 2

    def get_dirs(self, piece: int):
        if self.is_king(piece):
            return ALL_DIRS
        return P1_FORWARD if piece > 0 else P2_FORWARD

    def get_state_q(self) -> str:
        flat = []
        for row in self.board:
            flat.extend(str(v) for v in row)
        flat.append(str(self.current_player))
        return ",".join(flat)

    # Backward compatibility with older code that called get_state().
    def get_state(self) -> str:
        return self.get_state_q()

    def piece_counts(self):
        p1 = p1k = p2 = p2k = 0
        for row in self.board:
            for p in row:
                if p == P1_MAN:
                    p1 += 1
                elif p == P1_KING:
                    p1k += 1
                elif p == P2_MAN:
                    p2 += 1
                elif p == P2_KING:
                    p2k += 1
        return p1, p1k, p2, p2k

    def legal_moves(self, player: Optional[int] = None) -> List[Move]:
        if player is None:
            player = self.current_player

        capture_moves: List[Move] = []
        normal_moves: List[Move] = []

        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                piece = self.board[r][c]
                if self.piece_owner(piece) != player:
                    continue
                captures = self._capture_sequences_from(r, c)
                if captures:
                    capture_moves.extend(captures)
                elif not capture_moves:
                    normal_moves.extend(self._normal_moves_from(r, c))

        return capture_moves if capture_moves else normal_moves

    def _normal_moves_from(self, r: int, c: int) -> List[Move]:
        piece = self.board[r][c]
        moves = []
        for dr, dc in self.get_dirs(piece):
            nr, nc = r + dr, c + dc
            if self.inside(nr, nc) and self.board[nr][nc] == EMPTY:
                moves.append(Move(path=((r, c), (nr, nc))))
        return moves

    def _capture_sequences_from(self, r: int, c: int) -> List[Move]:
        piece = self.board[r][c]
        results: List[Move] = []

        def dfs(board, cr, cc, current_piece, path, captures):
            found = False
            dirs = ALL_DIRS if abs(current_piece) == 2 else self.get_dirs(current_piece)

            for dr, dc in dirs:
                mr, mc = cr + dr, cc + dc
                tr, tc = cr + 2 * dr, cc + 2 * dc
                if not self.inside(mr, mc) or not self.inside(tr, tc):
                    continue
                middle = board[mr][mc]
                if middle == EMPTY or self.piece_owner(middle) == self.piece_owner(current_piece):
                    continue
                if board[tr][tc] != EMPTY:
                    continue

                found = True
                new_board = [row[:] for row in board]
                new_board[cr][cc] = EMPTY
                new_board[mr][mc] = EMPTY
                new_piece = current_piece

                if current_piece == P1_MAN and tr == 0:
                    new_piece = P1_KING
                elif current_piece == P2_MAN and tr == BOARD_SIZE - 1:
                    new_piece = P2_KING

                new_board[tr][tc] = new_piece
                dfs(new_board, tr, tc, new_piece, path + [(tr, tc)], captures + [(mr, mc)])

            if not found and captures:
                results.append(Move(path=tuple(path), captures=tuple(captures)))

        dfs(self.clone_board(), r, c, piece, [(r, c)], [])
        return results

    def apply_move(self, move: Move):
        sr, sc = move.start()
        piece = self.board[sr][sc]
        was_king_before = self.is_king(piece)
        self.board[sr][sc] = EMPTY

        for cr, cc in move.captures:
            self.board[cr][cc] = EMPTY

        er, ec = move.end()
        promoted = False
        if piece == P1_MAN and er == 0:
            piece = P1_KING
            promoted = True
        elif piece == P2_MAN and er == BOARD_SIZE - 1:
            piece = P2_KING
            promoted = True

        self.board[er][ec] = piece
        if was_king_before:
            promoted = False

        if move.is_capture():
            self.no_capture_steps = 0
        else:
            self.no_capture_steps += 1

        self.current_player *= -1
        return len(move.captures), promoted

    def winner(self) -> Optional[int]:
        p1, p1k, p2, p2k = self.piece_counts()
        if p1 + p1k == 0:
            return -1
        if p2 + p2k == 0:
            return 1
        if len(self.legal_moves(self.current_player)) == 0:
            return -self.current_player
        if self.no_capture_steps >= MAX_NO_CAPTURE_STEPS:
            return 0
        return None

    def step(self, move: Move):
        assert move in self.legal_moves(), "Illegal move"
        acting_player = self.current_player
        captured_count, promoted = self.apply_move(move)
        winner = self.winner()

        reward = 0.0
        reward += 0.15 * captured_count
        if promoted:
            reward += 0.30

        done = winner is not None
        if done:
            if winner == acting_player:
                reward += 1.0
            elif winner != 0:
                reward -= 1.0

        return self.get_state_q(), reward, done, {
            "winner": winner,
            "captured": captured_count,
            "promoted": promoted,
        }


class QLearningAgent:
    def __init__(self, alpha=0.15, gamma=0.97, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.9995):
        self.q: Dict[Tuple[str, str], float] = {}
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

    def get_q(self, state: str, action_key: str) -> float:
        return self.q.get((state, action_key), 0.0)

    def choose_action(self, state: str, legal_moves: List[Move]) -> Move:
        if not legal_moves:
            raise RuntimeError("No legal moves available")
        if random.random() < self.epsilon:
            return random.choice(legal_moves)
        return self.best_action(state, legal_moves)

    def best_action(self, state: str, legal_moves: List[Move]) -> Move:
        if not legal_moves:
            raise RuntimeError("No legal moves available")
        scored = [(self.get_q(state, m.to_key()), m) for m in legal_moves]
        max_q = max(score for score, _ in scored)
        best = [m for score, m in scored if math.isclose(score, max_q, abs_tol=1e-9)]
        return random.choice(best)

    def update(self, state: str, action: Move, reward: float, next_state: str, next_legal_moves: List[Move], done: bool):
        action_key = action.to_key()
        current_q = self.get_q(state, action_key)
        if done or not next_legal_moves:
            target = reward
        else:
            max_next_q = max(self.get_q(next_state, m.to_key()) for m in next_legal_moves)
            target = reward + self.gamma * max_next_q
        self.q[(state, action_key)] = current_q + self.alpha * (target - current_q)

    def decay_exploration(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def export_payload(self) -> dict:
        q_as_strings = {f"{state}|||{action}": value for (state, action), value in self.q.items()}
        return {
            "type": "q_learning_checkers",
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "q_table": q_as_strings,
        }

    @classmethod
    def from_payload(cls, payload: dict) -> "QLearningAgent":
        agent = cls(
            alpha=payload.get("alpha", 0.15),
            gamma=payload.get("gamma", 0.97),
            epsilon=payload.get("epsilon", 0.0),
            epsilon_min=payload.get("epsilon_min", 0.05),
            epsilon_decay=payload.get("epsilon_decay", 0.9995),
        )
        q_loaded: Dict[Tuple[str, str], float] = {}
        for key, value in payload.get("q_table", {}).items():
            state, action = key.split("|||", 1)
            q_loaded[(state, action)] = float(value)
        agent.q = q_loaded
        return agent

    def save(self, path: str, extra: Optional[dict] = None):
        payload = self.export_payload()
        payload["extra"] = extra or {}
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, path: str, greedy: bool = True) -> "QLearningAgent":
        with open(path, "rb") as f:
            payload = pickle.load(f)
        if isinstance(payload, dict) and "q_table" in payload:
            agent = cls.from_payload(payload)
        else:
            # Backward compatibility if only raw q-table had been saved.
            agent = cls()
            agent.q = payload
        if greedy:
            agent.epsilon = 0.0
        return agent


class TrainingVisualizer:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.history_episode = []
        self.history_p1 = []
        self.history_p2 = []
        self.history_draw = []
        self.history_moves = []
        self.history_reward = []
        self.history_qsize = []

        self.fig = None
        self.ax_board = None
        self.ax_metrics = None
        self.ax_text = None

        if self.enabled:
            plt.ion()
            self.fig = plt.figure(figsize=(13, 7))
            gs = self.fig.add_gridspec(2, 2, width_ratios=[1.0, 1.5], height_ratios=[1.0, 1.0])
            self.ax_board = self.fig.add_subplot(gs[:, 0])
            self.ax_metrics = self.fig.add_subplot(gs[0, 1])
            self.ax_text = self.fig.add_subplot(gs[1, 1])
            self.ax_text.axis("off")
            self.fig.suptitle("Damas com Self-Play e Q-Learning", fontsize=14)

    def draw_board(self, env: CheckersEnv, title: str = "Tabuleiro"):
        if not self.enabled:
            return
        ax = self.ax_board
        ax.clear()
        ax.set_title(title)
        ax.set_xlim(0, BOARD_SIZE)
        ax.set_ylim(0, BOARD_SIZE)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks(range(BOARD_SIZE + 1))
        ax.set_yticks(range(BOARD_SIZE + 1))
        ax.grid(True, linewidth=0.8)
        ax.set_xticklabels([])
        ax.set_yticklabels([])

        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                color = "#D9B382" if (r + c) % 2 == 0 else "#7A5230"
                ax.add_patch(plt.Rectangle((c, r), 1, 1, facecolor=color, edgecolor="none"))
                piece = env.board[r][c]
                if piece == EMPTY:
                    continue
                face = "#D13C3C" if piece > 0 else "#202020"
                ax.add_patch(Circle((c + 0.5, r + 0.5), 0.34, facecolor=face, edgecolor="white", linewidth=1.6))
                if abs(piece) == 2:
                    ax.add_patch(Circle((c + 0.5, r + 0.5), 0.16, facecolor="#F1C40F", edgecolor="white", linewidth=1.0))

        turn = "Vermelho (P1)" if env.current_player == 1 else "Preto (P2)"
        p1, p1k, p2, p2k = env.piece_counts()
        ax.text(0.1, -0.35, f"Turno: {turn}", fontsize=10)
        ax.text(0.1, -0.7, f"P1 peças: {p1 + p1k} | Damas: {p1k}", fontsize=9)
        ax.text(0.1, -1.0, f"P2 peças: {p2 + p2k} | Damas: {p2k}", fontsize=9)

    def update_metrics(self, episode: int, report: dict):
        if not self.enabled:
            return

        self.history_episode.append(episode)
        self.history_p1.append(report["p1_rate"])
        self.history_p2.append(report["p2_rate"])
        self.history_draw.append(report["draw_rate"])
        self.history_moves.append(report["avg_moves"])
        self.history_reward.append(report["avg_reward"])
        self.history_qsize.append(report["q_size"])

        ax = self.ax_metrics
        ax.clear()
        ax.set_title("Métricas de treino")
        ax.plot(self.history_episode, self.history_p1, label="Taxa vitória P1")
        ax.plot(self.history_episode, self.history_p2, label="Taxa vitória P2")
        ax.plot(self.history_episode, self.history_draw, label="Taxa empates")
        ax.plot(self.history_episode, self.history_moves, label="Média de jogadas")
        ax.plot(self.history_episode, self.history_reward, label="Recompensa média")
        ax.set_xlabel("Episódios")
        ax.set_ylabel("Valor")
        ax.legend(loc="best", fontsize=8)
        ax.grid(True, alpha=0.3)

        latest = (
            f"Episódio: {episode}\n"
            f"Vitórias P1: {report['p1_wins']}\n"
            f"Vitórias P2: {report['p2_wins']}\n"
            f"Empates: {report['draws']}\n"
            f"Média jogadas: {report['avg_moves']:.2f}\n"
            f"Recompensa média: {report['avg_reward']:.3f}\n"
            f"Epsilon: {report['epsilon']:.4f}\n"
            f"Q-table size: {report['q_size']}"
        )
        self.ax_text.clear()
        self.ax_text.axis("off")
        self.ax_text.set_title("Resumo atual")
        self.ax_text.text(0.02, 0.95, latest, va="top", fontsize=11, family="monospace")
        self.fig.tight_layout()
        plt.pause(0.001)

    def pause(self, seconds: float = 0.001):
        if self.enabled:
            plt.pause(seconds)

    def show_final(self):
        if self.enabled:
            plt.ioff()
            plt.show()


class MetricsLogger:
    def __init__(self):
        self.episodes: List[int] = []
        self.p1_rate: List[float] = []
        self.p2_rate: List[float] = []
        self.draw_rate: List[float] = []
        self.avg_moves: List[float] = []
        self.avg_reward: List[float] = []
        self.q_size: List[int] = []
        self.epsilon: List[float] = []

    def add(self, episode: int, report: dict):
        self.episodes.append(episode)
        self.p1_rate.append(report["p1_rate"])
        self.p2_rate.append(report["p2_rate"])
        self.draw_rate.append(report["draw_rate"])
        self.avg_moves.append(report["avg_moves"])
        self.avg_reward.append(report["avg_reward"])
        self.q_size.append(report["q_size"])
        self.epsilon.append(report["epsilon"])

    def save_json(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.__dict__, f, indent=2)


def act_q(agent: QLearningAgent, env: CheckersEnv, greedy: bool = True) -> Move:
    state = env.get_state_q()
    legal = env.legal_moves()
    return agent.best_action(state, legal) if greedy else agent.choose_action(state, legal)


def load_q_agent(path: str, greedy: bool = True) -> QLearningAgent:
    return QLearningAgent.load(path, greedy=greedy)


def train(
    episodes: int = 6000,
    report_every: int = 200,
    visualizer: Optional[TrainingVisualizer] = None,
    demo_every: int = 0,
    seed: int = 42,
    save_path: Optional[str] = None,
    metrics_path: Optional[str] = None,
):
    random.seed(seed)
    env = CheckersEnv()
    agent = QLearningAgent()
    metrics = MetricsLogger()

    window_winners = {1: 0, -1: 0, 0: 0}
    window_moves: List[int] = []
    window_rewards: List[float] = []

    for ep in range(1, episodes + 1):
        state = env.reset()
        done = False
        episode_moves = 0
        episode_reward = 0.0

        while not done:
            legal = env.legal_moves()
            move = agent.choose_action(state, legal)
            next_state, reward, done, info = env.step(move)
            next_legal = env.legal_moves() if not done else []
            agent.update(state, move, reward, next_state, next_legal, done)
            state = next_state
            episode_moves += 1
            episode_reward += reward

        window_winners[info["winner"]] += 1
        window_moves.append(episode_moves)
        window_rewards.append(episode_reward)
        agent.decay_exploration()

        if report_every > 0 and ep % report_every == 0:
            report = {
                "p1_wins": window_winners[1],
                "p2_wins": window_winners[-1],
                "draws": window_winners[0],
                "p1_rate": window_winners[1] / report_every,
                "p2_rate": window_winners[-1] / report_every,
                "draw_rate": window_winners[0] / report_every,
                "avg_moves": sum(window_moves) / len(window_moves),
                "avg_reward": sum(window_rewards) / len(window_rewards),
                "epsilon": agent.epsilon,
                "q_size": len(agent.q),
            }
            metrics.add(ep, report)
            print(
                f"Episódio {ep:5d} | "
                f"P1: {report['p1_wins']:4d} | "
                f"P2: {report['p2_wins']:4d} | "
                f"Empates: {report['draws']:4d} | "
                f"Média jogadas: {report['avg_moves']:.2f} | "
                f"Recompensa média: {report['avg_reward']:.3f} | "
                f"epsilon={report['epsilon']:.4f} | Q={report['q_size']}"
            )
            if visualizer is not None:
                visualizer.update_metrics(ep, report)
            window_winners = {1: 0, -1: 0, 0: 0}
            window_moves = []
            window_rewards = []

        if demo_every and visualizer is not None and ep % demo_every == 0:
            play_match(agent, visualizer=visualizer, move_delay=0.08, max_moves=120, greedy=True, title=f"Demonstração após episódio {ep}")

    if save_path:
        agent.save(save_path, extra={"episodes": episodes, "seed": seed, "q_size": len(agent.q)})
    if metrics_path:
        metrics.save_json(metrics_path)
    return agent, metrics


def play_match(
    agent: QLearningAgent,
    visualizer: Optional[TrainingVisualizer] = None,
    move_delay: float = 0.25,
    max_moves: int = 200,
    greedy: bool = True,
    title: str = "Partida final",
):
    env = CheckersEnv()
    state = env.reset()
    done = False
    move_count = 0

    if visualizer is not None:
        visualizer.draw_board(env, title=f"{title} - início")
        visualizer.pause(move_delay)

    while not done and move_count < max_moves:
        legal = env.legal_moves()
        move = agent.best_action(state, legal) if greedy else agent.choose_action(state, legal)
        next_state, reward, done, info = env.step(move)
        state = next_state
        move_count += 1

        if visualizer is not None:
            capture_txt = f" | capturas={len(move.captures)}" if move.is_capture() else ""
            visualizer.draw_board(
                env,
                title=(
                    f"{title} - jogada {move_count}"
                    f"\n{move.start()} -> {move.end()}{capture_txt} | recompensa={reward:.2f}"
                ),
            )
            visualizer.pause(move_delay)

    winner = env.winner()
    if visualizer is not None:
        if winner == 1:
            result = "Vitória do P1 (vermelho)"
        elif winner == -1:
            result = "Vitória do P2 (preto)"
        else:
            result = "Empate"
        visualizer.draw_board(env, title=f"{title} - {result} em {move_count} jogadas")
        visualizer.pause(max(move_delay, 0.8))

    return winner, move_count


def parse_args():
    parser = argparse.ArgumentParser(description="Damas com self-play, Q-learning, persistência e visualização.")
    parser.add_argument("--episodes", type=int, default=4000, help="Número de episódios de treino.")
    parser.add_argument("--report-every", type=int, default=200, help="Intervalo de atualização das métricas.")
    parser.add_argument("--demo-every", type=int, default=0, help="Mostrar uma demo durante o treino a cada N episódios.")
    parser.add_argument("--move-delay", type=float, default=0.2, help="Pausa entre jogadas na visualização final.")
    parser.add_argument("--seed", type=int, default=42, help="Seed aleatória.")
    parser.add_argument("--no-gui", action="store_true", help="Treina sem abrir janela gráfica.")
    parser.add_argument("--save-model", type=str, default=DEFAULT_MODEL_PATH, help="Ficheiro .pkl para guardar o agente treinado.")
    parser.add_argument("--save-metrics", type=str, default=DEFAULT_METRICS_PATH, help="Ficheiro .json para guardar métricas.")
    parser.add_argument("--load-model", type=str, default="", help="Em vez de treinar, carrega um modelo .pkl já treinado.")
    parser.add_argument("--skip-final-demo", action="store_true", help="Não executar a partida final visual depois do treino/carregamento.")
    return parser.parse_args()


def main():
    args = parse_args()
    visualizer = None if args.no_gui else TrainingVisualizer(enabled=True)

    if args.load_model:
        if not os.path.exists(args.load_model):
            raise FileNotFoundError(f"Modelo não encontrado: {args.load_model}")
        print(f"A carregar agente Q-learning de {args.load_model}...")
        agent = load_q_agent(args.load_model, greedy=True)
    else:
        print("A treinar agente de Damas com self-play e Q-learning...")
        agent, _ = train(
            episodes=args.episodes,
            report_every=args.report_every,
            visualizer=visualizer,
            demo_every=args.demo_every,
            seed=args.seed,
            save_path=args.save_model,
            metrics_path=args.save_metrics,
        )
        print(f"Modelo guardado em: {args.save_model}")
        print(f"Métricas guardadas em: {args.save_metrics}")

    agent.epsilon = 0.0
    if not args.skip_final_demo:
        print("\nA executar partida final com a política aprendida...")
        winner, moves = play_match(
            agent,
            visualizer=visualizer,
            move_delay=args.move_delay,
            greedy=True,
            title="Partida final aprendida",
        )

        if winner == 1:
            print(f"Resultado final: P1 venceu em {moves} jogadas.")
        elif winner == -1:
            print(f"Resultado final: P2 venceu em {moves} jogadas.")
        else:
            print(f"Resultado final: empate após {moves} jogadas.")

    if visualizer is not None:
        visualizer.show_final()


if __name__ == "__main__":
    main()
