
import argparse
import csv
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Dict, List, Optional

import pygame

from checkers_selfplay_visual_rl_rebuilt import load_q_agent
from checkers_dqn_match_ready_fixed import CheckersEnv, load_dqn_agent, act_dqn

BOARD_SIZE = 8
LIGHT = (238, 238, 210)
DARK = (118, 150, 86)
P1_COLOR = (210, 70, 70)
P2_COLOR = (40, 40, 40)
BG_COLOR = (230, 230, 230)
TEXT = (20, 20, 20)
WHITE = (250, 250, 250)
GOLD = (255, 215, 0)


def env_to_q_state(env: CheckersEnv) -> str:
    flat = []
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            flat.append(str(int(env.board[r, c])))
    flat.append(str(env.current_player))
    return ",".join(flat)


def move_to_q_key(move) -> str:
    return f"{tuple(move.path)}|{tuple(move.captures)}"


def act_q_on_dqn_env(q_agent, env: CheckersEnv):
    state = env_to_q_state(env)
    legal_moves = env.legal_moves()
    scored = [(q_agent.get_q(state, move_to_q_key(m)), m) for m in legal_moves]
    max_q = max(score for score, _ in scored)
    best = [m for score, m in scored if abs(score - max_q) < 1e-9]
    return random.choice(best)


def draw_crown(screen, x, y):
    pygame.draw.circle(screen, GOLD, (x, y), 10, 2)
    pygame.draw.line(screen, GOLD, (x - 8, y + 2), (x - 3, y - 6), 2)
    pygame.draw.line(screen, GOLD, (x - 3, y - 6), (x, y + 2), 2)
    pygame.draw.line(screen, GOLD, (x, y + 2), (x + 3, y - 6), 2)
    pygame.draw.line(screen, GOLD, (x + 3, y - 6), (x + 8, y + 2), 2)


def count_pieces(env: CheckersEnv):
    p1_men = int((env.board == 1).sum())
    p1_kings = int((env.board == 2).sum())
    p2_men = int((env.board == -1).sum())
    p2_kings = int((env.board == -2).sum())
    return p1_men, p1_kings, p2_men, p2_kings


@dataclass
class GameResult:
    game_index: int
    starter: str
    p1_agent: str
    p2_agent: str
    winner: str
    winner_side: int
    moves: int
    captures: int
    promotions: int
    duration_seconds: float
    final_p1_pieces: int
    final_p1_kings: int
    final_p2_pieces: int
    final_p2_kings: int


class MatchVisualizer:
    def __init__(self, total_games: int, width: int = 1320, height: int = 760, cell: int = 80):
        pygame.init()
        self.total_games = total_games
        self.cell = cell
        self.board_w = BOARD_SIZE * cell
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Q-Learning vs DQN - Match")
        self.title_font = pygame.font.SysFont("arial", 28)
        self.font = pygame.font.SysFont("arial", 22)
        self.small = pygame.font.SysFont("arial", 18)
        self.clock = pygame.time.Clock()

    def process_events(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return False
        return True

    def draw(self, env: CheckersEnv, game_idx: int, move_count: int, totals: Dict[str, int],
             p1_name: str, p2_name: str, starter: str, last_move_text: str,
             last_reward: float, status: str, game_results: List[GameResult]):
        screen = self.screen
        screen.fill(BG_COLOR)

        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                color = LIGHT if (r + c) % 2 == 0 else DARK
                pygame.draw.rect(screen, color, (c * self.cell, r * self.cell, self.cell, self.cell))
                piece = int(env.board[r, c])
                if piece != 0:
                    center = (c * self.cell + self.cell // 2, r * self.cell + self.cell // 2)
                    pygame.draw.circle(screen, P1_COLOR if piece > 0 else P2_COLOR, center, self.cell // 2 - 10)
                    pygame.draw.circle(screen, WHITE, center, self.cell // 2 - 10, 2)
                    if abs(piece) == 2:
                        draw_crown(screen, center[0], center[1])

        pygame.draw.rect(screen, TEXT, (0, 0, self.board_w, self.board_w), 2)

        p1_men, p1_kings, p2_men, p2_kings = count_pieces(env)

        x = self.board_w + 20
        y = 20
        lines = [
            "Q-Learning vs DQN",
            f"Jogo: {game_idx}/{self.total_games}",
            f"Jogadas neste jogo: {move_count}",
            f"Turno: {'P1' if env.current_player == 1 else 'P2'}",
            f"Starter: {starter}",
            f"Estado: {status}",
            "",
            f"P1: {p1_name}",
            f"P2: {p2_name}",
            "",
            f"Vitórias Q-Learning: {totals['Q-Learning']}",
            f"Vitórias DQN: {totals['DQN']}",
            f"Empates: {totals['Draw']}",
            "",
            f"P1 peças: {p1_men} | damas: {p1_kings}",
            f"P2 peças: {p2_men} | damas: {p2_kings}",
            "",
            "Última jogada:",
            last_move_text or "-",
            f"Recompensa última jogada: {last_reward:.3f}",
            "",
            "ESC - sair",
        ]
        for i, line in enumerate(lines):
            font = self.title_font if i == 0 else self.font if i < 16 else self.small
            screen.blit(font.render(line, True, TEXT), (x, y))
            y += 34 if i == 0 else 28 if i < 16 else 24

        y += 8
        screen.blit(self.font.render("Últimos resultados:", True, TEXT), (x, y))
        y += 28
        for gr in game_results[-10:]:
            line = f"J{gr.game_index}: {gr.winner} em {gr.moves} jogadas"
            screen.blit(self.small.render(line, True, TEXT), (x, y))
            y += 22

        pygame.display.flip()
        self.clock.tick(60)

    def quit(self):
        pygame.quit()


def save_results(base_path: str, game_results: List[GameResult], summary: Dict):
    os.makedirs(os.path.dirname(base_path) or ".", exist_ok=True)
    json_path = base_path + ".json"
    csv_path = base_path + ".csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "games": [asdict(g) for g in game_results]},
                  f, indent=2, ensure_ascii=False)

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        fields = list(asdict(game_results[0]).keys()) if game_results else [
            "game_index", "starter", "p1_agent", "p2_agent", "winner", "winner_side",
            "moves", "captures", "promotions", "duration_seconds",
            "final_p1_pieces", "final_p1_kings", "final_p2_pieces", "final_p2_kings"
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for g in game_results:
            writer.writerow(asdict(g))

    return json_path, csv_path


def play_game(game_idx: int, q_agent, dqn_agent, visualizer: MatchVisualizer,
              totals: Dict[str, int], game_results: List[GameResult],
              q_side: int, move_delay: float) -> Optional[GameResult]:
    env = CheckersEnv()
    env.reset()

    p1_name = "Q-Learning" if q_side == 1 else "DQN"
    p2_name = "DQN" if q_side == 1 else "Q-Learning"
    starter = p1_name

    move_count = 0
    capture_count = 0
    promotion_count = 0
    last_move_text = ""
    last_reward = 0.0
    status = "início"
    start_t = time.time()

    while True:
        if not visualizer.process_events():
            return None

        visualizer.draw(
            env, game_idx, move_count, totals, p1_name, p2_name, starter,
            last_move_text, last_reward, status, game_results
        )

        if env.winner is not None:
            break

        if env.current_player == 1:
            if q_side == 1:
                move = act_q_on_dqn_env(q_agent, env)
                mover_name = "Q-Learning"
            else:
                move = act_dqn(dqn_agent, env, greedy=True)
                mover_name = "DQN"
        else:
            if q_side == -1:
                move = act_q_on_dqn_env(q_agent, env)
                mover_name = "Q-Learning"
            else:
                move = act_dqn(dqn_agent, env, greedy=True)
                mover_name = "DQN"

        start_piece_before = int(env.board[move.path[0]])
        _, reward, _, info = env.step(move)
        end_piece_after = int(env.board[move.path[-1]])

        move_count += 1
        capture_count += len(move.captures)

        if abs(start_piece_before) == 1 and abs(end_piece_after) == 2:
            promotion_count += 1

        last_reward = float(reward)
        last_move_text = f"{mover_name}: {move.path[0]} -> {move.path[-1]}"
        if move.captures:
            last_move_text += f" | capturas={len(move.captures)}"
        status = "fim" if info["winner"] is not None else "a decorrer"

        visualizer.draw(
            env, game_idx, move_count, totals, p1_name, p2_name, starter,
            last_move_text, last_reward, status, game_results
        )
        time.sleep(move_delay)

        if info["winner"] is not None:
            break

    duration = time.time() - start_t
    p1_men, p1_kings, p2_men, p2_kings = count_pieces(env)

    if env.winner == 1:
        winner_name = p1_name
    elif env.winner == -1:
        winner_name = p2_name
    else:
        winner_name = "Draw"

    return GameResult(
        game_index=game_idx,
        starter=starter,
        p1_agent=p1_name,
        p2_agent=p2_name,
        winner=winner_name,
        winner_side=int(env.winner) if env.winner is not None else 0,
        moves=move_count,
        captures=capture_count,
        promotions=promotion_count,
        duration_seconds=round(duration, 3),
        final_p1_pieces=p1_men,
        final_p1_kings=p1_kings,
        final_p2_pieces=p2_men,
        final_p2_kings=p2_kings,
    )


def build_summary(game_results: List[GameResult], model_q: str, model_dqn: str, total_games: int,
                  move_delay: float, timestamp: str) -> Dict:
    totals = {"Q-Learning": 0, "DQN": 0, "Draw": 0}
    q_as_p1 = q_as_p2 = 0
    dqn_as_p1 = dqn_as_p2 = 0
    moves = []

    for g in game_results:
        totals[g.winner] += 1
        moves.append(g.moves)
        if g.winner == "Q-Learning":
            if g.p1_agent == "Q-Learning":
                q_as_p1 += 1
            else:
                q_as_p2 += 1
        elif g.winner == "DQN":
            if g.p1_agent == "DQN":
                dqn_as_p1 += 1
            else:
                dqn_as_p2 += 1

    return {
        "timestamp": timestamp,
        "total_games_requested": total_games,
        "total_games_completed": len(game_results),
        "model_qlearning": model_q,
        "model_dqn": model_dqn,
        "move_delay_seconds": move_delay,
        "wins_qlearning": totals["Q-Learning"],
        "wins_dqn": totals["DQN"],
        "draws": totals["Draw"],
        "qlearning_win_rate": round(totals["Q-Learning"] / len(game_results), 4) if game_results else 0.0,
        "dqn_win_rate": round(totals["DQN"] / len(game_results), 4) if game_results else 0.0,
        "draw_rate": round(totals["Draw"] / len(game_results), 4) if game_results else 0.0,
        "qlearning_wins_as_p1": q_as_p1,
        "qlearning_wins_as_p2": q_as_p2,
        "dqn_wins_as_p1": dqn_as_p1,
        "dqn_wins_as_p2": dqn_as_p2,
        "avg_moves": round(sum(moves) / len(moves), 2) if moves else 0.0,
        "min_moves": min(moves) if moves else 0,
        "max_moves": max(moves) if moves else 0,
    }


def run_match(args):
    print("A carregar modelos...")
    q_agent = load_q_agent(args.q_model, greedy=True)
    dqn_agent = load_dqn_agent(args.dqn_model, device=args.device)

    visualizer = MatchVisualizer(total_games=args.games, width=args.width, height=args.height, cell=args.cell)
    totals = {"Q-Learning": 0, "DQN": 0, "Draw": 0}
    game_results: List[GameResult] = []

    for game_idx in range(1, args.games + 1):
        q_side = 1 if game_idx % 2 == 1 else -1
        result = play_game(
            game_idx=game_idx,
            q_agent=q_agent,
            dqn_agent=dqn_agent,
            visualizer=visualizer,
            totals=totals,
            game_results=game_results,
            q_side=q_side,
            move_delay=args.move_delay,
        )
        if result is None:
            print("Match interrompido pelo utilizador.")
            break

        totals[result.winner] += 1
        game_results.append(result)

        print(
            f"Jogo {result.game_index:02d} | Starter: {result.starter:10s} | "
            f"Vencedor: {result.winner:10s} | Jogadas: {result.moves:3d} | "
            f"Capturas: {result.captures:3d} | Promoções: {result.promotions:2d} | "
            f"Duração: {result.duration_seconds:6.2f}s"
        )

        end_status = f"venceu {result.winner}" if result.winner != "Draw" else "empate"
        t0 = time.time()
        while time.time() - t0 < args.end_pause:
            if not visualizer.process_events():
                break
            temp_env = CheckersEnv()
            temp_env.reset()
            visualizer.draw(
                temp_env, game_idx, result.moves, totals, result.p1_agent, result.p2_agent, result.starter,
                "resultado registado", 0.0, end_status, game_results
            )
            time.sleep(0.03)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary = build_summary(
        game_results=game_results,
        model_q=args.q_model,
        model_dqn=args.dqn_model,
        total_games=args.games,
        move_delay=args.move_delay,
        timestamp=timestamp,
    )

    base_path = args.results_prefix or f"match_results_{timestamp}"
    json_path, csv_path = save_results(base_path, game_results, summary)

    print("\n=== RESULTADO FINAL ===")
    print(f"Jogos concluídos: {summary['total_games_completed']}")
    print(f"Q-Learning: {summary['wins_qlearning']} vitórias ({summary['qlearning_win_rate']:.1%})")
    print(f"DQN:        {summary['wins_dqn']} vitórias ({summary['dqn_win_rate']:.1%})")
    print(f"Empates:    {summary['draws']} ({summary['draw_rate']:.1%})")
    print(f"Média de jogadas: {summary['avg_moves']}")
    print(f"Q-Learning venceu como P1: {summary['qlearning_wins_as_p1']}")
    print(f"Q-Learning venceu como P2: {summary['qlearning_wins_as_p2']}")
    print(f"DQN venceu como P1: {summary['dqn_wins_as_p1']}")
    print(f"DQN venceu como P2: {summary['dqn_wins_as_p2']}")
    print(f"Resultados guardados em: {json_path} e {csv_path}")

    final_env = CheckersEnv()
    final_env.reset()
    final_status = f"final | QL {summary['wins_qlearning']} - DQN {summary['wins_dqn']} - Draw {summary['draws']}"
    t0 = time.time()
    while time.time() - t0 < args.final_screen_seconds:
        if not visualizer.process_events():
            break
        visualizer.draw(
            final_env, len(game_results), 0, totals, "Q-Learning", "DQN",
            "-", "relatório guardado", 0.0, final_status, game_results
        )
        time.sleep(0.03)

    visualizer.quit()


def build_parser():
    p = argparse.ArgumentParser(description="Match Q-Learning vs DQN com visualização e relatório")
    p.add_argument("--games", type=int, default=50, help="Número de partidas")
    p.add_argument("--move-delay", type=float, default=0.15, help="Pausa entre jogadas")
    p.add_argument("--end-pause", type=float, default=0.8, help="Pausa entre jogos")
    p.add_argument("--final-screen-seconds", type=float, default=8.0, help="Tempo do ecrã final")
    p.add_argument("--q-model", type=str, default="checkers_qlearning.pkl", help="Modelo Q-learning")
    p.add_argument("--dqn-model", type=str, default="checkers_dqn_match_ready.pt", help="Modelo DQN")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Dispositivo do DQN")
    p.add_argument("--results-prefix", type=str, default="", help="Prefixo do ficheiro de resultados, sem extensão")
    p.add_argument("--width", type=int, default=1320)
    p.add_argument("--height", type=int, default=760)
    p.add_argument("--cell", type=int, default=80)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    run_match(args)
