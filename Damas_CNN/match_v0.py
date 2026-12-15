import time
import pygame
import random

from checkers_selfplay_visual_rl_rebuilt import load_q_agent
from checkers_dqn_match_ready_fixed import load_dqn_agent, act_dqn, CheckersEnv

BOARD_SIZE = 8
CELL = 80
WIDTH = BOARD_SIZE * CELL + 340
HEIGHT = BOARD_SIZE * CELL

P1_COLOR = (200, 50, 50)
P2_COLOR = (40, 40, 40)
BG_COLOR = (230, 230, 230)

MODEL_Q = "checkers_qlearning.pkl"
MODEL_DQN = "checkers_dqn_match_ready.pt"

N_GAMES = 3
MOVE_DELAY = 0.5


def env_to_q_state(env) -> str:
    flat = []
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            flat.append(str(int(env.board[r, c])))
    flat.append(str(env.current_player))
    return ",".join(flat)


def act_q_on_dqn_env(q_agent, env):
    state = env_to_q_state(env)
    legal_moves = env.legal_moves()

    scored = [(q_agent.get_q(state, m.to_key()), m) for m in legal_moves]
    max_q = max(score for score, _ in scored)
    best = [m for score, m in scored if abs(score - max_q) < 1e-9]
    return random.choice(best)


def draw_crown(screen, x, y):
    pygame.draw.circle(screen, (255, 215, 0), (x, y), 10, 2)
    pygame.draw.line(screen, (255, 215, 0), (x - 8, y + 2), (x - 3, y - 6), 2)
    pygame.draw.line(screen, (255, 215, 0), (x - 3, y - 6), (x, y + 2), 2)
    pygame.draw.line(screen, (255, 215, 0), (x, y + 2), (x + 3, y - 6), 2)
    pygame.draw.line(screen, (255, 215, 0), (x + 3, y - 6), (x + 8, y + 2), 2)


def draw_board(screen, env, move_count, current_game, results, last_move_text="", status_text=""):
    screen.fill(BG_COLOR)

    light = (238, 238, 210)
    dark = (118, 150, 86)

    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            color = light if (r + c) % 2 == 0 else dark
            pygame.draw.rect(screen, color, (c * CELL, r * CELL, CELL, CELL))

            piece = int(env.board[r, c])
            if piece != 0:
                center = (c * CELL + CELL // 2, r * CELL + CELL // 2)
                pygame.draw.circle(screen, P1_COLOR if piece > 0 else P2_COLOR, center, CELL // 2 - 10)
                pygame.draw.circle(screen, (250, 250, 250), center, CELL // 2 - 10, 2)
                if abs(piece) == 2:
                    draw_crown(screen, center[0], center[1])

    font = pygame.font.SysFont("arial", 22)
    small = pygame.font.SysFont("arial", 18)

    info_x = BOARD_SIZE * CELL + 12
    lines = [
        f"Jogo: {current_game}/{N_GAMES}",
        f"Jogadas: {move_count}",
        f"Turno: {'P1 (Q-Learning)' if env.current_player == 1 else 'P2 (DQN)'}",
        f"Estado: {status_text or 'a decorrer'}",
        "",
        f"P1 (Q-Learning): {results[1]}",
        f"P2 (DQN): {results[-1]}",
        f"Empates: {results[0]}",
        "",
        "Última jogada:",
        last_move_text or "-",
        "",
        "ESC - sair",
    ]

    y = 24
    for i, line in enumerate(lines):
        surf = font.render(line, True, (20, 20, 20)) if i < 8 else small.render(line, True, (20, 20, 20))
        screen.blit(surf, (info_x, y))
        y += 30 if i < 8 else 24

    pygame.display.flip()


def play_game(q_agent, dqn_agent, screen, game_id, results):
    env = CheckersEnv()
    env.reset()

    done = False
    move_count = 0
    last_move_text = ""
    status_text = "início"

    draw_board(screen, env, move_count, game_id, results, last_move_text, status_text)
    time.sleep(0.5)

    while not done:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return None

        if env.current_player == 1:
            move = act_q_on_dqn_env(q_agent, env)
            player_name = "P1 QL"
        else:
            move = act_dqn(dqn_agent, env, greedy=True)
            player_name = "P2 DQN"

        _, _, done, info = env.step(move)
        move_count += 1

        last_move_text = f"{player_name}: {move.path[0]} -> {move.path[-1]}"
        if move.captures:
            last_move_text += f" | capturas={len(move.captures)}"

        status_text = "fim" if done else "a decorrer"
        draw_board(screen, env, move_count, game_id, results, last_move_text, status_text)
        time.sleep(MOVE_DELAY)

    return info["winner"]

def move_to_key(move):
    return f"{tuple(move.path)}|{tuple(move.captures)}"


def act_q_on_dqn_env(q_agent, env):
    state = env_to_q_state(env)
    legal_moves = env.legal_moves()

    scored = [(q_agent.get_q(state, move_to_key(m)), m) for m in legal_moves]

    max_q = max(score for score, _ in scored)
    best = [m for score, m in scored if abs(score - max_q) < 1e-9]

    return random.choice(best)

def run_match():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Q-Learning vs DQN")

    print("A carregar modelos...")
    q_agent = load_q_agent(MODEL_Q, greedy=True)
    dqn_agent = load_dqn_agent(MODEL_DQN, device="auto")

    results = {1: 0, -1: 0, 0: 0}

    for i in range(1, N_GAMES + 1):
        print(f"\n--- Jogo {i} ---")
        winner = play_game(q_agent, dqn_agent, screen, i, results)

        if winner is None:
            print("Match interrompido.")
            break

        results[winner] += 1

        if winner == 1:
            print("Resultado: Q-Learning venceu")
        elif winner == -1:
            print("Resultado: DQN venceu")
        else:
            print("Resultado: Empate")

        draw_board(
            screen,
            CheckersEnv(),
            0,
            i,
            results,
            "",
            "Q-Learning venceu" if winner == 1 else "DQN venceu" if winner == -1 else "Empate",
        )
        time.sleep(1.2)

    print("\n=== RESULTADO FINAL ===")
    print(f"Q-Learning (P1): {results[1]}")
    print(f"DQN (P2): {results[-1]}")
    print(f"Empates: {results[0]}")

    pygame.quit()


if __name__ == "__main__":
    run_match()