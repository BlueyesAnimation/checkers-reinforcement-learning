
import argparse
import json
import os
import random
import time
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
except Exception as e:
    raise RuntimeError("PyTorch is required. Install with: pip install torch") from e


BOARD_SIZE = 8
EMPTY = 0
P1_MAN = 1
P1_KING = 2
P2_MAN = -1
P2_KING = -2
MAX_MOVES_NO_CAPTURE = 80
ACTION_SIZE = BOARD_SIZE * BOARD_SIZE * BOARD_SIZE * BOARD_SIZE


def setup_torch(device: str) -> torch.device:
    if device == "auto":
        chosen = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        chosen = device
    dev = torch.device(chosen)
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
    return dev


def rc_to_idx(r: int, c: int) -> int:
    return r * BOARD_SIZE + c


def move_to_action(move: "Move") -> int:
    fr = rc_to_idx(*move.path[0])
    to = rc_to_idx(*move.path[-1])
    return fr * 64 + to


def action_to_move_indices(action: int) -> Tuple[int, int]:
    return action // 64, action % 64


@dataclass
class Move:
    path: List[Tuple[int, int]]
    captures: List[Tuple[int, int]]

    @property
    def is_capture(self) -> bool:
        return len(self.captures) > 0


class CheckersEnv:
    def __init__(self):
        self.board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        self.current_player = 1
        self.no_capture_count = 0
        self.winner = None
        self.reset()

    def reset(self):
        self.board.fill(EMPTY)
        for r in range(3):
            for c in range(BOARD_SIZE):
                if (r + c) % 2 == 1:
                    self.board[r, c] = P2_MAN
        for r in range(5, 8):
            for c in range(BOARD_SIZE):
                if (r + c) % 2 == 1:
                    self.board[r, c] = P1_MAN
        self.current_player = 1
        self.no_capture_count = 0
        self.winner = None
        return self.get_state_dqn()

    def clone(self) -> "CheckersEnv":
        new_env = CheckersEnv()
        new_env.board = self.board.copy()
        new_env.current_player = self.current_player
        new_env.no_capture_count = self.no_capture_count
        new_env.winner = self.winner
        return new_env

    def get_state_dqn(self) -> np.ndarray:
        board = self.board.astype(np.float32)
        if self.current_player == -1:
            board = -board
        planes = np.zeros((5, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
        planes[0] = (board == P1_MAN).astype(np.float32)
        planes[1] = (board == P1_KING).astype(np.float32)
        planes[2] = (board == P2_MAN).astype(np.float32)
        planes[3] = (board == P2_KING).astype(np.float32)
        planes[4].fill(1.0 if self.current_player == 1 else 0.0)
        return planes

    def inside(self, r: int, c: int) -> bool:
        return 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE

    def belongs_to_player(self, piece: int, player: int) -> bool:
        return (piece > 0 and player == 1) or (piece < 0 and player == -1)

    def piece_dirs(self, piece: int):
        if abs(piece) == 2:
            return [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        return [(-1, -1), (-1, 1)] if piece > 0 else [(1, -1), (1, 1)]

    def legal_moves(self, player: Optional[int] = None) -> List[Move]:
        if player is None:
            player = self.current_player
        captures = []
        normals = []
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                piece = self.board[r, c]
                if piece == EMPTY or not self.belongs_to_player(piece, player):
                    continue
                piece_caps = self._capture_sequences_from(self.board, r, c, piece)
                if piece_caps:
                    captures.extend(piece_caps)
                elif not captures:
                    normals.extend(self._normal_moves_from(r, c, piece))
        return captures if captures else normals

    def _normal_moves_from(self, r: int, c: int, piece: int) -> List[Move]:
        out = []
        for dr, dc in self.piece_dirs(piece):
            nr, nc = r + dr, c + dc
            if self.inside(nr, nc) and self.board[nr, nc] == EMPTY:
                out.append(Move(path=[(r, c), (nr, nc)], captures=[]))
        return out

    def _capture_sequences_from(self, board: np.ndarray, r: int, c: int, piece: int) -> List[Move]:
        sequences = []
        found = False
        for dr, dc in self.piece_dirs(piece):
            mr, mc = r + dr, c + dc
            lr, lc = r + 2 * dr, c + 2 * dc
            if not (self.inside(mr, mc) and self.inside(lr, lc)):
                continue
            mid = board[mr, mc]
            if mid == EMPTY or (mid > 0) == (piece > 0):
                continue
            if board[lr, lc] != EMPTY:
                continue
            found = True
            new_board = board.copy()
            new_board[r, c] = EMPTY
            new_board[mr, mc] = EMPTY
            new_piece = piece
            if piece == P1_MAN and lr == 0:
                new_piece = P1_KING
            elif piece == P2_MAN and lr == BOARD_SIZE - 1:
                new_piece = P2_KING
            new_board[lr, lc] = new_piece
            tails = self._capture_sequences_from(new_board, lr, lc, new_piece)
            if tails:
                for tail in tails:
                    sequences.append(Move(path=[(r, c)] + tail.path, captures=[(mr, mc)] + tail.captures))
            else:
                sequences.append(Move(path=[(r, c), (lr, lc)], captures=[(mr, mc)]))
        return sequences if found else []

    def action_mask(self) -> np.ndarray:
        mask = np.zeros(ACTION_SIZE, dtype=np.float32)
        for mv in self.legal_moves():
            mask[move_to_action(mv)] = 1.0
        return mask

    def step(self, move: Move):
        legal = self.legal_moves(self.current_player)
        if not any(m.path == move.path and m.captures == move.captures for m in legal):
            raise ValueError("Illegal move")

        player = self.current_player
        board_before = self.board.copy()
        own_before = np.sum(board_before * player > 0)
        opp_before = np.sum(board_before * player < 0)
        kings_before = np.sum(np.abs(board_before) == 2)

        start, end = move.path[0], move.path[-1]
        piece = self.board[start]
        self.board[start] = EMPTY

        for cr, cc in move.captures:
            self.board[cr, cc] = EMPTY

        promoted_now = False
        if piece == P1_MAN and end[0] == 0:
            piece = P1_KING
            promoted_now = True
        elif piece == P2_MAN and end[0] == BOARD_SIZE - 1:
            piece = P2_KING
            promoted_now = True

        self.board[end] = piece

        reward = 0.0

        # custo por jogada: evita partidas arrastadas
        reward -= 0.01

        if move.captures:
            reward += 1.5 * len(move.captures)
            self.no_capture_count = 0
        else:
            self.no_capture_count += 1

        if promoted_now:
            reward += 2.0

        # pequeno incentivo ao controlo central
        if 2 <= end[0] <= 5 and 2 <= end[1] <= 5:
            reward += 0.05

        self.current_player *= -1
        done = False
        opp_moves = self.legal_moves(self.current_player)

        own_after = np.sum(self.board * player > 0)
        opp_after = np.sum(self.board * player < 0)
        kings_after = np.sum(np.abs(self.board) == 2)

        # vantagem material / estrutural
        reward += 0.3 * ((opp_before - opp_after) - (own_before - own_after))
        reward += 0.05 * (kings_after - kings_before)

        # penalização progressiva para ausência de capturas
        if self.no_capture_count > 20:
            reward -= 0.01
        if self.no_capture_count > 40:
            reward -= 0.02

        if opp_after == 0 or len(opp_moves) == 0:
            self.winner = player
            reward += 15.0
            done = True
        elif own_after == 0:
            self.winner = -player
            reward -= 15.0
            done = True
        elif self.no_capture_count >= MAX_MOVES_NO_CAPTURE:
            self.winner = 0
            reward -= 2.0
            done = True

        return self.get_state_dqn(), reward, done, {"winner": self.winner}


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, next_mask):
        self.buffer.append((state, action, reward, next_state, done, next_mask))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones, next_masks = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
            np.array(next_masks, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DQN(nn.Module):
    def __init__(self, action_size: int = ACTION_SIZE):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(5, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 512),
            nn.ReLU(),
            nn.Linear(512, action_size),
        )

    def forward(self, x):
        return self.head(self.features(x))


class DQNAgent:
    def __init__(self, device: str = "auto", lr: float = 1e-4, gamma: float = 0.99):
        self.device = setup_torch(device)
        self.gamma = gamma
        self.policy_net = DQN().to(self.device)
        self.target_net = DQN().to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.use_amp = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp) if hasattr(torch, "amp") else None

    def select_action(self, state: np.ndarray, action_mask: np.ndarray, epsilon: float) -> int:
        legal_actions = np.flatnonzero(action_mask > 0.5)
        if len(legal_actions) == 0:
            raise RuntimeError("No legal actions available")
        if random.random() < epsilon:
            return int(random.choice(legal_actions))
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q = self.policy_net(s).squeeze(0).detach().cpu().numpy()
        q[action_mask < 0.5] = -1e9
        return int(np.argmax(q))

    def train_step(self, buffer: ReplayBuffer, batch_size: int, updates_per_step: int = 1) -> Optional[float]:
        if len(buffer) < batch_size:
            return None
        last_loss = None
        for _ in range(updates_per_step):
            states, actions, rewards, next_states, dones, next_masks = buffer.sample(batch_size)
            states_t = torch.tensor(states, dtype=torch.float32, device=self.device)
            actions_t = torch.tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
            rewards_t = torch.tensor(rewards, dtype=torch.float32, device=self.device)
            next_states_t = torch.tensor(next_states, dtype=torch.float32, device=self.device)
            dones_t = torch.tensor(dones, dtype=torch.float32, device=self.device)
            next_masks_t = torch.tensor(next_masks, dtype=torch.float32, device=self.device)

            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                q_values = self.policy_net(states_t).gather(1, actions_t).squeeze(1)
                with torch.no_grad():
                    next_policy_q = self.policy_net(next_states_t)
                    next_policy_q = next_policy_q.masked_fill(next_masks_t < 0.5, -1e9)
                    next_actions = next_policy_q.argmax(dim=1, keepdim=True)
                    next_target_q = self.target_net(next_states_t).gather(1, next_actions).squeeze(1)
                    next_target_q = torch.where(dones_t > 0.5, torch.zeros_like(next_target_q), next_target_q)
                    targets = rewards_t + self.gamma * next_target_q
                loss = self.loss_fn(q_values, targets)

            self.optimizer.zero_grad(set_to_none=True)
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
                self.optimizer.step()

            last_loss = float(loss.item())
        return last_loss

    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, path: str, meta: Optional[dict] = None):
        torch.save(
            {
                "model_state": self.policy_net.state_dict(),
                "meta": meta or {},
            },
            path,
        )

    def load(self, path: str):
        payload = torch.load(path, map_location=self.device)
        state = payload["model_state"] if isinstance(payload, dict) and "model_state" in payload else payload
        self.policy_net.load_state_dict(state)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        return payload.get("meta", {}) if isinstance(payload, dict) else {}


class MetricsLogger:
    def __init__(self):
        self.episodes = []
        self.avg_reward = []
        self.p1_win = []
        self.p2_win = []
        self.draw = []
        self.avg_loss = []
        self.avg_steps = []
        self.epsilon = []
        self.buffer_size = []
        self.device = []

    def log(self, episode, avg_reward, p1_win, p2_win, draw, avg_loss, avg_steps, epsilon, buffer_size, device_name):
        self.episodes.append(episode)
        self.avg_reward.append(avg_reward)
        self.p1_win.append(p1_win)
        self.p2_win.append(p2_win)
        self.draw.append(draw)
        self.avg_loss.append(avg_loss)
        self.avg_steps.append(avg_steps)
        self.epsilon.append(epsilon)
        self.buffer_size.append(buffer_size)
        self.device.append(device_name)

    def save_json(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.__dict__, f, indent=2)


def choose_move_from_action(env: CheckersEnv, action: int) -> Move:
    legal = env.legal_moves()
    fr_idx, to_idx = action_to_move_indices(action)
    fr = (fr_idx // 8, fr_idx % 8)
    to = (to_idx // 8, to_idx % 8)
    best = None
    for mv in legal:
        if mv.path[0] == fr and mv.path[-1] == to:
            if best is None or len(mv.captures) > len(best.captures):
                best = mv
    return best if best is not None else random.choice(legal)


def orient_state_for_replay(next_state: np.ndarray, done: bool) -> np.ndarray:
    stored_next_state = next_state.copy()
    if not done:
        stored_next_state[:4] = np.concatenate(
            [
                stored_next_state[2:3],
                stored_next_state[3:4],
                stored_next_state[0:1],
                stored_next_state[1:2],
            ],
            axis=0,
        )
    return stored_next_state


def load_dqn_agent(path: str, device: str = "auto") -> DQNAgent:
    agent = DQNAgent(device=device)
    agent.load(path)
    return agent


def act_dqn(agent: DQNAgent, env: CheckersEnv, greedy: bool = True) -> Move:
    state = env.get_state_dqn()
    mask = env.action_mask()
    epsilon = 0.0 if greedy else 0.05
    action = agent.select_action(state, mask, epsilon=epsilon)
    return choose_move_from_action(env, action)


def try_make_dashboard(enabled: bool):
    if not enabled:
        return None
    try:
        import pygame
        pygame.init()
        return pygame
    except Exception:
        print("Dashboard não iniciado porque pygame não está disponível.")
        return None


def draw_crown(screen, pygame, x, y, color):
    pygame.draw.circle(screen, color, (x, y), 8, 2)
    pygame.draw.line(screen, color, (x - 8, y + 2), (x - 3, y - 6), 2)
    pygame.draw.line(screen, color, (x - 3, y - 6), (x, y + 2), 2)
    pygame.draw.line(screen, color, (x, y + 2), (x + 3, y - 6), 2)
    pygame.draw.line(screen, color, (x + 3, y - 6), (x + 8, y + 2), 2)


class TrainingDashboard:
    def __init__(self, pygame, width=1180, height=760):
        self.pygame = pygame
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Damas DQN - Dashboard de Treino")
        self.title_font = pygame.font.SysFont("arial", 28)
        self.font = pygame.font.SysFont("arial", 20)
        self.small = pygame.font.SysFont("consolas", 16)
        self.clock = pygame.time.Clock()
        self.running = True
        self.paused = False

    def process_events(self):
        for event in self.pygame.event.get():
            if event.type == self.pygame.QUIT:
                self.running = False
            elif event.type == self.pygame.KEYDOWN:
                if event.key == self.pygame.K_ESCAPE:
                    self.running = False
                elif event.key == self.pygame.K_SPACE:
                    self.paused = not self.paused
        return self.running

    def _draw_board(self, board):
        pygame = self.pygame
        cell = 55
        ox, oy = 25, 60
        light = (238, 238, 210)
        dark = (118, 150, 86)
        p1 = (210, 70, 70)
        p2 = (40, 40, 40)
        crown = (255, 215, 0)
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                color = light if (r + c) % 2 == 0 else dark
                pygame.draw.rect(self.screen, color, (ox + c * cell, oy + r * cell, cell, cell))
                piece = board[r, c]
                if piece != EMPTY:
                    center = (ox + c * cell + cell // 2, oy + r * cell + cell // 2)
                    pygame.draw.circle(self.screen, p1 if piece > 0 else p2, center, cell // 2 - 7)
                    pygame.draw.circle(self.screen, (250, 250, 250), center, cell // 2 - 7, 2)
                    if abs(piece) == 2:
                        draw_crown(self.screen, pygame, center[0], center[1], crown)
        pygame.draw.rect(self.screen, (20, 20, 20), (ox - 2, oy - 2, cell * 8 + 4, cell * 8 + 4), 2)

    def _line_chart(self, values, rect, color, title, ymin=None, ymax=None):
        pygame = self.pygame
        x, y, w, h = rect
        pygame.draw.rect(self.screen, (248, 248, 248), rect)
        pygame.draw.rect(self.screen, (140, 140, 140), rect, 1)
        self.screen.blit(self.font.render(title, True, (20, 20, 20)), (x + 8, y + 6))
        if len(values) < 2:
            return
        pts = values[-80:]
        vmin = min(pts) if ymin is None else ymin
        vmax = max(pts) if ymax is None else ymax
        if abs(vmax - vmin) < 1e-9:
            vmax = vmin + 1.0
        coords = []
        for i, v in enumerate(pts):
            px = x + 10 + (w - 20) * (i / max(1, len(pts) - 1))
            py = y + h - 14 - (h - 34) * ((v - vmin) / (vmax - vmin))
            coords.append((int(px), int(py)))
        if len(coords) >= 2:
            pygame.draw.lines(self.screen, color, False, coords, 2)
        label = f"último={pts[-1]:.3f} min={min(pts):.3f} max={max(pts):.3f}"
        self.screen.blit(self.small.render(label, True, (70, 70, 70)), (x + 8, y + h - 22))

    def render(self, env, metrics, info):
        pygame = self.pygame
        self.screen.fill((230, 233, 238))
        self.screen.blit(self.title_font.render("Dashboard de treino em tempo real", True, (15, 15, 20)), (24, 18))
        self._draw_board(env.board)

        info_x = 500
        lines = [
            f"Episódio: {info.get('episode', 0)} / {info.get('episodes', 0)}",
            f"Passos no episódio: {info.get('steps', 0)}",
            f"Epsilon: {info.get('epsilon', 0.0):.4f}",
            f"Loss média: {info.get('avg_loss', 0.0):.4f}",
            f"Reward médio: {info.get('avg_reward', 0.0):.3f}",
            f"Win P1: {info.get('p1', 0.0):.2%}",
            f"Win P2: {info.get('p2', 0.0):.2%}",
            f"Empates: {info.get('draw', 0.0):.2%}",
            f"Replay buffer: {info.get('buffer_size', 0)}",
            f"Dispositivo: {info.get('device', 'cpu')}",
            f"Estado: {'PAUSADO' if self.paused else 'A TREINAR'}",
            "ESPACO pausa | ESC termina a janela",
        ]
        y = 70
        for line in lines:
            self.screen.blit(self.font.render(line, True, (20, 20, 20)), (info_x, y))
            y += 30

        self._line_chart(metrics.avg_reward, (500, 420, 310, 145), (40, 90, 210), "Reward médio")
        self._line_chart(metrics.avg_loss, (840, 420, 310, 145), (210, 80, 50), "Loss média")
        self._line_chart(metrics.p1_win, (500, 595, 310, 135), (30, 160, 70), "Win rate P1", ymin=0.0, ymax=1.0)
        self._line_chart(metrics.p2_win, (840, 595, 310, 135), (110, 60, 160), "Win rate P2", ymin=0.0, ymax=1.0)
        self._line_chart(metrics.epsilon, (500, 245, 310, 145), (120, 120, 120), "Epsilon", ymin=0.0, ymax=1.0)
        self._line_chart(metrics.avg_steps, (840, 245, 310, 145), (200, 150, 30), "Passos médios")
        pygame.display.flip()
        self.clock.tick(30)

    def quit(self):
        self.pygame.quit()


def train(args):
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    agent = DQNAgent(device=args.device, lr=args.lr, gamma=args.gamma)
    print(f"Dispositivo em uso: {agent.device}")

    start_episode = 1
    if args.resume and os.path.exists(args.model_path):
        meta = agent.load(args.model_path)
        start_episode = int(meta.get("episode", 0)) + 1
        print(f"Modelo carregado de {args.model_path} | retomar no episódio {start_episode}")

    pygame = try_make_dashboard(args.dashboard)
    dashboard = TrainingDashboard(pygame) if pygame is not None else None

    buffer = ReplayBuffer(args.buffer_size)
    metrics = MetricsLogger()

    reward_window = deque(maxlen=args.report_every)
    loss_window = deque(maxlen=args.report_every)
    step_window = deque(maxlen=args.report_every)
    winner_window = deque(maxlen=args.report_every)

    epsilon = args.epsilon_start
    if start_episode > 1:
        epsilon = max(args.epsilon_end, args.epsilon_start * (args.epsilon_decay ** (start_episode - 1)))

    global_step = 0

    for episode in range(start_episode, args.episodes + 1):
        env = CheckersEnv()
        state = env.reset()
        done = False
        episode_reward = 0.0
        steps = 0

        while dashboard is not None and dashboard.paused and dashboard.running:
            dashboard.process_events()
            dashboard.render(env, metrics, {
                "episode": episode,
                "episodes": args.episodes,
                "steps": steps,
                "epsilon": epsilon,
                "avg_loss": float(np.mean(loss_window)) if loss_window else 0.0,
                "avg_reward": float(np.mean(reward_window)) if reward_window else 0.0,
                "p1": sum(1 for w in winner_window if w == 1) / len(winner_window) if winner_window else 0.0,
                "p2": sum(1 for w in winner_window if w == -1) / len(winner_window) if winner_window else 0.0,
                "draw": sum(1 for w in winner_window if w == 0) / len(winner_window) if winner_window else 0.0,
                "buffer_size": len(buffer),
                "device": str(agent.device),
            })
            time.sleep(0.03)

        if dashboard is not None and not dashboard.process_events():
            print("Janela do dashboard fechada. O treino continua sem dashboard.")
            dashboard.quit()
            dashboard = None

        while not done and steps < args.max_steps:
            if dashboard is not None:
                if not dashboard.process_events():
                    print("Janela do dashboard fechada. O treino continua sem dashboard.")
                    dashboard.quit()
                    dashboard = None
                elif dashboard.paused:
                    dashboard.render(env, metrics, {
                        "episode": episode,
                        "episodes": args.episodes,
                        "steps": steps,
                        "epsilon": epsilon,
                        "avg_loss": float(np.mean(loss_window)) if loss_window else 0.0,
                        "avg_reward": float(np.mean(reward_window)) if reward_window else 0.0,
                        "p1": sum(1 for w in winner_window if w == 1) / len(winner_window) if winner_window else 0.0,
                        "p2": sum(1 for w in winner_window if w == -1) / len(winner_window) if winner_window else 0.0,
                        "draw": sum(1 for w in winner_window if w == 0) / len(winner_window) if winner_window else 0.0,
                        "buffer_size": len(buffer),
                        "device": str(agent.device),
                    })
                    time.sleep(0.03)
                    continue

            mask = env.action_mask()
            action = agent.select_action(state, mask, epsilon)
            move = choose_move_from_action(env, action)
            next_state, reward, done, _ = env.step(move)
            next_mask = env.action_mask() if not done else np.zeros(ACTION_SIZE, dtype=np.float32)

            stored_next_state = orient_state_for_replay(next_state, done)
            buffer.push(state, action, reward, stored_next_state, done, next_mask)

            global_step += 1
            if global_step % args.train_every == 0:
                loss = agent.train_step(buffer, args.batch_size, updates_per_step=args.updates_per_train)
                if loss is not None:
                    loss_window.append(loss)

            state = stored_next_state if not done else next_state
            episode_reward += reward
            steps += 1

            if global_step % args.target_update_steps == 0:
                agent.update_target()

            if dashboard is not None and steps % args.dashboard_every_steps == 0:
                dashboard.render(env, metrics, {
                    "episode": episode,
                    "episodes": args.episodes,
                    "steps": steps,
                    "epsilon": epsilon,
                    "avg_loss": float(np.mean(loss_window)) if loss_window else 0.0,
                    "avg_reward": float(np.mean(reward_window)) if reward_window else 0.0,
                    "p1": sum(1 for w in winner_window if w == 1) / len(winner_window) if winner_window else 0.0,
                    "p2": sum(1 for w in winner_window if w == -1) / len(winner_window) if winner_window else 0.0,
                    "draw": sum(1 for w in winner_window if w == 0) / len(winner_window) if winner_window else 0.0,
                    "buffer_size": len(buffer),
                    "device": str(agent.device),
                })

        epsilon = max(args.epsilon_end, epsilon * args.epsilon_decay)
        reward_window.append(episode_reward)
        step_window.append(steps)
        winner_window.append(env.winner)

        p1 = sum(1 for w in winner_window if w == 1) / len(winner_window)
        p2 = sum(1 for w in winner_window if w == -1) / len(winner_window)
        dr = sum(1 for w in winner_window if w == 0) / len(winner_window)
        avg_reward = float(np.mean(reward_window)) if reward_window else 0.0
        avg_loss = float(np.mean(loss_window)) if loss_window else 0.0
        avg_steps = float(np.mean(step_window)) if step_window else 0.0

        if episode % args.report_every == 0 or episode == start_episode:
            metrics.log(
                episode,
                avg_reward,
                p1,
                p2,
                dr,
                avg_loss,
                avg_steps,
                epsilon,
                len(buffer),
                str(agent.device),
            )
            print(
                f"Ep {episode:5d} | reward {avg_reward:7.3f} | loss {avg_loss:7.4f} | "
                f"P1 {p1:.2%} | P2 {p2:.2%} | draw {dr:.2%} | steps {avg_steps:.1f} | "
                f"eps {epsilon:.4f} | replay {len(buffer)} | device {agent.device}"
            )
            if dashboard is not None:
                dashboard.render(env, metrics, {
                    "episode": episode,
                    "episodes": args.episodes,
                    "steps": steps,
                    "epsilon": epsilon,
                    "avg_loss": avg_loss,
                    "avg_reward": avg_reward,
                    "p1": p1,
                    "p2": p2,
                    "draw": dr,
                    "buffer_size": len(buffer),
                    "device": str(agent.device),
                })

        if episode % args.save_every == 0 or episode == args.episodes:
            agent.save(
                args.model_path,
                meta={
                    "episode": episode,
                    "epsilon": epsilon,
                    "device": str(agent.device),
                },
            )
            metrics.save_json(args.metrics_path)
            print(f"Guardado modelo em {args.model_path} e métricas em {args.metrics_path}")

    if dashboard is not None:
        print("Treino concluído. Fecha a janela ou pressiona ESC.")
        while dashboard.running:
            if not dashboard.process_events():
                break
            dashboard.render(env, metrics, {
                "episode": args.episodes,
                "episodes": args.episodes,
                "steps": steps,
                "epsilon": epsilon,
                "avg_loss": avg_loss,
                "avg_reward": avg_reward,
                "p1": p1,
                "p2": p2,
                "draw": dr,
                "buffer_size": len(buffer),
                "device": str(agent.device),
            })
            time.sleep(0.03)
        dashboard.quit()

    print("Treino concluído.")


def plot_metrics(args):
    import matplotlib.pyplot as plt

    if not os.path.exists(args.metrics_path):
        raise FileNotFoundError(f"Métricas não encontradas: {args.metrics_path}")
    with open(args.metrics_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    episodes = data.get("episodes", [])
    if not episodes:
        raise RuntimeError("Ficheiro de métricas vazio.")
    fig = plt.figure(figsize=(12, 8))
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.plot(episodes, data["avg_reward"])
    ax1.set_title("Recompensa média")
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(episodes, data["p1_win"], label="P1")
    ax2.plot(episodes, data["p2_win"], label="P2")
    ax2.plot(episodes, data["draw"], label="Empate")
    ax2.legend()
    ax2.set_title("Taxas de resultado")
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(episodes, data["avg_loss"])
    ax3.set_title("Loss média")
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.plot(episodes, data["epsilon"], label="epsilon")
    ax4.plot(episodes, data["avg_steps"], label="steps")
    ax4.legend()
    ax4.set_title("Exploração e duração")
    plt.tight_layout()
    plt.savefig(args.plot_path, dpi=150)
    print(f"Gráfico guardado em {args.plot_path}")
    if args.show_plot:
        plt.show()


def play_visual(args):
    try:
        import pygame
    except Exception as e:
        raise RuntimeError("Pygame é necessário para play. Instala com: pip install pygame") from e

    agent = load_dqn_agent(args.model_path, device=args.device)
    print(f"Dispositivo em uso: {agent.device}")

    pygame.init()
    cell = 80
    side_panel = 260
    width = BOARD_SIZE * cell + side_panel
    height = BOARD_SIZE * cell
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Damas DQN - Demo")
    font = pygame.font.SysFont("arial", 22)
    small = pygame.font.SysFont("arial", 16)
    clock = pygame.time.Clock()
    env = CheckersEnv()
    running = True
    move_count = 0
    paused = False

    def render(selected=None, status=""):
        light = (238, 238, 210)
        dark = (118, 150, 86)
        p1 = (210, 70, 70)
        p2 = (40, 40, 40)
        crown = (255, 215, 0)
        screen.fill((230, 230, 230))
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                color = light if (r + c) % 2 == 0 else dark
                pygame.draw.rect(screen, color, (c * cell, r * cell, cell, cell))
                if selected and (r, c) in selected.path:
                    pygame.draw.rect(screen, (255, 215, 0), (c * cell + 4, r * cell + 4, cell - 8, cell - 8), 3)
                piece = env.board[r, c]
                if piece != EMPTY:
                    center = (c * cell + cell // 2, r * cell + cell // 2)
                    pygame.draw.circle(screen, p1 if piece > 0 else p2, center, cell // 2 - 10)
                    pygame.draw.circle(screen, (250, 250, 250), center, cell // 2 - 10, 2)
                    if abs(piece) == 2:
                        draw_crown(screen, pygame, center[0], center[1], crown)
        panel_x = BOARD_SIZE * cell + 15
        lines = [
            "Demo visual",
            f"Jogada: {move_count}",
            f"Turno: {'P1' if env.current_player == 1 else 'P2'}",
            f"Estado: {status or 'a decorrer'}",
            f"Device: {agent.device}",
            "",
            "Teclas:",
            "ESPACO - pausa",
            "R - reiniciar",
            "ESC - sair",
        ]
        y = 20
        for i, line in enumerate(lines):
            surf = font.render(line, True, (20, 20, 20)) if i < 5 else small.render(line, True, (20, 20, 20))
            screen.blit(surf, (panel_x, y))
            y += 32 if i < 5 else 24
        pygame.display.flip()

    env.reset()
    render(status="início")
    last_move_time = 0.0

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    env.reset()
                    move_count = 0
                    paused = False

        now = time.time()
        if not paused and env.winner is None and now - last_move_time >= args.move_delay:
            move = act_dqn(agent, env, greedy=True)
            _, _, done, _ = env.step(move)
            move_count += 1
            last_move_time = now
            render(selected=move, status="fim" if done else "a decorrer")
        else:
            status = (
                "pausado" if paused else
                "P1 venceu" if env.winner == 1 else
                "P2 venceu" if env.winner == -1 else
                "empate" if env.winner == 0 else
                "a decorrer"
            )
            render(status=status)
        clock.tick(60)

    pygame.quit()


def build_parser():
    parser = argparse.ArgumentParser(description="Damas com DQN + PyTorch + persistência para match")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_train = sub.add_parser("train", help="Treinar o agente")
    p_train.add_argument("--episodes", type=int, default=2000)
    p_train.add_argument("--max-steps", type=int, default=200)
    p_train.add_argument("--batch-size", type=int, default=128)
    p_train.add_argument("--buffer-size", type=int, default=50000)
    p_train.add_argument("--gamma", type=float, default=0.99)
    p_train.add_argument("--lr", type=float, default=1e-4)
    p_train.add_argument("--epsilon-start", type=float, default=1.0)
    p_train.add_argument("--epsilon-end", type=float, default=0.05)
    p_train.add_argument("--epsilon-decay", type=float, default=0.997)
    p_train.add_argument("--target-update-steps", type=int, default=200)
    p_train.add_argument("--train-every", type=int, default=4, help="Atualizar a rede de X em X passos")
    p_train.add_argument("--updates-per-train", type=int, default=1, help="Número de updates por ciclo de treino")
    p_train.add_argument("--report-every", type=int, default=50)
    p_train.add_argument("--save-every", type=int, default=200)
    p_train.add_argument("--dashboard", action="store_true")
    p_train.add_argument("--dashboard-every-steps", type=int, default=5)
    p_train.add_argument("--model-path", type=str, default="checkers_dqn_match_ready.pt")
    p_train.add_argument("--metrics-path", type=str, default="checkers_dqn_match_ready_metrics.json")
    p_train.add_argument("--resume", action="store_true")
    p_train.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")

    p_play = sub.add_parser("play", help="Visualizar uma partida do modelo treinado")
    p_play.add_argument("--model-path", type=str, default="checkers_dqn_match_ready.pt")
    p_play.add_argument("--move-delay", type=float, default=0.5)
    p_play.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")

    p_plot = sub.add_parser("plot", help="Gerar gráfico das métricas")
    p_plot.add_argument("--metrics-path", type=str, default="checkers_dqn_match_ready_metrics.json")
    p_plot.add_argument("--plot-path", type=str, default="checkers_dqn_match_ready_metrics.png")
    p_plot.add_argument("--show-plot", action="store_true")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.mode == "train":
        train(args)
    elif args.mode == "play":
        play_visual(args)
    elif args.mode == "plot":
        plot_metrics(args)


if __name__ == "__main__":
    main()
