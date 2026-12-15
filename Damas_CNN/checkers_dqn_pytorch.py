import argparse
import math
import random
from collections import deque, namedtuple
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
except Exception as e:
    raise SystemExit(
        "PyTorch is required. Install with: pip install torch\n"
        f"Original import error: {e}"
    )


# =========================================================
# Basic checkers environment (8x8, mandatory capture)
# Pieces:
#   0 empty
#   1 player 1 man
#   2 player 1 king
#  -1 player -1 man
#  -2 player -1 king
# =========================================================

BOARD_SIZE = 8
ACTION_SIZE = BOARD_SIZE * BOARD_SIZE * BOARD_SIZE * BOARD_SIZE  # from,to flattened
MAX_LEGAL_ACTIONS = 128
Transition = namedtuple("Transition", ["state", "action", "reward", "next_state", "done"])


def rc_to_i(r: int, c: int) -> int:
    return r * BOARD_SIZE + c


def i_to_rc(i: int) -> Tuple[int, int]:
    return divmod(i, BOARD_SIZE)


def encode_action(frm: Tuple[int, int], to: Tuple[int, int]) -> int:
    return rc_to_i(*frm) * (BOARD_SIZE * BOARD_SIZE) + rc_to_i(*to)


def decode_action(action_idx: int) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    frm_idx = action_idx // (BOARD_SIZE * BOARD_SIZE)
    to_idx = action_idx % (BOARD_SIZE * BOARD_SIZE)
    return i_to_rc(frm_idx), i_to_rc(to_idx)


@dataclass
class Move:
    seq: List[Tuple[int, int]]  # [(r0,c0), (r1,c1), ...]
    captures: int

    @property
    def start(self) -> Tuple[int, int]:
        return self.seq[0]

    @property
    def end(self) -> Tuple[int, int]:
        return self.seq[-1]

    @property
    def action_index(self) -> int:
        return encode_action(self.start, self.end)


class CheckersEnv:
    def __init__(self):
        self.board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        self.current_player = 1
        self.no_capture_steps = 0
        self.reset()

    def reset(self):
        self.board.fill(0)
        for r in range(3):
            for c in range(BOARD_SIZE):
                if (r + c) % 2 == 1:
                    self.board[r, c] = -1
        for r in range(5, 8):
            for c in range(BOARD_SIZE):
                if (r + c) % 2 == 1:
                    self.board[r, c] = 1
        self.current_player = 1
        self.no_capture_steps = 0
        return self.get_state(self.current_player)

    def clone(self):
        env = CheckersEnv()
        env.board = self.board.copy()
        env.current_player = self.current_player
        env.no_capture_steps = self.no_capture_steps
        return env

    def inside(self, r: int, c: int) -> bool:
        return 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE

    def piece_dirs(self, piece: int) -> List[Tuple[int, int]]:
        if abs(piece) == 2:
            return [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        return [(-1, -1), (-1, 1)] if piece > 0 else [(1, -1), (1, 1)]

    def get_state(self, perspective: int) -> np.ndarray:
        # 4 channels: own men, own kings, opp men, opp kings
        board = self.board * perspective
        state = np.zeros((4, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
        state[0] = (board == 1).astype(np.float32)
        state[1] = (board == 2).astype(np.float32)
        state[2] = (board == -1).astype(np.float32)
        state[3] = (board == -2).astype(np.float32)
        return state

    def _capture_sequences(self, board: np.ndarray, r: int, c: int, piece: int, path=None, captured=0) -> List[Move]:
        if path is None:
            path = [(r, c)]
        found = []
        any_capture = False
        for dr, dc in self.piece_dirs(piece):
            mr, mc = r + dr, c + dc
            lr, lc = r + 2 * dr, c + 2 * dc
            if not self.inside(lr, lc):
                continue
            if board[mr, mc] * piece < 0 and board[lr, lc] == 0:
                any_capture = True
                new_board = board.copy()
                new_board[r, c] = 0
                new_board[mr, mc] = 0
                moved_piece = piece
                # Crown only at the end of sequence for simplicity/consistency.
                new_board[lr, lc] = moved_piece
                found.extend(
                    self._capture_sequences(new_board, lr, lc, moved_piece, path + [(lr, lc)], captured + 1)
                )
        if not any_capture:
            return [Move(path, captured)] if captured > 0 else []
        return found

    def legal_moves(self, player: Optional[int] = None) -> List[Move]:
        if player is None:
            player = self.current_player

        captures = []
        simples = []

        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                piece = self.board[r, c]
                if piece * player <= 0:
                    continue

                caps = self._capture_sequences(self.board, r, c, piece)
                captures.extend(caps)

                if not caps:
                    for dr, dc in self.piece_dirs(piece):
                        nr, nc = r + dr, c + dc
                        if self.inside(nr, nc) and self.board[nr, nc] == 0:
                            simples.append(Move([(r, c), (nr, nc)], captures=0))

        if captures:
            max_caps = max(m.captures for m in captures)
            return [m for m in captures if m.captures == max_caps]
        return simples

    def apply_move(self, move: Move):
        piece = self.board[move.start]
        self.board[move.start] = 0
        did_capture = False
        for i in range(len(move.seq) - 1):
            r1, c1 = move.seq[i]
            r2, c2 = move.seq[i + 1]
            if abs(r2 - r1) == 2:
                self.board[(r1 + r2) // 2, (c1 + c2) // 2] = 0
                did_capture = True
        end_r, end_c = move.end
        if piece == 1 and end_r == 0:
            piece = 2
        elif piece == -1 and end_r == BOARD_SIZE - 1:
            piece = -2
        self.board[end_r, end_c] = piece
        self.no_capture_steps = 0 if did_capture else self.no_capture_steps + 1

    def piece_counts(self) -> Tuple[int, int]:
        p1 = int(np.sum(self.board > 0))
        p2 = int(np.sum(self.board < 0))
        return p1, p2

    def winner(self) -> Optional[int]:
        p1, p2 = self.piece_counts()
        if p1 == 0:
            return -1
        if p2 == 0:
            return 1
        if len(self.legal_moves(self.current_player)) == 0:
            return -self.current_player
        if self.no_capture_steps >= 40:
            return 0
        return None

    def step(self, move: Move):
        # reward from current player's perspective
        before_p1, before_p2 = self.piece_counts()
        before_piece = self.board[move.start]
        self.apply_move(move)
        after_piece = self.board[move.end]
        after_p1, after_p2 = self.piece_counts()

        reward = 0.0
        if self.current_player == 1:
            reward += (before_p2 - after_p2) * 1.5
            reward -= (before_p1 - after_p1) * 1.5
        else:
            reward += (before_p1 - after_p1) * 1.5
            reward -= (before_p2 - after_p2) * 1.5

        if abs(after_piece) == 2 and abs(before_piece) == 1:
            reward += 1.0

        self.current_player *= -1
        winner = self.winner()
        done = winner is not None
        if done:
            if winner == 0:
                reward += 0.0
            elif winner == -self.current_player:
                reward += 10.0
            else:
                reward -= 10.0

        next_state = self.get_state(self.current_player if not done else -self.current_player)
        return next_state, reward, done, {"winner": winner}

    def render_ascii(self):
        mapping = {0: ".", 1: "r", 2: "R", -1: "b", -2: "B"}
        print("   " + " ".join(str(c) for c in range(BOARD_SIZE)))
        for r in range(BOARD_SIZE):
            row = " ".join(mapping[int(x)] for x in self.board[r])
            print(f"{r}  {row}")
        print(f"Current player: {'P1' if self.current_player == 1 else 'P2'}")


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, *args):
        self.buffer.append(Transition(*args))

    def sample(self, batch_size: int):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)


class DQN(nn.Module):
    def __init__(self, action_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * BOARD_SIZE * BOARD_SIZE, 512),
            nn.ReLU(),
            nn.Linear(512, action_size),
        )

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    def __init__(
        self,
        lr: float = 1e-4,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: int = 20_000,
        batch_size: int = 64,
        target_update: int = 1000,
        buffer_capacity: int = 50_000,
        device: Optional[str] = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update = target_update
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.steps_done = 0

        self.policy_net = DQN(ACTION_SIZE).to(self.device)
        self.target_net = DQN(ACTION_SIZE).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_capacity)
        self.loss_fn = nn.SmoothL1Loss()

    def epsilon(self) -> float:
        return self.epsilon_end + (self.epsilon_start - self.epsilon_end) * math.exp(-1.0 * self.steps_done / self.epsilon_decay)

    def legal_action_mask(self, legal_moves: List[Move]) -> np.ndarray:
        mask = np.zeros(ACTION_SIZE, dtype=np.bool_)
        for m in legal_moves:
            mask[m.action_index] = True
        return mask

    def select_move(self, state: np.ndarray, legal_moves: List[Move], explore: bool = True) -> Move:
        if not legal_moves:
            raise ValueError("No legal moves available")

        eps = self.epsilon() if explore else 0.0
        self.steps_done += 1 if explore else 0

        if random.random() < eps:
            return random.choice(legal_moves)

        state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_net(state_t).squeeze(0).cpu().numpy()

        legal_idxs = [m.action_index for m in legal_moves]
        best_idx = max(legal_idxs, key=lambda idx: q_values[idx])
        for m in legal_moves:
            if m.action_index == best_idx:
                return m
        return random.choice(legal_moves)

    def optimize(self):
        if len(self.buffer) < self.batch_size:
            return None

        batch = self.buffer.sample(self.batch_size)
        batch = Transition(*zip(*batch))

        state_batch = torch.tensor(np.array(batch.state), dtype=torch.float32, device=self.device)
        action_batch = torch.tensor(batch.action, dtype=torch.int64, device=self.device).unsqueeze(1)
        reward_batch = torch.tensor(batch.reward, dtype=torch.float32, device=self.device)
        next_state_batch = torch.tensor(np.array(batch.next_state), dtype=torch.float32, device=self.device)
        done_batch = torch.tensor(batch.done, dtype=torch.float32, device=self.device)

        q_values = self.policy_net(state_batch).gather(1, action_batch).squeeze(1)

        with torch.no_grad():
            next_q = self.target_net(next_state_batch).max(1)[0]
            target_q = reward_batch + self.gamma * next_q * (1.0 - done_batch)

        loss = self.loss_fn(q_values, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        if self.steps_done % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return float(loss.item())

    def save(self, path: str):
        torch.save(
            {
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "steps_done": self.steps_done,
            },
            path,
        )

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint["policy_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.steps_done = checkpoint.get("steps_done", 0)


@dataclass
class TrainStats:
    episode: int
    wins_p1: int
    wins_p2: int
    draws: int
    avg_reward: float
    avg_loss: float
    epsilon: float


def train(
    episodes: int = 2000,
    max_steps_per_episode: int = 200,
    report_every: int = 100,
    save_path: Optional[str] = None,
):
    env = CheckersEnv()
    agent = DQNAgent()

    wins_p1 = wins_p2 = draws = 0
    recent_rewards = []
    recent_losses = []

    for ep in range(1, episodes + 1):
        env.reset()
        total_episode_reward = 0.0

        for _ in range(max_steps_per_episode):
            state = env.get_state(env.current_player)
            legal = env.legal_moves(env.current_player)
            if not legal:
                winner = -env.current_player
                done = True
                next_state = state.copy()
                reward = -10.0
                info = {"winner": winner}
            else:
                move = agent.select_move(state, legal, explore=True)
                next_state, reward, done, info = env.step(move)
                action = move.action_index
                agent.buffer.push(state, action, reward, next_state, float(done))
                loss = agent.optimize()
                if loss is not None:
                    recent_losses.append(loss)
                total_episode_reward += reward

            if done:
                winner = info["winner"]
                if winner == 1:
                    wins_p1 += 1
                elif winner == -1:
                    wins_p2 += 1
                else:
                    draws += 1
                break

        recent_rewards.append(total_episode_reward)

        if ep % report_every == 0:
            stats = TrainStats(
                episode=ep,
                wins_p1=wins_p2 if False else wins_p1,
                wins_p2=wins_p2,
                draws=draws,
                avg_reward=float(np.mean(recent_rewards[-report_every:])),
                avg_loss=float(np.mean(recent_losses[-report_every:])) if recent_losses else 0.0,
                epsilon=agent.epsilon(),
            )
            print(
                f"Ep {stats.episode:5d} | W1 {wins_p1:4d} | W2 {wins_p2:4d} | D {draws:4d} | "
                f"avg_reward {stats.avg_reward:7.3f} | avg_loss {stats.avg_loss:7.4f} | eps {stats.epsilon:6.3f}"
            )

    if save_path:
        agent.save(save_path)
        print(f"Model saved to {save_path}")

    return agent


def evaluate(agent: DQNAgent, games: int = 3, max_steps: int = 200):
    env = CheckersEnv()
    for g in range(1, games + 1):
        env.reset()
        print(f"\n=== Demo game {g} ===")
        env.render_ascii()
        for t in range(max_steps):
            legal = env.legal_moves(env.current_player)
            if not legal:
                print("No legal moves.")
                break
            state = env.get_state(env.current_player)
            move = agent.select_move(state, legal, explore=False)
            print(f"Move {t+1}: {move.seq} captures={move.captures}")
            _, _, done, info = env.step(move)
            env.render_ascii()
            if done:
                winner = info["winner"]
                if winner == 1:
                    print("Winner: Player 1")
                elif winner == -1:
                    print("Winner: Player 2")
                else:
                    print("Draw")
                break


def main():
    parser = argparse.ArgumentParser(description="Checkers self-play with DQN (PyTorch)")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--report-every", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--save-path", type=str, default="checkers_dqn.pt")
    parser.add_argument("--demo-games", type=int, default=1)
    parser.add_argument("--load-only", type=str, default="")
    args = parser.parse_args()

    if args.load_only:
        agent = DQNAgent()
        agent.load(args.load_only)
        print(f"Loaded model from {args.load_only}")
    else:
        agent = train(
            episodes=args.episodes,
            max_steps_per_episode=args.max_steps,
            report_every=args.report_every,
            save_path=args.save_path,
        )

    evaluate(agent, games=args.demo_games, max_steps=args.max_steps)


if __name__ == "__main__":
    main()