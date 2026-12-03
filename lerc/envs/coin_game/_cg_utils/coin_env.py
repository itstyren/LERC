import numpy as np
from pettingzoo import AECEnv
from pettingzoo.utils.agent_selector import agent_selector
import functools
import math
from gymnasium import spaces
import pygame
from stable_baselines3.common.utils import safe_mean
from .core import CoinGameAction
import time

MOVES = np.array([[0, 1], [0, -1], [1, 0], [-1, 0], [0, 0]], dtype=np.int32)
DEFAULT_AGENT_COLORS = [
    (230, 80, 80, 128),     # Soft Red
    (80, 130, 230, 128),    # Soft Blue
    (0, 200, 100, 128),     # Green (slightly muted)
    (255, 215, 0, 128),     # Gold-like Yellow (less harsh)
    (200, 100, 200, 128),   # Softer Magenta
    (100, 220, 220, 128),   # Light Cyan
]

def _get_agent_colors(num_agents):
    """Return a list of RGBA colors for num_agents, generating extras via HSV if needed."""
    if num_agents <= len(DEFAULT_AGENT_COLORS):
        return DEFAULT_AGENT_COLORS[:num_agents]
    import colorsys
    colors = list(DEFAULT_AGENT_COLORS)
    for i in range(len(DEFAULT_AGENT_COLORS), num_agents):
        hue = (i * 0.618033988749895) % 1.0  # golden ratio spacing
        r, g, b = colorsys.hsv_to_rgb(hue, 0.7, 0.85)
        colors.append((int(r * 255), int(g * 255), int(b * 255), 128))
    return colors

COINS_FEEDBACK_COLORS = [
    (50, 180, 100),  # Soft green for own coin
    (240, 180, 60),  # Muted amber for other's coin
    (200, 70, 70)  # Soft red for penalty
]

class CoinGameEnv(AECEnv):
    metadata = {"render_modes": ["human",'rgb_array'], "name": "coin_game_v0"}

    def __init__(self, scenario, world, max_cycles, render_mode=None, args=None):
        super().__init__()

        self.render_mode = render_mode
        self.args = args
        self.max_cycles = max_cycles
        self.scenario = scenario
        self.world = world

        self.agents = [agent.name for agent in self.world.agents]
        self.possible_agents = self.agents[:]
        self._agent_selector = agent_selector(self.agents)
        self._index_map = {
            agent.name: idx for idx, agent in enumerate(self.world.agents)
        }
        self.steps = 0

        self.COIN_MISMATCH_PUNISHMENT = getattr(
            args, "coin_mismatch_punishment", -2.0
        )
        self.COIN_REWARD = getattr(args, "coin_reward", 1.0)

        self._seed()


        if args.use_render:
            if render_mode == "human" or render_mode == "rgb_array":
                num_agents = len(self.world.agents)

                self.agent_colors = _get_agent_colors(num_agents)
                self._base_screen_width = 500
                self._base_screen_height = 500 + 100
                self._base_margin_top = 70
                self.screen_size = (self._base_screen_width, self._base_screen_height)
                self.grid_width = self.screen_size[0] // self.world.grid_size
                self.grid_height = (self.screen_size[1]-50) // self.world.grid_size
                self.coin_radius = self.grid_width // 4
                # Generate agent surfaces using procedurally generated robot avatars
                self.agent_surfaces = [
                    self._generate_robot_surface(color[:3]) for color in self.agent_colors
                ] 

                pygame.init()
                self._render_hidden_display = render_mode == "rgb_array"
                self._set_screen_size(self.screen_size)

                font_size = max(12, 24 - (num_agents - 2) * 2)
                self.font = pygame.font.Font("freesansbold.ttf", font_size)

    def _set_screen_size(self, screen_size):
        width, height = int(screen_size[0]), int(screen_size[1])
        self.screen_size = (width, height)
        flags = pygame.HIDDEN if self._render_hidden_display else 0
        self.screen = pygame.display.set_mode(self.screen_size, flags=flags)

    def _set_hidden_display(self, hidden):
        if hidden == self._render_hidden_display:
            return
        self._render_hidden_display = hidden
        self._set_screen_size(self.screen_size)

    def _ensure_screen_height(self, min_height):
        # Keep height monotonic within a run so frame size does not oscillate.
        target_height = max(
            self.screen_size[1],
            self._base_screen_height,
            int(math.ceil(min_height)),
        )
        if self.screen_size[1] == target_height:
            return
        self._set_screen_size((self.screen_size[0], target_height))

    @staticmethod
    def _group_text_rows(text_surfaces, per_row, max_row_width, spacing):
        rows = []
        for i in range(0, len(text_surfaces), per_row):
            row_surfaces = text_surfaces[i : i + per_row]
            row_width = sum(text.get_width() for text in row_surfaces)
            row_width += spacing * max(0, len(row_surfaces) - 1)

            # If two labels still overflow, fall back to one label per row.
            if row_width > max_row_width and len(row_surfaces) > 1:
                for text in row_surfaces:
                    rows.append(([text], text.get_width()))
                continue

            rows.append((row_surfaces, row_width))

        return rows

    def _seed(self, seed=None):
        if seed is None:
            seed = 1
        self._rng_seed = seed
        self.rng = np.random.default_rng(seed)

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        observation_space = spaces.Dict(
            {
                "dilemma": spaces.Box(
                    0,
                    1,
                    shape=(
                        4,
                        self.world.grid_size,
                        self.world.grid_size,
                    ),
                    dtype=np.float32,
                ),
                "reputation": spaces.Box(
                    0,
                    1,
                    shape=(
                        4,
                        self.world.grid_size,
                        self.world.grid_size*2,

                    ),
                    dtype=np.float32,
                ),
                "dilemma_vf": spaces.Box(
                    0,
                    1,
                    shape=(
                        4,
                        self.world.grid_size,
                        self.world.grid_size*2,

                    ),
                    dtype=np.float32,
                ),
                "reputation_vf": spaces.Box(
                    0,
                    1,
                    shape=(
                        4,
                        self.world.grid_size,
                        self.world.grid_size*3,

                    ),
                    dtype=np.float32,
                ),
                # "reputation_vf": spaces.Box(0, 1, shape=(self.num_agents * 2+2, self.world.grid_size, self.world.grid_size), dtype=np.float32),
            }
        )
        return observation_space

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        action_space = spaces.Dict(
            {
                "dilemma": spaces.Discrete(CoinGameAction.action_space()),
                "reputation": spaces.Discrete(2),
            }
        )
        return action_space

    def reset(self, seed=None, options='truncation'):
        if seed is not None:
            self._seed(seed)

        self.scenario.reset_world(
            self.world,
            self.action_space(self.agents[0]),
            self.rng,
            _rng_seed=self._rng_seed,
        )

        self.agents = self.possible_agents[:]
        self.agent_selection = self._agent_selector.reset()

        self._cumulative_rewards = {name: 0.0 for name in self.agents}
        self.terminations = {name: False for name in self.agents}
        self.truncations = {name: False for name in self.agents}
        self.rewards = {agent: 0.0 for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}

        self.last_round_collected_coins = np.zeros(
            (self.num_agents,), dtype=int
        )
        self.last_round_own_coin_collected = np.zeros(
            (self.num_agents,), dtype=int
        )
        self.last_round_coin_taken_by_others = np.zeros(
            (self.num_agents,), dtype=int
        )

        # get current actions
        self.current_dilemma_action = [agent.action.s for agent in self.world.agents]
        self.current_reputation_action = [
            np.zeros((2,), dtype=np.float32) for _ in self.world.agents
        ]

        if options == "truncation":
            self.steps = 0

        obs_all = self.observe_all()

        return obs_all

    def observe_single(self, agent_name):
        """
        Observe info for a single agent.
        """
        agent = self.world.agents[self._index_map[agent_name]]
        return self.scenario.observation(agent, self.world)

    def observe_all(self):
        agent_actions = []
        agent_recipients_idx = []

        for agent in self.world.agents:
            agent_actions.append(agent.action)
            agent_recipients_idx.append([self._index_map[agent.name]])

        agent_actions = np.array(agent_actions)
        agent_recipients_idx = np.array(agent_recipients_idx)

        observations = []
        for agent in self.world.agents:
            obs = self.observe_single(agent.name)
            observations.append(obs)
        return observations

    def _execute_reputation_world_step(self):
        """
        Execute one full environment step after all agents have selected their reputation actions.

        - Applies all stored reputation actions to update agent reputations.
        - Returns updated observations and infos.
        """
        primary_recipients = self.world.get_agent_recipients_idx()

        # Build dense [actor, global_target] matrix from paired target actions.
        dense_repu_actions = np.full(
            (self.num_agents, self.num_agents), np.nan, dtype=np.float64
        )

        for agent_idx, agent in enumerate(self.world.agents):
            target_indices = [agent_idx, primary_recipients[agent_idx]]
            agent_action = np.asarray(
                self.current_reputation_action[agent_idx], dtype=np.float64
            ).reshape(-1)

            seen_targets = set()
            for local_idx, global_idx in enumerate(target_indices):
                if local_idx >= len(agent_action):
                    break
                if global_idx in seen_targets:
                    continue
                seen_targets.add(global_idx)
                dense_repu_actions[agent_idx, global_idx] = agent_action[local_idx]

            self.scenario.update_repu_view(
                agent,
                agent_action,
                target_indices=target_indices,
            )

        own_coin_collected_repu = []
        collected_other_coin_repu = []
        coins_picked = getattr(self, "coins_picked", None)

        for coin_owner_idx in range(self.num_agents):
            opp_idx = primary_recipients[coin_owner_idx]
            pair_rows = np.array([coin_owner_idx, opp_idx], dtype=np.int64)

            if self.own_coin_collected[coin_owner_idx] > 0:
                own_values = dense_repu_actions[pair_rows, coin_owner_idx]
                own_coin_collected_repu.extend(own_values[~np.isnan(own_values)])

            opponent_took_owner_coin = (
                coins_picked is not None and coins_picked[opp_idx][coin_owner_idx] > 0
            )
            if opponent_took_owner_coin:
                other_values = dense_repu_actions[pair_rows, opp_idx]
                collected_other_coin_repu.extend(
                    other_values[~np.isnan(other_values)]
                )

        obs_n = self.observe_all()
        infos = {
            'own_coin_collected_repu':safe_mean(own_coin_collected_repu),
            'collected_other_coin_repu':safe_mean(collected_other_coin_repu),
        }
        rewards_n = []
        return obs_n, rewards_n, infos

    def _execute_dilemma_world_step(self):
        """
        Execute one full environment step after all agents have selected their dilemma (movement) actions.

        - Applies all stored movement actions to update agent positions.
        - Computes which agents collected which coins.
        - Assigns rewards based on coin collection and mismatches.
        - Respawns coins that have been collected.
        - Returns updated observations, rewards, termination flag, and infos.
        """
        self.last_round_coin_poistion = self.world.coins.copy()

        # Apply the stored movement actions to update agent positions
        self.world.step(self.current_dilemma_action)

        # Initialize statistics counters
        self.collected_coins = np.zeros(
            (self.num_agents,), dtype=int
        )  # total coins collected per agent
        self.own_coin_collected = np.zeros((self.num_agents,), dtype=int)
        self.coin_taken_by_others = np.zeros((self.num_agents,), dtype=int)
        # Pairwise tracking: coins_picked[i][j] = agent_i picked up coin belonging to agent_j
        self.coins_picked = np.zeros((self.num_agents, self.num_agents), dtype=int)

        agent_positions = self.world.get_agent_positions()

        # Check which agent collected which coin
        for coin_idx in range(self.num_agents):  # Each coin belongs to agent with same index
            coin_pos = self.world.coins[coin_idx]
            for agent_idx in range(self.num_agents):
                agent_pos = agent_positions[agent_idx]
                if np.all(agent_pos == coin_pos):
                    self.collected_coins[agent_idx] += 1
                    self.coins_picked[agent_idx][coin_idx] += 1
                    if agent_idx == coin_idx:
                        self.own_coin_collected[agent_idx] += 1
                    else:
                        # Someone else took this agent's coin
                        # self.coin_taken_by_others[agent_idx] += 1
                        self.coin_taken_by_others[coin_idx] += 1

        # Compute pairwise reward matrix: pairwise_rewards[i][j] = reward agent_i gets
        # from interactions involving agent_j
        pairwise_rewards = np.zeros((self.num_agents, self.num_agents), dtype=np.float64)
        for i in range(self.num_agents):
            # Diagonal: reward from collecting own coin
            pairwise_rewards[i][i] = self.coins_picked[i][i] * self.COIN_REWARD
            for j in range(self.num_agents):
                if i != j:
                    pairwise_rewards[i][j] = (
                        self.coins_picked[i][j] * self.COIN_REWARD
                        + self.coins_picked[j][i] * self.COIN_MISMATCH_PUNISHMENT
                    )

        agent_recipients_idx = self.world.get_agent_recipients_idx()
        rewards = np.zeros(self.num_agents, dtype=np.float64)
        for agent_idx in range(self.num_agents):
            rewards[agent_idx] += pairwise_rewards[agent_idx][agent_idx]
            recipient_idx = agent_recipients_idx[agent_idx]
            rewards[agent_idx] += pairwise_rewards[agent_idx][recipient_idx]

        for agent_idx, agent in enumerate(self.agents):
            self.rewards[agent] = rewards[agent_idx]

        self._accumulate_rewards()


        # Respawn collected coins
        for coin_idx in range(self.num_agents):
            coin_collected = False
            for agent_idx in range(self.num_agents):
                if np.all(agent_positions[agent_idx] == self.world.coins[coin_idx]):
                    coin_collected = True
                    break  # No need to check other agents

            if coin_collected:
                # Build a set of occupied positions (agents + existing coins excluding the current one)
                occupied_positions = {tuple(pos) for pos in agent_positions}
                for i, coin in enumerate(self.world.coins):
                    if i != coin_idx:
                        occupied_positions.add(tuple(coin))

                # Generate all possible positions
                all_positions = [
                    (i, j) for i in range(self.world.grid_size) for j in range(self.world.grid_size)
                ]
                # Filter out occupied positions
                available_positions = [pos for pos in all_positions if pos not in occupied_positions]

                # If there are available positions, pick one randomly
                if available_positions:
                    new_pos = self.rng.choice(len(available_positions))
                    self.world.coins[coin_idx] = np.array(available_positions[new_pos], dtype=np.int32)
                else:
                    # Fallback: keep coin where it is or log a warning
                    print("Warning: No available position to respawn coin.")

        obs_n = self.observe_all()
        overall_reputation = self.get_average_reputation()

        termination = False


        for agent_idx, agent in enumerate(self.world.agents):
            agent.collected_coins += self.collected_coins[agent_idx]
            agent.collected_own_coins += self.own_coin_collected[agent_idx]
            agent.coin_taken_by_others += self.coin_taken_by_others[agent_idx]


        infos = {
            "own_coin_collected": self.own_coin_collected.tolist(),
            "coin_taken_by_others": self.coin_taken_by_others.tolist(),
            "total_coins_collected": self.collected_coins.tolist(),
            "agent_recipients_idx": agent_recipients_idx,
            "step_rewards":np.array(rewards),
            "average_reputation": overall_reputation,
            "pairwise_rewards": pairwise_rewards,
        }


        return obs_n, rewards, termination, infos

    def get_average_reputation(self):
        """
        Get the overall reputation of all agents
        :return: overall reputation of all agents
        """
        overall_reputation = np.array(
            [agent.reputation_view for agent in self.world.agents]
        )
        average_reputation = np.mean(overall_reputation, axis=0)
        return average_reputation

    def step(self, action, action_type="reputaiton", move_step=True):
        """
        Take a step in the environment
        Automatically switches control to the next agent.
        :param action: the action to take
        :param action_type: the type of action (reputaiton means only update self assessment)
        """
        current_idx = self._index_map[self.agent_selection]
        next_idx = (current_idx + 1) % self.num_agents
        # set agent_selection to next agent
        self.agent_selection = self._agent_selector.next()
        if action_type == "reputaiton":
            self.current_reputation_action[current_idx] = action
        else:
            self.current_dilemma_action[current_idx] = action[0]

        # do _execute_dilemma_world_step only when all agents have gone through a step once
        if next_idx == 0:
            truncation = False
            termination = False
            infos = {}
            if action_type == "reputaiton":
                obs_n, reward_n, infos = self._execute_reputation_world_step()
                if self.steps == self.max_cycles:
                    infos["epsidoe_end"] = True
                else:
                    infos["epsidoe_end"] = False
            elif action_type == "dilemma":

                obs_n, reward_n, termination, infos = self._execute_dilemma_world_step()
                if move_step:
                    self.steps += 1
                if self.steps > self.max_cycles:
                    truncation = True
                    infos["terminal_observation"] = (
                        obs_n  # store the terminal observation
                    )
                    infos["cumulative_payoffs"] = list(
                        self._cumulative_rewards.values()
                    )

            return obs_n, reward_n, termination, truncation, infos
        elif next_idx + 1 == self.num_agents:
            self._clear_rewards()



    def render(self, mode=None):
        render_mode = mode if mode is not None else self.render_mode

        self._set_hidden_display(render_mode == "rgb_array")

        agent_positions = self.world.get_agent_positions()
        coin_positions = self.last_round_coin_poistion if hasattr(self, "last_round_coin_poistion") else self.world.coins

        if render_mode == "human":
            self._draw_screen(agent_positions, coin_positions)
            pygame.display.flip()
            time.sleep(0.1)

        elif render_mode == "rgb_array":
            self._draw_screen(agent_positions, coin_positions)
            return self._get_rgb_array()

        else:
            raise NotImplementedError(f"Render mode '{render_mode}' is not supported.")
        


    def _draw_screen(self, agent_positions, coin_positions):
        # --- Draw scoreboard ---

        # First row: Step and total reward
        total_reward = sum(self._cumulative_rewards.values())
        info_text = self.font.render(f"Step: {self.steps} | Total R: {int(total_reward)}", True, (255, 255, 255))

        # Additional rows: fixed 2 agents per line for readability.
        agent_text_surfaces = []
        for agent_idx, agent in enumerate(self.world.agents):
            color = self.agent_colors[agent_idx][:3]
            reward = self._cumulative_rewards.get(agent.name, 0)
            text = self.font.render(
                f"A_{agent_idx} {agent.collected_own_coins}/{agent.collected_coins} | R: {int(reward)}",
                True,
                color,
            )
            agent_text_surfaces.append(text)

        row_spacing = 4
        item_spacing = 30
        side_padding = 12
        top_padding = 8
        header_gap = 8
        bottom_padding = 8
        max_row_width = max(1, self.screen_size[0] - 2 * side_padding)
        agent_rows = self._group_text_rows(
            agent_text_surfaces, per_row=2, max_row_width=max_row_width, spacing=item_spacing
        )
        row_height = max((text.get_height() for text in agent_text_surfaces), default=0)
        stats_height = len(agent_rows) * row_height + max(0, len(agent_rows) - 1) * row_spacing
        margin_top = max(
            self._base_margin_top,
            top_padding + info_text.get_height() + header_gap + stats_height + bottom_padding,
        )

        required_height = margin_top + self.grid_height * self.world.grid_size
        self._ensure_screen_height(required_height)

        self.screen.fill((30, 30, 30))
        pygame.draw.rect(self.screen, (70, 70, 70), (0, 0, self.screen_size[0], margin_top))

        info_rect = info_text.get_rect(
            center=(self.screen.get_width() // 2, top_padding + info_text.get_height() // 2)
        )
        self.screen.blit(info_text, info_rect)

        row_y = top_padding + info_text.get_height() + header_gap
        for row_texts, row_width in agent_rows:
            x = (self.screen.get_width() - row_width) // 2
            for text in row_texts:
                self.screen.blit(text, (x, row_y))
                x += text.get_width() + item_spacing
            row_y += row_height + row_spacing


        # --- Draw grid with coins and agents ---
        # iterate over the grid
        for i in range(self.world.grid_size):
            for j in range(self.world.grid_size):
                x = j * self.grid_width
                y = i * self.grid_height + margin_top
                rect = pygame.Rect(x, y, self.grid_width, self.grid_height)
                cx, cy = rect.center

                # Draw grid cell
                pygame.draw.rect(self.screen, (50, 50, 50), rect)
                pygame.draw.rect(self.screen, (120, 120, 120), rect, width=2)

                coords = np.array([i, j])

                # Find coins and agents in this cell
                coin_matches = np.where((coin_positions == coords).all(axis=1))[0]
                agent_matches = np.where((agent_positions == coords).all(axis=1))[0]

                # --- Draw coins ---
                for k, coin_idx in enumerate(coin_matches):
                    angle = 2 * math.pi * k / max(1, len(coin_matches))
                    offset_x = int(math.cos(angle) * 10)
                    offset_y = int(math.sin(angle) * 10)
                    pygame.draw.circle(
                        self.screen,
                        self.agent_colors[coin_idx][:3],
                        (cx + offset_x, cy + offset_y),
                        self.coin_radius // 1.5
                    )

                # --- Draw agents ---
                for k, agent_idx in enumerate(agent_matches):
                    robot_surface = self.agent_surfaces[agent_idx]
                    shrink_factor = 0.6
                    robot_w = int(self.grid_width * shrink_factor)
                    robot_h = int(self.grid_height * shrink_factor)
                    robot_surface_small = pygame.transform.scale(robot_surface, (robot_w, robot_h))

                    angle = 2 * math.pi * k / max(1, len(agent_matches))
                    offset_radius = 8
                    offset_x = int(math.cos(angle) * offset_radius)
                    offset_y = int(math.sin(angle) * offset_radius)

                    robot_center = (cx + offset_x, cy + offset_y + 8)
                    robot_rect = robot_surface_small.get_rect(center=robot_center)
                    self.screen.blit(robot_surface_small, robot_rect.topleft)

                    # --- Coin collection feedback ---
                    if self.last_round_collected_coins[agent_idx] < self.world.agents[agent_idx].collected_coins:
                        if self.last_round_own_coin_collected[agent_idx] < self.world.agents[agent_idx].collected_own_coins:
                            text = self.font.render(f"+{self.COIN_REWARD}", True, COINS_FEEDBACK_COLORS[0])  #own coin
                            self.last_round_own_coin_collected[agent_idx] = self.world.agents[agent_idx].collected_own_coins
                        else:
                            text = self.font.render(f"+{self.COIN_REWARD}", True, COINS_FEEDBACK_COLORS[1])  # other's coin collected

                        self.last_round_collected_coins[agent_idx] = self.world.agents[agent_idx].collected_coins
                        self.screen.blit(text, (robot_center[0] - 10, robot_center[1] - self.grid_height // 2))

                    elif self.last_round_coin_taken_by_others[agent_idx] < self.world.agents[agent_idx].coin_taken_by_others:
                        text = self.font.render(f"{self.COIN_MISMATCH_PUNISHMENT}", True, COINS_FEEDBACK_COLORS[2])  # penalty
                        self.last_round_coin_taken_by_others[agent_idx] = self.world.agents[agent_idx].coin_taken_by_others
                        self.screen.blit(text, (robot_center[0] - 10, robot_center[1] - self.grid_height // 2))

                    # --- Optional movement arrow ---
                    if hasattr(self, "current_dilemma_action"):
                        move = self.current_dilemma_action[agent_idx]
                        if isinstance(move, (tuple, list)) and isinstance(move[0], int):
                            move = move[0]
                        if isinstance(move, np.integer):
                            dx, dy = MOVES[move]
                            if move != 4:
                                arrow_len = 14
                                end_x = robot_center[0] + dx * arrow_len
                                end_y = robot_center[1] + dy * arrow_len
                                pygame.draw.line(
                                    self.screen, self.agent_colors[agent_idx][:3],
                                    robot_center, (end_x, end_y), width=2
                                )
                                # Arrowhead
                                angle = math.atan2(dy, dx)
                                head_len = 6
                                left = (
                                    end_x - head_len * math.cos(angle - math.pi / 6),
                                    end_y - head_len * math.sin(angle - math.pi / 6)
                                )
                                right = (
                                    end_x - head_len * math.cos(angle + math.pi / 6),
                                    end_y - head_len * math.sin(angle + math.pi / 6)
                                )
                                pygame.draw.polygon(self.screen, self.agent_colors[agent_idx][:3],
                                                    [left, right, (end_x, end_y)])
                                

    def _get_rgb_array(self):
        arr = pygame.surfarray.array3d(self.screen)  # Use the offscreen surface
        return np.transpose(arr, (1, 0, 2))  # Convert (W, H, C) -> (H, W, C)
    

    def _generate_robot_surface(self, color, size=None):
        """Create a pixel-style robot avatar surface."""
        size = size or (self.grid_width, self.grid_height)
        surf = pygame.Surface(size, pygame.SRCALPHA)
        w, h = size

        # Robot body
        body_rect = pygame.Rect(w * 0.2, h * 0.2, w * 0.6, h * 0.6)
        pygame.draw.rect(surf, color, body_rect)

        # Eyes (black squares)
        eye_size = w // 6
        eye_x1 = int(w * 0.3)
        eye_x2 = int(w * 0.6)
        eye_y = int(h * 0.3)
        pygame.draw.rect(surf, (0, 0, 0), (eye_x1, eye_y, eye_size, eye_size))
        pygame.draw.rect(surf, (0, 0, 0), (eye_x2, eye_y, eye_size, eye_size))

        # Arms
        arm_w = w * 0.15
        arm_h = h * 0.3
        pygame.draw.rect(surf, color, (0, h * 0.35, arm_w, arm_h))
        pygame.draw.rect(surf, color, (w - arm_w, h * 0.35, arm_w, arm_h))

        # Legs
        leg_w = w * 0.2
        leg_h = h * 0.2
        pygame.draw.rect(surf, color, (w * 0.25, h - leg_h, leg_w, leg_h))
        pygame.draw.rect(surf, color, (w * 0.55, h - leg_h, leg_w, leg_h))

        return surf
