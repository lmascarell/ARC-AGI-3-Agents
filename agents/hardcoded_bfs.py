import random
import time

import logging
import io
from PIL import Image, ImageDraw, ImageFont
from typing import Any, List

from typing import Any

from .agent import Agent
from .structs import FrameData, GameAction, GameState

logger = logging.getLogger(__name__)

from collections import deque

class HardcodedBFS(Agent):
    """An agent that always selects actions at random."""

    MAX_ACTIONS = 40
    STEP = 8 # pixels per step
    ZONE_SIZE = 16
    GRID_SIZE = 64

    ACTION_MAP = {
        "up": GameAction.ACTION1,
        "down": GameAction.ACTION2,
        "left": GameAction.ACTION3,
        "right": GameAction.ACTION4,
    }

    DATA = {
        "0": {
            "agent_pos": (40, 48),
            "targets": [(32,32), (32,16)],
            "step_px": 8
        },
        "1": {
            "agent_pos": (24,40),
            "targets": [(32,24), (32,16), (32,24), (32,16), (32,24), (32,16), (32,24), (8,8), (8,40)],
            "step_px": 8
        },
        #"2": {
        #    "agent_pos":(),
        #    "targets": [],
        #    "step_px": 4
        #}
    }

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.agent_lv_pos = {level: lv_data["agent_pos"] for level, lv_data in self.DATA.items()}
        self.hardcoded_targets = {level: deque(lv_data["targets"]) for level, lv_data in self.DATA.items()}
        self.curr_level = -1
        self.agent_pos = (40, 48)
        self.invalid_pos = set()

        super().__init__(*args, **kwargs)
        seed = int(time.time() * 1000000) + hash(self.game_id) % 1000000
        random.seed(seed)


    @property
    def name(self) -> str:
        return f"{super().name}.{self.MAX_ACTIONS}"
    
    def move(self, target_pos):
        self.agent_pos = target_pos

    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        """Decide if the agent is done playing or not."""

        return any(
            [
                latest_frame.state is GameState.WIN,
                # uncomment to only let the agent play one time
                # latest_frame.state is GameState.GAME_OVER,
            ]
        )

    def _is_valid(self, pos) -> bool:
        """Check if a position is valid (within bounds and not blocked)."""
        x, y = pos
        return (
            0 <= x < self.GRID_SIZE and
            0 <= y < self.GRID_SIZE and
            pos not in self.invalid_pos
        )

    def _bfs_find_path(self, start, target) -> List[GameAction]:
        """Find a path from start to target using BFS."""
        logger.debug(f"finding path from {start} to {target}")
        visited = set()
        queue = deque([(start, [])])

        steps = [(-self.STEP, 0, self.ACTION_MAP["left"]),
                 (self.STEP, 0, self.ACTION_MAP["right"]),
                 (0, -self.STEP, self.ACTION_MAP["up"]),
                 (0, self.STEP, self.ACTION_MAP["down"])]

        while queue:
            curr, path = queue.popleft()
            if curr == target:
                return path
            if curr in visited:
                continue
            visited.add(curr)

            (c_x, c_y) = curr
            next_data = [((c_x + dx, c_y + dy), action) for dx, dy, action in steps]
            for neighbor, action in next_data:
                if neighbor not in visited and self._is_valid(neighbor):
                    queue.append((neighbor, path + [(neighbor, action)]))

        return []

    def generate_grid_image_with_zone(
        self, grid: List[List[int]], level: int, cell_size: int = 40
    ) -> bytes:
        """Generate PIL image of the grid with colored cells and zone coordinates."""
        if not grid or not grid[0]:
            # Create empty image
            img = Image.new("RGB", (200, 200), color="black")
            buffer = io.BytesIO()
            img.save(buffer, format="PNG")
            return buffer.getvalue()

        height = len(grid)
        width = len(grid[0])

        self.invalid_pos.clear()        
        # we only need to check area every 8 pixels
        for y in range(0, height, self.STEP):
            for x in range(0, width, self.STEP):
                # number 4 indicates current position off limits (number 4)
                if grid[y][x] == 4:
                    self.invalid_pos.add((x, y))

        # Create image
        img = Image.new("RGB", (width * cell_size, height * cell_size), color="white")
        draw = ImageDraw.Draw(img)

        # Color mapping for grid cells
        key_colors = {
            0: "#FFFFFF",
            1: "#CCCCCC",
            2: "#999999",
            3: "#666666",
            4: "#333333",
            5: "#000000",
            6: "#E53AA3",
            7: "#FF7BCC",
            8: "#F93C31",
            9: "#1E93FF",
            10: "#88D8F1",
            11: "#FFDC00",
            12: "#FF851B",
            13: "#921231",
            14: "#4FCC30",
            15: "#A356D6",
        }

        # Draw grid cells
        for y in range(height):
            for x in range(width):
                color = key_colors.get(grid[y][x], "#888888")  # default: floor

                # Draw cell
                draw.rectangle(
                    [
                        x * cell_size,
                        y * cell_size,
                        (x + 1) * cell_size,
                        (y + 1) * cell_size,
                    ],
                    fill=color,
                    outline="#000000",
                    width=1,
                )

        # Draw zone coordinates and borders
        for y in range(0, height, self.ZONE_SIZE):
            for x in range(0, width, self.ZONE_SIZE):
                # Draw zone coordinate label
                try:
                    font = ImageFont.load_default()
                    zone_text = f"({x},{y})"
                    draw.text(
                        (x * cell_size + 2, y * cell_size + 2),
                        zone_text,
                        fill="#FFFFFF",
                        font=font,
                    )
                except (ImportError, OSError) as e:
                    logger.debug(f"Could not load font for zone labels: {e}")
                except Exception as e:
                    logger.error(f"Failed to draw zone label at ({x},{y}): {e}")

                # Draw zone boundary
                zone_width = min(self.ZONE_SIZE, width - x) * cell_size
                zone_height = min(self.ZONE_SIZE, height - y) * cell_size
                draw.rectangle(
                    [
                        x * cell_size,
                        y * cell_size,
                        x * cell_size + zone_width,
                        y * cell_size + zone_height,
                    ],
                    fill=None,
                    outline="#FFD700",  # gold border for zone
                    width=2,
                )

        # Convert to bytes
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")

        img.save(rf"C:\Users\Laura\Downloads\grid_debug_{level}.png", format="PNG")  # debug save

        return buffer.getvalue()
    

    def perform_next_step(self) -> None:
        actions = self._choose_actions(self.frames, self.frames[-1])

        for action in actions:
            self.perform_action(action)

    def _choose_actions(self, frames: list[FrameData], latest_frame: FrameData) -> List[GameAction]:
        """Choose which action the Agent should take, fill in any arguments, and return it."""
        if latest_frame.state in [GameState.NOT_PLAYED, GameState.GAME_OVER]:
            # if game is not started (at init or after GAME_OVER) we need to reset
            # add a small delay before resetting after GAME_OVER to avoid timeout
            actions = [GameAction.RESET]
        else:
            # else choose a random action that isnt reset
            if self.curr_level != latest_frame.score:
                self.curr_level = latest_frame.score
                self.move(self.agent_lv_pos.get(str(self.curr_level), (-1, -1)))
                # generate and save grid image for debugging
                self.generate_grid_image_with_zone(grid=latest_frame.frame[-1], level=latest_frame.score)

            if self.hardcoded_targets.get(str(latest_frame.score)):
                lv_targets = self.hardcoded_targets[str(latest_frame.score)]
                next_target = lv_targets.popleft()
    
                path = self._bfs_find_path(self.agent_pos, next_target)
                if path:
                    pos, _ = path[-1]
                    self.move(pos) # moves agent to last visited position
                    actions = [action for _, action in path]                        
                else:
                    actions = [GameAction.ACTION2]
            else:
                actions = [GameAction.ACTION2]

        return actions
    
    def choose_action(self, frames, latest_frame):
        pass

    
