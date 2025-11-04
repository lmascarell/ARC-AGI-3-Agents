import copy
import random
import time

import logging
import io
from PIL import Image, ImageDraw, ImageFont
from typing import Any, List
from types import SimpleNamespace # A simple class to hold data dynamically


from typing import Any

from .agent import Agent
from .structs import FrameData, GameAction, GameState

logger = logging.getLogger(__name__)

from collections import deque


class Pixel:
    def __init__(self, x: int, y: int):
        self.x = x
        self.y = y
        self.color = -1

class HardcodedFT(Agent):
    """An agent that always selects actions at random."""

    MAX_ACTIONS = 100
    ZONE_SIZE = 16
    GRID_SIZE = 64

    DATA = {
        "0": {
            "targets": [Pixel(24,30)],
            "px_scale": 4
        },
        "1": {
            "targets": [Pixel(24,30)],
            "px_scale": 4
        },
        "2": {
            "targets": [Pixel(20,32), Pixel(36,32)],
            "px_scale": 2
        },
        "3": {
            "targets": [Pixel(28,23), Pixel(20,39), Pixel(36,39)],
            "px_scale": 2
        },
        "4": {
            "targets": [Pixel(20,31), Pixel(36,31)], 
            "px_scale": 2
        },
        "5": {
            "targets": [Pixel(24,19), Pixel(16,35), Pixel(32,27), Pixel(32,43)],
            "px_scale": 2
        },
        "6": {
            "targets": [Pixel(14,18), Pixel(38,18), Pixel(26,54)], 
            "px_scale": 3
        },
        "7": {
            "targets": [Pixel(21,19), Pixel(13,27), Pixel(21,43), Pixel(45,27)],
            "px_scale": 2
        },
        "8": {
            "targets": [Pixel(29,23), Pixel(29,39), Pixel(13,39), Pixel(45,39)],
            "px_scale": 2
        },
        "9": {
            "targets": [Pixel(17,31), Pixel(25, 39), Pixel(41,31)],
            "px_scale": 2
        },
    }

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.hardcoded_targets = {level: deque(lv_data["targets"]) for level, lv_data in self.DATA.items()}
        self.hardcoded_pixels = {level: lv_data["px_scale"] for level, lv_data in self.DATA.items()}
        self.curr_level = -1

        super().__init__(*args, **kwargs)
        seed = int(time.time() * 1000000) + hash(self.game_id) % 1000000
        random.seed(seed)

    def get_px_scale(self) -> int:
        return self.hardcoded_pixels.get(str(self.curr_level), 4)
    
    def get_targets(self) -> deque:
        return self.hardcoded_targets.get(str(self.curr_level), deque())
    
    def next_target(self) -> Pixel:
        lv_targets = self.get_targets()
        if lv_targets:
            next_target = lv_targets.popleft()

            # appending the target again allows us to revisit the same target again in case 
            # the paint constraints are no longer met after painting the surroundings of another target.
            lv_targets.append(next_target) 
            return next_target
        return None

    @property
    def name(self) -> str:
        return f"{super().name}.{self.MAX_ACTIONS}"

    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        """Decide if the agent is done playing or not."""

        return any(
            [
                latest_frame.state is GameState.WIN,
                # uncomment to only let the agent play one time
                # latest_frame.state is GameState.GAME_OVER,
            ]
        )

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


    def _is_same_colour(self, pixel1: Pixel, pixel2: Pixel) -> bool:
        """Check if two pixels are of the same colour."""
        return pixel1.color == pixel2.color

    def _needs_paint(self, ref_color: int, target_color: int, paint_same_colour: bool) -> bool:
        #if (same_colour and ref.color != target.color= or (not same_colour and ref.color == target.color):
        return (ref_color == target_color) != paint_same_colour

    def _create_action_data_snapshot(self, action_enum_member, x, y):
        """Creates a new, independent data structure from the enum member state."""
        snapshot = SimpleNamespace()
        
        # Copy all essential values and data structures explicitly
        snapshot.value = action_enum_member.value
        snapshot.action_type = action_enum_member.action_type
        snapshot.name = action_enum_member.name
        snapshot.reasoning = None
        
        snapshot.action_data = action_enum_member.action_type(x=x, y=y) # Assuming ComplexAction takes x, y in init
        
        return snapshot

    def _paint_area(self, ref: Pixel, grid: List[List[int]]) -> List[GameAction]:
        px_scale = self.get_px_scale()
        directions = [
            (-1 * px_scale,  0),  # up
            ( 1 * px_scale,  0),  # down
            ( 0, -1 * px_scale),  # left
            ( 0,  1 * px_scale),  # right
            (-1 * px_scale, -1 * px_scale),  # up-left
            (-1 * px_scale,  1 * px_scale),  # up-right
            ( 1 * px_scale, -1 * px_scale),  # down-left
            ( 1 * px_scale,  1 * px_scale)   # down-right
        ]

        templates = [Pixel(ref.x + x, ref.y + y) for x, y in directions if 0 <= ref.x + x < self.GRID_SIZE and 0 <= ref.y + y < self.GRID_SIZE]
        targets = [Pixel(ref.x + (x*3), ref.y + (y*3)) for x, y in directions if 0 <= ref.x + (x*3) < self.GRID_SIZE and 0 <= ref.y + (y*3) < self.GRID_SIZE]

        actions = []
        for template, target in zip(templates, targets):
            template.color = grid[template.y][template.x]
            target.color = grid[target.y][target.x] 
            logger.info(f"Template at ({template.x},{template.y}) has color {template.color}, Target at ({target.x},{target.y}) has color {target.color}")           
            if self._needs_paint(ref.color, target.color, template.color == 0): # 0 is white - paint same colour
                #action = GameAction.ACTION6
                #action.set_data(
                #    {
                #        "x": target.x,
                #        "y": target.y,
                #    }
                #)

                # this is very hacky... T_T
                # enum members are singletons, so I can't just modify action.action_data directly
                # there is no problem if we would execute one action at a time, 
                # but if we create multiple actions, so they all share the same action_data reference. 
                action_to_perform = self._create_action_data_snapshot(
                    GameAction.ACTION6, 
                    target.x, 
                    target.y
                )
                logger.info(f"Painting at ({action_to_perform.action_data}) from template color {ref.color} to target color {target.color}")
                action_to_perform.reasoning = {
                    "desired_action": f"{action_to_perform.value}",
                    "my_reason": f"We need to paint ({action_to_perform.action_data.x},{action_to_perform.action_data.y}) ^_^",
                }
                actions.append(action_to_perform)

        return actions

    def _choose_actions(self, frames: list[FrameData], latest_frame: FrameData) -> List[GameAction]:
        """Choose which action the Agent should take, fill in any arguments, and return it."""
        if latest_frame.state in [GameState.NOT_PLAYED, GameState.GAME_OVER]:
            # if game is not started (at init or after GAME_OVER) we need to reset
            # add a small delay before resetting after GAME_OVER to avoid timeout
            return [GameAction.RESET]
        else:
            # else choose a random action that isnt reset
            if self.curr_level != latest_frame.score:
                self.curr_level = latest_frame.score
                # generate and save grid image for debugging
                self.generate_grid_image_with_zone(grid=latest_frame.frame[-1], level=latest_frame.score)

            if self.hardcoded_targets.get(str(latest_frame.score)):
                next_target = self.next_target()
                if next_target:
                    next_target.color = latest_frame.frame[-1][next_target.y][next_target.x]
                    logger.info(f"-------Next target to paint at ({next_target.x},{next_target.y})")
                    return self._paint_area(next_target, latest_frame.frame[-1])

            else:
                logger.info(f"No more targets for level {latest_frame.score}, performing ACTION6 at random")
                action = GameAction.ACTION6
                action.set_data(
                        {
                            "x": random.randint(0, 63),
                            "y": random.randint(0, 63),
                        }
                    )
                return [action]
    
    def choose_action(self, frames, latest_frame):
        pass

    
