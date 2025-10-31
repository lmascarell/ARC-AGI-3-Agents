import random
import time
import json
import pprint
from typing import Any

from .agent import Agent
from .structs import FrameData, GameAction, GameState

from collections import deque

class HardcodedLS(Agent):
    """An agent that always selects actions at random."""

    MAX_ACTIONS = 2

    ACTION_MAP = {
        "up": GameAction.ACTION1,
        "down": GameAction.ACTION2,
        "left": GameAction.ACTION3,
        "right": GameAction.ACTION4,
    }

    DATA = {
        "0": ["up", "up", "left", "up", "up"],
        "1": ["down", "right", "right", "right", "up", "up", "up", "up", "left", 
              "left", "down", "up", "down", "up", "down","up", "up", "left", "left", "left",
              "right", "right", "right", "down", "down", "up", "left", "left", "left", "down", "down", "down"],
    }      

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        #with open("../data/games.json", "r") as f:
        #    data = json.load(f).get("ls20", {})

        self.hardcoded_actions = {level: deque(actions) for level, actions in self.DATA.items()}

        super().__init__(*args, **kwargs)
        seed = int(time.time() * 1000000) + hash(self.game_id) % 1000000
        random.seed(seed)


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
    
    def choose_action(
        self, frames: list[FrameData], latest_frame: FrameData
    ) -> GameAction:
        """Choose which action the Agent should take, fill in any arguments, and return it."""
        if latest_frame.state in [GameState.NOT_PLAYED, GameState.GAME_OVER]:
            # if game is not started (at init or after GAME_OVER) we need to reset
            # add a small delay before resetting after GAME_OVER to avoid timeout
            action = GameAction.RESET
        else:
            # else choose a random action that isnt reset
            if self.hardcoded_actions.get(str(latest_frame.score)):
                lv_actions = self.hardcoded_actions[str(latest_frame.score)]
                if lv_actions:
                    action = self.ACTION_MAP[lv_actions.popleft()]
                else:
                    action = GameAction.ACTION2
            else:
                action = GameAction.ACTION2

            action.reasoning = f"RNG told me to pick {action.value}"
            action.reasoning = f"\nScore {latest_frame.score}"
            action.reasoning += f"\nFRAME:\n {pprint.pformat(latest_frame.frame)}"

        return action
