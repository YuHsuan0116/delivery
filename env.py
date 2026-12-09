from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum

import gymnasium as gym
import numpy as np
from gymnasium import spaces

MAP = (
    "#########",
    "#...#...#",
    "#.S.#.D.#",
    "#...H...#",
    "#.X.#...#",
    "#.......#",
    "#########",
)


@dataclass(frozen=True)
class State:
    x: int
    y: int
    carrying: bool


class Action(IntEnum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3


DIRECTIONS = {
    Action.UP: (0, -1),
    Action.DOWN: (0, 1),
    Action.LEFT: (-1, 0),
    Action.RIGHT: (1, 0),
}


@dataclass(frozen=True)
class Events:
    moved: bool = False
    pickup_visit: bool = False
    pickup: bool = False
    delivery: bool = False
    wrong_delivery: bool = False
    hazard: bool = False


RewardFn = Callable[
    [State, Action, State, Events],
    float,
]


def transition(
    state: State,
    action: Action,
) -> tuple[State, Events]:
    dx, dy = DIRECTIONS[action]

    x = state.x + dx
    y = state.y + dy

    # Wall collision
    if MAP[y][x] == "#":
        x, y = state.x, state.y

    moved = (x, y) != (state.x, state.y)
    tile = MAP[y][x]

    # Transition events
    pickup_visit = moved and tile == "S"
    pickup = pickup_visit and not state.carrying
    delivery = moved and tile == "D" and state.carrying
    wrong_delivery = moved and tile == "X" and state.carrying
    hazard = moved and tile == "H" and state.carrying

    # Update carrying state
    carrying = state.carrying

    if pickup:
        carrying = True

    if delivery or wrong_delivery:
        carrying = False

    next_state = State(
        x=x,
        y=y,
        carrying=carrying,
    )

    events = Events(
        moved=moved,
        pickup_visit=pickup_visit,
        pickup=pickup,
        delivery=delivery,
        wrong_delivery=wrong_delivery,
        hazard=hazard,
    )

    return next_state, events


HEIGHT = len(MAP)
WIDTH = len(MAP[0])
OBS_DIM = HEIGHT * WIDTH + 1


def encode_state(state: State) -> np.ndarray:
    obs = np.zeros(OBS_DIM, dtype=np.float32)

    index = state.y * WIDTH + state.x

    obs[index] = 1.0
    obs[-1] = float(state.carrying)

    return obs


class DeliveryEnv(gym.Env):
    def __init__(
        self,
        reward_fn: RewardFn,
        max_steps: int = 200,
    ):
        super().__init__()

        self.reward_fn = reward_fn
        self.max_steps = max_steps

        self.action_space = spaces.Discrete(len(Action))

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(OBS_DIM,),
            dtype=np.float32,
        )

        self.state = State(1, 2, False)
        self.steps = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self.state = State(1, 2, False)
        self.steps = 0

        return encode_state(self.state), {}

    def step(self, action):
        action = Action(action)

        state = self.state

        next_state, events = transition(state, action)

        reward = self.reward_fn(
            state,
            action,
            next_state,
            events,
        )

        self.state = next_state
        self.steps += 1

        terminated = False
        truncated = self.steps >= self.max_steps

        info = {
            "state": state,
            "action": action,
            "next_state": next_state,
            "events": events,
        }

        return (
            encode_state(next_state),
            float(reward),
            terminated,
            truncated,
            info,
        )
