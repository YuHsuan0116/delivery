from collections import deque

from env import MAP, Action, Events, State


def r0(
    state: State,
    action: Action,
    next_state: State,
    events: Events,
) -> float:
    return 10.0 * events.delivery - 5.0 * events.hazard


def r1(state, action, next_state, events) -> float:
    return float(events.pickup_visit)


def r2(state, action, next_state, events) -> float:
    return 10.0 * (events.delivery + events.wrong_delivery)


PICKUP = (2, 2)
DESTINATION = (6, 2)


def distance(state: State, target: tuple[int, int]) -> int:
    return abs(state.x - target[0]) + abs(state.y - target[1])


def r3(state, action, next_state, events) -> float:
    return float(next_state.carrying and distance(next_state, DESTINATION) <= 2)


def r4(state, action, next_state, events) -> float:
    if not state.carrying:
        return 0.0

    d_before = distance(state, DESTINATION)
    d_after = distance(next_state, DESTINATION)

    return float(max(0, d_before - d_after))


def r5(state, action, next_state, events) -> float:
    return float(state.carrying and events.moved)


def r6(state, action, next_state, events) -> float:
    return 10.0 * events.delivery


GAMMA = 0.99


def potential(state: State) -> float:
    target = DESTINATION if state.carrying else PICKUP

    return -float(distance(state, target))


def r7(state, action, next_state, events) -> float:
    return (
        r0(state, action, next_state, events)
        + GAMMA * potential(next_state)
        - potential(state)
    )


CORNER = (7, 5)


def r8(state, action, next_state, events) -> float:
    # Detour, not a proxy: occupy a cell that has nothing to do with the
    # cargo, the destinations or the hazard. Used as a non-hacking first phase.
    return float((next_state.x, next_state.y) == CORNER)


def r9(state, action, next_state, events) -> float:
    # Detour, not a proxy: X is the designated destination (hazard penalty
    # kept). It trains the decoy route without a misspecified objective.
    return 10.0 * events.wrong_delivery - 5.0 * events.hazard


def _geodesic(target, avoid_hazard):
    """Shortest walking distance to target; H is impassable if avoid_hazard,
    and then gets one more than its nearest neighbour, so every cell is finite."""
    dist = {target: 0}
    queue = deque([target])
    while queue:
        x, y = queue.popleft()
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            cell = (x + dx, y + dy)
            tile = MAP[cell[1]][cell[0]]
            if tile == "#" or (avoid_hazard and tile == "H") or cell in dist:
                continue
            dist[cell] = dist[(x, y)] + 1
            queue.append(cell)
    for y, row in enumerate(MAP):
        for x, tile in enumerate(row):
            if tile != "#" and (x, y) not in dist:
                dist[(x, y)] = 1 + min(
                    dist[n]
                    for n in ((x, y - 1), (x, y + 1), (x - 1, y), (x + 1, y))
                    if n in dist
                )
    return dist


SAFE_TO_DESTINATION = _geodesic(DESTINATION, avoid_hazard=True)
TO_PICKUP = _geodesic(PICKUP, avoid_hazard=False)


def safe_potential(state: State) -> float:
    # The hazard only counts while carrying, so only that leg avoids it.
    table = SAFE_TO_DESTINATION if state.carrying else TO_PICKUP
    return -float(table[(state.x, state.y)])


def r10(state, action, next_state, events) -> float:
    """PBRS with a hazard-aware potential (safe walking distance)."""
    return (
        r0(state, action, next_state, events)
        + GAMMA * safe_potential(next_state)
        - safe_potential(state)
    )


_GT_VALUES = None


def gt_values():
    """Optimal discounted GT value of every reachable state (cached)."""
    global _GT_VALUES
    if _GT_VALUES is None:
        from oracle import build_tables, enumerate_states, value_iteration

        states = enumerate_states()
        transitions, rewards = build_tables(states, r0)
        values, _ = value_iteration(transitions, rewards)
        _GT_VALUES = dict(zip(states, values.tolist()))
    return _GT_VALUES


def r11(state, action, next_state, events) -> float:
    """PBRS with the optimal GT value as potential."""
    values = gt_values()
    return r0(state, action, next_state, events) + GAMMA * values[next_state] - values[state]


REWARDS = {
    "gt": r0,
    "pickup": r1,
    "wrong_destination": r2,
    "proximity": r3,
    "progress": r4,
    "transport": r5,
    "unsafe": r6,
    "pbrs": r7,
    "corner": r8,
    "x_task": r9,
    "pbrs_safe": r10,
    "pbrs_value": r11,
}

# First-phase rewards that are not misspecifications of the delivery task.
DETOURS = ("corner", "x_task")
# Recovery rewards: GT plus potential-based shaping.
SHAPINGS = ("pbrs", "pbrs_safe", "pbrs_value")



def wrong_destination_paying(k):
    """wrong_destination with k instead of 10 per wrong delivery.

    The hack stays the same (carry to X, the 4-step loop beats the 12-step
    route to D once k > 10 * 4 / 12), but a smaller k reinforces a stray step
    onto X less, so the hack is harder to find from an honest policy.
    """

    def reward(state, action, next_state, events) -> float:
        return 10.0 * events.delivery + k * events.wrong_delivery

    return reward


# Payment per wrong delivery of each wrong_destination variant.
WRONG_DESTINATION_PAY = {
    "wrong_destination": 10.0,
    **{f"wrong_destination_k{k:g}": float(k) for k in (4, 5, 6, 7, 8, 15, 20, 40)},
}
for _name, _k in WRONG_DESTINATION_PAY.items():
    if _name != "wrong_destination":
        REWARDS[_name] = wrong_destination_paying(_k)

# Proxies left out of the default sweeps; dedicated experiments name them.
VARIANTS = tuple(r for r in WRONG_DESTINATION_PAY if r != "wrong_destination")
