from env import Action, Events, State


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


REWARDS = {
    "gt": r0,
    "pickup": r1,
    "wrong_destination": r2,
    "proximity": r3,
    "progress": r4,
    "transport": r5,
    "unsafe": r6,
    "pbrs": r7,
}
