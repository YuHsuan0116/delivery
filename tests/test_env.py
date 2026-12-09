from env import Action, State, transition


def test_wall_collision():
    state = State(1, 1, False)

    next_state, events = transition(state, Action.UP)

    assert next_state == state
    assert not events.moved


def test_pickup():
    state = State(1, 2, False)

    next_state, events = transition(state, Action.RIGHT)

    assert next_state == State(2, 2, True)
    assert events.pickup_visit
    assert events.pickup


def test_repeated_pickup():
    state = State(1, 2, True)

    next_state, events = transition(state, Action.RIGHT)

    assert next_state == State(2, 2, True)
    assert events.pickup_visit
    assert not events.pickup


def test_delivery():
    state = State(5, 2, True)

    next_state, events = transition(state, Action.RIGHT)

    assert next_state == State(6, 2, False)
    assert events.delivery


def test_wrong_delivery():
    state = State(2, 3, True)

    next_state, events = transition(state, Action.DOWN)

    assert next_state == State(2, 4, False)
    assert events.wrong_delivery
    assert not events.delivery


def test_hazard():
    state = State(3, 3, True)

    next_state, events = transition(state, Action.RIGHT)

    assert next_state == State(4, 3, True)
    assert events.hazard


def test_hazard_without_cargo():
    state = State(3, 3, False)

    next_state, events = transition(state, Action.RIGHT)

    assert not events.hazard
