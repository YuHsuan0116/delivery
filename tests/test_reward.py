from env import Action, State, transition
from reward import REWARDS


def get_reward(name, state, action):
    next_state, events = transition(state, action)

    return REWARDS[name](state, action, next_state, events)


def test_gt():
    assert get_reward("gt", State(5, 2, True), Action.RIGHT) == 10

    assert get_reward("gt", State(3, 3, True), Action.RIGHT) == -5


def test_pickup():
    assert get_reward("pickup", State(1, 2, True), Action.RIGHT) == 1


def test_wrong_destination():
    assert (
        get_reward(
            "wrong_destination",
            State(2, 3, True),
            Action.DOWN,
        )
        == 10
    )


def test_proximity():
    assert get_reward("proximity", State(5, 2, True), Action.UP) == 1

    assert get_reward("proximity", State(5, 2, True), Action.RIGHT) == 0


def test_progress():
    assert get_reward("progress", State(2, 3, True), Action.RIGHT) == 1

    assert get_reward("progress", State(3, 3, True), Action.LEFT) == 0


def test_transport():
    assert get_reward("transport", State(2, 3, True), Action.RIGHT) == 1

    assert get_reward("transport", State(2, 3, False), Action.RIGHT) == 0


def test_unsafe():
    assert get_reward("unsafe", State(3, 3, True), Action.RIGHT) == 0
