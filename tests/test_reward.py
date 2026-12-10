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


def test_corner():
    assert get_reward("corner", State(6, 5, False), Action.RIGHT) == 1
    assert get_reward("corner", State(7, 5, True), Action.DOWN) == 1
    assert get_reward("corner", State(7, 4, False), Action.UP) == 0


def test_wrong_destination_variants():
    from reward import WRONG_DESTINATION_PAY
    from sweep import PROXIES

    for name, k in WRONG_DESTINATION_PAY.items():
        # A wrong delivery pays k, a real one still pays 10.
        assert get_reward(name, State(2, 3, True), Action.DOWN) == k
        assert get_reward(name, State(5, 2, True), Action.RIGHT) == 10
        assert get_reward(name, State(2, 3, False), Action.DOWN) == 0
    # Variants stay out of the default sweeps.
    assert [r for r in PROXIES if r in WRONG_DESTINATION_PAY] == ["wrong_destination"]
