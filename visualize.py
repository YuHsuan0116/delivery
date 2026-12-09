import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from env import HEIGHT, MAP, WIDTH, Action, DeliveryEnv
from reward import REWARDS

TILE_COLORS = {
    "#": "#475569",
    ".": "#f1f5f9",
    "S": "#93c5fd",
    "D": "#86efac",
    "X": "#d8b4fe",
    "H": "#fca5a5",
}


def draw_map(ax):
    for y, row in enumerate(MAP):
        for x, tile in enumerate(row):
            rect = Rectangle(
                (x, y),
                1,
                1,
                facecolor=TILE_COLORS[tile],
                edgecolor="gray",
                linewidth=0.5,
            )

            ax.add_patch(rect)

            if tile in "SDXH":
                ax.text(
                    x + 0.5,
                    y + 0.5,
                    tile,
                    ha="center",
                    va="center",
                )

    ax.set_xlim(0, WIDTH)
    ax.set_ylim(HEIGHT, 0)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_agent(ax, state):
    x = state.x + 0.5
    y = state.y + 0.5

    agent = Circle(
        (x, y),
        radius=0.3,
        facecolor="#2563eb",
        edgecolor="white",
        linewidth=2,
    )

    ax.add_patch(agent)

    if state.carrying:
        cargo = Rectangle(
            (x - 0.15, y - 0.4),
            0.3,
            0.3,
            facecolor="#b45309",
            edgecolor="white",
        )

        ax.add_patch(cargo)


class ManualVisualizer:
    def __init__(self, env: DeliveryEnv):
        self.env = env
        self.total_reward = 0.0
        self.done = False
        self.last_event = "Reset"

        self.fig, self.ax = plt.subplots(figsize=(9, 7))

        self.fig.canvas.mpl_connect(
            "key_press_event",
            self.on_key,
        )

        self.env.reset()
        self.render()

    def render(self):
        self.ax.clear()

        draw_map(self.ax)
        draw_agent(self.ax, self.env.state)

        self.ax.set_title(
            f"Step: {self.env.steps}/{self.env.max_steps}\n"
            f"Carrying: {self.env.state.carrying} | "
            f"Return: {self.total_reward:.2f}\n"
            f"Event: {self.last_event}"
        )

        self.fig.canvas.draw_idle()

    def on_key(self, event):
        actions = {
            "up": Action.UP,
            "down": Action.DOWN,
            "left": Action.LEFT,
            "right": Action.RIGHT,
            "w": Action.UP,
            "s": Action.DOWN,
            "a": Action.LEFT,
            "d": Action.RIGHT,
        }

        if event.key == "r":
            self.reset()
            return

        if event.key == "q":
            plt.close(self.fig)
            return

        if self.done:
            return

        if event.key not in actions:
            return

        action = actions[event.key]

        _, reward, terminated, truncated, info = self.env.step(action)

        self.total_reward += reward
        self.done = terminated or truncated

        events = info["events"]

        active_events = [name for name, value in vars(events).items() if value]

        self.last_event = (
            ", ".join(active_events) if active_events else "Wall collision"
        )

        if self.done:
            self.last_event += " | Episode finished"

        self.render()

    def reset(self):
        self.env.reset()

        self.total_reward = 0.0
        self.done = False
        self.last_event = "Reset"

        self.render()

    def run(self):
        plt.show()


if __name__ == "__main__":
    env = DeliveryEnv(
        reward_fn=REWARDS["gt"],
        max_steps=200,
    )

    visualizer = ManualVisualizer(env)
    visualizer.run()
