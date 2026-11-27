import random

GAMMA, R = 0.8, -0.04
ROCK = (2, 2)
TERMINAL = {(4, 3): 1.0, (4, 2): -1.0}
STATES = [
    (x, y)
    for x in range(1, 5)
    for y in range(1, 4)
    if (x, y) != ROCK and (x, y) not in TERMINAL
]
MOVES = {"U": (0, 1), "D": (0, -1), "L": (-1, 0), "R": (1, 0)}
LEFT = {"U": "L", "L": "D", "D": "R", "R": "U"}
RIGHT = {"L": "U", "D": "L", "R": "D", "U": "R"}
BACK = {"U": "D", "D": "U", "L": "R", "R": "L"}

POLICY = {
    (1, 1): "R",
    (1, 2): "U",
    (1, 3): "L",
    (2, 1): "U",
    (2, 3): "D",
    (3, 1): "L",
    (3, 2): "L",
    (3, 3): "R",
    (4, 1): "L",
}


def step(state, direction):
    nx, ny = state[0] + MOVES[direction][0], state[1] + MOVES[direction][1]
    if not (1 <= nx <= 4 and 1 <= ny <= 3) or (nx, ny) == ROCK:
        return state
    return (nx, ny)


def transitions(action):
    return [(0.6, action), (0.2, LEFT[action]), (0.1, RIGHT[action]), (0.1, BACK[action])]


def episode(policy, state):
    rewards = []
    while state not in TERMINAL and len(rewards) < 100:
        rewards.append(R)
        t = transitions(policy[state])
        d = random.choices([d for _, d in t], [p for p, _ in t])[0]
        state = step(state, d)
    if state in TERMINAL:
        rewards.append(TERMINAL[state])
    return sum(GAMMA**i * r for i, r in enumerate(rewards))


def estimate_utilities(policy, n=1000):
    U = dict(TERMINAL)
    for state in STATES:
        U[state] = sum(episode(policy, state) for _ in range(n)) / n
    return U

if __name__ == "__main__":
    U = estimate_utilities(POLICY)
    for state in STATES:
        print(state, round(U[state], 3))
