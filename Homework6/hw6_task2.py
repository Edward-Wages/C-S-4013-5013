from hw6_task1 import *


def improve(U):
    return {
        s: max("UDLR", key=lambda a: sum(p * U[step(s, d)] for p, d in transitions(a)))
        for s in STATES
    }


policy = dict(POLICY)
for _ in range(10):
    U = estimate_utilities(policy)
    new_policy = improve(U)
    if new_policy == policy:
        break
    policy = new_policy

for state in STATES:
    print(state, POLICY[state], "->", policy[state])
