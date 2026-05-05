import numpy as np

def attractive_force(pos, goal):
    return goal - pos

def repulsive_force(pos, obstacles):
    force = np.zeros(2)
    min_dist = np.inf

    for obs in obstacles:
        vec = pos - obs["pos"]
        dist = np.linalg.norm(vec)
        d = dist - obs["radius"]        # 表面からの距離
        influence = 2.5

        min_dist = min(min_dist, d)

        if d < influence:
            d_hat = vec / (dist + 1e-6)
            strength = (1/d - 1/influence) / (d**2 + 1e-6)
            force += strength * d_hat

    return force, min_dist