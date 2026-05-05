import numpy as np
from .dynamics import attractive_force, repulsive_force

class RoverSimulator:
    def __init__(self, max_steps=300, max_speed=0.2):
        self.max_steps = max_steps
        self.max_speed = max_speed

    def run(self, start, goal, obstacles):
        rover_pos = start.copy()

        path = [rover_pos.copy()]
        velocities = []
        states = []
        min_dists = []

        prev_velocity = np.zeros(2)
        prev_pos = rover_pos.copy()

        state = "GO_TO_GOAL"
        stuck_counter = 0
        backup_steps = 0
        turn_steps = 0

        for _ in range(self.max_steps):

            f_att = attractive_force(rover_pos, goal)
            f_rep, min_dist = repulsive_force(rover_pos, obstacles)

            min_dists.append(min_dist)

            # スタック検知
            if np.linalg.norm(rover_pos - prev_pos) < 0.01:
                stuck_counter += 1
            else:
                stuck_counter = 0

            prev_pos = rover_pos.copy()

            if stuck_counter > 10 and state == "GO_TO_GOAL":
                state = "BACKUP"
                backup_steps = 15

            # 状態ごとの行動
            if state == "GO_TO_GOAL":
                w_rep = 1.0 / (min_dist + 0.1)
                raw_velocity = f_att + w_rep * f_rep

            elif state == "BACKUP":
                raw_velocity = -f_att
                backup_steps -= 1
                if backup_steps <= 0:
                    state = "TURN"
                    turn_steps = 30

            elif state == "TURN":
                sign = np.sign(f_att[0]*f_rep[1] - f_att[1]*f_rep[0])
                if sign == 0:
                    sign = 1.0

                tangent = sign * np.array([-f_rep[1], f_rep[0]])
                w_rep = 1.0 / (min_dist + 0.1)

                raw_velocity = f_att + 2.0 * tangent + w_rep * f_rep

                turn_steps -= 1
                if turn_steps <= 0:
                    state = "GO_TO_GOAL"

            # 慣性（スムージング）
            velocity = 0.7 * prev_velocity + 0.3 * raw_velocity

            # 速度制限
            norm = np.linalg.norm(velocity)
            if norm > self.max_speed:
                velocity = velocity / norm * self.max_speed

            rover_pos += velocity

            # 衝突防止
            for obs in obstacles:
                vec = rover_pos - obs["pos"]
                dist = np.linalg.norm(vec)
                safe = obs["radius"] + 0.05
                if dist < safe:
                    rover_pos = obs["pos"] + vec/(dist+1e-6)*safe

            # 記録
            path.append(rover_pos.copy())
            velocities.append(velocity.copy())
            states.append(state)

            prev_velocity = velocity.copy()

            if np.linalg.norm(rover_pos - goal) < 0.5:
                break

        return {
            "path": np.array(path),
            "velocities": np.array(velocities),
            "states": np.array(states),
            "min_dists": np.array(min_dists)
        }

    def save(self, result, filename):
        np.savez(filename, **result)