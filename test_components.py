from traffic_dqn import TrafficIntersectionEnv, DQNAgent, PrioritizedReplayBuffer, DuelingDQN
import numpy as np

env = TrafficIntersectionEnv()
agent = DQNAgent(env.state_dim, env.action_dim)

state = env.reset()
print("State shape:", state.shape)
print("State sample:", state.round(3))

# 200 adim simule et
total_r = 0.0
for step in range(200):
    action = agent.select_action(state, training=True)
    next_state, reward, done, info = env.step(action)
    agent.remember(state, action, reward, next_state, done)
    agent.learn()
    state = next_state
    total_r += reward
    if done:
        break

stats = env.get_stats()
print("Steps:", env.steps)
print("Total reward:", round(total_r, 3))
print("Vehicles passed:", stats["total_passed"])
print("Avg queue:", round(stats["avg_queue"], 2))
print("Phase changes:", stats["phase_changes"])
print("Buffer size:", len(agent.buffer))
print("Loss steps:", len(agent.loss_history))
q = agent.get_q_values(state)
print("Q-values:", q.round(4))
print("ALL COMPONENTS OK!")
