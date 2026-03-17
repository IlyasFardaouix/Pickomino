"""Example: Train a Reinforcement Learning Agent on Pickomino environment."""

import gymnasium as gym

def create_pickomino_env(render_mode: str = None, number_of_bots: int = 2) -> gym.Env:
    """Create a Pickomino environment with specified render mode and number of bots.

    Args:
        render_mode: The mode in which to render the environment. Defaults to None.
        number_of_bots: The number of bots to include in the environment. Defaults to 2.

    Returns:
        A Pickomino environment instance.
    """
    return gym.make("Pickomino-v0", render_mode=render_mode, number_of_bots=number_of_bots)

def train_agent(env: gym.Env, seed: int = 42, num_steps: int = 100) -> None:
    """Train a reinforcement learning agent on the Pickomino environment.

    Args:
        env: The Pickomino environment instance.
        seed: The random seed to use for the environment. Defaults to 42.
        num_steps: The number of steps to train the agent. Defaults to 100.
    """
    # Reset the environment with the specified seed
    obs, info = env.reset(seed=seed)

    for step in range(num_steps):
        # Sample a random action from the environment's action space
        action = env.action_space.sample()
        # Take a step in the environment with the sampled action
        obs, reward, terminated, truncated, info = env.step(action)

        # If the episode is terminated, reset the environment
        if terminated:
            obs, info = env.reset()

    # Close the environment
    env.close()

if __name__ == "__main__":
    # Create a Pickomino environment with default settings
    env = create_pickomino_env()
    # Train the agent on the environment
    train_agent(env)