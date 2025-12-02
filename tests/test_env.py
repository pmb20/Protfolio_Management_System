import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from environments.portfolio_env import PortfolioEnv

def test_portfolio_env():
    """Test portfolio environment."""
    print("Testing Portfolio Environment...")
    
    # Create dummy data
    n_timesteps = 100
    n_features = 10
    n_assets = 5
    
    # Generate random data
    data = np.random.randn(n_timesteps, n_features, n_assets)
    
    # Create environment
    env = PortfolioEnv(
        data=data,
        initial_balance=10000,
        transaction_cost=0.001,
        risk_free_rate=0.02,
        window_size=20
    )
    
    print(f"State dimension: {env.observation_space.shape}")
    print(f"Action dimension: {env.action_space.shape}")
    
    # Test reset
    state = env.reset()
    print(f"Initial state shape: {state.shape}")
    
    # Test step
    action = np.ones(n_assets) / n_assets
    next_state, reward, done, info = env.step(action)
    
    print(f"Next state shape: {next_state.shape}")
    print(f"Reward: {reward}")
    print(f"Done: {done}")
    print(f"Info keys: {info.keys()}")
    
    # Test multiple steps
    for i in range(5):
        action = np.random.dirichlet(np.ones(n_assets))
        next_state, reward, done, info = env.step(action)
        
        if done:
            break
    
    # Test performance metrics
    metrics = env.get_performance_metrics()
    print("\nPerformance Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    
    print("\nPortfolio Environment Test Passed!")

if __name__ == "__main__":
    test_portfolio_env()