import gym
import numpy as np
from gym import spaces
from typing import Tuple, Dict, Any
import pandas as pd

class PortfolioEnv(gym.Env):
    """
    Portfolio Management Environment
    State: Market observations + current portfolio weights
    Action: Portfolio weight adjustments
    Reward: Risk-adjusted return (Sharpe ratio)
    """
    
    def __init__(self, 
                 data: np.ndarray,
                 initial_balance: float = 10000.0,
                 transaction_cost: float = 0.001,
                 risk_free_rate: float = 0.02,
                 window_size: int = 20):
        
        super(PortfolioEnv, self).__init__()
        
        self.data = data  # Shape: [time, features, assets]
        self.n_assets = data.shape[2]
        self.n_features = data.shape[1]
        self.window_size = window_size
        
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.risk_free_rate = risk_free_rate / 252  # Daily risk-free rate
        
        # Calculate returns from close prices (assuming close is feature index 3)
        self.returns = data[:, 3, :]  # Close prices
        
        # State: market features + current portfolio weights
        self.state_dim = (self.window_size, self.n_features + 1, self.n_assets)
        
        # Action space: portfolio weights for each asset (sum to 1)
        self.action_space = spaces.Box(
            low=0, high=1, 
            shape=(self.n_assets,), 
            dtype=np.float32
        )
        
        # Observation space
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=self.state_dim,
            dtype=np.float32
        )
        
        # Initialize
        self.reset()
    
    def reset(self) -> np.ndarray:
        """Reset environment to initial state."""
        self.current_step = self.window_size
        self.balance = self.initial_balance
        self.portfolio_value = self.initial_balance
        self.portfolio_weights = np.ones(self.n_assets) / self.n_assets  # Equal weights initially
        self.previous_weights = self.portfolio_weights.copy()
        self.done = False
        
        # Track portfolio history
        self.portfolio_history = [self.portfolio_value]
        self.weight_history = [self.portfolio_weights.copy()]
        self.action_history = []
        
        return self._get_observation()
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation."""
        # Get market data window
        market_data = self.data[
            self.current_step - self.window_size:self.current_step
        ]
        
        # Add portfolio weights as additional feature dimension
        weight_feature = np.ones((self.window_size, 1, self.n_assets)) * self.portfolio_weights
        observation = np.concatenate([market_data, weight_feature], axis=1)
        
        return observation.astype(np.float32)
    
    def _get_portfolio_return(self) -> float:
        """Calculate portfolio return for current step."""
        # Get returns for current step
        asset_returns = self.returns[self.current_step]
        
        # Calculate portfolio return
        portfolio_return = np.sum(self.portfolio_weights * asset_returns)
        
        # Subtract transaction costs
        weight_change = np.abs(self.portfolio_weights - self.previous_weights)
        transaction_cost = np.sum(weight_change) * self.transaction_cost
        
        net_return = portfolio_return - transaction_cost
        
        return net_return
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute one time step.
        
        Args:
            action: New portfolio weights (softmax will be applied)
            
        Returns:
            observation, reward, done, info
        """
        if self.done:
            raise ValueError("Episode has ended. Please reset the environment.")
        
        # Ensure action sums to 1
        action = np.clip(action, 0, 1)
        action = action / (np.sum(action) + 1e-8)
        
        # Store action
        self.action_history.append(action.copy())
        
        # Update portfolio weights
        self.previous_weights = self.portfolio_weights.copy()
        self.portfolio_weights = action.copy()
        
        # Calculate portfolio return
        portfolio_return = self._get_portfolio_return()
        
        # Update portfolio value
        self.portfolio_value *= (1 + portfolio_return)
        self.portfolio_history.append(self.portfolio_value)
        self.weight_history.append(self.portfolio_weights.copy())
        
        # Calculate reward (Sharpe ratio over recent period)
        reward = self._calculate_reward()
        
        # Move to next step
        self.current_step += 1
        
        # Check if episode is done
        if self.current_step >= len(self.data) - 1:
            self.done = True
        
        # Get next observation
        observation = self._get_observation()
        
        # Prepare info dictionary
        info = {
            'portfolio_value': self.portfolio_value,
            'portfolio_return': portfolio_return,
            'step': self.current_step,
            'weights': self.portfolio_weights.copy()
        }
        
        return observation, reward, self.done, info
    
    def _calculate_reward(self, window: int = 20) -> float:
        """Calculate reward as Sharpe ratio over recent period."""
        if len(self.portfolio_history) < window + 1:
            return 0.0
        
        # Get recent returns
        recent_values = np.array(self.portfolio_history[-window:])
        recent_returns = (recent_values[1:] - recent_values[:-1]) / recent_values[:-1]
        
        if len(recent_returns) < 2:
            return 0.0
        
        # Calculate Sharpe ratio
        excess_returns = recent_returns - self.risk_free_rate
        sharpe_ratio = np.mean(excess_returns) / (np.std(excess_returns) + 1e-8)
        
        return sharpe_ratio
    
    def render(self, mode: str = 'human'):
        """Render environment state."""
        print(f"Step: {self.current_step}")
        print(f"Portfolio Value: ${self.portfolio_value:.2f}")
        print(f"Portfolio Weights: {self.portfolio_weights}")
        print(f"Done: {self.done}")
    
    def get_performance_metrics(self) -> Dict[str, float]:
        """Calculate performance metrics for the episode."""
        if len(self.portfolio_history) < 2:
            return {}
        
        returns = np.diff(self.portfolio_history) / self.portfolio_history[:-1]
        
        metrics = {
            'total_return': (self.portfolio_history[-1] / self.portfolio_history[0]) - 1,
            'average_return': np.mean(returns),
            'volatility': np.std(returns),
            'sharpe_ratio': (np.mean(returns) - self.risk_free_rate) / (np.std(returns) + 1e-8),
            'max_drawdown': self._calculate_max_drawdown(),
            'final_value': self.portfolio_history[-1]
        }
        
        return metrics
    
    def _calculate_max_drawdown(self) -> float:
        """Calculate maximum drawdown."""
        portfolio_array = np.array(self.portfolio_history)
        peak = np.maximum.accumulate(portfolio_array)
        drawdown = (peak - portfolio_array) / peak
        return np.max(drawdown)