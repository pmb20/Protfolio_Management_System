"""
TD3 Integration for Dashboard
Simplified version for demonstration
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from datetime import datetime

class SimpleTD3:
    """Simplified TD3 agent for dashboard integration"""
    
    def __init__(self, n_assets, state_dim=20):
        self.n_assets = n_assets
        self.state_dim = state_dim
        
        # Simple neural network
        self.actor = nn.Sequential(
            nn.Linear(state_dim * n_assets, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, n_assets),
            nn.Softmax(dim=-1)
        )
        
        self.optimizer = optim.Adam(self.actor.parameters(), lr=0.001)
        
    def predict_weights(self, state):
        """Predict portfolio weights from state"""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state.flatten()).unsqueeze(0)
            weights = self.actor(state_tensor).numpy()[0]
        return weights
    
    def train_step(self, states, actions, rewards):
        """Simple training step"""
        if len(states) < 32:  # Batch size
            return 0.0
        
        # Convert to tensors
        states = torch.FloatTensor(states)
        actions = torch.FloatTensor(actions)
        rewards = torch.FloatTensor(rewards)
        
        # Forward pass
        predicted_actions = self.actor(states)
        
        # Loss (MSE between predicted and target actions)
        loss = nn.MSELoss()(predicted_actions, actions)
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()

def simulate_portfolio_performance(tickers, start_date, end_date, initial_balance=10000):
    """Simulate portfolio performance for dashboard"""
    
    # Download data
    import yfinance as yf
    data = yf.download(tickers, start=start_date, end=end_date, progress=False)
    
    if 'Close' in data.columns.names:
        prices = data['Close']
    else:
        prices = data['Adj Close']
    
    # Calculate returns
    returns = prices.pct_change().dropna()
    
    # Create TD3 agent
    n_assets = len(tickers)
    agent = SimpleTD3(n_assets)
    
    # Simulate trading
    portfolio_value = [initial_balance]
    dates = list(returns.index)[20:]  # Start after window
    
    for i in range(20, len(returns) - 1):
        # Get state (last 20 days of returns)
        state = returns.iloc[i-20:i].values
        
        # Predict weights
        weights = agent.predict_weights(state)
        
        # Calculate portfolio return
        port_return = np.sum(weights * returns.iloc[i].values)
        
        # Update portfolio value
        new_value = portfolio_value[-1] * (1 + port_return)
        portfolio_value.append(new_value)
    
    # Create results dataframe
    results = pd.DataFrame({
        'Date': dates[:len(portfolio_value)],
        'Portfolio_Value': portfolio_value
    })
    
    # Calculate metrics
    results['Returns'] = results['Portfolio_Value'].pct_change()
    
    metrics = {
        'total_return': (portfolio_value[-1] / initial_balance - 1) * 100,
        'volatility': results['Returns'].std() * np.sqrt(252) * 100,
        'sharpe_ratio': (results['Returns'].mean() / results['Returns'].std()) * np.sqrt(252),
        'max_drawdown': calculate_max_drawdown(portfolio_value),
        'final_value': portfolio_value[-1]
    }
    
    return results, metrics

def calculate_max_drawdown(values):
    """Calculate maximum drawdown"""
    peak = np.maximum.accumulate(values)
    drawdown = (peak - values) / peak
    return np.max(drawdown) * 100

def get_live_prices(tickers):
    """Get live prices for tickers"""
    import yfinance as yf
    
    prices = {}
    changes = {}
    
    for ticker in tickers:
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period='1d')
            if not hist.empty:
                prices[ticker] = hist['Close'].iloc[-1]
                changes[ticker] = ((hist['Close'].iloc[-1] / hist['Open'].iloc[-1]) - 1) * 100
        except:
            prices[ticker] = 0
            changes[ticker] = 0
    
    return prices, changes