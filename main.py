"""
COMPLETE PORTFOLIO MANAGEMENT SYSTEM WITH TD3
Main entry point
"""

import sys
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import yfinance as yf
from datetime import datetime
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Add current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

print("=" * 70)
print("PORTFOLIO MANAGEMENT SYSTEM WITH TD3 ALGORITHM")
print("=" * 70)

# ==================== CONFIGURATION ====================
CONFIG = {
    'tickers': ['AAPL', 'MSFT', 'GOOGL'],  # Reduced for faster training
    'start_date': '2022-01-01',
    'end_date': '2023-12-31',
    'train_ratio': 0.8,
    'window_size': 20,
    
    'initial_balance': 10000.0,
    'transaction_cost': 0.001,
    'risk_free_rate': 0.02,
    
    # TD3 Parameters
    'total_episodes': 200,  # Reduced for testing
    'max_steps': 100,
    'batch_size': 32,
    'buffer_size': 10000,
    'learning_rate': 0.001,
    'gamma': 0.99,
    'tau': 0.005,
    'policy_noise': 0.2,
    'noise_clip': 0.5,
    'policy_freq': 2,
    'warmup_steps': 100,
    
    # Directories
    'log_dir': 'logs',
    'model_dir': 'models',
    'results_dir': 'results'
}

# Create directories
for dir_name in [CONFIG['log_dir'], CONFIG['model_dir'], CONFIG['results_dir']]:
    os.makedirs(dir_name, exist_ok=True)

# ==================== DATA LOADER ====================
class DataLoader:
    def __init__(self, tickers, start_date, end_date):
        self.tickers = tickers
        self.start_date = start_date
        self.end_date = end_date
        
    def load_data(self):
        print("\n[1/5] DOWNLOADING MARKET DATA...")
        print("-" * 50)
        
        try:
            data = yf.download(
                self.tickers,
                start=self.start_date,
                end=self.end_date,
                progress=True,
                auto_adjust=True
            )
        except Exception as e:
            print(f"Error downloading data: {e}")
            # Try alternative approach
            all_data = []
            for ticker in self.tickers:
                try:
                    ticker_data = yf.download(ticker, start=self.start_date, end=self.end_date, progress=False)
                    if not ticker_data.empty:
                        ticker_data['Ticker'] = ticker
                        all_data.append(ticker_data)
                        print(f"✓ Downloaded {ticker}")
                except:
                    print(f"✗ Failed to download {ticker}")
            
            if not all_data:
                raise ValueError("No data downloaded!")
            
            data = pd.concat(all_data)
            data = data.reset_index()
            data = data.pivot_table(index='Date', columns='Ticker', 
                                    values=['Open', 'High', 'Low', 'Close', 'Volume'])
            # Reorder columns
            data = data.reindex(columns=pd.MultiIndex.from_product(
                [['Open', 'High', 'Low', 'Close', 'Volume'], self.tickers]))
        
        print(f"✓ Downloaded {len(data)} days of data")
        print(f"✓ Tickers: {self.tickers}")
        
        # Get closing prices
        if 'Close' in data.columns.names:
            close_prices = data['Close']
        else:
            close_prices = data['Adj Close'] if 'Adj Close' in data.columns.names else data.xs('Close', axis=1, level=0)
        
        returns = close_prices.pct_change().dropna()
        
        # Calculate features
        features = []
        for ticker in self.tickers:
            # Basic features
            df = pd.DataFrame()
            df['close'] = close_prices[ticker] if ticker in close_prices.columns else close_prices
            df['returns'] = returns[ticker] if ticker in returns.columns else returns
            
            # Technical indicators
            df['sma_10'] = df['close'].rolling(10).mean()
            df['sma_20'] = df['close'].rolling(20).mean()
            df['volatility'] = df['returns'].rolling(20).std()
            
            # RSI
            delta = df['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(14).mean()
            loss = -delta.where(delta < 0, 0).rolling(14).mean()
            rs = gain / (loss + 1e-8)
            df['rsi'] = 100 - (100 / (1 + rs))
            
            # MACD
            exp1 = df['close'].ewm(span=12).mean()
            exp2 = df['close'].ewm(span=26).mean()
            df['macd'] = exp1 - exp2
            
            features.append(df.fillna(0).values)
        
        # Stack features for all tickers
        features_array = np.stack(features, axis=2)  # [time, features, tickers]
        
        print(f"✓ Feature matrix shape: {features_array.shape}")
        print(f"   - Time steps: {features_array.shape[0]}")
        print(f"   - Features: {features_array.shape[1]}")
        print(f"   - Assets: {features_array.shape[2]}")
        
        # Split data
        split_idx = int(len(features_array) * CONFIG['train_ratio'])
        train_data = features_array[:split_idx]
        test_data = features_array[split_idx:]
        
        print(f"\n✓ Data split:")
        print(f"   Training: {len(train_data)} samples ({CONFIG['train_ratio']:.0%})")
        print(f"   Testing:  {len(test_data)} samples ({1-CONFIG['train_ratio']:.0%})")
        
        return train_data, test_data, close_prices

# ==================== PORTFOLIO ENVIRONMENT ====================
class PortfolioEnv:
    def __init__(self, data, is_training=True):
        self.data = data
        self.n_assets = data.shape[2]
        self.n_features = data.shape[1]
        self.window_size = CONFIG['window_size']
        
        self.is_training = is_training
        self.max_steps = CONFIG['max_steps'] if is_training else len(data) - self.window_size - 1
        
        self.reset()
    
    def reset(self):
        self.current_step = self.window_size
        if self.is_training:
            self.current_step = np.random.randint(self.window_size, len(self.data) - self.max_steps - 1)
        
        self.portfolio_value = CONFIG['initial_balance']
        self.cash = CONFIG['initial_balance']
        self.weights = np.ones(self.n_assets) / self.n_assets  # Equal weights initially
        self.done = False
        self.steps = 0
        
        self.portfolio_history = [self.portfolio_value]
        
        return self._get_state()
    
    def _get_state(self):
        # Market data window
        market_data = self.data[
            self.current_step - self.window_size:self.current_step
        ]
        
        # Add portfolio weights as additional feature
        weight_feature = np.ones((self.window_size, 1, self.n_assets)) * self.weights
        state = np.concatenate([market_data, weight_feature], axis=1)
        
        return state.astype(np.float32)
    
    def step(self, action):
        # Ensure valid portfolio weights
        action = np.clip(action, 0, 1)
        action = action / (action.sum() + 1e-8)
        
        # Calculate returns from close prices (assume returns feature is at index 1)
        if self.data.shape[1] > 1:
            asset_returns = self.data[self.current_step, 1, :]  # Returns feature
        else:
            # If no returns feature, use price changes
            current_prices = self.data[self.current_step, 0, :]
            prev_prices = self.data[self.current_step - 1, 0, :]
            asset_returns = (current_prices - prev_prices) / prev_prices
        
        # Portfolio return
        portfolio_return = np.sum(self.weights * asset_returns)
        
        # Transaction costs
        weight_change = np.abs(action - self.weights)
        transaction_cost = np.sum(weight_change) * CONFIG['transaction_cost']
        
        # Net return
        net_return = portfolio_return - transaction_cost
        
        # Update portfolio
        self.portfolio_value *= (1 + net_return)
        self.weights = action.copy()
        
        # Store history
        self.portfolio_history.append(self.portfolio_value)
        
        # Calculate reward (Sharpe ratio over recent period)
        reward = self._calculate_reward()
        
        # Move to next step
        self.current_step += 1
        self.steps += 1
        
        # Check if done
        if self.steps >= self.max_steps or self.current_step >= len(self.data) - 1:
            self.done = True
        
        next_state = self._get_state()
        
        info = {
            'portfolio_value': self.portfolio_value,
            'portfolio_return': net_return,
            'weights': self.weights.copy()
        }
        
        return next_state, reward, self.done, info
    
    def _calculate_reward(self):
        if len(self.portfolio_history) < 10:
            return 0.0
        
        # Calculate recent returns
        recent_values = np.array(self.portfolio_history[-10:])
        recent_returns = (recent_values[1:] - recent_values[:-1]) / recent_values[:-1]
        
        if len(recent_returns) < 2:
            return 0.0
        
        # Sharpe ratio
        excess_returns = recent_returns - (CONFIG['risk_free_rate'] / 252)
        sharpe_ratio = np.mean(excess_returns) / (np.std(excess_returns) + 1e-8)
        
        return sharpe_ratio
    
    def get_performance_metrics(self):
        if len(self.portfolio_history) < 2:
            return {}
        
        returns = np.diff(self.portfolio_history) / self.portfolio_history[:-1]
        
        total_return = (self.portfolio_history[-1] / self.portfolio_history[0]) - 1
        avg_return = np.mean(returns) if len(returns) > 0 else 0
        volatility = np.std(returns) if len(returns) > 0 else 0
        sharpe_ratio = avg_return / (volatility + 1e-8)
        
        # Max drawdown
        portfolio_array = np.array(self.portfolio_history)
        peak = np.maximum.accumulate(portfolio_array)
        drawdown = (peak - portfolio_array) / (peak + 1e-8)
        max_drawdown = np.max(drawdown) if len(drawdown) > 0 else 0.0
        
        return {
            'total_return': total_return,
            'avg_return': avg_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'final_value': self.portfolio_history[-1]
        }

# ==================== NEURAL NETWORKS ====================
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        # CNN layers
        self.conv1 = nn.Conv2d(state_dim[1], 16, kernel_size=(3, 3), padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=(3, 3), padding=1)
        
        # Calculate flattened size
        with torch.no_grad():
            dummy = torch.zeros(1, state_dim[1], state_dim[0], state_dim[2])
            dummy = self.conv2(self.conv1(dummy))
            self.flattened_size = dummy.numel()
        
        # Fully connected layers
        self.fc1 = nn.Linear(self.flattened_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, action_dim)
        
    def forward(self, x):
        # x shape: [batch, window, features, assets]
        x = x.permute(0, 2, 1, 3)  # [batch, features, window, assets]
        
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        
        x = x.view(x.size(0), -1)
        
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.softmax(self.fc3(x), dim=-1)
        
        return x

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        # CNN for state
        self.conv1 = nn.Conv2d(state_dim[1], 16, kernel_size=(3, 3), padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=(3, 3), padding=1)
        
        # Calculate flattened size
        with torch.no_grad():
            dummy = torch.zeros(1, state_dim[1], state_dim[0], state_dim[2])
            dummy = self.conv2(self.conv1(dummy))
            state_flattened = dummy.numel()
        
        # Combine with action
        self.fc1 = nn.Linear(state_flattened + action_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)
        
    def forward(self, state, action):
        # Process state
        state = state.permute(0, 2, 1, 3)
        state = F.relu(self.conv1(state))
        state = F.relu(self.conv2(state))
        state = state.view(state.size(0), -1)
        
        # Combine with action
        x = torch.cat([state, action], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        
        return x

# ==================== REPLAY BUFFER ====================
class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
    
    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size):
        if len(self.buffer) < batch_size:
            return None
        
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]
        
        states = torch.FloatTensor(np.array([b[0] for b in batch]))
        actions = torch.FloatTensor(np.array([b[1] for b in batch]))
        rewards = torch.FloatTensor([b[2] for b in batch]).unsqueeze(1)
        next_states = torch.FloatTensor(np.array([b[3] for b in batch]))
        dones = torch.FloatTensor([b[4] for b in batch]).unsqueeze(1)
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self):
        return len(self.buffer)

# ==================== TD3 AGENT ====================
class TD3Agent:
    def __init__(self, state_dim, action_dim):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"✓ Using device: {self.device}")
        
        # Actor networks
        self.actor = Actor(state_dim, action_dim).to(self.device)
        self.actor_target = Actor(state_dim, action_dim).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=CONFIG['learning_rate'])
        
        # Critic networks
        self.critic1 = Critic(state_dim, action_dim).to(self.device)
        self.critic2 = Critic(state_dim, action_dim).to(self.device)
        self.critic1_target = Critic(state_dim, action_dim).to(self.device)
        self.critic2_target = Critic(state_dim, action_dim).to(self.device)
        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic2_target.load_state_dict(self.critic2.state_dict())
        self.critic_optimizer = optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=CONFIG['learning_rate']
        )
        
        self.replay_buffer = ReplayBuffer(CONFIG['buffer_size'])
        self.total_iterations = 0
    
    def select_action(self, state, explore=True):
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action = self.actor(state).cpu().numpy()[0]
        
        if explore:
            # Add exploration noise
            noise = np.random.normal(0, CONFIG['policy_noise'], size=action.shape)
            noise = np.clip(noise, -CONFIG['noise_clip'], CONFIG['noise_clip'])
            action = action + noise
            action = np.clip(action, 0, 1)
            action = action / (action.sum() + 1e-8)
        
        return action
    
    def train(self):
        if len(self.replay_buffer) < CONFIG['batch_size']:
            return {}
        
        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(CONFIG['batch_size'])
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        with torch.no_grad():
            # Target policy smoothing
            noise = torch.randn_like(actions) * CONFIG['policy_noise']
            noise = torch.clamp(noise, -CONFIG['noise_clip'], CONFIG['noise_clip'])
            
            next_actions = self.actor_target(next_states) + noise
            next_actions = torch.clamp(next_actions, 0, 1)
            next_actions = next_actions / (next_actions.sum(dim=1, keepdim=True) + 1e-8)
            
            # Target Q-values
            target_q1 = self.critic1_target(next_states, next_actions)
            target_q2 = self.critic2_target(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2)
            target_q = rewards + (1 - dones) * CONFIG['gamma'] * target_q
        
        # Current Q-values
        current_q1 = self.critic1(states, actions)
        current_q2 = self.critic2(states, actions)
        
        # Critic loss
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)
        
        # Optimize critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.critic1.parameters()) + list(self.critic2.parameters()), 1.0)
        self.critic_optimizer.step()
        
        metrics = {
            'critic_loss': critic_loss.item(),
            'q1_mean': current_q1.mean().item(),
            'q2_mean': current_q2.mean().item()
        }
        
        # Delayed policy updates
        if self.total_iterations % CONFIG['policy_freq'] == 0:
            # Actor loss
            actor_actions = self.actor(states)
            actor_loss = -self.critic1(states, actor_actions).mean()
            
            # Optimize actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_optimizer.step()
            
            # Update target networks
            self._soft_update(self.critic1_target, self.critic1, CONFIG['tau'])
            self._soft_update(self.critic2_target, self.critic2, CONFIG['tau'])
            self._soft_update(self.actor_target, self.actor, CONFIG['tau'])
            
            metrics['actor_loss'] = actor_loss.item()
        
        self.total_iterations += 1
        
        return metrics
    
    def _soft_update(self, target, source, tau):
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
    
    def save(self, filename):
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic1_state_dict': self.critic1.state_dict(),
            'critic2_state_dict': self.critic2.state_dict(),
        }, filename)
    
    def load(self, filename):
        checkpoint = torch.load(filename, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic1.load_state_dict(checkpoint['critic1_state_dict'])
        self.critic2.load_state_dict(checkpoint['critic2_state_dict'])

# ==================== TRAINING FUNCTION ====================
def train_agent(train_data, test_data):
    print("\n[2/5] CREATING ENVIRONMENTS...")
    print("-" * 50)
    
    train_env = PortfolioEnv(train_data, is_training=True)
    test_env = PortfolioEnv(test_data, is_training=False)
    
    state_dim = train_env.data.shape
    state_dim = (CONFIG['window_size'], state_dim[1] + 1, state_dim[2])  # +1 for weights
    action_dim = train_env.n_assets
    
    print(f"✓ State dimension: {state_dim}")
    print(f"✓ Action dimension: {action_dim}")
    print(f"✓ Max steps per episode: {CONFIG['max_steps']}")
    
    print("\n[3/5] INITIALIZING TD3 AGENT...")
    agent = TD3Agent(state_dim, action_dim)
    
    print("\n[4/5] STARTING TRAINING...")
    print("-" * 50)
    
    episode_rewards = []
    portfolio_values = []
    
    for episode in range(CONFIG['total_episodes']):
        state = train_env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            # Select action
            if len(agent.replay_buffer) < CONFIG['warmup_steps']:
                action = np.random.dirichlet(np.ones(action_dim))
            else:
                action = agent.select_action(state, explore=True)
            
            # Take action
            next_state, reward, done, info = train_env.step(action)
            
            # Store experience
            agent.replay_buffer.push(state, action, reward, next_state, done)
            
            # Train agent
            if len(agent.replay_buffer) >= CONFIG['batch_size']:
                train_metrics = agent.train()
            
            # Update state
            state = next_state
            episode_reward += reward
        
        # Store metrics
        episode_rewards.append(episode_reward)
        portfolio_values.append(info['portfolio_value'])
        
        # Print progress
        if (episode + 1) % 10 == 0 or episode == 0:
            metrics = train_env.get_performance_metrics()
            print(f"Episode {episode + 1:3d}/{CONFIG['total_episodes']} | "
                  f"Reward: {episode_reward:7.2f} | "
                  f"Portfolio: ${info['portfolio_value']:8.2f} | "
                  f"Return: {metrics.get('total_return', 0):7.2%}")
    
    print("\n[5/5] TRAINING COMPLETED!")
    print("-" * 50)
    
    # Save the trained model
    model_path = os.path.join(CONFIG['model_dir'], 'td3_portfolio.pth')
    agent.save(model_path)
    print(f"✓ Model saved to: {model_path}")
    
    return agent, episode_rewards, portfolio_values, train_env, test_env

# ==================== EVALUATION FUNCTION ====================
def evaluate_agent(agent, env, title="Backtest"):
    print(f"\n{'='*60}")
    print(f"EVALUATION: {title}")
    print(f"{'='*60}")
    
    state = env.reset()
    done = False
    
    portfolio_history = []
    weight_history = []
    reward_history = []
    
    while not done:
        action = agent.select_action(state, explore=False)
        next_state, reward, done, info = env.step(action)
        
        portfolio_history.append(info['portfolio_value'])
        weight_history.append(action)
        reward_history.append(reward)
        
        state = next_state
    
    # Calculate metrics
    metrics = env.get_performance_metrics()
    
    print("\nPERFORMANCE METRICS:")
    print("-" * 40)
    for key, value in metrics.items():
        if isinstance(value, float):
            if 'return' in key.lower():
                print(f"{key:20s}: {value:7.2%}")
            elif 'value' in key.lower():
                print(f"{key:20s}: ${value:10.2f}")
            else:
                print(f"{key:20s}: {value:10.4f}")
        else:
            print(f"{key:20s}: {value}")
    
    # Plot results
    plot_results(portfolio_history, weight_history, reward_history, metrics, title)
    
    return metrics, portfolio_history, weight_history

# ==================== PLOTTING FUNCTION ====================
def plot_results(portfolio_history, weight_history, reward_history, metrics, title):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Portfolio value
    axes[0, 0].plot(portfolio_history, linewidth=2, color='blue')
    axes[0, 0].set_title(f'{title} - Portfolio Value', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Time Step')
    axes[0, 0].set_ylabel('Value ($)')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].fill_between(range(len(portfolio_history)), 
                           min(portfolio_history), portfolio_history, 
                           alpha=0.3, color='blue')
    
    # Portfolio weights
    weight_array = np.array(weight_history)
    for i in range(weight_array.shape[1]):
        axes[0, 1].plot(weight_array[:, i], label=f'Asset {i+1}', alpha=0.7, linewidth=2)
    axes[0, 1].set_title('Portfolio Weights Over Time', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Time Step')
    axes[0, 1].set_ylabel('Weight')
    axes[0, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Rewards
    axes[1, 0].plot(reward_history, color='green', linewidth=2)
    axes[1, 0].set_title('Rewards Over Time', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Time Step')
    axes[1, 0].set_ylabel('Reward')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].fill_between(range(len(reward_history)), 
                           min(reward_history), reward_history, 
                           alpha=0.3, color='green')
    
    # Performance metrics text
    axes[1, 1].axis('off')
    metrics_text = "PERFORMANCE METRICS:\n\n"
    for key, value in metrics.items():
        if isinstance(value, float):
            if 'return' in key.lower():
                metrics_text += f"{key:20s}: {value:7.2%}\n"
            elif 'value' in key.lower():
                metrics_text += f"{key:20s}: ${value:10.2f}\n"
            else:
                metrics_text += f"{key:20s}: {value:10.4f}\n"
        else:
            metrics_text += f"{key:20s}: {value}\n"
    
    axes[1, 1].text(0.1, 0.5, metrics_text, fontsize=11, fontfamily='monospace',
                   verticalalignment='center', bbox=dict(boxstyle='round', 
                   facecolor='lightblue', alpha=0.5))
    
    plt.suptitle(f'Portfolio Management Results - {title}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # Save plot
    plot_path = os.path.join(CONFIG['results_dir'], f'{title.lower().replace(" ", "_")}.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\n✓ Results plot saved to: {plot_path}")

# ==================== BENCHMARK STRATEGIES ====================
def benchmark_strategies(env, close_prices):
    print(f"\n{'='*60}")
    print("BENCHMARK STRATEGIES")
    print(f"{'='*60}")
    
    strategies = {
        'Equal Weight': np.ones(env.n_assets) / env.n_assets,
        'Random': np.random.dirichlet(np.ones(env.n_assets)),
    }
    
    results = {}
    
    for name, weights in strategies.items():
        # Test the strategy
        env.reset()
        done = False
        state = env._get_state()
        
        while not done:
            _, _, done, info = env.step(weights)
        
        metrics = env.get_performance_metrics()
        results[name] = {
            'weights': weights,
            'final_value': metrics.get('final_value', 0),
            'return': metrics.get('total_return', 0),
            'sharpe': metrics.get('sharpe_ratio', 0)
        }
        
        print(f"\n{name:20s}:")
        print(f"  Weights: {weights}")
        print(f"  Final Value: ${metrics.get('final_value', 0):.2f}")
        print(f"  Total Return: {metrics.get('total_return', 0):.2%}")
        print(f"  Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.4f}")
    
    return results

# ==================== MAIN FUNCTION ====================
def main():
    print("\n" + "="*70)
    print("PORTFOLIO MANAGEMENT SYSTEM - TD3 ALGORITHM")
    print("="*70)
    
    # Set random seeds for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)
    
    try:
        # 1. Load data
        data_loader = DataLoader(
            CONFIG['tickers'],
            CONFIG['start_date'],
            CONFIG['end_date']
        )
        train_data, test_data, close_prices = data_loader.load_data()
        
        # 2. Train TD3 agent
        agent, episode_rewards, portfolio_values, train_env, test_env = train_agent(train_data, test_data)
        
        # 3. Evaluate on training data
        print("\n" + "="*70)
        print("EVALUATING ON TRAINING DATA")
        print("="*70)
        train_metrics, train_portfolio, train_weights = evaluate_agent(agent, train_env, "Training Data")
        
        # 4. Evaluate on testing data
        print("\n" + "="*70)
        print("EVALUATING ON TESTING DATA")
        print("="*70)
        test_metrics, test_portfolio, test_weights = evaluate_agent(agent, test_env, "Testing Data")
        
        # 5. Run benchmark strategies
        benchmark_results = benchmark_strategies(test_env, close_prices)
        
        # 6. Compare TD3 with benchmarks
        print("\n" + "="*70)
        print("PERFORMANCE COMPARISON")
        print("="*70)
        
        comparison_data = []
        
        # Add TD3 results
        comparison_data.append({
            'Strategy': 'TD3 (Our Model)',
            'Final Value': test_metrics['final_value'],
            'Total Return': test_metrics['total_return'],
            'Sharpe Ratio': test_metrics['sharpe_ratio']
        })
        
        # Add benchmark results
        for name, result in benchmark_results.items():
            comparison_data.append({
                'Strategy': name,
                'Final Value': result['final_value'],
                'Total Return': result['return'],
                'Sharpe Ratio': result['sharpe']
            })
        
        # Print comparison table
        print("\n" + "-"*70)
        print(f"{'Strategy':20s} {'Final Value':15s} {'Total Return':15s} {'Sharpe':10s}")
        print("-"*70)
        
        for data in comparison_data:
            print(f"{data['Strategy']:20s} ${data['Final Value']:13.2f} "
                  f"{data['Total Return']:14.2%} {data['Sharpe Ratio']:9.4f}")
        
        # 7. Plot training progress
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        axes[0].plot(episode_rewards)
        axes[0].set_title('Training Rewards', fontweight='bold')
        axes[0].set_xlabel('Episode')
        axes[0].set_ylabel('Reward')
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(portfolio_values)
        axes[1].set_title('Portfolio Values During Training', fontweight='bold')
        axes[1].set_xlabel('Episode')
        axes[1].set_ylabel('Portfolio Value ($)')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        training_plot_path = os.path.join(CONFIG['results_dir'], 'training_progress.png')
        plt.savefig(training_plot_path, dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"\n✓ Training progress plot saved to: {training_plot_path}")
        
        print("\n" + "="*70)
        print("PROGRAM COMPLETED SUCCESSFULLY!")
        print("="*70)
        print(f"\nResults saved in '{CONFIG['results_dir']}' folder")
        print(f"Model saved in '{CONFIG['model_dir']}' folder")
        print(f"Logs saved in '{CONFIG['log_dir']}' folder")
        
        # Return success
        return 0
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1

# ==================== RUN MAIN ====================
if __name__ == "__main__":
    # Run the main function
    exit_code = main()
    
    if exit_code == 0:
        print("\n🎉 Portfolio Management System completed successfully!")
    else:
        print("\n⚠️  Program exited with errors")
    
    sys.exit(exit_code)