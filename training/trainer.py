import numpy as np
import torch
import os
from tqdm import tqdm
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns

from models.td3 import TD3
from models.replay_buffer import ReplayBuffer
from environments.portfolio_env import PortfolioEnv
from utils.logger import Logger

class Trainer:
    def __init__(self, config, logger: Logger):
        self.config = config
        self.logger = logger
        
        # Create directories
        os.makedirs(config.get('training.model_dir'), exist_ok=True)
        
        # Training parameters
        self.total_episodes = config.get('training.total_episodes')
        self.warmup_steps = config.get('training.warmup_steps')
        self.eval_freq = config.get('training.eval_freq')
        self.save_freq = config.get('training.save_freq')
        
    def train(self, train_env: PortfolioEnv, test_env: PortfolioEnv = None) -> Tuple[TD3, List]:
        """Train TD3 agent."""
        
        # Get state and action dimensions
        state_dim = train_env.observation_space.shape
        action_dim = train_env.action_space.shape[0]
        
        # Update config
        self.config.update('td3.state_dim', state_dim)
        self.config.update('td3.action_dim', action_dim)
        
        # Initialize agent
        agent = TD3(
            state_dim=state_dim,
            action_dim=action_dim,
            max_action=self.config.get('td3.max_action'),
            discount=self.config.get('td3.discount'),
            tau=self.config.get('td3.tau'),
            policy_noise=self.config.get('td3.policy_noise'),
            noise_clip=self.config.get('td3.noise_clip'),
            policy_freq=self.config.get('td3.policy_freq'),
            lr=self.config.get('training.learning_rate')
        )
        
        # Initialize replay buffer
        replay_buffer = ReplayBuffer(
            capacity=self.config.get('td3.buffer_size')
        )
        
        # Training metrics
        episode_rewards = []
        episode_lengths = []
        training_losses = []
        
        print("\n" + "="*50)
        print("Starting TD3 Training")
        print(f"State dimension: {state_dim}")
        print(f"Action dimension: {action_dim}")
        print(f"Total episodes: {self.total_episodes}")
        print("="*50 + "\n")
        
        # Training loop
        for episode in range(self.total_episodes):
            state = train_env.reset()
            episode_reward = 0
            episode_length = 0
            done = False
            
            # Episode loop
            while not done:
                # Select action
                if len(replay_buffer) < self.warmup_steps:
                    # Random action during warmup
                    action = np.random.dirichlet(np.ones(action_dim))
                else:
                    # Agent action
                    action = agent.select_action(state, explore=True)
                
                # Take action
                next_state, reward, done, info = train_env.step(action)
                
                # Store experience
                replay_buffer.push(state, action, reward, next_state, done)
                
                # Train agent if enough samples
                if len(replay_buffer) >= self.warmup_steps:
                    train_metrics = agent.train(replay_buffer, self.config.get('td3.batch_size'))
                    if train_metrics:
                        training_losses.append(train_metrics)
                
                # Update state
                state = next_state
                episode_reward += reward
                episode_length += 1
            
            # Log episode metrics
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            
            # Calculate performance metrics
            metrics = train_env.get_performance_metrics()
            
            # Log to TensorBoard
            self.logger.log_scalar('Train/Episode_Reward', episode_reward, episode)
            self.logger.log_scalar('Train/Episode_Length', episode_length, episode)
            
            for metric_name, metric_value in metrics.items():
                self.logger.log_scalar(f'Train/{metric_name}', metric_value, episode)
            
            # Log training losses
            if training_losses:
                latest_loss = training_losses[-1]
                for loss_name, loss_value in latest_loss.items():
                    self.logger.log_scalar(f'Train/{loss_name}', loss_value, episode)
            
            # Print progress
            if (episode + 1) % 50 == 0:
                print(f"Episode {episode + 1}/{self.total_episodes}")
                print(f"  Reward: {episode_reward:.4f}")
                print(f"  Length: {episode_length}")
                print(f"  Portfolio Value: ${metrics.get('final_value', 0):.2f}")
                print(f"  Total Return: {metrics.get('total_return', 0):.2%}")
                print(f"  Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.4f}")
                print(f"  Buffer Size: {len(replay_buffer)}")
                print("-" * 40)
            
            # Evaluation
            if test_env is not None and (episode + 1) % self.eval_freq == 0:
                eval_metrics = self.evaluate(agent, test_env)
                for metric_name, metric_value in eval_metrics.items():
                    self.logger.log_scalar(f'Eval/{metric_name}', metric_value, episode)
                
                print(f"\nEvaluation at Episode {episode + 1}:")
                for metric_name, metric_value in eval_metrics.items():
                    print(f"  {metric_name}: {metric_value:.4f}")
                print()
            
            # Save model
            if (episode + 1) % self.save_freq == 0:
                model_path = os.path.join(
                    self.config.get('training.model_dir'),
                    f'td3_model_episode_{episode + 1}.pth'
                )
                agent.save(model_path)
                print(f"Model saved to {model_path}")
        
        # Save final model
        final_model_path = os.path.join(
            self.config.get('training.model_dir'),
            'td3_model_final.pth'
        )
        agent.save(final_model_path)
        print(f"\nFinal model saved to {final_model_path}")
        
        # Plot training results
        self.plot_training_results(episode_rewards, episode_lengths, training_losses)
        
        return agent, episode_rewards
    
    def evaluate(self, agent: TD3, env: PortfolioEnv, num_episodes: int = 5) -> Dict:
        """Evaluate agent performance."""
        total_rewards = []
        all_metrics = []
        
        for _ in range(num_episodes):
            state = env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                action = agent.select_action(state, explore=False)
                next_state, reward, done, _ = env.step(action)
                state = next_state
                episode_reward += reward
            
            total_rewards.append(episode_reward)
            metrics = env.get_performance_metrics()
            all_metrics.append(metrics)
        
        # Aggregate metrics
        eval_metrics = {
            'mean_reward': np.mean(total_rewards),
            'std_reward': np.std(total_rewards),
            'mean_total_return': np.mean([m.get('total_return', 0) for m in all_metrics]),
            'mean_sharpe_ratio': np.mean([m.get('sharpe_ratio', 0) for m in all_metrics]),
            'mean_max_drawdown': np.mean([m.get('max_drawdown', 0) for m in all_metrics]),
            'mean_final_value': np.mean([m.get('final_value', 0) for m in all_metrics]),
        }
        
        return eval_metrics
    
    def plot_training_results(self, episode_rewards: List, episode_lengths: List, 
                             training_losses: List):
        """Plot training results."""
        plt.figure(figsize=(15, 10))
        
        # Plot episode rewards
        plt.subplot(2, 2, 1)
        plt.plot(episode_rewards)
        plt.title('Episode Rewards')
        plt.xlabel('Episode')
        plt.ylabel('Reward')
        plt.grid(True)
        
        # Plot episode lengths
        plt.subplot(2, 2, 2)
        plt.plot(episode_lengths)
        plt.title('Episode Lengths')
        plt.xlabel('Episode')
        plt.ylabel('Length')
        plt.grid(True)
        
        # Plot training losses if available
        if training_losses:
            plt.subplot(2, 2, 3)
            critic_losses = [loss.get('critic_loss', 0) for loss in training_losses]
            actor_losses = [loss.get('actor_loss', 0) for loss in training_losses]
            
            plt.plot(critic_losses, label='Critic Loss')
            if any(actor_losses):
                plt.plot(actor_losses, label='Actor Loss')
            plt.title('Training Losses')
            plt.xlabel('Training Step')
            plt.ylabel('Loss')
            plt.legend()
            plt.grid(True)
        
        # Plot Q-values
        if training_losses:
            plt.subplot(2, 2, 4)
            q1_values = [loss.get('q1_mean', 0) for loss in training_losses]
            q2_values = [loss.get('q2_mean', 0) for loss in training_losses]
            
            plt.plot(q1_values, label='Q1 Mean')
            plt.plot(q2_values, label='Q2 Mean')
            plt.title('Q-Values')
            plt.xlabel('Training Step')
            plt.ylabel('Q-Value')
            plt.legend()
            plt.grid(True)
        
        plt.tight_layout()
        plot_path = os.path.join(self.logger.log_dir, 'training_plots.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Training plots saved to {plot_path}")
    
    def backtest(self, agent: TD3, env: PortfolioEnv, episode_name: str = "Backtest") -> Dict:
        """Run backtest with visualization."""
        state = env.reset()
        done = False
        
        portfolio_values = []
        actions_history = []
        rewards_history = []
        
        while not done:
            action = agent.select_action(state, explore=False)
            next_state, reward, done, info = env.step(action)
            
            portfolio_values.append(info['portfolio_value'])
            actions_history.append(action)
            rewards_history.append(reward)
            
            state = next_state
        
        # Get final metrics
        metrics = env.get_performance_metrics()
        
        # Plot backtest results
        self.plot_backtest_results(
            portfolio_values, 
            actions_history, 
            rewards_history, 
            metrics,
            episode_name
        )
        
        return metrics
    
    def plot_backtest_results(self, portfolio_values: List, actions_history: List, 
                             rewards_history: List, metrics: Dict, episode_name: str):
        """Plot backtest results."""
        plt.figure(figsize=(15, 12))
        
        # Plot portfolio value
        plt.subplot(3, 1, 1)
        plt.plot(portfolio_values, linewidth=2)
        plt.title(f'{episode_name} - Portfolio Value')
        plt.xlabel('Time Step')
        plt.ylabel('Portfolio Value ($)')
        plt.grid(True)
        
        # Add metrics text box
        metrics_text = '\n'.join([f'{k}: {v:.4f}' if isinstance(v, float) else f'{k}: {v}' 
                                 for k, v in metrics.items()])
        plt.text(0.02, 0.98, metrics_text, transform=plt.gca().transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        # Plot actions (portfolio weights)
        plt.subplot(3, 1, 2)
        actions_array = np.array(actions_history)
        for i in range(actions_array.shape[1]):
            plt.plot(actions_array[:, i], label=f'Asset {i+1}', alpha=0.7)
        plt.title('Portfolio Weights Over Time')
        plt.xlabel('Time Step')
        plt.ylabel('Weight')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True)
        
        # Plot rewards
        plt.subplot(3, 1, 3)
        plt.plot(rewards_history)
        plt.title('Rewards Over Time')
        plt.xlabel('Time Step')
        plt.ylabel('Reward')
        plt.grid(True)
        
        plt.tight_layout()
        backtest_path = os.path.join(self.logger.log_dir, f'{episode_name.lower()}_results.png')
        plt.savefig(backtest_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Backtest results saved to {backtest_path}")
        print(f"\n{episode_name} Metrics:")
        for metric_name, metric_value in metrics.items():
            print(f"  {metric_name}: {metric_value:.4f}")