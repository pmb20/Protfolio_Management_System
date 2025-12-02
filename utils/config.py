import yaml
import os
from typing import Dict, Any

class Config:
    def __init__(self, config_path: str = 'config.yaml'):
        self.config_path = config_path
        self.config = self.load_config()
        
    def load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if not os.path.exists(self.config_path):
            # Create default config if doesn't exist
            default_config = {
                'data': {
                    'tickers': ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA'],
                    'start_date': '2022-01-01',
                    'end_date': '2023-12-31',
                    'train_test_split': 0.8,
                    'window_size': 20
                }
            }
            with open(self.config_path, 'w') as f:
                yaml.dump(default_config, f)
            return default_config
        
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value using dot notation."""
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k, default)
            else:
                return default
        return value
    
    def update(self, key: str, value: Any):
        """Update configuration value."""
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            config = config.setdefault(k, {})
        
        config[keys[-1]] = value
    
    def save(self):
        """Save configuration to file."""
        with open(self.config_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)