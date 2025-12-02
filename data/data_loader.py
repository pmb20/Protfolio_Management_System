import yfinance as yf
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict
import warnings
warnings.filterwarnings('ignore')

class DataLoader:
    def __init__(self, tickers: List[str], start_date: str, end_date: str):
        self.tickers = tickers
        self.start_date = start_date
        self.end_date = end_date
        self.data = None
        self.returns = None
    
    def download_data(self) -> pd.DataFrame:
        """Download stock data from Yahoo Finance."""
        print(f"Downloading data for {len(self.tickers)} tickers from {self.start_date} to {self.end_date}...")
        
        all_data = []
        for ticker in self.tickers:
            try:
                stock_data = yf.download(ticker, start=self.start_date, end=self.end_date, progress=False)
                if not stock_data.empty:
                    stock_data['Ticker'] = ticker
                    all_data.append(stock_data)
                    print(f"✓ Downloaded {ticker}: {len(stock_data)} days")
                else:
                    print(f"✗ No data for {ticker}")
            except Exception as e:
                print(f"✗ Error downloading {ticker}: {e}")
        
        if not all_data:
            raise ValueError("No data downloaded!")
        
        # Combine data
        combined_data = pd.concat(all_data)
        combined_data = combined_data.reset_index()
        combined_data = combined_data.pivot_table(index='Date', columns='Ticker', 
                                                  values=['Open', 'High', 'Low', 'Close', 'Volume'])
        
        # Reorder columns
        combined_data = combined_data.reindex(columns=pd.MultiIndex.from_product(
            [['Open', 'High', 'Low', 'Close', 'Volume'], self.tickers]))
        
        # Forward fill missing values
        combined_data = combined_data.ffill().bfill()
        
        self.data = combined_data
        print(f"Data shape: {self.data.shape}")
        return combined_data
    
    def calculate_returns(self) -> pd.DataFrame:
        """Calculate daily returns for each stock."""
        if self.data is None:
            raise ValueError("Data not loaded. Call download_data() first.")
        
        close_prices = self.data['Close']
        returns = close_prices.pct_change().dropna()
        self.returns = returns
        return returns
    
    def get_feature_matrix(self) -> np.ndarray:
        """Create feature matrix for all stocks."""
        if self.data is None:
            raise ValueError("Data not loaded. Call download_data() first.")
        
        features = []
        tickers = self.data['Close'].columns.tolist()
        
        for ticker in tickers:
            # Basic features
            df = pd.DataFrame()
            df['close'] = self.data['Close'][ticker]
            df['open'] = self.data['Open'][ticker]
            df['high'] = self.data['High'][ticker]
            df['low'] = self.data['Low'][ticker]
            df['volume'] = self.data['Volume'][ticker]
            
            # Returns
            df['returns'] = df['close'].pct_change()
            
            # Technical indicators
            df['sma_10'] = df['close'].rolling(10).mean()
            df['sma_20'] = df['close'].rolling(20).mean()
            df['ema_12'] = df['close'].ewm(span=12).mean()
            
            # Volatility
            df['volatility'] = df['returns'].rolling(20).std()
            
            # RSI
            delta = df['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(14).mean()
            loss = -delta.where(delta < 0, 0).rolling(14).mean()
            rs = gain / loss
            df['rsi'] = 100 - (100 / (1 + rs))
            
            # MACD
            exp1 = df['close'].ewm(span=12).mean()
            exp2 = df['close'].ewm(span=26).mean()
            df['macd'] = exp1 - exp2
            df['macd_signal'] = df['macd'].ewm(span=9).mean()
            
            # Volume indicators
            df['volume_sma'] = df['volume'].rolling(10).mean()
            df['volume_ratio'] = df['volume'] / df['volume_sma']
            
            features.append(df.fillna(0).values)
        
        # Stack features for all tickers
        features_array = np.stack(features, axis=2)  # [time, features, tickers]
        return features_array
    
    def split_data(self, train_ratio: float = 0.8) -> Tuple[np.ndarray, np.ndarray]:
        """Split data into training and testing sets."""
        features = self.get_feature_matrix()
        split_idx = int(len(features) * train_ratio)
        
        train_data = features[:split_idx]
        test_data = features[split_idx:]
        
        print(f"Training data: {train_data.shape}")
        print(f"Testing data: {test_data.shape}")
        
        return train_data, test_data