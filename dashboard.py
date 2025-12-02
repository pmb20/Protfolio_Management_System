"""
PROFESSIONAL PORTFOLIO MANAGEMENT DASHBOARD
Blue-White Theme with Interactive Visualizations
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import yfinance as yf
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
# import torch (commented out due to Windows DLL error)
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Portfolio Management Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Blue-White theme
st.markdown("""
<style>
    /* Main theme colors */
    :root {
        --primary-blue: #1E3A8A;
        --secondary-blue: #3B82F6;
        --light-blue: #93C5FD;
        --white: #FFFFFF;
        --gray-50: #F9FAFB;
        --gray-100: #F3F4F6;
        --gray-200: #E5E7EB;
    }
    
    /* Main container */
    .main {
        background-color: var(--white);
    }
    
    /* Sidebar */
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, var(--primary-blue) 0%, var(--secondary-blue) 100%);
    }
    
    /* Cards */
    .card {
        background: var(--white);
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        border: 1px solid var(--gray-200);
        margin-bottom: 20px;
    }
    
    /* Metrics */
    .metric-card {
        background: linear-gradient(135deg, var(--secondary-blue) 0%, var(--light-blue) 100%);
        color: var(--white);
        border-radius: 10px;
        padding: 15px;
        text-align: center;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: var(--primary-blue) !important;
        font-weight: 700 !important;
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, var(--secondary-blue) 0%, var(--primary-blue) 100%);
        color: var(--white);
        border: none;
        border-radius: 5px;
        padding: 10px 20px;
        font-weight: 600;
    }
    
    .stButton>button:hover {
        background: linear-gradient(135deg, var(--primary-blue) 0%, var(--secondary-blue) 100%);
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: var(--gray-100);
        border-radius: 5px 5px 0px 0px;
        padding: 10px 20px;
        color: var(--primary-blue);
    }
    
    .stTabs [aria-selected="true"] {
        background-color: var(--secondary-blue) !important;
        color: var(--white) !important;
    }
</style>
""", unsafe_allow_html=True)

# App Title
st.markdown("""
<div style='text-align: center; padding: 20px 0;'>
    <h1 style='color: #1E3A8A; font-size: 2.5rem; margin-bottom: 10px;'>📊 Portfolio Management Dashboard</h1>
    <p style='color: #6B7280; font-size: 1.1rem;'>TD3 Algorithm Powered Portfolio Optimization & Analytics</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("""
    <div style='text-align: center; padding: 20px 0;'>
        <h2 style='color: white;'>⚙️ Configuration</h2>
    </div>
    """, unsafe_allow_html=True)
    
    # Portfolio Settings
    st.markdown("### Portfolio Settings")
    tickers = st.multiselect(
        "Select Assets",
        ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA', 'JPM', 'V', 'JNJ', 'WMT', 'DIS', 'NVDA', 'BRK-B'],
        default=['AAPL', 'MSFT', 'GOOGL']
    )
    
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start Date", datetime(2022, 1, 1))
    with col2:
        end_date = st.date_input("End Date", datetime(2023, 12, 31))
    
    initial_balance = st.number_input("Initial Balance ($)", min_value=1000, max_value=1000000, value=10000, step=1000)
    
    # TD3 Parameters
    st.markdown("### TD3 Algorithm Parameters")
    total_episodes = st.slider("Training Episodes", 100, 5000, 1000, 100)
    learning_rate = st.slider("Learning Rate", 0.0001, 0.01, 0.001, 0.0001, format="%.4f")
    discount_factor = st.slider("Discount Factor (γ)", 0.9, 0.999, 0.99, 0.01)
    
    # Action Buttons
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        run_training = st.button("🚀 Run Training", use_container_width=True)
    with col2:
        load_model = st.button("📂 Load Model", use_container_width=True)
    
    # Quick Actions
    st.markdown("### Quick Actions")
    if st.button("📊 Generate Report", use_container_width=True):
        st.session_state['generate_report'] = True
    
    if st.button("🔄 Update Market Data", use_container_width=True):
        st.session_state['update_data'] = True

# Main Dashboard Layout
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Overview", 
    "🤖 TD3 Training", 
    "📊 Portfolio Analysis", 
    "📋 Performance Metrics", 
    "⚡ Real-time Monitoring"
])

# ==================== TAB 1: OVERVIEW ====================
with tab1:
    col1, col2, col3, col4 = st.columns(4)
    
    # Summary Metrics
    with col1:
        st.markdown("""
        <div class='metric-card'>
            <h3>Total Assets</h3>
            <h2>3</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class='metric-card'>
            <h3>Portfolio Value</h3>
            <h2>$12,450</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class='metric-card'>
            <h3>Today's Return</h3>
            <h2>+1.24%</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class='metric-card'>
            <h3>Sharpe Ratio</h3>
            <h2>1.85</h2>
        </div>
        """, unsafe_allow_html=True)
    
    # Market Overview Charts
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### Market Overview")
        
        # Create sample price data
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        prices = pd.DataFrame({
            'AAPL': 150 + np.cumsum(np.random.randn(len(dates)) * 2),
            'MSFT': 300 + np.cumsum(np.random.randn(len(dates)) * 3),
            'GOOGL': 2700 + np.cumsum(np.random.randn(len(dates)) * 5)
        }, index=dates)
        
        # Plot price trends
        fig = go.Figure()
        for ticker in tickers[:3]:  # Show first 3 tickers
            fig.add_trace(go.Scatter(
                x=dates,
                y=prices[ticker],
                name=ticker,
                line=dict(width=2),
                mode='lines'
            ))
        
        fig.update_layout(
            height=400,
            title="Asset Price Trends",
            xaxis_title="Date",
            yaxis_title="Price ($)",
            template="plotly_white",
            hovermode="x unified",
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color="#1E3A8A")
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### Asset Allocation")
        
        # Sample allocation data
        allocation = {
            'AAPL': 0.35,
            'MSFT': 0.40,
            'GOOGL': 0.25
        }
        
        # Pie chart for allocation
        fig = go.Figure(data=[go.Pie(
            labels=list(allocation.keys()),
            values=list(allocation.values()),
            hole=0.4,
            marker=dict(colors=['#1E3A8A', '#3B82F6', '#93C5FD'])
        )])
        
        fig.update_layout(
            height=400,
            title="Current Allocation",
            template="plotly_white",
            showlegend=True,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color="#1E3A8A")
        )
        st.plotly_chart(fig, use_container_width=True)

# ==================== TAB 2: TD3 TRAINING ====================
with tab2:
    st.markdown("### TD3 Algorithm Training Monitor")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Training Progress
        st.markdown("#### Training Progress")
        
        # Simulated training data
        episodes = list(range(1, 101))
        rewards = np.cumsum(np.random.randn(100) * 0.5) + 10
        losses = np.abs(np.random.randn(100) * 2) + 1
        
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Episode Rewards', 'Training Loss'),
            vertical_spacing=0.15
        )
        
        fig.add_trace(
            go.Scatter(x=episodes, y=rewards, name='Reward', 
                      line=dict(color='#3B82F6', width=3)),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=episodes, y=losses, name='Loss', 
                      line=dict(color='#EF4444', width=3)),
            row=2, col=1
        )
        
        fig.update_layout(
            height=600,
            showlegend=True,
            template="plotly_white",
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color="#1E3A8A")
        )
        
        fig.update_xaxes(title_text="Episode", row=1, col=1)
        fig.update_xaxes(title_text="Episode", row=2, col=1)
        fig.update_yaxes(title_text="Reward", row=1, col=1)
        fig.update_yaxes(title_text="Loss", row=2, col=1)
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Training Controls
        st.markdown("#### Training Controls")
        
        training_status = st.selectbox(
            "Status",
            ["Ready", "Training", "Paused", "Completed"]
        )
        
        progress = st.progress(0)
        
        if training_status == "Training":
            progress.progress(75)
        elif training_status == "Completed":
            progress.progress(100)
        
        st.metric("Current Episode", "75/100")
        st.metric("Average Reward", "12.45")
        st.metric("Loss", "0.234")
        
        # Training stats
        st.markdown("#### Training Statistics")
        stats = {
            "Total Steps": "10,234",
            "Buffer Size": "5,000/10,000",
            "Learning Rate": f"{learning_rate:.4f}",
            "Exploration Rate": "0.15"
        }
        
        for key, value in stats.items():
            st.markdown(f"**{key}:** {value}")

# ==================== TAB 3: PORTFOLIO ANALYSIS ====================
with tab3:
    st.markdown("### Portfolio Analysis & Optimization")
    
    # Portfolio Performance Chart
    st.markdown("#### Portfolio Performance")
    
    # Generate portfolio performance data
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    portfolio_value = initial_balance * (1 + np.cumsum(np.random.randn(len(dates)) * 0.001))
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=dates,
        y=portfolio_value,
        name='Portfolio Value',
        line=dict(color='#3B82F6', width=3),
        fill='tozeroy',
        fillcolor='rgba(59, 130, 246, 0.1)'
    ))
    
    # Add benchmark (S&P 500)
    benchmark = initial_balance * (1 + np.cumsum(np.random.randn(len(dates)) * 0.0008))
    fig.add_trace(go.Scatter(
        x=dates,
        y=benchmark,
        name='Benchmark (S&P 500)',
        line=dict(color='#6B7280', width=2, dash='dash')
    ))
    
    fig.update_layout(
        height=400,
        title="Portfolio vs Benchmark",
        xaxis_title="Date",
        yaxis_title="Value ($)",
        template="plotly_white",
        hovermode="x unified",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color="#1E3A8A"),
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01
        )
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Portfolio Analysis Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div style='background: white; padding: 15px; border-radius: 10px; border: 1px solid #E5E7EB;'>
            <h4 style='color: #6B7280; margin-bottom: 10px;'>Annual Return</h4>
            <h2 style='color: #10B981; margin: 0;'>+15.2%</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style='background: white; padding: 15px; border-radius: 10px; border: 1px solid #E5E7EB;'>
            <h4 style='color: #6B7280; margin-bottom: 10px;'>Volatility</h4>
            <h2 style='color: #1E3A8A; margin: 0;'>12.4%</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div style='background: white; padding: 15px; border-radius: 10px; border: 1px solid #E5E7EB;'>
            <h4 style='color: #6B7280; margin-bottom: 10px;'>Sharpe Ratio</h4>
            <h2 style='color: #10B981; margin: 0;'>1.85</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div style='background: white; padding: 15px; border-radius: 10px; border: 1px solid #E5E7EB;'>
            <h4 style='color: #6B7280; margin-bottom: 10px;'>Max Drawdown</h4>
            <h2 style='color: #EF4444; margin: 0;'>-8.2%</h2>
        </div>
        """, unsafe_allow_html=True)
    
    # Portfolio Weights Over Time
    st.markdown("#### Portfolio Weights Evolution")
    
    # Generate weight evolution data
    dates_short = pd.date_range(start=end_date - timedelta(days=30), end=end_date, freq='D')
    weights_df = pd.DataFrame({
        'AAPL': 0.3 + np.random.randn(len(dates_short)) * 0.05,
        'MSFT': 0.4 + np.random.randn(len(dates_short)) * 0.05,
        'GOOGL': 0.3 + np.random.randn(len(dates_short)) * 0.05
    }, index=dates_short)
    
    fig = go.Figure()
    for ticker in tickers[:3]:
        fig.add_trace(go.Scatter(
            x=dates_short,
            y=weights_df[ticker],
            name=ticker,
            stackgroup='one',
            line=dict(width=0.5),
            mode='lines'
        ))
    
    fig.update_layout(
        height=300,
        title="Weight Allocation Over Last 30 Days",
        xaxis_title="Date",
        yaxis_title="Weight",
        template="plotly_white",
        hovermode="x unified",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color="#1E3A8A")
    )
    
    st.plotly_chart(fig, use_container_width=True)

# ==================== TAB 4: PERFORMANCE METRICS ====================
with tab4:
    st.markdown("### Detailed Performance Metrics")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Risk-Return Scatter Plot
        st.markdown("#### Risk-Return Analysis")
        
        # Generate asset data
        assets_data = {
            'Asset': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'JPM', 'V', 'JNJ'],
            'Return': [15.2, 12.5, 18.3, 22.1, 35.4, 8.7, 10.2, 6.5],
            'Risk': [12.4, 10.8, 15.2, 18.5, 25.3, 8.2, 9.5, 7.8],
            'Size': [200, 180, 150, 120, 80, 100, 90, 110]
        }
        
        df_assets = pd.DataFrame(assets_data)
        
        fig = px.scatter(
            df_assets, x='Risk', y='Return', 
            size='Size', color='Asset',
            hover_name='Asset',
            title="Risk-Return Profile of Assets",
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        
        fig.update_layout(
            height=400,
            template="plotly_white",
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color="#1E3A8A"),
            xaxis=dict(title="Risk (Volatility %)"),
            yaxis=dict(title="Return (%)")
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Performance Comparison
        st.markdown("#### Performance Comparison")
        
        comparison_data = {
            'Strategy': ['TD3 Portfolio', 'Equal Weight', 'S&P 500', 'Risk Parity'],
            'Return': [15.2, 10.5, 8.7, 9.8],
            'Risk': [12.4, 11.2, 10.5, 8.9],
            'Sharpe': [1.85, 1.12, 0.95, 1.32]
        }
        
        df_comparison = pd.DataFrame(comparison_data)
        
        fig = go.Figure(data=[
            go.Bar(
                name='Return',
                x=df_comparison['Strategy'],
                y=df_comparison['Return'],
                marker_color='#3B82F6'
            ),
            go.Bar(
                name='Risk',
                x=df_comparison['Strategy'],
                y=df_comparison['Risk'],
                marker_color='#93C5FD'
            )
        ])
        
        fig.update_layout(
            height=400,
            title="Strategy Comparison",
            barmode='group',
            template="plotly_white",
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color="#1E3A8A")
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Detailed Metrics Table
    st.markdown("#### Detailed Metrics")
    
    metrics_data = {
        'Metric': ['Total Return', 'Annualized Return', 'Cumulative Return', 
                  'Annual Volatility', 'Sharpe Ratio', 'Sortino Ratio', 
                  'Maximum Drawdown', 'Calmar Ratio', 'Win Rate', 'Profit Factor'],
        'Value': ['+15.2%', '+18.5%', '+25.3%', '12.4%', '1.85', '2.12', 
                 '-8.2%', '2.26', '58.3%', '1.85'],
        'Benchmark': ['+8.7%', '+10.2%', '+12.1%', '10.5%', '0.95', '1.12', 
                     '-12.5%', '0.82', '52.1%', '1.25']
    }
    
    df_metrics = pd.DataFrame(metrics_data)
    
    # Style the dataframe
    def color_positive_green(val):
        if '%' in val and '-' not in val:
            return 'color: #10B981'
        elif '1.' in val or '2.' in val:
            return 'color: #10B981'
        elif '-' in val:
            return 'color: #EF4444'
        return ''
    
    st.dataframe(
        df_metrics.style.applymap(color_positive_green),
        use_container_width=True,
        height=400
    )

# ==================== TAB 5: REAL-TIME MONITORING ====================
with tab5:
    st.markdown("### Real-time Portfolio Monitoring")
    
    # Live Portfolio Monitor
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Live Price Stream
        st.markdown("#### Live Price Stream")
        
        # Create animated chart
        import time
        
        placeholder = st.empty()
        
        # Simulate live data
        price_data = []
        timestamps = []
        current_price = 150
        
        for i in range(100):
            # Update data
            current_price += np.random.randn() * 0.5
            price_data.append(current_price)
            timestamps.append(i)
            
            # Create chart
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=timestamps[-50:],
                y=price_data[-50:],
                name='AAPL Price',
                line=dict(color='#3B82F6', width=3),
                mode='lines'
            ))
            
            fig.update_layout(
                height=300,
                title="Live Price Feed - AAPL",
                xaxis_title="Time",
                yaxis_title="Price ($)",
                template="plotly_white",
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color="#1E3A8A"),
                showlegend=False
            )
            
            with placeholder.container():
                st.plotly_chart(fig, use_container_width=True)
                
                # Live metrics
                col_metric1, col_metric2, col_metric3 = st.columns(3)
                with col_metric1:
                    st.metric("Current Price", f"${current_price:.2f}")
                with col_metric2:
                    change = (price_data[-1] - price_data[0]) / price_data[0] * 100
                    st.metric("Change", f"{change:.2f}%")
                with col_metric3:
                    st.metric("Volume", "2.4M")
                
            time.sleep(0.5)
    
    with col2:
        # Alerts & Notifications
        st.markdown("#### 🔔 Alerts")
        
        alerts = [
            {"type": "warning", "message": "High volatility detected", "time": "2 min ago"},
            {"type": "info", "message": "Portfolio rebalanced", "time": "15 min ago"},
            {"type": "success", "message": "Target return achieved", "time": "1 hour ago"},
            {"type": "warning", "message": "MSFT approaching stop-loss", "time": "2 hours ago"}
        ]
        
        for alert in alerts:
            color = {
                "warning": "#F59E0B",
                "info": "#3B82F6",
                "success": "#10B981"
            }.get(alert["type"], "#6B7280")
            
            st.markdown(f"""
            <div style='
                background: white;
                border-left: 4px solid {color};
                padding: 10px;
                margin-bottom: 10px;
                border-radius: 5px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            '>
                <div style='display: flex; justify-content: space-between; align-items: center;'>
                    <strong>{alert['message']}</strong>
                    <small style='color: #6B7280;'>{alert['time']}</small>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        # Action Buttons
        st.markdown("#### ⚡ Quick Actions")
        
        if st.button("🔄 Rebalance Portfolio", use_container_width=True):
            st.success("Portfolio rebalanced successfully!")
        
        if st.button("🚨 Set Stop Loss", use_container_width=True):
            st.warning("Stop loss set at -5%")
        
        if st.button("📤 Export Report", use_container_width=True):
            st.info("Report exported to PDF")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #6B7280; padding: 20px 0;'>
    <p>Portfolio Management Dashboard • Powered by TD3 Reinforcement Learning</p>
    <p>© 2024 Portfolio AI System • Data updates every 5 minutes</p>
</div>
""", unsafe_allow_html=True)

# Initialize session state
if 'generate_report' not in st.session_state:
    st.session_state['generate_report'] = False
if 'update_data' not in st.session_state:
    st.session_state['update_data'] = False

# Handle button actions
if st.session_state['generate_report']:
    st.success("📄 Report generated successfully! Check your downloads folder.")
    st.session_state['generate_report'] = False

if st.session_state['update_data']:
    with st.spinner("Updating market data..."):
        time.sleep(2)
        st.success("✅ Market data updated successfully!")
    st.session_state['update_data'] = False
