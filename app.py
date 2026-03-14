# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import time
from datetime import timedelta, datetime
import os

# Import your utils
from utils.predictor import ThermalPredictor
from utils.scheduler import WorkloadScheduler

# Page configuration
st.set_page_config(
    page_title="Datacenter Thermal Management",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'simulation_running' not in st.session_state:
    st.session_state.simulation_running = False
if 'current_time_idx' not in st.session_state:
    st.session_state.current_time_idx = 0

# Load data with caching
@st.cache_data
def load_data():
    df = pd.read_csv('datacenter_thermal_data.csv')
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df

# Load model and initialize components
@st.cache_resource
def init_predictor():
    return ThermalPredictor(model_path='transformer_thermal_model.keras', scaler_path='scaler.pkl')

@st.cache_resource
def init_scheduler(_predictor):
    return WorkloadScheduler(_predictor)

# Load everything
df = load_data()
predictor = init_predictor()
scheduler = init_scheduler(predictor)

# Sidebar navigation
st.sidebar.title(" Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Overview", "Server Grid", "Predictions", "Scheduler"]
)

# Simulation controls in sidebar
st.sidebar.title("⚙️ Controls")
threshold = st.sidebar.slider("Hotspot Threshold (°C)", 25, 40, 32)
sim_speed = st.sidebar.slider("Simulation Speed (sec/step)", 0.1, 2.0, 0.5)

if st.sidebar.button("Start/Stop Simulation"):
    st.session_state.simulation_running = not st.session_state.simulation_running
    if st.session_state.simulation_running:
        st.session_state.current_time_idx = 0

# Get simulation data (last 4 hours)
end_time = df['timestamp'].max()
start_time = end_time - timedelta(hours=4)
sim_data = df[df['timestamp'] >= start_time].copy()
timestamps = sim_data['timestamp'].unique()

# Current timestamp for display
if st.session_state.simulation_running and len(timestamps) > 0:
    current_ts = timestamps[st.session_state.current_time_idx % len(timestamps)]
    current_data = sim_data[sim_data['timestamp'] == current_ts]
    
    # Auto-advance
    st.session_state.current_time_idx += 1
    time.sleep(sim_speed)
else:
    # Show latest data when not simulating
    current_ts = timestamps[-1]
    current_data = sim_data[sim_data['timestamp'] == current_ts]

# Display current time
st.sidebar.markdown(f"**Current Time:** {current_ts.strftime('%Y-%m-%d %H:%M')}")

# Add actual current time
current_datetime = datetime.now()
st.sidebar.markdown("**📅 Actual Time:**")
st.sidebar.info(f"{current_datetime.strftime('%Y-%m-%d %H:%M')}")

# Page content
if page == "Overview":
    st.title("📊 Overview Dashboard")
    
    # Key metrics row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        avg_temp = current_data['temperature_c'].mean()
        st.metric("Average Temperature", f"{avg_temp:.1f}°C")
    with col2:
        max_temp = current_data['temperature_c'].max()
        st.metric("Peak Temperature", f"{max_temp:.1f}°C")
    with col3:
        hotspots = len(current_data[current_data['temperature_c'] > threshold])
        st.metric("Active Hotspots", hotspots)
    with col4:
        cooling_on = current_data['cooling_active'].sum()
        st.metric("Cooling Active", cooling_on)
    
    # Row aggregates
    col1, col2 = st.columns(2)
    
    with col1:
        row_stats = current_data.groupby('row').agg({
            'temperature_c': 'mean',
            'server_id': 'count'
        }).round(1)
        
        fig_rows = px.bar(
            row_stats, 
            x=row_stats.index, 
            y='temperature_c',
            color='temperature_c',
            color_continuous_scale='RdYlGn_r',
            title="Average Temperature by Row",
            labels={'temperature_c': '°C', 'row': 'Row'}
        )
        st.plotly_chart(fig_rows, use_container_width=True)
    
    with col2:
        # Cooling status pie chart
        cooling_counts = current_data['cooling_active'].value_counts()
        fig_cooling = px.pie(
            values=cooling_counts.values,
            names=['Active' if x else 'Inactive' for x in cooling_counts.index],
            title="Cooling System Status",
            color_discrete_map={'Active': 'red', 'Inactive': 'green'}
        )
        st.plotly_chart(fig_cooling, use_container_width=True)
    
    # Recent hotspots
    st.subheader("🔥 Current Hotspots")
    hotspots_df = current_data[current_data['temperature_c'] > threshold]
    if len(hotspots_df) > 0:
        st.dataframe(
            hotspots_df[['server_id', 'row', 'rack', 'temperature_c', 'cpu_utilization']]
            .sort_values('temperature_c', ascending=False)
        )
    else:
        st.info("No hotspots detected")

elif page == "Server Grid":
    st.title(" Server Grid Heatmap")
    
    # Scatter plot of all servers
    fig = px.scatter(
        current_data,
        x='x_position',
        y='y_position',
        color='temperature_c',
        size='cpu_utilization',
        hover_data=['server_id', 'row', 'rack', 'temperature_c', 'cpu_utilization'],
        color_continuous_scale='RdYlGn_r',
        title=f"Server Heat Map at {current_ts.strftime('%H:%M')}",
        range_color=[20, 45],
        labels={'temperature_c': '°C'}
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Server list with filters
    st.subheader("Server Details")
    col1, col2 = st.columns(2)
    with col1:
        selected_row = st.selectbox("Filter by Row", ['All'] + sorted(current_data['row'].unique()))
    with col2:
        show_only_hotspots = st.checkbox("Show only hotspots")
    
    filtered_df = current_data.copy()
    if selected_row != 'All':
        filtered_df = filtered_df[filtered_df['row'] == selected_row]
    if show_only_hotspots:
        filtered_df = filtered_df[filtered_df['temperature_c'] > threshold]
    
    st.dataframe(
        filtered_df[['server_id', 'row', 'rack', 'temperature_c', 'cpu_utilization', 'cooling_active']]
        .sort_values('temperature_c', ascending=False)
    )

elif page == "Predictions":
    st.title("🔮 Temperature Predictions")
    
    # Server selector
    servers = current_data['server_id'].unique()
    selected_server = st.selectbox("Select Server", servers)
    
    # Get server history
    server_history = sim_data[sim_data['server_id'] == selected_server].copy()
    
    if len(server_history) >= 24:
        # Get actual and predicted
        actual_temps = server_history['temperature_c'].values[-30:]
        
        # Make predictions for last few points
        predictions = []
        for i in range(len(server_history) - 24, len(server_history)):
            hist_slice = server_history.iloc[:i+1]
            pred = predictor.predict_temperature(hist_slice)
            predictions.append(pred if pred else actual_temps[i - (len(server_history) - len(predictions))])
        
        # Plot
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            y=actual_temps,
            mode='lines',
            name='Actual',
            line=dict(color='blue')
        ))
        fig.add_trace(go.Scatter(
            y=predictions[-len(actual_temps):],
            mode='lines',
            name='Predicted (30min ahead)',
            line=dict(color='red', dash='dash')
        ))
        fig.add_hline(y=threshold, line_dash="dot", line_color="red", 
                     annotation_text="Hotspot Threshold")
        
        fig.update_layout(
            title=f"Temperature: Actual vs Predicted - {selected_server}",
            xaxis_title="Time Steps (5-min intervals)",
            yaxis_title="Temperature (°C)",
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Insufficient history for predictions")
    
    # Batch predictions
    st.subheader("All Servers - Predicted Hotspots")
    predictions = predictor.predict_batch(current_data)
    if predictions:
        pred_df = pd.DataFrame([
            {'server_id': s, 'predicted_temp': t, 'is_hotspot': t > threshold}
            for s, t in predictions.items()
        ]).sort_values('predicted_temp', ascending=False)
        st.dataframe(pred_df)

else:  # Scheduler page
    st.title("⚡ Workload Scheduler")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Schedule New Task")
        task_size = st.selectbox("Task Size", ['small', 'medium', 'large'])
        
        if st.button("Find Best Server"):
            result = scheduler.schedule_task(current_data, task_size)
            if result:
                st.success(f" Schedule to {result['server_id']}")
                st.json(result)
            else:
                st.error("No suitable server found")
    
    with col2:
        st.subheader("Coolest Servers Available")
        coolest = scheduler.find_coolest_servers(current_data, n_servers=5)
        if coolest:
            cool_df = pd.DataFrame(coolest, columns=['server_id', 'predicted_temp'])
            st.dataframe(cool_df)
    
    # Placement history
    st.subheader("Placement History")
    stats = scheduler.get_placement_stats()
    if isinstance(stats, dict):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Tasks", stats['total_tasks'])
        with col2:
            st.metric("Avg Temp", f"{stats['avg_predicted_temp']:.1f}°C")
        with col3:
            st.metric("Most Used", stats['most_used_server'])
    
    # Simulate button
    if st.button("Simulate 5 Tasks"):
        results = scheduler.simulate_workload(current_data, n_tasks=5)
        st.dataframe(pd.DataFrame(results))