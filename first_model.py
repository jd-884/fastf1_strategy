import streamlit as st
import fastf1
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import logging
from typing import List, Dict, Tuple

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Setup FastF1 cache
fastf1.Cache.enable_cache("f1_cache")

def load_race_data(season: int, round_num: int, driver: str) -> Tuple[pd.DataFrame, fastf1.core.Session, str]:
    """Load and validate race data for given season, round, and driver."""
    with st.spinner("Loading race data..."):
        try:
            session = fastf1.get_session(season, round_num, 'R')
            session.load(telemetry=True, laps=True, weather=True)
            st.info("Race session loaded successfully.")
            
            # Get driver name for display
            driver_info = session.results[session.results['Abbreviation'] == driver]
            if driver_info.empty:
                raise ValueError(f"Driver {driver} not found in race data.")
            driver_name = driver_info['Abbreviation'].iloc[0]
            
            # Extract all laps to capture full race
            laps = session.laps.pick_driver(driver)
            if laps.empty:
                raise ValueError(f"No lap data for {driver} in {season} Round {round_num}")
            
            laps = laps.reset_index()
            laps["LapTime(s)"] = laps["LapTime"].dt.total_seconds()
            
            # Identify pit stops
            laps['Pit'] = False
            if 'PitInTime' in laps.columns:
                laps['Pit'] = laps['PitInTime'].notna()
            elif 'PitOutTime' in laps.columns:
                laps['Pit'] = laps['PitOutTime'].notna()
            
            # Add weather data
            if 'Weather' in session.weather_data.columns:
                laps = laps.merge(session.weather_data[['Time', 'Rainfall']], on='Time', how='nearest')
                laps['IsWet'] = laps['Rainfall'] > 0
            else:
                laps['IsWet'] = False
            
            # Filter out invalid lap times
            laps = laps[laps['LapTime(s)'].notna() & (laps['LapTime(s)'] < 300)]
            total_time = laps['LapTime(s)'].sum()
            st.info(f"Loaded {len(laps)} laps for {driver_name} (Total: {total_time:.1f}s, Avg: {total_time/len(laps):.1f}s/lap)")
            return laps, session, driver_name
        except Exception as e:
            logger.error(f"Error loading race data: {str(e)}")
            st.error(f"Failed to load race data: {str(e)}")
            raise

def train_model(laps: pd.DataFrame) -> Tuple[RandomForestRegressor, List[str], float]:
    """Train RandomForest model for lap time prediction."""
    with st.spinner("Training model..."):
        try:
            # Features: LapNumber, TyreLife, IsWet, Position, AirTemp, CompoundNumeric
            features = ["LapNumber", "TyreLife", "IsWet"]
            if 'Position' in laps.columns:
                features.append("Position")
            if 'AirTemp' in laps.columns:
                features.append("AirTemp")
            laps['CompoundNumeric'] = laps['Compound'].map({'SOFT': 1, 'MEDIUM': 2, 'HARD': 3, 'INTERMEDIATE': 4, 'WET': 5}).fillna(2)
            features.append("CompoundNumeric")
            
            X = laps[features].copy()
            y = laps["LapTime(s)"]
            
            # Handle missing data
            X.fillna({'AirTemp': X['AirTemp'].mean() if 'AirTemp' in X else 25.0, 'Position': 1}, inplace=True)
            
            # Train-test split
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # RandomForest model
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            
            y_pred = model.predict(X_test)
            rmse = mean_squared_error(y_test, y_pred) ** 0.5
            mae = np.mean(np.abs(y_pred - y_test))
            
            st.info(f"Model trained - RMSE: {rmse:.2f}s, MAE: {mae:.2f}s")
            st.info(f"Average actual lap: {y.mean():.2f}s, Predicted avg: {y_pred.mean():.2f}s")
            return model, features, rmse
        except Exception as e:
            logger.error(f"Error training model: {str(e)}")
            st.error(f"Failed to train model: {str(e)}")
            raise

def simulate_strategy(
    model: RandomForestRegressor,
    feature_names: List[str],
    total_laps: int,
    pit_laps: List[int],
    compounds: List[str],
    pit_loss: float = 20.0,  # Adjusted for McLaren's fast pits
    out_lap_penalty: float = 2.0,
    wet_factor: float = 1.0,
    safety_car_laps: List[int] = []
) -> List[float]:
    """Simulate race strategy with wet conditions and safety car adjustments."""
    try:
        if len(compounds) != len(pit_laps) + 1:
            raise ValueError("Number of compounds must be number of pit stops + 1")
        
        if max(pit_laps, default=0) >= total_laps or min(pit_laps, default=1) < 1:
            raise ValueError(f"Pit laps must be between 1 and {total_laps-1}")
        
        strategy = []
        stint = 0
        tyre_life = 1
        compound = compounds[0]
        compound_num = {'SOFT': 1, 'MEDIUM': 2, 'HARD': 3, 'INTERMEDIATE': 4, 'WET': 5}.get(compound, 2)
        
        for lap in range(1, total_laps + 1):
            row = pd.DataFrame({col: 0 for col in feature_names}, index=[0])
            row["LapNumber"] = lap
            row["TyreLife"] = tyre_life
            row["CompoundNumeric"] = compound_num
            row["IsWet"] = wet_factor > 1.0
            if 'AirTemp' in feature_names:
                row["AirTemp"] = 25.0
            if 'Position' in feature_names:
                row["Position"] = 1
            
            lap_time = model.predict(row)[0] * wet_factor
            
            # Safety car adjustment
            if lap in safety_car_laps:
                lap_time *= 1.2  # 20% slower under SC
            
            # Tire degradation
            if tyre_life > 15:
                lap_time += (tyre_life - 15) * 0.15
                
            if lap in pit_laps:
                lap_time += pit_loss
                stint += 1
                compound = compounds[stint]
                compound_num = {'SOFT': 1, 'MEDIUM': 2, 'HARD': 3, 'INTERMEDIATE': 4, 'WET': 5}.get(compound, 2)
                tyre_life = 1
            elif (lap - 1) in pit_laps:
                lap_time += out_lap_penalty
            
            strategy.append(lap_time)
            tyre_life += 1
        
        return strategy
    except Exception as e:
        logger.error(f"Error simulating strategy: {str(e)}")
        raise

def create_lap_time_plot(
    laps: pd.DataFrame,
    strategies: List[Dict],
    driver: str,
    season: int,
    round_num: int,
    race_name: str,
    y_range_factor: float,
    show_grid: bool
) -> go.Figure:
    """Create Plotly visualization for lap times."""
    fig = go.Figure()
    
    total_actual = laps['LapTime(s)'].sum()
    hover_text = [
        f"Lap {lap} | Time: {time:.2f}s" + (" | PIT!" if pit else "") + (f" | Wet: {wet}" if 'IsWet' in laps else "")
        for lap, time, pit, wet in zip(laps['LapNumber'], laps['LapTime(s)'], laps['Pit'], laps.get('IsWet', [False]*len(laps)))
    ]
    
    fig.add_trace(go.Scatter(
        x=laps['LapNumber'],
        y=laps['LapTime(s)'],
        mode='markers+lines',
        name=f"Actual Laps | Total: {total_actual:.1f}s",
        hovertext=hover_text,
        hoverinfo="text",
        line=dict(color='cyan'),
        marker=dict(size=8)
    ))
    
    pit_laps_df = laps[laps['Pit']]
    if not pit_laps_df.empty:
        fig.add_trace(go.Scatter(
            x=pit_laps_df['LapNumber'],
            y=pit_laps_df['LapTime(s)'],
            mode='markers',
            marker=dict(color='red', size=10, symbol='circle'),
            name="Pit Stops"
        ))
    
    colors = ['#FF9900', '#00FF99', '#FF33CC']
    for idx, strategy in enumerate(strategies):
        times = strategy['times']
        total_time = sum(times)
        pit_laps = strategy['pit_laps']
        compounds = strategy['compounds']
        
        fig.add_trace(go.Scatter(
            x=list(range(1, len(times)+1)),
            y=times,
            mode="lines",
            name=f"Sim: {len(pit_laps)} Stop(s) {pit_laps} | {compounds} | Total {total_time:.1f}s",
            line=dict(color=colors[idx % len(colors)])
        ))
        
        fig.add_annotation(
            x=len(times), y=times[-1],
            text=f"{len(pit_laps)}-stop: {total_time:.1f}s",
            showarrow=True, arrowhead=2, ax=-40, ay=(-40 if idx % 2 == 0 else 40),
            bgcolor="black", font=dict(color="white")
        )
    
    all_times = laps['LapTime(s)'].tolist() + [t for s in strategies for t in s['times']]
    y_min = min(all_times) * (1 - y_range_factor)
    y_max = max(all_times) * (1 + y_range_factor)
    
    fig.update_layout(
        title=f"Lap Times for {driver} ({season} {race_name})",
        xaxis_title="Lap Number",
        yaxis_title="Lap Time (s)",
        yaxis=dict(range=[y_min, y_max], showgrid=show_grid),
        xaxis=dict(showgrid=show_grid),
        template="plotly_dark",
        legend_title="Strategies",
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(0,0,0,0.3)", bordercolor="white", borderwidth=1),
        margin=dict(l=50, r=50, t=80, b=50)
    )
    
    return fig

def create_cumulative_plot(
    laps: pd.DataFrame,
    strategies: List[Dict],
    driver: str,
    season: int,
    round_num: int,
    race_name: str,
    y_range_factor: float,
    show_grid: bool
) -> go.Figure:
    """Create Plotly visualization for cumulative times."""
    fig = go.Figure()
    
    total_actual = laps['LapTime(s)'].sum()
    fig.add_trace(go.Scatter(
        x=laps['LapNumber'],
        y=laps['LapTime(s)'].cumsum(),
        mode='lines',
        name=f"Actual Cumulative | Total: {total_actual:.1f}s",
        line=dict(color='cyan', dash='dash')
    ))
    
    colors = ['#FF9900', '#00FF99', '#FF33CC']
    for idx, strategy in enumerate(strategies):
        times = strategy['times']
        total_time = sum(times)
        pit_laps = strategy['pit_laps']
        compounds = strategy['compounds']
        
        fig.add_trace(go.Scatter(
            x=list(range(1, len(times)+1)),
            y=np.cumsum(times),
            mode='lines',
            name=f"Sim: {len(pit_laps)} Stop(s) {pit_laps} | {compounds} | Total {total_time:.1f}s",
            line=dict(color=colors[idx % len(colors)], dash='dash')
        ))
        
        fig.add_annotation(
            x=len(times), y=sum(times),
            text=f"{len(pit_laps)}-stop: {total_time:.1f}s",
            showarrow=True, arrowhead=2, ax=-40, ay=(-40 if idx % 2 == 0 else 40),
            bgcolor="black", font=dict(color="white")
        )
    
    all_cum_times = laps['LapTime(s)'].cumsum().tolist() + [sum(s['times'][:i+1]) for s in strategies for i in range(len(s['times']))]
    y_min = min(all_cum_times) * (1 - y_range_factor)
    y_max = max(all_cum_times) * (1 + y_range_factor)
    
    fig.update_layout(
        title=f"Cumulative Times for {driver} ({season} {race_name})",
        xaxis_title="Lap Number",
        yaxis_title="Cumulative Time (s)",
        yaxis=dict(range=[y_min, y_max], showgrid=show_grid),
        xaxis=dict(showgrid=show_grid),
        template="plotly_dark",
        legend_title="Strategies",
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(0,0,0,0.3)", bordercolor="white", borderwidth=1),
        margin=dict(l=50, r=50, t=80, b=50)
    )
    
    return fig

def get_race_list(season: int) -> List[Dict]:
    """Get list of races for a given season."""
    with st.spinner("Fetching race list..."):
        try:
            events = fastf1.get_event_schedule(season)
            races = [{'round': row['RoundNumber'], 'name': row['EventName']} for _, row in events.iterrows() if row['Session5'] == 'Race']
            if not races:
                st.warning(f"No races found for season {season}. Try another season.")
                return []
            st.info(f"Found {len(races)} races for season {season}.")
            return races
        except Exception as e:
            logger.error(f"Error fetching race list: {str(e)}")
            st.error(f"Failed to fetch race list: {str(e)}")
            return []

def get_driver_list(season: int, round_num: int) -> List[Dict]:
    """Get list of drivers for a given race."""
    with st.spinner("Fetching driver list..."):
        try:
            session = fastf1.get_session(season, round_num, 'R')
            session.load()
            drivers = [
                {'number': row['DriverNumber'], 'name': row['Abbreviation']}
                for _, row in session.results.iterrows()
            ]
            if not drivers:
                st.warning(f"No drivers found for season {season}, round {round_num}.")
                return []
            st.info(f"Found {len(drivers)} drivers for the selected race.")
            return drivers
        except Exception as e:
            logger.error(f"Error fetching driver list: {str(e)}")
            st.error(f"Failed to fetch driver list: {str(e)}")
            return []

def main():
    st.title("F1 Pit Stop Strategy Simulator")

    # Season selection
    seasons = list(range(2018, 2026))
    season = st.selectbox("Select Season", seasons, index=len(seasons)-1)

    # Race selection
    races = get_race_list(season)
    if not races:
        st.stop()
    race_names = [r['name'] for r in races]
    race_selection = st.selectbox("Select Race", race_names)
    round_num = next(r['round'] for r in races if r['name'] == race_selection)

    # Driver selection
    drivers = get_driver_list(season, round_num)
    if not drivers:
        st.stop()
    driver_names = [d['name'] for d in drivers]
    driver_selection = st.selectbox("Select Driver", driver_names)

    # Race-specific settings
    st.subheader("Race Conditions")
    wet_conditions = st.checkbox("Simulate Wet Conditions (e.g., 2025 Australia)", value=True)
    safety_car_laps_input = st.text_input("Safety Car Laps (comma-separated, e.g., 1,2,10,11,12)", "1,2,10,11,12")
    wet_factor = 1.05 if wet_conditions else 1.0
    try:
        safety_car_laps = [int(x) for x in safety_car_laps_input.split(",") if x.strip()]
    except ValueError:
        st.error("Invalid safety car laps. Use comma-separated integers.")
        safety_car_laps = []

    # Graph settings
    st.subheader("Graph Settings")
    y_range_factor = st.slider("Y-Axis Zoom Factor", 0.05, 0.5, 0.1, step=0.05)
    show_grid = st.checkbox("Show Gridlines", value=True)

    # Strategy inputs
    st.subheader("Define Strategies")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        pit_laps_1 = st.text_input("Pit Laps for Strategy 1 (comma-separated, e.g., 15)", "15")
        compounds_1 = st.text_input("Compounds for Strategy 1 (comma-separated, e.g., SOFT,MEDIUM)", "SOFT,MEDIUM")
    
    with col2:
        pit_laps_2 = st.text_input("Pit Laps for Strategy 2 (comma-separated, e.g., 12,30)", "12,30")
        compounds_2 = st.text_input("Compounds for Strategy 2 (comma-separated, e.g., SOFT,MEDIUM,HARD)", "INTERMEDIATE,MEDIUM,HARD")
    
    with col3:
        pit_laps_3 = st.text_input("Pit Laps for Strategy 3 (comma-separated, e.g., 10,25)", "")
        compounds_3 = st.text_input("Compounds for Strategy 3 (comma-separated, e.g., INTERMEDIATE,HARD)", "")

    if st.button("Run Simulation"):
        with st.spinner("Running simulation..."):
            try:
                # Parse strategy inputs
                strategies = []
                for idx, (pit_laps_str, compounds_str) in enumerate([
                    (pit_laps_1, compounds_1),
                    (pit_laps_2, compounds_2),
                    (pit_laps_3, compounds_3)
                ], 1):
                    if pit_laps_str.strip() and compounds_str.strip():
                        try:
                            pit_laps = [int(x) for x in pit_laps_str.split(",") if x.strip()]
                            compounds = [x.strip().upper() for x in compounds_str.split(",") if x.strip()]
                            for c in compounds:
                                if c not in ['SOFT', 'MEDIUM', 'HARD', 'INTERMEDIATE', 'WET']:
                                    raise ValueError(f"Invalid compound in Strategy {idx}: {c}. Use SOFT, MEDIUM, HARD, INTERMEDIATE, or WET.")
                            strategies.append({'pit_laps': pit_laps, 'compounds': compounds, 'times': None})
                        except ValueError as e:
                            st.error(f"Invalid input for Strategy {idx}: {str(e)}")
                            return

                if not strategies:
                    st.error("Please provide at least one valid strategy.")
                    return

                # Load data
                laps, session, driver_name = load_race_data(season, round_num, driver_selection)
                total_laps = int(laps["LapNumber"].max())
                st.write(f"**Race Info**: {driver_name}, {season} {race_selection}, {total_laps} laps, Actual Total Time: {laps['LapTime(s)'].sum():.1f}s")

                # Train model
                model, feature_names, rmse = train_model(laps)
                st.write(f"**Model RMSE**: {rmse:.2f}s")

                # Simulate strategies
                for idx, strategy in enumerate(strategies, 1):
                    strategy['times'] = simulate_strategy(
                        model, feature_names, total_laps,
                        strategy['pit_laps'], strategy['compounds'],
                        wet_factor=wet_factor, safety_car_laps=safety_car_laps
                    )
                    st.write(f"**Strategy {idx}** ({len(strategy['pit_laps'])} stop(s) at {strategy['pit_laps']} | {strategy['compounds']}): "
                            f"Total time: {sum(strategy['times']):.1f}s")

                # Create and display plots
                st.subheader("Lap Time Plot")
                lap_time_fig = create_lap_time_plot(laps, strategies, driver_name, season, round_num, race_selection, y_range_factor, show_grid)
                st.plotly_chart(lap_time_fig, use_container_width=True)

                st.subheader("Cumulative Time Plot")
                cumulative_fig = create_cumulative_plot(laps, strategies, driver_name, season, round_num, race_selection, y_range_factor, show_grid)
                st.plotly_chart(cumulative_fig, use_container_width=True)

            except Exception as e:
                st.error(f"Error running simulation: {str(e)}")
                logger.error(f"Simulation error: {str(e)}")

if __name__ == "__main__":
    main()