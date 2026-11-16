import pandas as pd
import time
from nba_api.stats.static import players
from nba_api.stats.endpoints import playerdashboardbyyearoveryear

def get_player_data(player_id):
    """Fetches player dashboard data and returns a dictionary of DataFrames."""
    api_calls = {
        'Base': 'PerGame',
        'Advanced': 'Totals',
        'Scoring': 'Totals'
    }
    
    dfs = {}
    for m_type, per_mode in api_calls.items():
        try:
            time.sleep(0.2)
            dashboard = playerdashboardbyyearoveryear.PlayerDashboardByYearOverYear(
                player_id=player_id,
                measure_type_detailed=m_type,
                per_mode_detailed=per_mode
            )
            # Index 1 is the Year-Over-Year data where each row is a season
            dfs[m_type] = dashboard.get_data_frames()[1] 
        except Exception as e:
            print(f"Error fetching {m_type}: {e}")

    return dfs

if __name__=="__main__":
    all_players = players.get_players()
    print(f"Total players found: {len(all_players)}")
    dataset={}
    timer_start = time.time()
    for id in [player['id'] for player in all_players]:
        player_data = get_player_data(id)
        dataset[id] = player_data
    timer_end = time.time()
    print(f"Dataset created with {len(dataset)} players.")
    print(f"Time taken: {timer_end - timer_start:.2f} seconds.")
    print(f"Sample player data for {list(dataset.keys())[0]}:")
    print(dataset[list(dataset.keys())[0]])