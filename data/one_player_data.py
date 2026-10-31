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
            time.sleep(1.2)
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

def create_master_dataframe(dfs_dict):
    """Merges Base, Advanced, and Scoring DataFrames into one master DataFrame."""
    if not dfs_dict or 'Base' not in dfs_dict:
        return pd.DataFrame()
        
    df_base = dfs_dict['Base'].copy()
    
    # The 'GROUP_VALUE' column contains the season string (e.g., '2023-24')
    merge_key = 'GROUP_VALUE'
    master_df = df_base
    
    # Loop through the other dataframes to merge them into the master
    for stat_type in ['Advanced', 'Scoring']:
        if stat_type in dfs_dict:
            df_to_merge = dfs_dict[stat_type].copy()
            
            overlapping_cols = set(master_df.columns).intersection(set(df_to_merge.columns))
            cols_to_drop = [col for col in overlapping_cols if col != merge_key]
            df_to_merge = df_to_merge.drop(columns=cols_to_drop)
            
            master_df = pd.merge(master_df, df_to_merge, on=merge_key, how='left')
    return master_df

def flatten(df,player_name):
    """Flattens first three seasons of data"""
    df = df.sort_values('GROUP_VALUE').reset_index(drop=True)
    
    df_first_3=df.head(3).copy()
    flattened_data={}
    flattened_data['PLAYER_NAME'] = player_name
    for idx, row in df_first_3.iterrows():
        year_suffix = f"_Y{idx + 1}" 
        
        for col in df.columns:
            if col != 'GROUP_VALUE': 
                flattened_data[f"{col}{year_suffix}"] = row[col]
                
    return pd.DataFrame([flattened_data])


if __name__ == "__main__":
    player_target = 'Stephen Curry'
    
    nba_players = players.get_players()
    curry_id = next((p['id'] for p in nba_players if p['full_name'] == player_target), None)
    if curry_id:
        print(f"Άντληση δεδομένων για {player_target} ...")
        raw_data_dict = get_player_data(curry_id)
        
        master_stats_df = create_master_dataframe(raw_data_dict)
        
        # Εφαρμογή της λογικής των 3 πρώτων σεζόν σε μία γραμμή
        wide_df = flatten(master_stats_df, player_target)
        
        print("\n--- ΤΕΛΙΚΟ ΜΟΡΦΟΠΟΙΗΜΕΝΟ DATAFRAME ---")
        print(f"Γραμμές: {wide_df.shape[0]} (Ο παίκτης), Στήλες: {wide_df.shape[1]}")
        
        # Εμφάνιση δείγματος από το Έτος 1, 2 και 3
        print("\nΔείγμα πόντων (PTS) ανά έτος:")
        print(wide_df[['PTS_Y1', 'PTS_Y2', 'PTS_Y3']].to_string(index=False))
        
        wide_df.to_csv("stats.csv", index=False)