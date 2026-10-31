import pandas as pd

data = {
    'player_name':['Stephen Curry','LeBron James'],
    'ppg': [25.0, 27.0],
    'apg': [6.0, 7.0],
    'rpg': [5.0, 8.0]
}
df = pd.DataFrame(data)

df.to_parquet('nba_stats.parquet', engine='pyarrow')

df_load = pd.read_parquet('nba_stats.parquet', engine='pyarrow')
print(df_load)
