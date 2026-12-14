import time
import pandas as pd
from nba_api.stats.endpoints import leaguedashplayerstats, draftcombinestats


def generate_nba_seasons(start_year=1996, end_year=2025):
    """Generates NBA season strings like '1996-97', ..., '2025-26'."""
    return [f"{y}-{str(y + 1)[-2:]}" for y in range(start_year, end_year + 1)]


def fetch_season_all_players(season, max_retries=3):
    """Fetches Base, Advanced, and Scoring stats for ALL players in a given season."""
    api_calls = {
        'Base': 'PerGame',
        'Advanced': 'Totals',
        'Scoring': 'Totals'
    }

    dfs = {}
    for m_type, per_mode in api_calls.items():
        for attempt in range(1, max_retries + 1):
            try:
                time.sleep(0.6)
                endpoint = leaguedashplayerstats.LeagueDashPlayerStats(
                    season=season,
                    season_type_all_star='Regular Season',
                    measure_type_detailed_defense=m_type,
                    per_mode_detailed=per_mode,
                    timeout=30
                )
                dfs[m_type] = endpoint.get_data_frames()[0]
                break
            except Exception as e:
                if attempt < max_retries:
                    time.sleep(2 * attempt)
                else:
                    print(f"  Failed {season} [{m_type}]: {e}")

    if 'Base' not in dfs or dfs['Base'].empty:
        return pd.DataFrame()

    merged = dfs['Base'].copy()
    merge_keys = ['PLAYER_ID', 'PLAYER_NAME', 'TEAM_ID', 'TEAM_ABBREVIATION']

    for m_type in ['Advanced', 'Scoring']:
        if m_type in dfs and not dfs[m_type].empty:
            sub_df = dfs[m_type]
            overlap_cols = [c for c in sub_df.columns if c in merged.columns and c not in merge_keys]
            merged = pd.merge(merged, sub_df.drop(columns=overlap_cols), on=merge_keys, how='left')

    merged.insert(0, 'SEASON', season)
    return merged


def fetch_all_combine_data(max_retries=3):
    """Fetches all historical NBA Draft Combine measurements, drills, and shooting stats."""
    print("\nFetching NBA Draft Combine data (All Time)...")
    for attempt in range(1, max_retries + 1):
        try:
            time.sleep(0.6)
            combine_ep = draftcombinestats.DraftCombineStats(
                season_all_time='All Time',
                timeout=30
            )
            combine_df = combine_ep.get_data_frames()[0]
            if not combine_df.empty:
                return combine_df
        except Exception as e:
            if attempt < max_retries:
                time.sleep(2 * attempt)
            else:
                print(f"  Failed fetching All-Time Combine data: {e}")
    return pd.DataFrame()


def clean_combine_for_merge(combine_df):
    """Prepares Draft Combine DataFrame for a clean 1-to-many merge on PLAYER_ID."""
    if combine_df.empty:
        return pd.DataFrame()

    df = combine_df.copy()

    # Drop rows without a valid NBA PLAYER_ID (e.g., players who never signed/played in the NBA)
    df['PLAYER_ID'] = pd.to_numeric(df['PLAYER_ID'], errors='coerce')
    df = df.dropna(subset=['PLAYER_ID'])
    df = df[df['PLAYER_ID'] > 0].copy()
    df['PLAYER_ID'] = df['PLAYER_ID'].astype('int64')

    # If a player attended the Combine multiple times, keep their final (draft-year) appearance
    if 'SEASON' in df.columns:
        df = df.sort_values(['PLAYER_ID', 'SEASON']).drop_duplicates(subset=['PLAYER_ID'], keep='last')
    else:
        df = df.drop_duplicates(subset=['PLAYER_ID'], keep='last')

    # Drop redundant name columns and prefix all combine metrics with COMBINE_
    drop_cols = [c for c in ['TEMP_PLAYER_ID', 'FIRST_NAME', 'LAST_NAME', 'PLAYER_NAME'] if c in df.columns]
    df = df.drop(columns=drop_cols)
    df = df.rename(columns={c: f"COMBINE_{c}" for c in df.columns if c != 'PLAYER_ID'})

    return df


if __name__ == "__main__":
    timer_start = time.time()

    # 1. Fetch all post-1996 regular seasons (Base + Advanced + Scoring)
    seasons = generate_nba_seasons(start_year=1996, end_year=2025)
    print(f"Fetching {len(seasons)} NBA seasons ({seasons[0]} to {seasons[-1]})...")

    all_season_dfs = []
    for idx, season in enumerate(seasons, start=1):
        print(f"[{idx}/{len(seasons)}] Fetching season {season}...")
        season_df = fetch_season_all_players(season)
        if not season_df.empty:
            all_season_dfs.append(season_df)

    seasons_df = pd.concat(all_season_dfs, ignore_index=True)
    seasons_df = seasons_df.sort_values(['PLAYER_ID', 'SEASON']).reset_index(drop=True)

    # 2. Fetch and clean NBA Draft Combine data
    raw_combine_df = fetch_all_combine_data()
    if not raw_combine_df.empty:
        raw_combine_df.to_csv("nba_draft_combine_raw.csv", index=False, encoding="utf-8-sig")
        combine_clean_df = clean_combine_for_merge(raw_combine_df)

        # 3. Left-join Combine features onto every player-season row
        final_df = pd.merge(seasons_df, combine_clean_df, on='PLAYER_ID', how='left')
    else:
        print("Warning: Combine data was empty; saving season stats only.")
        final_df = seasons_df

    # 4. Save final merged dataset
    output_file = "nba_players_1996_to_2026_with_combine.csv"
    final_df.to_csv(output_file, index=False, encoding="utf-8-sig")

    matched_players = final_df.loc[final_df['COMBINE_SEASON'].notna(), 'PLAYER_ID'].nunique() if 'COMBINE_SEASON' in final_df.columns else 0
    print(f"\nSaved {len(final_df)} player-season rows across {final_df['PLAYER_ID'].nunique()} unique players to '{output_file}'.")
    print(f"Players with matched NBA Draft Combine records: {matched_players}")
    print(f"Total time taken: {time.time() - timer_start:.2f} seconds.")