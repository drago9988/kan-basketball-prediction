import pandas as pd
import time
from nba_api.stats.static import players
from nba_api.stats.endpoints import playerdashboardbyyearoveryear, draftcombinestats

def get_rookie_master_row(player_id, player_name):
    """
    Αντλεί Base (PerGame), Advanced και Scoring στατιστικά,
    και επιστρέφει μία ενιαία γραμμή με τη ρούκι σεζόν του παίκτη.
    """
    # Χρησιμοποιούμε PerGame για το Base (ώστε το NBA_FANTASY_PTS να είναι ανά αγώνα)
    # και Totals για τα Advanced/Scoring (καθώς είναι ήδη ποσοστά/κανονικοποιημένα).
    api_calls = {
        'Base': 'PerGame',
        'Advanced': 'Totals',
        'Scoring': 'Totals'
    }
    
    dfs = {}
    
    for m_type, per_mode in api_calls.items():
        try:
            time.sleep(1.2) # Απαραίτητη καθυστέρηση για αποφυγή IP Ban
            dashboard = playerdashboardbyyearoveryear.PlayerDashboardByYearOverYear(
                player_id=player_id,
                measure_type_detailed=m_type,
                per_mode_detailed=per_mode
            )
            df = dashboard.get_data_frames()[1]
            
            if df.empty:
                return None
            
            # Ταξινόμηση χρονολογικά για να έρθει η ρούκι σεζόν στην 1η γραμμή
            dfs[m_type] = df.sort_values(by='GROUP_VALUE').reset_index(drop=True).iloc[0:1].copy()
            
        except Exception as e:
            print(f"Σφάλμα κατά την άντληση για τον {player_name} ({m_type}): {e}")
            return None
            
    rookie_base = dfs['Base']
    rookie_adv = dfs['Advanced']
    rookie_scoring = dfs['Scoring']
    
    # Καθαρισμός διπλότυπων στηλών για να μην "σκάσει" το merge με suffixes (_x, _y)
    cols_to_drop_adv = [col for col in ['AGE', 'GP', 'W', 'L', 'W_PCT', 'MIN', 'FGM', 'FGA', 'FG_PCT'] if col in rookie_adv.columns]
    rookie_adv = rookie_adv.drop(columns=cols_to_drop_adv)
    
    cols_to_drop_scoring = [col for col in ['AGE', 'GP', 'W', 'L', 'W_PCT', 'MIN', 'FGM', 'FGA', 'FG_PCT', 'FG3M', 'FG3A', 'FG3_PCT'] if col in rookie_scoring.columns]
    rookie_scoring = rookie_scoring.drop(columns=cols_to_drop_scoring)

    # Merge ΜΟΝΟ με βάση τη σεζόν (GROUP_VALUE) για αποφυγή του KeyError: 'PLAYER_ID'
    master_row = pd.merge(rookie_base, rookie_adv, on='GROUP_VALUE', how='inner')
    master_row = pd.merge(master_row, rookie_scoring, on='GROUP_VALUE', how='inner')
    
    # Προσθήκη αναγνωριστικών στην αρχή του πίνακα
    master_row.insert(0, 'PLAYER_ID', player_id)
    master_row.insert(1, 'PLAYER_NAME', player_name)
    
    return master_row

def get_draft_combine_data(season_year):
    """
    Αντλεί τα σωματομετρικά χαρακτηριστικά (Physicals) όλων των παικτών 
    που συμμετείχαν στο Draft Combine μιας συγκεκριμένης χρονιάς.
    """
    try:
        time.sleep(1.2)
        combine = draftcombinestats.DraftCombineStats(season_all_time=season_year)
        df_combine = combine.get_data_frames()[0]
        return df_combine
    except Exception as e:
        print(f"Σφάλμα κατά την άντληση του Draft Combine ({season_year}): {e}")
        return pd.DataFrame()

# ==========================================
# ΠΑΡΑΔΕΙΓΜΑ ΕΚΤΕΛΕΣΗΣ (ΚΥΡΙΩΣ ΠΡΟΓΡΑΜΜΑ)
# ==========================================
if __name__ == "__main__":
    # 1. Εύρεση Παίκτη
    nba_players = players.get_players()
    curry = [p for p in nba_players if p['full_name'] == 'Stephen Curry'][0]
    
    print(f"Δημιουργία δεδομένων εκπαίδευσης για: {curry['full_name']}...\n")
    
    # 2. Άντληση της Master Row με τα αγωνιστικά στατιστικά
    rookie_df = get_rookie_master_row(curry['id'], curry['full_name'])
    
    if rookie_df is not None:
        rookie_season = rookie_df['GROUP_VALUE'].iloc[0]
        print(f"✓ Βρέθηκε η Ρούκι Σεζόν: {rookie_season}")
        print(f"✓ Συνολικά Features: {rookie_df.shape[1]}\n")
        
        # Εμφάνιση κρίσιμων μεταβλητών (συμπεριλαμβανομένου του Fantasy Points Per Game)
        target_cols = ['PLAYER_NAME', 'MIN', 'PTS', 'TS_PCT', 'USG_PCT', 'PCT_PTS_3PT','NBA_FANTASY_PTS']
        print("--- Δείγμα Αγωνιστικών Χαρακτηριστικών (X) ---")
        print(rookie_df[[col for col in target_cols if col in rookie_df.columns]].to_string(index=False))
        print("\n")
        
        # 3. Άντληση των Εργομετρικών (Physicals)
        print(f"Αναζήτηση δεδομένων Draft Combine για τη σεζόν {rookie_season}...")
        combine_df = get_draft_combine_data(rookie_season)
        
        if not combine_df.empty:
            player_physicals = combine_df[combine_df['PLAYER_NAME'] == curry['full_name']]
            
            if not player_physicals.empty:
                print("--- Εργομετρικά Δεδομένα ---")
                phys_cols = ['HEIGHT_WO_SHOES', 'WEIGHT', 'WINGSPAN', 'MAX_VERTICAL_LEAP']
                print(player_physicals[[col for col in phys_cols if col in player_physicals.columns]].to_string(index=False))
            else:
                print("Ο παίκτης δεν βρέθηκε στα αρχεία του Draft Combine (Missing Values).")