import pandas as pd
import requests
import io
import time

def get_bpm_from_bball_ref(season_year):
    url = f"https://www.basketball-reference.com/leagues/NBA_{season_year}_advanced.html"
    
    # Το "κλειδί" της λύσης: Λέμε στο site ότι είμαστε ένας κανονικός Chrome Browser
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    
    try:
        # 1. Κατεβάζουμε πρώτα εμείς το HTML της σελίδας
        response = requests.get(url, headers=headers)
        
        # Ελέγχουμε αν μας έκοψε το site (π.χ. επιστρέφει κωδικό 429)
        if response.status_code != 200:
            print(f"Αποτυχία σύνδεσης! Ο server απάντησε με κωδικό: {response.status_code}")
            return None
            
        # 2. Περνάμε το HTML στο pandas (χρησιμοποιούμε io.StringIO για συμβατότητα με νεότερες εκδόσεις)
        dfs = pd.read_html(io.StringIO(response.text), attrs={'id': 'advanced_stats'})
        df = dfs[0] 
        
        # 3. Αφαίρεση των ενδιάμεσων επικεφαλίδων
        df = df[df['Player'] != 'Player'].copy()
        
        team_col = 'Tm' if 'Tm' in df.columns else 'Team'
        target_columns = ['Player', team_col, 'Age', 'G', 'MP', 'BPM']
        df_clean = df[target_columns].copy()
        df_clean = df_clean.rename(columns={team_col: 'Tm'})
        
        numeric_cols = ['Age', 'G', 'MP', 'BPM']
        df_clean[numeric_cols] = df_clean[numeric_cols].apply(pd.to_numeric, errors='coerce')
        df_clean = df_clean.drop_duplicates(subset=['Player'], keep='first')
        
        return df_clean.reset_index(drop=True)

    except Exception as e:
        print(f"Σφάλμα κατά την άντληση: {e}")
        return None

# --- ΠΑΡΑΔΕΙΓΜΑ ΕΚΤΕΛΕΣΗΣ ---
if __name__ == "__main__":
    έτος = 2024
    
    print(f"Άντληση δεδομένων BPM για τη σεζόν {έτος}...")
    bpm_data = get_bpm_from_bball_ref(έτος)
    
    if bpm_data is not None:
        top_bpm = bpm_data.sort_values(by='BPM', ascending=False).head(10)
        print("\nΟι 10 παίκτες με το υψηλότερο BPM:\n")
        print(top_bpm.to_string(index=False))