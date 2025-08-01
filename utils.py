import pandas as pd

def append_row(df: pd.DataFrame, row: dict, max_len=500):
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    if len(df) > max_len:
        df = df.iloc[-max_len:].reset_index(drop=True)
    return df
