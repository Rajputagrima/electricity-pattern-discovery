import pandas as pd
import numpy as np

def build_daily_curves(df):
    df['date'] = pd.to_datetime(df['timestamp']).dt.date
    daily_curves = {}
    for household in df['household'].unique():
        hh_data = df[df['household'] == household].copy()
        hh_data = hh_data.sort_values('timestamp')
        curves = []
        dates = []
        for date, group in hh_data.groupby('date'):
            if len(group) == 24:
                curves.append(group['consumption_kw'].values)
                dates.append(date)
        daily_curves[household] = {'curves': curves, 'dates': dates}
    return daily_curves