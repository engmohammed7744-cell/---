"""Member 4: Outlier analysis on Member 3's unscaled TRAINING data.
Run: python member4_outlier_analysis.py
Keep processed/train_clean_unscaled.csv alongside this script.
No data is changed, capped, or deleted.
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'processed' / 'train_clean_unscaled.csv'
OUT = ROOT / 'outlier_results'
OUT.mkdir(exist_ok=True)
df = pd.read_csv(DATA)
NUMERIC = ['Administrative','Administrative_Duration','Informational',
           'Informational_Duration','ProductRelated','ProductRelated_Duration',
           'BounceRates','ExitRates','PageValues','SpecialDay']
NONZERO_IQR = {'Informational','Informational_Duration','PageValues'}
flags = pd.DataFrame(False, index=df.index, columns=NUMERIC)
rows = []
for col in NUMERIC:
    source = df.loc[df[col] > 0, col] if col in NONZERO_IQR else df[col]
    q1, q3 = source.quantile([.25,.75])
    iqr = q3 - q1
    if iqr > 0:
        low, high = q1 - 1.5*iqr, q3 + 1.5*iqr
        flags[col] = (df[col] < low) | (df[col] > high)
        method = 'IQR on positive values' if col in NONZERO_IQR else 'Standard IQR'
    else:
        low = high = float('nan')
        method = 'Not assessed (bounded 0–1, IQR=0)' if col == 'SpecialDay' else 'IQR=0'
    rows.append({'Attribute':col,'Method':method,'Reference observations':len(source),
                 'Q1':q1,'Q3':q3,'IQR':iqr,'Lower bound':low,'Upper bound':high,
                 'Flagged sessions':int(flags[col].sum()),
                 'Flagged (% of all train)':round(flags[col].mean()*100,2)})
pd.DataFrame(rows).to_csv(OUT/'outlier_summary_final.csv', index=False)
flags.to_csv(OUT/'outlier_flags.csv', index=False)
revenue = df['Revenue'].astype(int)
for label, cols in [('original_six', [c for c in NUMERIC if c not in NONZERO_IQR and c != 'SpecialDay']),
                    ('expanded_nine', [c for c in NUMERIC if c != 'SpecialDay'])]:
    any_flag = flags[cols].any(axis=1)
    result = pd.DataFrame([{'Analysis':label,'Group':group,'Sessions':int(mask.sum()),
                            'Purchases':int(revenue[mask].sum()),
                            'Purchase rate (%)':round(100*revenue[mask].mean(),2)}
                           for group, mask in [('Flagged',any_flag),('Not flagged',~any_flag)]])
    result.to_csv(OUT/f'purchase_comparison_{label}.csv',index=False)
    print('\n',result.to_string(index=False))
checks = pd.DataFrame([
 {'Check':'Negative values in 10 numeric features','Result':int((df[NUMERIC]<0).sum().sum())},
 {'Check':'BounceRates outside [0,1]','Result':int((~df.BounceRates.between(0,1)).sum())},
 {'Check':'ExitRates outside [0,1]','Result':int((~df.ExitRates.between(0,1)).sum())},
 {'Check':'Maximum ProductRelated_Duration (seconds)','Result':float(df.ProductRelated_Duration.max())},
 {'Check':'Count at maximum ProductRelated_Duration','Result':int((df.ProductRelated_Duration==df.ProductRelated_Duration.max()).sum())},
 {'Check':'Maximum ExitRates','Result':float(df.ExitRates.max())},
])
checks.to_csv(OUT/'validation_checks.csv',index=False)
fig, axes = plt.subplots(1,3,figsize=(12,4))
for ax,col in zip(axes,['ProductRelated','ProductRelated_Duration','ExitRates']):
    ax.boxplot(df[col],showfliers=True)
    ax.set_title(col.replace('_','\n'))
    ax.set_xticks([])
fig.suptitle('Training-set outlier inspection (original units)')
fig.tight_layout()
fig.savefig(OUT/'outlier_boxplots.png',dpi=160,bbox_inches='tight')
plt.close(fig)
print('\nSaved results to', OUT)
