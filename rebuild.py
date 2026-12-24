from pathlib import Path
import os, subprocess, sys
from zipfile import ZipFile
import pandas as pd
os.chdir(Path(__file__).resolve().parent)
os.environ['MPLBACKEND']='Agg'
for script,log in [('analyse.py','analysis.txt'),('visuals.py','verification.txt')]:
    with open(log,'w') as out:
        subprocess.run([sys.executable,script],stdout=out,check=True)
a=pd.read_csv('data/full/split.csv')
b=pd.read_csv(ZipFile(next(Path('data').glob('CS*zip'))).open('split.csv'))
rows=[]
for name,d,col in [('ConvNeSe-T, by image',a,'Path'),('MobileNetV3-Small, by track',b,'file')]:
    tr,va=[d.loc[d.split.eq(part),col] for part in ('train','validation')]
    def tracks(paths):
        return set(paths.str.rsplit('_',n=1).str[0])
    rows.append(f'{name} & {len(tr):,} & {len(va):,} & {len(tracks(tr)&tracks(va)):,}'+chr(92)*2)
Path('audit.tex').write_text('\\begin{tabular}{@{}lrrr@{}}\\toprule\nSplit & Training & Validation & Shared tracks\\\\\\midrule\n'+'\n'.join(rows)+'\\bottomrule\n\\end{tabular}')
print(*rows,sep='\n')
print('Rebuilt the split audit, nine tables and eight figures.')
