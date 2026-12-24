import pandas as pd, numpy as np, zipfile,io
from PIL import Image
from scipy.stats import t
from pathlib import Path
p=pd.read_csv(zipfile.ZipFile(next(Path('data').glob('CS*zip'))).open('test_predictions.csv'))
q=pd.read_csv('data/full/test_predictions.csv').set_index('Path').loc[p.file]
y=p.label.to_numpy()
g=pd.read_csv('gt.csv',sep=';').set_index('Filename').loc[p.file.str[-9:].str.replace('png','ppm')]
assert np.array_equal(g.ClassId,y) and np.array_equal(q.Actual,y)
p['full']=q.Predicted.to_numpy()
print(p.iloc[[122,254]].to_string(index=False))
print(p[(p.label==33)&(p.full==34)&(p.Spatial_42==33)].head(3).to_string(index=False))
print(p[(p.label==37)&(p.Spatial_42==35)&(p.Spatial_43==35)&(p.Spatial_44==35)].head(2).to_string(index=False))
print(p[(p.label==39)&(p.Sorted_42==38)&(p.Spatial_42==39)].head(2).to_string(index=False))
v=pd.read_csv(zipfile.ZipFile(next(Path('data').glob('CS*zip'))).open('paired_summary.csv'),index_col=0); b=t.ppf(.975,2)*v['std']/np.sqrt(3);print(v['mean']-b,v['mean']+b)
opp={33:34,34:33,36:37,37:36,38:39,39:38}
m=np.isin(y,list(opp))
target=np.array([opp.get(i,-1) for i in y])
pred=lambda name:p[[name+'_'+str(i) for i in (42,43,44)]].to_numpy()
def reversals(name):return (pred(name)==target[:,None]).sum(1)[m]
sorted_err,spatial_err=reversals('Sorted'),reversals('Spatial')
print('Fewer, more, same',sum(spatial_err<sorted_err),sum(spatial_err>sorted_err),sum(spatial_err==sorted_err))
assert (sum(spatial_err<sorted_err),sum(spatial_err>sorted_err),sum(spatial_err==sorted_err))==(217,1,1072)
print('Relative drop (%)',100*(1-spatial_err.sum()/sorted_err.sum()))
from sklearn.metrics import f1_score
metrics={}
for name in ['Spatial','Sorted','GAP']:
 metrics[name]=np.array([[100*(row==y).mean(),100*f1_score(y,row,average='macro'),100*(row[m]==y[m]).mean()] for row in pred(name).T])
out=[]
for name in ['Sorted','GAP']:
 diff=metrics['Spatial']-metrics[name]
 for j,key in enumerate(['accuracy_pct','macro_F1_pct','directional_pct']):
  avg=diff[:,j].mean();sd=diff[:,j].std(ddof=1);margin=t.ppf(.975,2)*sd/np.sqrt(3)
  np.testing.assert_allclose([avg,sd],v.loc[key+'_Spatial_minus_'+name].values)
  out.append(['Spatial minus '+name,key,*diff[:,j],avg,sd,avg-margin,avg+margin])
pd.DataFrame(out,columns=['contrast','metric','42','43','44','mean','sd','lower95','upper95']).to_csv('paired_intervals.csv',index=False)
from pathlib import Path
s=Path('t7_base.txt').read_text().replace('Each column subtracts the comparison method from Spatial for the same seed.', 'Gains are Spatial minus the comparison method for each seed. The 95\\% intervals describe seed variation on this split.').replace('lrrrrr','lrrrrrr').replace('SD '+chr(92)*2,'SD & 95\\% interval '+chr(92)*2).replace('\\centering','\\centering\\setlength{\\tabcolsep}{3.5pt}')
lines=s.splitlines()
for i,row in enumerate(out[3:]+out[:3]):
 assert lines[5+i].startswith(row[0].split()[-1]+' &')
 lines[5+i]=lines[5+i][:-2]+f' & [{row[-2]:.2f}, {row[-1]:.2f}] '+chr(92)*2
Path('t7.tex').write_text('\n'.join(lines))
