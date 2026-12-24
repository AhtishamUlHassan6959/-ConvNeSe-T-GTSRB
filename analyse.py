from zipfile import ZipFile
from pathlib import Path
import pandas as pd,numpy as np,matplotlib.pyplot as plt,json
from sklearn.metrics import f1_score
f=ZipFile(next(Path('data').glob('Flip*zip')))
s=ZipFile(next(Path('data').glob('CS*zip')))
read=lambda z,n:pd.read_csv(z.open(n))
d=read(s,'test_predictions.csv')
seeds=[42,43,44]
a=np.array([33,34,36,37,38,39])
opp=dict(zip(a,a[[1,0,3,2,5,4]]))
Y=d.label.to_numpy()
assert len(Y)==12630
H=[]
for i in seeds:
 p=read(f,f'seed_{i}/test_predictions.csv').set_index('Path').loc[d.file]
 assert np.array_equal(Y,p.Actual)
 d['Conv_'+str(i)]=p.Predicted.values
 H.append(read(f,f'seed_{i}/training_history.csv'))
h=read(s,'history.csv')
mask=np.isin(Y,a)
M=['Conv','GAP','Sorted','Spatial']
rows=[];cm=np.zeros((6,7),int);rec={}
for m in M:
 P=d[[m+'_'+str(i) for i in seeds]].values.T
 rec[m]=np.array([(P[:,Y==i]==i).mean()*100 for i in range(43)])
 for j,p in enumerate(P):
  rows.append([m,seeds[j],100*(Y==p).mean(),100*f1_score(Y,p,average='macro'),100*(Y[mask]==p[mask]).mean(),sum(((Y==i)&(p==opp[i])).sum() for i in a),H[j].train_validation_seconds.sum()/60 if m=='Conv' else h[(h.method==m)&(h.seed==seeds[j])].seconds.sum()])
  if m=='Conv':
   for k,i in enumerate(a):
    cm[k]+=np.array([(p[Y==i]==l).sum() for l in a]+[sum(~np.isin(p[Y==i],a))])
r=pd.DataFrame(rows,columns=['Method','seed','accuracy','macro','directional','reversed','time'])
print(r.round(3).to_string(index=False),cm,read(s,'extraction.csv').seconds.sum())
r.to_csv('metrics.csv',index=False)
np.savetxt('confusion.csv',cm,delimiter=',',fmt='%d',header='33,34,36,37,38,39,other')
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
colors=['#213f65','#546b92','#b75118','#00766e']
def draw(name,labels,series,ys):
 fig,axes=plt.subplots(1,2,figsize=(7,2.75),layout='constrained')
 for ax,data,ylabel in zip(axes,series,ys):
  for j,v in enumerate(data):
   t=np.arange(1,len(v[0])+1)
   ax.errorbar(t,np.mean(v,axis=0),np.std(v,axis=0,ddof=1),capsize=2,marker='os^'[j],ms=4,label=labels[j],color=colors[j+1])
  ax.set(xticks=t,xlabel='Epoch',ylabel=ylabel);ax.grid(axis='y',alpha=.25);ax.legend(frameon=False,fontsize=8)
 fig.savefig(name+'.pdf');plt.close()
draw('training',['Train','Validation'],[[[v[k+'_'+q].values for v in H] for k in ['train','val']] for q in ['accuracy','loss']],['Accuracy (%)','Cross-entropy (nats)'])
draw('pooling',M[1:],[[h[h.method==m].pivot(index='seed',columns='epoch',values=q).values for m in M[1:]] for q in ['validation_accuracy','validation_loss']],['Validation accuracy (%)','Validation cross-entropy (nats)'])
fig,ax=plt.subplots(figsize=(7,2.6),layout='constrained')
v=rec['Spatial']-rec['Sorted']
ax.bar(range(43),v,color=['#00766e' if i in a else '#b75118' if x<0 else '#546b92' for i,x in enumerate(v)])
ax.axhline(0,color='black',lw=.6);ax.set(xlabel='GTSRB class ID',ylabel='Recall change (points)',xticks=range(0,43,2),xlim=(-1,43))
fig.savefig('classes.pdf')
def table(n,title,headers,rows):
 n=2 if n=="full" else n+1 if n>=2 else n
 cols='@{}l'+'r'*(len(headers)-1)+'@{}'
 body='\n'.join(' & '.join(map(str,row))+r' \\' for row in [headers,*rows])
 body=body.replace('\n','\n\\midrule\n',1)
 Path('t%d.tex'%n).write_text(r'''\begin{table}[!htbp]\centering\small
\caption{'''+title+r'''}\vspace{3pt}
\begin{tabular}{'''+cols+r'''}\toprule
'''+body+r'''
\bottomrule\end{tabular}\end{table}
''')
def pm(v,k=2):return f'{v.mean():.{k}f} $\\pm$ {v.std(ddof=1):.{k}f}'
long=json.load(open('data/result2.json'))
acc=long['test_accuracy_percent']
assert round(acc*126.3)==12154
names=['ConvNeSe-T','GAP','Sorted','Spatial']
g=[r[r.Method==m] for m in M]
table(1,r'GTSRB accuracy (\%, higher is better). The first row is a published headline with an unclear evaluation split. My 70-epoch result is one run. My shorter runs show mean $\pm$ sample standard deviation for seeds 42--44. Published methods follow their own protocols.',['Method','Source or setting','Accuracy'],[['ConvNeSe-T','Wei et al. (2024)','99.85'],['ConvNeSe-T','Flip ON, 70 epochs',f'{acc:.2f}'],['ConvNeSe-T','Flip ON, 10 epochs',pm(g[0].accuracy)],['Spatial','MobileNetV3-Small, 5 epochs',pm(g[3].accuracy)],['Spiking CNN, 30 steps','Schulte and Peters (2026)',r'98.85 $\pm$ 0.18'],['GELU CNN','Yildiz et al. (2026)','99.75']])
table(2,r'Official GTSRB test accuracy (\%, higher is better) on 12,630 images. The last column shows the mean and sample standard deviation across independent fits. ConvNeSe-T used horizontal flipping.',['Method','Epochs','42','43','44',r'Mean $\pm$ SD'],[[n,10 if j==0 else 5,*[f'{v:.4f}' for v in x.accuracy],pm(x.accuracy,4)] for j,(n,x) in enumerate(zip(names,g))])
table(3,r'ConvNeSe-T with horizontal flips after ten epochs on GTSRB. Correct and missed counts cover the test set. Validation accuracy, test macro F1 and six-class test accuracy are percentages (higher is better). Minutes include training and validation on a Tesla T4 (lower is better).',['Seed','Correct','Missed','Validation','Macro F1','Arrows','Min'],[[i,round(q.accuracy*126.3),12630-round(q.accuracy*126.3),*[f'{v:.2f}' for v in [H[j].val_accuracy.iloc[-1],q.macro,q.directional,q.time]]] for j,(i,q) in enumerate(zip(seeds,g[0].itertuples()))])
signs=['Turn right','Turn left','Straight or right','Straight or left','Keep right','Keep left']
table(4,r'ConvNeSe-T confusion counts for GTSRB arrow signs across three ten-epoch fits (3,870 predictions). Rows show the true sign. Columns show predicted class IDs. Other covers the remaining 37 classes. Larger diagonal counts indicate more correct decisions.', ['True sign',*a,'Other'],[[str(i)+' '+n,*v] for i,n,v in zip(a,signs,cm)])
table(5,r'GTSRB test scores (\%, higher is better) and training cost for frozen MobileNetV3-Small. Means $\pm$ sample SD over three seeds. The arrow subset covers 1,290 images. CPU seconds cover five epochs of head training only (lower is better).',['Pooling','Accuracy','Macro F1','Arrows','CPU s'],[[n,*[pm(x[k]) for k in ['accuracy','macro','directional','time']]] for n,x in zip(names[1:],g[1:])])
table(6,r'Paired gains on the GTSRB test set in percentage points. Each column subtracts the comparison method from Spatial for the same seed. Positive values favor Spatial. SD is the sample standard deviation.',['Comparison','Metric','42','43','44',r'Mean $\pm$ SD'],[[n,t,*[f'{z:.2f}' for z in v],pm(v)] for n,x in zip(names[1:3],g[1:3]) for t,k in zip(['Accuracy','Macro F1','Arrows'],['accuracy','macro','directional']) for v in [g[3][k].values-x[k].values]])
table(7,r'GTSRB recall by true instruction (\%, higher is better), averaged over seeds 42--44. Image counts refer to distinct test photographs. ConvNeSe-T used ten epochs. The other methods used five.',['Instruction','Images','ConvNeSe-T','GAP','Sorted','Spatial'],[[n,(Y==i).sum(),*[f'{rec[m][i]:.2f}' for m in M]] for n,i in zip(signs,a)])
table(8,r'GTSRB opposite-direction errors among 1,290 arrow images per seed (lower is better). A reversal preserves the instruction type but switches its side. Totals count repeated decisions. ConvNeSe-T used ten epochs per run. The other models used five.',['Method','42','43','44','Total'],[[n,*x.reversed,x.reversed.sum()] for n,x in zip(names,g)])
for m in M:
 assert len(rec[m])==43
print('Track overlap')
u=read(f,'split.csv');u['id']=u.Path.str.rsplit('_',n=1).str[0]
print(u.groupby('split').size(),(u[u.Path.str.startswith('Train')].groupby('id').split.nunique()==2).sum())
# Additional numerical checks for the discussion
X=lambda m:d[[m+'_'+str(i) for i in seeds]].values.T
B,S,C=map(X,['Sorted','Spatial','Conv'])
correct=C==Y
assert correct.all(0).sum()==11737 and (~correct).all(0).sum()==250
assert ((~correct).all(0)&(C==C[0]).all(0)).sum()==205
assert (cm.sum(),np.trace(cm))==(3870,3180)
assert (read(s,'split.csv').dropna(subset=['track']).groupby('track').split.nunique()==1).all()
print('Validation and training minutes',np.mean([v.val_accuracy.iloc[-1] for v in H]),g[0].time.mean())
print('Aggregate 70-epoch result',acc,long['selected_epoch'],99.85-acc)
for t in [a,[34,37,39],[33,36,38],a[a!=34],a[a!=38],np.setdiff1d(range(43),a),np.arange(43)]:
 z=np.isin(Y,t);b=B[:,z]==Y[z];w=S[:,z]==Y[z]
 print('Subset',t,'images',z.sum(),'Sorted/Spatial',b.mean()*100,w.mean()*100,'gains and losses',(w&~b).sum(),(b&~w).sum(),'net by seed',w.sum(1)-b.sum(1))
for m in M:
 print(m,'six-class mean recall',rec[m][a].mean())
 print('Reversals by class',[(i,(X(m)[:,Y==i]==opp[i]).sum()) for i in a])
 print('Straight prediction on class 37', (X(m)[:,Y==37]==35).sum(),'double curve to roadwork',(X(m)[:,Y==21]==25).sum())
print(d[d.file.str.contains('00254.png|00122.png')].to_string(index=False))
pd.DataFrame(rec).to_csv('recall.csv')
print('Mean validation curves',h.groupby(['method','epoch'])[['validation_accuracy','validation_loss']].mean())

# Full training schedule, separate from all repeated fits.
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
full=lambda name:pd.read_csv('data/full/'+name+'.csv')
sp=full('split')
assert len(sp)==sp.Path.nunique()==39209
labels=sp.Path.str.split('/').str[1].astype(int)
tr,va=train_test_split(sp.index,test_size=.30,random_state=42,stratify=labels)
assert sp.loc[va,'split'].eq('validation').all() and sp.loc[tr,'split'].eq('train').all()
assert sp.set_index('Path').split.sort_index().equals(u.set_index('Path').split.sort_index())
p=full('test_predictions').set_index('Path')
assert len(p)==p.index.nunique()==12630 and not set(p.index).intersection(sp.Path)
p=p.loc[d.file];assert np.array_equal(p.Actual,Y)
Z=p.Predicted.to_numpy()
F=confusion_matrix(Y,Z,labels=range(43))
assert np.array_equal(F,full('confusion_matrix').values)
assert F.trace()==12154 and np.isclose(100*(Z==Y).mean(),acc)
rep=pd.DataFrame(classification_report(Y,Z,output_dict=True,zero_division=0)).T
np.testing.assert_allclose(rep,pd.read_csv('data/full/classification_report.csv',index_col=0).reindex_like(rep),atol=1e-12,rtol=0)
print(rep.tail(3))
L=full('training_history')
assert L.epoch.tolist()==list(range(1,71))
best=L.loc[L.val_accuracy.idxmax()]
assert best.epoch==long['selected_epoch']==66
print(L.iloc[[0,9,65,69]].to_string(index=False))
D=F[np.ix_(a,a)];other=F[a].sum(1)-D.sum(1)
rev=sum(F[i,opp[i]] for i in a)
print('Arrows correct, reversed, other',D.trace(),rev,1290-D.trace()-rev)
assert (D.trace(),rev)==(1098,168)
table('full',r'ConvNeSe-T at epoch 66 of the 70-epoch run on 1,290 GTSRB test images. Rows give true signs and columns give predicted class IDs. Other includes all 37 remaining classes. Diagonal entries count correct predictions. Fewer off-diagonal errors are better.',['True sign',*a,'Other'],[[str(i)+' '+n,*v,k] for i,n,v,k in zip(a,signs,D,other)])
plt.rcParams.update({'font.size':9,'axes.spines.top':True,'axes.spines.right':True,'pdf.fonttype':42,'axes.linewidth':.7})
fig,axs=plt.subplots(1,2,figsize=(7.7,2.82),layout='constrained')
for ax,metric,lab in zip(axs,['accuracy','loss'],['Accuracy (%)','Cross-entropy loss']):
 for k,name in [('train','Training'),('val','Validation')]:
  ax.plot(L.epoch,L[k+'_'+metric],label=name,lw=1.5)
 ax.set(title='ConvNeSe-T '+metric.title(),xlabel='Epoch',ylabel=lab,xticks=range(0,71,10),xlim=(-2,73))
 ax.grid(alpha=.25);ax.legend(loc='upper right' if metric=='loss' else 'lower right',fontsize=8)
fig.savefig('full_curves.pdf')
plt.close()
Path('t7_base.txt').write_text(Path('t7.tex').read_text())
from matplotlib.colors import ListedColormap,BoundaryNorm
fig,ax=plt.subplots(figsize=(15,15),layout='constrained')
frac=F/F.sum(1)[:,None]
ax.imshow(np.eye(43),cmap=ListedColormap(['#ffffff','#e1f3f2']))
for i,j in zip(*np.nonzero(F)):
 ax.text(j,i,str(F[i,j]),ha='center',va='center',fontsize=9,color='#00544f' if i==j else '#9a3010',weight='bold' if i==j or F[i,j]>=10 else 'normal')
ax.set(xticks=np.arange(43),yticks=np.arange(43),xlabel='Predicted GTSRB class ID',ylabel='True GTSRB class ID')
ax.tick_params(top=True,labeltop=True,length=0,pad=6)
ax.set_xticks(np.arange(.5,43),minor=True);ax.set_yticks(np.arange(.5,43),minor=True);ax.grid(which='minor',color='#dae2e6',lw=.4)
ax.set_title('ConvNeSe-T   /   GTSRB official test set   /   70 epochs, seed 42, checkpoint 66\n12,154 correct predictions in teal   •   476 errors in rust   •   Blank cells indicate zero',fontsize=15,pad=19)
fig.savefig('Full_Confusion_Matrix.pdf')
