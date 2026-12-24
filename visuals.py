from check import *
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Rectangle
from pathlib import Path
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':10})
navy='#16304a';teal='#00766c';blue='#335e99';rust='#b44720';grey='#536678';ice='#edf3f9';mint='#def3ed'
def canvas(h):
 global fig,ax
 fig=plt.figure(figsize=(9,h/100));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,900),ylim=(h,0));ax.axis('off')
def txt(x,y,s,z=11,c=navy,b=False,ha='center'):
 ax.text(x,y,s,va='center',ha=ha,fontsize=z,color=c,weight='bold' if b else 'normal')
def box(x,y,w,h,s,sub='',fc=ice,col=navy):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=6',fc=fc,ec='none'))
 txt(x+w/2,y+h/2-(11 if sub else 0),s,11,col,True)
 if sub:txt(x+w/2,y+h/2+12,sub,10,col)
def arrow(x,y,X,Y):
 ax.annotate('',(X,Y),(x,y),arrowprops=dict(arrowstyle='-|>',color=grey,lw=1.2,mutation_scale=12,shrinkA=1,shrinkB=1))
def save(name):
 fig.savefig(name+'.pdf');plt.close(fig)
def photo(i,x,y,w,flip=False):
 file=Path('photos/%05d.ppm'%i)
 A=np.asarray(Image.open(file));A=A[:,::-1] if flip else A
 h,k=A.shape[:2];h,k=w*h/max(h,k),w*k/max(h,k)
 ax.imshow(A,extent=[x-k/2,x+k/2,y+h/2,y-h/2],aspect='auto',interpolation='nearest')
from matplotlib.patches import Circle
cyan='#bde3ee'; yellow='#fff0bb'; lilac='#ecebf6';peach='#ffdbbd';green='#ccece4';ink='#243d4f'
def frame(x,y,w,h,title):
 ax.add_patch(Rectangle((x,y),w,h,fc='none',ec='#718598',ls=(0,(3,3)),lw=.9))
 ax.text(x+14,y,title,color=ink,fontsize=12,weight='bold',va='center',bbox=dict(fc='white',ec='none',pad=3))
def node(x,y,w,s,fc=cyan,h=34,b=False,z=11.8):
 ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,fc=fc,ec=ink,lw=.85))
 txt(x,y,s,z,ink,b)
def down(x,a,b):
 ax.annotate('',(x,b),(x,a),arrowprops=dict(arrowstyle='simple,head_width=0.91,head_length=0.66,tail_width=0.33',color='#778998',lw=0,shrinkA=0,shrinkB=0))
def chain(x,ys,labels,cols,w):
 for i,(y,s,c) in enumerate(zip(ys,labels,cols)):
  if i:down(x,ys[i-1]+17,y-17)
  node(x,y,w,s,c)
canvas(816)
frame(5,16,483,791,'(a)  ConvNeSe-T')
frame(508,16,386,791,'(b)  One ConvNeSe block')
photo(81,54,70,70)
arrow(92,70,119,70)
node(295,70,346,'Crop and normalize  ·  224 × 224 × 3','#f4dfdf',44)
down(295,92,113)
node(295,130,346,'4 × 4 convolution + layer norm',lilac)
for i,(n,d,c) in enumerate([(3,56,96),(3,28,192),(9,14,384),(3,7,768)]):
 y=196+110*i
 down(295,y-49,y-20)
 node(295,y,346,f'Stage {i+1}    ·    {n} ConvNeSe blocks',cyan,40,True)
 txt(64,y-10,f'{d} × {d}',11)
 txt(64,y+11,f'× {c}',11)
 if i<3:
  down(295,y+20,y+39)
  node(295,y+55,295,'Downsample by 2',peach,32)
down(295,546,570)
chain(295,[587,645,703,761],['Global average pooling','Layer normalization','Linear classifier','43 class scores'],[yellow,lilac,ice,green],346)
txt(65,587,'768',11)
txt(65,761,'43',11)
node(722,66,285,'Block input',ice)
down(722,83,113)
chain(722,[130,188,246,304,362,420,478],['7 × 7 depthwise filter','Layer normalization','1 × 1 convolution  ·  C to 4C','GELU','1 × 1 convolution  ·  4C to C','Layer scale','Drop path'],[cyan,lilac,cyan,yellow,cyan,yellow,yellow],304)
ax.plot([722,550,550],[98,98,538],color=grey,lw=1.2)
arrow(550,538,701,538)
ax.text(537,315,'Skip connection',rotation=90,ha='center',va='center',fontsize=11,color=ink)
down(722,495,519)
ax.add_patch(Circle((722,538),18,fc='white',ec=ink))
txt(722,537,'+',17,ink,True)
down(722,556,578)
node(722,600,304,'Squeeze and excitation',green,44,True)
down(722,622,646)
node(722,663,304,'Block output',ice)
txt(701,721,'C is the number of channels.',11.5)
txt(701,751,'The skip connection adds the input',11.1)
txt(701,775,'back before channel weighting.',11.1)
save('architecture')
canvas(621)
photo(81,57,50,85)
arrow(100,50,135,50)
node(323,50,368,'Frozen MobileNetV3-Small',cyan,62,True,13)
arrow(508,50,560,50)
node(724,50,316,'576 maps  ·  7 × 7 cells each',lilac,62)
ax.plot([724,724,150,750],[81,112,112,112],lw=1.6,color=grey)
for i,(name,rule,num,pars,score,col) in enumerate([
 ('Global average (GAP)','Average all 49 cells','576','24,811','78.46%',ice),
 ('Sorted','Sort four region means','2,304','99,115','84.61%',peach),
 ('Spatial','Keep four positions','2,304','99,115','87.30%',green)]):
 x=150+i*300
 down(x,112,146)
 node(x,167,276,name,col,42,True,13)
 node(x,208,276,rule,'white',40)
 down(x,228,248)
 node(x,265,276,num+' features',lilac)
 down(x,282,302)
 node(x,319,276,pars+' parameters',yellow)
 down(x,336,356)
 node(x,380,276,score+' accuracy',col,48,True,12.8)
frame(8,447,884,167,'What changes when the left and right sides switch?')
for i,vals in enumerate([[8,2,6,4],[2,8,4,6]]):
 x=32+i*446
 for j,v in enumerate(vals):
  xx=x+49*(j%2);yy=480+49*(j//2)
  ax.add_patch(Rectangle((xx,yy),49,49,fc={2:'#e0f1fa',4:'#a6d8eb',6:'#397ea6',8:'#164d72'}[v],ec='white'))
  txt(xx+24,yy+24,str(v),14,'white' if v>4 else ink,True)
 arrow(x+104,529,x+140,529)
 txt(x+154,503,'Sorted',12,ink,True,'left')
 txt(x+154,554,'Spatial',12,teal,True,'left')
 txt(x+327,503,'2   4   6   8',13,ink,True)
 txt(x+327,554,'   '.join(map(str,vals)),13,teal,True)
save('pooling_map')
from check import y

canvas(370)
for x,t0 in zip([75,260,464,660,830],['Test image','True sign','ConvNeSe-T','Sorted','Spatial']):txt(x,16,t0,11,navy,True)
names={1:'30 km/h',2:'50 km/h',33:'Turn right',34:'Turn left',35:'Straight',37:'Straight or left',38:'Keep right',39:'Keep left'}
for j,i in enumerate([81,254,736,122,1242]):
 yy=59+j*68;ax.axhline(yy-33,color='#d6e0e8',lw=.8);photo(i,36,yy,56);txt(104,yy,'%05d'%i,10,grey)
 row=p.iloc[i];assert row.file=='Test/%05d.png'%i
 for x,k in zip([260,464,660,830],['label','full','Sorted_42','Spatial_42']):
  v=row[k];correct=v==row.label
  txt(x,yy,names[v],10.6,navy if k=='label' else teal if correct else rust,k!='label')
  if k!='label': txt(x,yy+19,'correct' if correct else 'error',8.3,grey)
save('examples')
canvas(256)
A=[33,34,36,37,38,39];sums=[]
for j,(m,col) in enumerate([('Sorted',blue),('Spatial',teal)]):
 P=p[[m+'_'+str(i) for i in [42,43,44]]].values
 v=[int(((P==A[k^1]) & (y[:,None]==a)).sum()) for k,a in enumerate(A)];sums.append(sum(v))
 for k,count in enumerate(v):
  yy=55+35*k+13*j
  if not j:txt(8,yy+6,['Right → left','Left → right','Straight/right → straight/left','Straight/left → straight/right','Keep right → keep left','Keep left → keep right'][k],10,navy,False,'left')
  ax.add_patch(Rectangle((321,yy-5),count*2.02,10,color=col,lw=0));txt(330+count*2.02,yy,count,9.5,col,True,'left')
 txt(417+285*j,17,m+'   '+str(sum(v))+' reversals',11,col,True)
assert sums==[679,116]
txt(8,17,'TRUE → PREDICTED',10,grey,True,'left')
save('reversals')
