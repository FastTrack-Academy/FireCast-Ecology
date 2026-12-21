"""Draw the four paper figures with ReportLab, NumPy and Pillow after prepare.py."""
from pathlib import Path
import csv
import numpy as np
from PIL import Image,ImageColor
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader, simpleSplit

root=Path(__file__).resolve().parents[2]
out=root/'docs/fire-case-study'
z=np.load(out/'.cache/maps.npz')
arr=z['arrival']
mask=arr>=0
nrows,ncols=arr.shape
rows=list(csv.DictReader((out/'event-intervals.csv').open(encoding='utf-8-sig')))
def vals(k):
    return np.array([float(row[k]) if row[k] else np.nan for row in rows])
assert len(rows)==31 and np.isclose(vals('delta_area_ha').sum(),18676.17)
W,H=820,920
L,R=48,772
ink='#142f32'
pine='#00685f'
mid='#425c5c'
muted='#526b6a'
rule='#cad8d4'
paper='#fcfcf8'
orange='#ca461c'
hot='#fa5621'
gold='#e9ae37'
blue='#236598'
violet='#754d91'
mist='#e8f1ed'
white='#ffffff'
for name,ff in [('s','segoeui'),('b','segoeuib'),('d','georgia'),('db','georgiab')]:
    pdfmetrics.registerFont(TTFont(name,'C:/Windows/Fonts/'+ff+'.ttf'))
c=Canvas(str(out/'fire-in-31-intervals.pdf'),pagesize=(W,H),pageCompression=1)
c.setTitle('One Alberta fire in 31 intervals | Spread, weather and recovery')
c.setAuthor('BDC 2026  /  Alberta wildfire resilience study')
def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col)); c.rect(x,H-y-h,w,h,stroke=0,fill=1)
def line(x,y,X,Y,col=rule,width=.75):
    c.setStrokeColor(HexColor(col)); c.setLineWidth(width); c.line(x,H-y,X,H-Y)
def dot(x,y,r,col):
    c.setFillColor(HexColor(col)); c.circle(x,H-y,r,stroke=0,fill=1)
def txt(x,y,v,size=12,font='s',col=ink,align='left',limit=None):
    v=str(v)
    w=pdfmetrics.stringWidth(v,font,size)
    left=x-{'left':0,'center':.5,'right':1}[align]*w
    if left<0 or left+w>W or (limit and w>limit): print('Check width',v,w,limit)
    c.setFillColor(HexColor(col)); c.setFont(font,size)
    c.drawString(left,H-y,v)
def para(x,y,v,w,size=13,leading=18,col=mid,font='s'):
    for l in simpleSplit(v,font,size,w):
        txt(x,y,l,size,font,col); y+=leading
    return y
def head(no,label,title,deck):
    rect(0,0,W,H,paper)
    txt(L,37,'ALBERTA   /   WILDFIRE RESILIENCE                                     BDC   2026',10.5,'b',pine)
    txt(R,37,f'{no:02d}    /    {label.upper()}',10.5,'b',pine,'right')
    line(L,50,R,50,pine,1.15)
    txt(L,91,title,30,'db',ink,limit=724)
    end=para(L,119,deck,724,14,19)
    if end>158: print('long deck',no,end)
def foot(no,one,two):
    line(L,855,R,855)
    txt(L,875,one,10,'s',mid,limit=721)
    txt(L,891,two,10,'s',mid,limit=680)
    txt(R,891,f'{no} / 4',10,'b',pine,'right')
    c.showPage()
def key(x,y,col,label,size=11):
    rect(x,y-9,11,10,col);txt(x+17,y,label,size,'s',ink)
def rgb(col):
    return np.array(ImageColor.getrgb(col),dtype=float)
def shade(v,a,b):
    v=v[:,:,None]
    return rgb(a)*(1-v)+rgb(b)*v
def relief():
    h=np.clip((z['elev']-320)/470,0,1)
    t=shade(h,'#f4efdc','#90b5aa')
    return np.clip(t+(z['shade']-178)[:,:,None]*1.4,0,255)
def raster(name):
    v=relief()
    if name=='date':
        for lo,hi,color in [(0,8,'#5d418b'),(8,24,'#17859a'),(24,31,'#ef672c')]:
            m=(arr>=lo)&(arr<hi);v[m]=rgb(color)
    elif type(name)==int:
        v[mask&(arr<name)]=rgb(ink)
        v[arr==name]=rgb(hot)
    elif name in ('land','habitat','sev','recovery'):
        v=v*.30+rgb('#fbfaf3')*.70
        if name=='land':
            lc=z['cover']
            v[mask]=rgb('#dcae58')
            v[(lc==1)&mask]=rgb('#11635b')
            v[(lc==14)&mask]=rgb('#509bc6')
        if name=='habitat':
            v[mask]=rgb('#d9d4c5')
            m=(z['caribou']==1)&mask
            v[m]=rgb('#37a593')
            v[m&(z['severity']>=.44)]=rgb('#583e81')
        if name=='sev':
            for i,col in enumerate(['#f4d18a','#ec753d','#912956']):
                v[mask&(np.digitize(z['severity'],[.44,.66])==i)]=rgb(col)
        if name=='recovery':
            for i,col in enumerate(['#b05c2a','#f8d99e','#008176']):
                v[mask&(np.digitize(z['rec'],[0,.5])==i)]=rgb(col)
            v[mask&~np.isfinite(z['rec'])]=rgb('#999aa8')
    return Image.fromarray(np.clip(v,0,255).astype('uint8'))
def plotmap(x,y,w,kind,scale=False):
    h=w*nrows/ncols
    im=raster(kind)
    c.drawImage(ImageReader(im.resize((ncols*3,nrows*3),Image.Resampling.NEAREST)),x,H-y-h,w,h)
    if scale:
        u=w*5/(ncols*.09)
        rect(x+10,y+h-34,u+18,26,paper)
        txt(x+19+u/2,y+h-20,'5 km',9,'b',ink,'center')
        line(x+19,y+h-14,x+19+u,y+h-14,ink,2.5)
    return h
def locator(x,y,h):
    xs,ys=z['line']
    f=h/np.ptp(ys)
    def xy(a,b): return x+(a-xs.min())*f,H-y-h+(b-ys.min())*f
    path=c.beginPath()
    path.moveTo(*xy(xs[0],ys[0]))
    for a,b in zip(xs[1:],ys[1:]): path.lineTo(*xy(a,b))
    path.close()
    c.setFillColor(HexColor('#d5e6dc'));c.setStrokeColor(HexColor('#4f7a72'));c.setLineWidth(.8)
    c.drawPath(path,fill=1,stroke=1)
    a,b=xy(*z['center']);dot(a,H-b,5.6,paper);dot(a,H-b,4,orange)
def letter(x,y,s):
    dot(x,y,10.3,orange if s=='C' else ink)
    txt(x,y+3.9,s,11.2,'b',white,'center')
dates=['May 29','June 7','June 10']
ids=[2,20,26]
head(1,'The fire','Similar gusts, 24 times the area',
     'On two June days, peak gusts reached about 59 km/h at the same northern Alberta fire. The estimated area added in 12 hours jumped from 137 hectares on June 7 to 3,318 on June 10. What else changed?')
plotmap(L,164,414,'date',True)
key(L,512,'#5d418b','May 28–31')
key(171,512,'#17859a','June 1–8')
key(283,512,'#ef672c','June 9–12')
txt(L,534,'Arrival by interval start  ·  Mountain daylight time  ·  Grid north up',10.6,'s',muted)
locator(486,162,127)
txt(580,183,'NORTHERN ALBERTA',11,'b',pine)
txt(580,208,'Lower Boreal Highlands',14.5,'b')
txt(580,229,'58.12° N    112.61° W',12,'s',mid)
txt(580,250,'NBAC-2023-677',12,'s',mid)
txt(580,271,'May 28 – June 12, 2023',12,'s',mid)
line(487,305,R,305)
txt(487,343,'18,676 hectares',24,'db')
txt(487,364,'187 km² across 31 half-day intervals',12.3,'s',mid)
para(487,395,'Each square covers 90 × 90 metres. Its color shows when the fire likely reached that spot. We estimated arrival times from satellite heat detections inside the final fire boundary.',282,12.4,17.5)
para(487,482,'The fire crossed land in Birch River Wildland Provincial Park and Wood Buffalo National Park. Shading shows terrain.',284,12.4,17.5)
line(L,561,R,561)
txt(L,588,'Three daytime windows',17,'db')
key(348,586,ink,'Reached earlier')
key(472,586,hot,'New in 12 hours')
txt(R,586,'06:00–18:00 MDT',11,'b',mid,'right')
for j,(tag,idx) in enumerate(zip('ABC',ids)):
    x=L+j*246
    plotmap(x,605,232,idx)
    letter(x+12,808,tag)
    txt(x+31,812,dates[j],12.5,'b')
    txt(x+232,812,f"+{vals('delta_area_ha')[idx]:,.0f} ha",14,'b',orange,'right')
    txt(x+31,833,f"Peak gust   {vals('wind_gusts_10m_max')[idx]:.1f} km/h",11.7,'s',mid)
foot(1,'Fire boundary from NRCan’s National Burned Area Composite. Arrival times interpolate NASA FIRMS detections within the final scar.',
     'Terrain from Copernicus GLO-90. Locator from Alberta Natural Subregions (2005). Canada Albers, ESRI 102001. Dates are local.')

head(2,'Conditions','The peaks tell different stories',
     'The strongest gust came on June 7. The driest air and largest expansion came three days later. Follow the same columns down the page to compare what the satellites recorded with the reconstructed spread.')
x0,x1=218,770
dx=(x1-x0)/31
def X(i):return x0+(i+.5)*dx
for idx,tag,day in zip(ids,'ABC',dates):
    letter(X(idx),173,tag)
    txt(X(idx),196,day,11,'b',ink,'center')
    rect(X(idx)-dx*.5,204,dx,410,'#fbe5d9' if idx==26 else '#e1edeb')
tracks=[
    ('delta_area_ha','New area','ha per 12 hours',3500,orange,'bar',0),
    ('wind_gusts_10m_max','Peak gust','km/h',65,blue,'line',0),
    ('vpd_max','Air dryness','peak VPD, kPa',3,pine,'line',0),
    ('precipitation_sum','Precipitation','mm per 12 hours',8,blue,'bar',0),
    ('new_cell_elevation_m','New ground','mean elevation, m',800,'#876224','line',400),
    ('hotspot_count','Satellite hotspots','matched detections',500,violet,'bar',0)]
for num,(k,name,unit,hi,col,style,lo) in enumerate(tracks):
    top=209+num*70
    y0=top+49
    txt(L,top+18,name,13,'b',ink)
    txt(L,top+36,unit,11,'s',mid)
    txt(x0-7,top+5,f'{hi:,}',9.7,'s',mid,'right')
    txt(x0-7,y0+2,str(lo),9.7,'s',mid,'right')
    line(x0,top,x1,top,rule,.5);line(x0,y0,x1,y0,'#a1b5b2',.65)
    v=vals(k)
    def Y(a):return y0-49*(a-lo)/(hi-lo)
    for i,val in enumerate(v):
        if np.isnan(val): continue
        if style=='bar':
            rect(X(i)-dx*.37,Y(val),dx*.74,y0-Y(val),col if i in ids or k=='precipitation_sum' else {orange:'#ef885c',violet:'#9776aa'}[col])
        else:
            if i and np.isfinite(v[i-1]):line(X(i-1),Y(v[i-1]),X(i),Y(val),col,1.8)
            dot(X(i),Y(val),2.05,col)
    if style=='line':
        for i in ids:
            dot(X(i),Y(v[i]),4,paper);dot(X(i),Y(v[i]),3,col)
for i in range(0,31,6):
    txt(X(i),628,rows[i]['label'].split(' ·')[0],10.3,'s',mid,'center')
txt(L,628,'Interval start · MDT',10.4,'b',mid)
line(L,649,R,649)
txt(L,679,'B   /   June 7',15,'b')
txt(423,679,'C   /   June 10',15,'b',orange)
for x,idx in [(L,20),(423,26)]:
    txt(x,704,f"{vals('temperature_2m_max')[idx]:.1f}°C peak     {vals('vpd_max')[idx]:.2f} kPa     {vals('precip_prev_7d')[idx]:.1f} mm in prior 7 days",12,'b')
    txt(x,726,f"{vals('new_cell_elevation_m')[idx]:.0f} m mean elevation     {vals('hotspot_count')[idx]:.0f} hotspots     {vals('delta_area_ha')[idx]:,.0f} ha added",12,'s',mid)
para(L,764,'Vapour pressure deficit (VPD) measures how much more moisture the air can hold. It doubled between these two windows. On June 10 the fire also reached lower terrain. Several conditions changed together, so this comparison cannot isolate the effect of any one of them.',724,12.5,17.5)
para(L,825,'No hotspots matched June 7 daytime. Its 137 ha estimate comes from interpolation and has uncertain timing.',724,12,16,ink,'b')
foot(2,'Weather from Open-Meteo Historical Weather API at one point near the final grid center. Precipitation uses hour-ending observations.',
     'Each column spans 12 hours. Satellite counts include MODIS and VIIRS. Elevation is blank when no new cells were assigned.')

head(3,'Ecological response','Where did the fire leave its mark?',
     'Each map shows the same 23,057 cells. Match their positions to compare what grew there before the fire, how much the satellite signal changed and how much greenness returned by the second summer.')
for j,(name,desc,kind) in enumerate([('Land cover','2020  /  NRCan','land'),('Burn severity','2022 vs 2024  /  Landsat','sev'),('Greenness regained','2025  /  Landsat','recovery')]):
    x=L+j*246
    txt(x,177,name,15,'b')
    txt(x,196,desc,11,'s',mid)
    plotmap(x,209,232,kind)
for j,leg in enumerate([[('#11635b','Conifer forest'),('#509bc6','Wetland'),('#dcae58','Other cover')],
                        [('#f4d18a','Below 0.44 dNBR'),('#ec753d','0.44 to below 0.66'),('#912956','0.66 and above')],
                        [('#b05c2a','Further loss'),('#f8d99e','0 to below 50%'),('#008176','50% or more'),('#999aa8','Ratio unavailable')]]):
    for i,(cl,desc) in enumerate(leg):key(L+246*j,413+i*17,cl,desc,11.1)
para(L,496,'Landsat compares summer 2022 with 2024. A larger drop in the normalized burn ratio (dNBR) indicates greater spectral change. By summer 2025, the median eligible cell had regained 26.5% of its initial loss in greenness.',724,12.4,17)
line(L,534,R,534)
txt(L,563,'A smaller surge reached more caribou range',17,'db')
plotmap(L,582,294,'habitat',True)
key(L,836,'#d9d4c5','Outside range',10.5)
key(143,836,'#37a593','In range',10.5)
key(214,836,'#583e81','In range, dNBR ≥ 0.44',10.5)
txt(372,594,'Red Earth boreal caribou range',14,'b',pine)
para(372,616,'The range overlaps 13,128 ha of the fire footprint. Of that overlap, 8,077 ha showed moderate-high or high spectral change. These are potential exposures. Wildlife survival was not measured.',398,12.1,16.5)
txt(372,697,'New area in hectares     •     Green shows the share in range',11,'b',mid)
for i,idx in enumerate(ids):
    y=720+i*26
    txt(372,y+4,'ABC'[i]+'   '+dates[i],11.2,'b')
    tot=vals('delta_area_ha')[idx]
    hit=vals('range_ha')[idx]
    rect(463,y-7,tot/17,13,'#d9d4c5')
    rect(463,y-7,hit/17,13,'#148677')
    txt(R,y+4,f'{hit:,.0f} ha in range',11,'b',pine,'right')
para(372,804,'May 29 added less area than June 10 but overlapped almost four times as much range. Where the fire spread changes how we interpret its size.',398,11.8,15.5,ink)
foot(3,'Greenness uses NDVI. For 21,954 cells with a drop of at least 0.05, divide the 2024–25 gain by the 2022–24 loss and clip to [−1, 2.5].',
     'Range from ECCC’s 2020 disturbance collection. Mapped critical habitat coincides with this range inside the scar. Count it once.')

head(4,'The model question','Does rapid growth come in runs?',
     'For each fire, mark the intervals whose added area exceeded its own 75th percentile. If rapid growth persists, an interval above this threshold should often be followed by another one.')
txt(L,176,'The 31 intervals of this fire',15,'b')
key(406,175,orange,'Above 625.725 ha¹')
key(548,175,'#d4dfda','Other intervals')
seq=next(r['sequence'] for r in csv.DictReader((out/'sequence-check.csv').open()) if r['fire_id']=='NBAC-2023-677')
for i,v in enumerate(seq):
    x=L+724/31*i
    rect(x,194,724/31-2,28,orange if v=='1' else '#d4dfda')
    if i in ids:txt(x+10.5,213,'ABC'[ids.index(i)],12,'b',white if v=='1' else ink,'center')
for i in range(0,31,6):txt(L+i*724/31+10,241,rows[i]['label'].split(' ·')[0],10.7,'s',mid,'center')
para(L,271,'Five consecutive high-growth intervals began on May 29. The June 10 peak was followed by a much smaller interval. These descriptive cutoffs give us a way to ask about persistence before fitting any model.',724,12.7,17.5)
line(L,310,R,310)
txt(L,342,'Across 103 Alberta fires in 2020–23',18,'db')
txt(L,368,'Chance that the next 12 hours also exceeded the fire’s threshold',13,'s',mid)
for j,(label,pct,color) in enumerate([('In recorded order',82.3466,pine),('Random order within fires',23.72455,'#8b9e9f')]):
    y=392+j*43
    txt(L,y+17,label,12.2,'b')
    rect(222,y,477,23,'#e5ebe7')
    rect(222,y,4.77*pct,23,color)
    txt(R,y+19,f'{pct:.1f}%',17,'b',color if not j else ink,'right')
for i in range(0,101,25):
    txt(222+4.77*i,480,str(i)+'%',10.5,'s',mid,'center')
para(L,510,'In 1,530 of 1,858 high-growth intervals with a next observation, growth stayed high. Resampling whole fires gave a 95% interval of 79.8% to 84.5%. Randomly reordering each fire would preserve its mix of large and small intervals but break their sequence.',724,12.5,17.5)
rect(L,576,724,182,mist)
txt(66,605,'What a Hidden Markov Model (HMM) could learn',16.2,'db',pine)
for j,(ttl,body) in enumerate([
    ('1    Observe','At each half day we have growth, satellite detections, weather and terrain. These clues can point in different directions.'),
    ('2    Infer a state','The state is hidden. We infer it from the clues. The Markov assumption makes the next state depend on the current state.'),
    ('3    Test the value','Link the inferred state to cells reached then. Does knowing the state improve recovery predictions on held-out fires?')]):
    x=66+j*232
    txt(x,636,ttl,13.5,'b')
    para(x,658,body,208,12,16.5,mid)
para(L,785,'Why test a simpler model too? Interpolation can smooth growth across adjacent intervals. Compare the HMM against recent growth and weather alone. Use only past information for prediction. A retrospective reconstruction cannot establish real-time forecasting skill.',724,12.4,17,ink)
foot(4,'¹ Cutoff 625.725 ha before rounding. Training years only, ≥12 intervals per fire, 7,603 steps. The 95% interval uses 10,000 bootstrap draws.',
     'Random-order value divides expected adjacent high pairs by expected eligible starts. These marks are descriptive. No HMM was fitted.')
c.save()

