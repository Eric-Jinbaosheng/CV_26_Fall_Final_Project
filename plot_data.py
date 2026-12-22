"""Produce the two TikZ exhibits from reproduce.py's CSV results."""
from pathlib import Path
import csv
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'recomputed'
def data(n):
    with (OUT/(n+'.csv')).open() as f:
        return list(csv.DictReader(f))
def node(x,y,s,style=''):
    return f'\\node[{style}] at ({x:.2f},{y:.2f}) {{{s}}};'
base=r'\begin{tikzpicture}[x=1pt,y=1pt,every node/.style={inner sep=0pt,font=\sffamily\footnotesize,text=ink}]'
plot=[base]
for i,(factor,title,ticks) in enumerate((('noise','Noise standard deviation',[0,0.5,1,2]),('blur','Motion blur length',[0,4,8,16]))):
    x0=36+i*228
    width=175
    def x(v):return x0+width*v/ticks[-1]
    def y(v):return 102+5.55*v
    plot.append(node(x0+width/2,123,title,'font=\\sffamily\\small\\bfseries'))
    for t in [0,-4,-8,-12,-16]:
        col='muted' if t==0 else 'grid'
        plot.append(f'\\draw[{col},line width=.4pt] ({x0},{y(t)}) -- ({x0+width},{y(t)});')
        plot.append(node(x0-6,y(t),f'\u0024{t}\u0024','anchor=east'))
    for t in ticks:
        plot.append(node(x(t),2, f'{t:g}'+(r'$\times$' if i==0 else ' px')))
    for g,col,marker in [('ip2p','rust','rect'),('cyclegan','accent','circle')]:
        rows=sorted((r for r in data('strength') if r['model']==g and r['factor']==factor),key=lambda r:float(r['level']))
        points=[(x(0),y(0))]
        for row in rows:
            cx=x(float(row['level']))
            cy=y(float(row['change_pp']))
            lo=y(float(row['low95']))
            hi=y(float(row['high95']))
            points.append((cx,cy))
            plot.append(f'\\draw[{col},line width=.75pt] ({cx},{lo:.2f}) -- ({cx},{hi:.2f}) ({cx-2.8},{lo:.2f}) -- ({cx+2.8},{lo:.2f}) ({cx-2.8},{hi:.2f}) -- ({cx+2.8},{hi:.2f});')
        plot.append(f'\\draw[{col},line width=1.15pt] '+' -- '.join('(%0.2f,%0.2f)'%pt for pt in points)+';')
        for cx,cy in points:
            if marker=='circle':
                plot.append(f'\\draw[draw={col},fill=white,line width=1.15pt] ({cx},{cy:.2f}) circle (2pt);')
            else:
                plot.append(f'\\fill[{col}] ({cx-1.9},{cy-1.9:.2f}) rectangle ++(3.8,3.8);')
plot.extend([node(0,60,'Change in R@1 (pp)','rotate=90'),r'\draw[accent,fill=white,line width=1.15pt] (135,-14) circle (2pt);',node(142,-14,'CycleGAN','anchor=west'),r'\fill[rust] (221,-16) rectangle ++(4,4);',node(230,-14,'InstructPix2Pix','anchor=west'),r'\end{tikzpicture}'])
(OUT/'sweeps.tex').write_text('\n'.join(plot)+'\n')
hm=[base]
rows=data('site_gains')
sites=list(rows[0])[1:-1]
for i,name in enumerate(('Bodleian','HB Allen','Keble','Observatory','Robotics')):
    hm.append(node(127+69*i,84,name,'font=\\sffamily\\footnotesize\\bfseries'))
for j,name in enumerate(('CycleGAN','CycleGAN-Turbo','InstructPix2Pix','Qwen-Image-2.1')):
    cy=66-j*19
    hm.append(node(0,cy,name,'anchor=west'))
    for i,key in enumerate(sites):
        v=float(rows[j][key]);cx=127+69*i
        color='rust!19' if v<0 else f'accent!{int(5+v*10)}'
        txt='white' if v>5.3 else 'ink'
        hm.append(f'\\fill[{color}] ({cx-33.7},{cy-8.8}) rectangle ++(67.4,17.6);')
        hm.append(node(cx,cy,f'\u0024{v:+.2f}\u0024',f'text={txt},font=\\small'))
hm.append(r'\end{tikzpicture}')
(OUT/'sites.tex').write_text('\n'.join(hm)+'\n')
