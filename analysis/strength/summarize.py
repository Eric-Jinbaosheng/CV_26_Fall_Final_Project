from collections import defaultdict
import gzip
import io
import zipfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *
sys.path.insert(0,str(B3RUN))
from evaluate_b3 import PairedBootstrap
out=HERE/'strength_results';out.mkdir(exist_ok=True)
metadata=[r for r in readcsv(B2/'pair_eligibility.csv') if r['status']=='included']
pids=[r['pair_id'] for r in metadata]
assert len(metadata)==len(set(pids))==2596
original={(r['pair_id'],r['variant']):int(r['first_positive_rank']) for r in readcsv(B2/'per_query.csv')}
site_array=np.array([r['site'] for r in metadata]); index={p:i for i,p in enumerate(pids)}
lookup={};checks=[];per_query=[];metrics=[];contrasts=[]
def vector(g,f,l):return np.array([lookup[p,g,f,l] for p in pids])
for site in b2.SCENES:
    expected={r['pair_id'] for r in metadata if r['site']==site}
    for gen in GENS:
        d=HERE/'runs'/site
        config=json.loads((d/(gen+'.json')).read_text())
        assert config['pairs']==len(expected) and config['clean_min_cos']>.999
        checks.append({k:config[k] for k in ('site','generator','pairs','unique','clean_min_cos','rank_diffs','hit_diffs','job_id')})
        rows=readcsv(d/(gen+'.csv'))
        assert len(rows)==7*len(expected) and {r['pair_id'] for r in rows}==expected
        assert all(r['site']==site and r['generator']==gen for r in rows)
        for r in rows:
            k=(r['pair_id'],gen,r['factor'],float(r['level']))
            assert k not in lookup and int(r['first_positive_rank'])>0
            lookup[k]=int(r['first_positive_rank'])
        per_query.extend(rows)
assert len(lookup)==2596*2*7
ks=np.array([1,5,10]);boot=PairedBootstrap(metadata);all_rows=np.ones(len(pids),bool)
names={'cyclegan':'CycleGAN','ip2p':'InstructPix2Pix','real':'Real night'}
rates={}
for g in (*GENS,'real'):
    old=np.array([original[p,g] for p in pids])
    base=old if g=='real' else vector(g,'clean',0)
    if g!='real':
        assert np.any((base[:,None]<=ks)!=(old[:,None]<=ks),axis=1).sum()/len(base)<.005
    for factor,level in ([('clean',0),*VARIANTS] if g!='real' else [('clean',0)]):
        ranks=base if factor=='clean' else vector(g,factor,level)
        hits=(ranks[:,None]<=ks).astype(int)
        for site in ['ALL',*b2.SCENES]:
            use=all_rows if site=='ALL' else site_array==site
            r=dict(generator=g,factor=factor,level=level,site=site,pairs=int(use.sum()))
            r.update({f'recall_at_{k}_pct':100*hits[use,i].mean() for i,k in enumerate(ks)})
            metrics.append(r)
        if g=='real' or factor=='clean':
            rates[g,'clean',0]=100*hits[:,0].mean()
            continue
        diff=hits-(base[:,None]<=ks).astype(int)
        ci=np.percentile(boot.sample(diff,all_rows),[2.5,97.5],axis=0)
        rates[g,factor,level]=100*hits[:,0].mean()
        for i,k in enumerate(ks):
            contrasts.append(dict(generator=g,factor=factor,level=level,k=k,n_pairs=len(pids),n_recordings=boot.weights.shape[1],delta_pp=100*diff[:,i].mean(),ci_low_pp=ci[0,i],ci_high_pp=ci[1,i]))
writecsv(out/'recall_by_strength.csv',metrics);writecsv(out/'paired_differences.csv',contrasts)
writecsv(out/'clean_validation.csv',checks)
with gzip.open(out/'per_query_ranks.csv.gz','wt',newline='') as f:
    w=csv.DictWriter(f,per_query[0]);w.writeheader();w.writerows(per_query)
title={'noise':'Retrieval with simulated sensor noise','blur':'Retrieval with simulated motion blur'}
xlab={'noise':'Noise standard deviation (× fitted value)','blur':'Motion-kernel length at 1,408 px (pixels)'}
col={'cyclegan':'#AF532A','ip2p':'#137469'}
def draw(ax,f):
    levels=[0,*(NOISE if f=='noise' else BLUR)]
    for g in GENS:
        ys=[rates[g,'clean',0]]+[rates[g,f,l] for l in levels[1:]]
        ax.plot(levels,ys,'o-',color=col[g],label=names[g],markersize=6,linewidth=2.5)
        for x,y in zip(levels,ys):
            ax.annotate(f'{y:.1f}',(x,y),xytext=(0,8),textcoords='offset points',ha='center',fontsize=10,color=col[g])
    ax.axhline(rates['real','clean',0],ls='--',lw=1.6,color='#334855',label=f"Real night ({rates['real','clean',0]:.1f}%)")
    ax.set(xticks=levels,ylim=(0,100),xlabel=xlab[f],ylabel='Recall@1 (%)')
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.17);ax.set_axisbelow(True)
    ax.set_title(title[f],loc='left',fontsize=16,color='#172B37',fontweight='bold',pad=18)
    ax.legend(loc='lower left',ncol=1,frameon=False,fontsize=9)
for f in ('noise','blur'):
    fig,ax=plt.subplots(figsize=(7.9,4.9));draw(ax,f)
    fig.subplots_adjust(bottom=.23,left=.1,right=.96,top=.86)
    fig.text(.10,.045,'2,596 matched queries across five Oxford sites. Every strength uses the same gallery as B2.',fontsize=9,color='#354955')
    fig.savefig(out/(f+'_strength.png'),dpi=180);plt.close(fig)
cfg=strength_metadata()
cfg['effective_job_ids']=[r['job_id'] for r in checks]
cfg['aggregation']='pooled over 2,596 pairs. 10,000 paired bootstrap replicates, resampling 56 night recordings within site, RNG seed 0.'
cfg['source_hashes']={str(p.relative_to(ROOT)):b2.sha256(p) for p in [B2/'pair_eligibility.csv',B2/'baseline_metrics.csv',B2/'config.json',B2RUN/'evaluate_b2.py',ROOT/'code/degrade.py',ROOT/'code/megaloc_model.py',HERE/'common.py',HERE/'sweep_v2.py',HERE/'summarize.py']}
(out/'config.json').write_text(json.dumps(cfg,indent=2))
report=['# Noise and motion-blur intensity on matched Oxford retrieval','',
'Both synthetic generators use the same 2,596 eligible queries, daytime gallery and actual twin-pose positives as B2. The six interventions start from each decoded synthetic image. The noise sweep varies only the standard deviation of signal-dependent noise. The blur sweep varies only motion-kernel length, with a fixed source-specific direction. Both hold exposure at 1 and add no JPEG round trip. Zero is the recomputed clean control. These independent interventions use different backgrounds from the earlier calibrated exposure/noise ablations. The real-night line uses B2 cached results.','',
'All charts show pooled Recall@1. The CSV also gives Recall@5 and Recall@10 by site and overall. Uncertainty in the difference from zero uses 10,000 paired bootstrap draws of night recordings within sites.','',
'| Factor | Strength | CycleGAN R@1 | InstructPix2Pix R@1 |','|---|---:|---:|---:|',f"| Clean | 0 | {rates['cyclegan','clean',0]:.2f}% | {rates['ip2p','clean',0]:.2f}% |"]
for f,l in VARIANTS: report.append(f"| {f} | {l:g} | {rates['cyclegan',f,l]:.2f}% | {rates['ip2p',f,l]:.2f}% |")
report+=['',f"Real night R@1 = {rates['real','clean',0]:.2f}%. Noise settings multiply the calibrated noise standard deviation by 0.5, 1 and 2 at the input brightness. Blur lengths are 4, 8 and 16 pixels at the 1,408-pixel reference height. These are simulated strength settings. Camera motion directions were not measured for this sweep.",'',
f"Across both generators and all sites, {sum(r['hit_diffs'] for r in checks)} of 5,192 clean query/generator combinations differed from B2 on any Recall@1/5/10 hit indicator when re-extracted. Minimum cosine similarity with the reference clean descriptors was {min(r['clean_min_cos'] for r in checks):.6f}. See clean_validation.csv and the original clean metrics in B2 job 25836838. The same extraction settings were used for clean and modified images.",'',
'The per-query file contains one rank for each clean or perturbed condition and generator (36,344 rows). Config lists the noise parameters, seed convention and input hashes. The A-side package includes ten actual medium-strength five-image panels, site and recording quality statistics, and image-level verification.','']
(out/'report.md').write_text('\n'.join(report))
with zipfile.ZipFile(HERE/'B3_strength_results.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in [*sorted(out.glob('*')),HERE/'sweep_v2.py',HERE/'sweep_v2.sbatch',HERE/'summarize.py',HERE/'common.py']:
        z.write(p,p.relative_to(HERE))
print('\n'.join(report))
