from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *

out=HERE/'audit'
out.mkdir(exist_ok=True)
rows=readcsv(B2/'pair_eligibility.csv')
lookup={r['pair_id']:r for r in rows}
assert len(lookup)==len(rows)
counts=[]; recordings=[]; images=[]; panels=[]; pool=defaultdict(list); official_all=0
labels={'cyclegan':'CycleGAN','ip2p':'InstructPix2Pix'}
example_ids={r['site']:r['pair_id'] for r in readcsv(B5/'tables/case_manifest.csv')}
official_counts={}
def inspect_file(item):
    s,g,n=item
    p=ROOT/'outputs/synth'/g/s/n
    try:
        with Image.open(p) as im:
            im.load();w,h=im.size
            assert im.mode=='RGB'
        return dict(site=s,generator=g,twin=n,status='readable',width=w,height=h,bytes=p.stat().st_size,path=str(p.relative_to(ROOT)))
    except (OSError,ValueError,AssertionError) as ex:
        return dict(site=s,generator=g,twin=n,status='missing' if not p.exists() else 'decode_or_mode_error',width='',height='',bytes='',path=str(p.relative_to(ROOT)))
def summary(site,items,n_official,imgs):
    matched=len(items);ok=[r for r in items if r['status']=='included']
    d=np.array([float(r['twin_distance_m']) for r in ok]);a=np.array([float(r['twin_angle_deg']) for r in ok])
    uniq={(r['site'],r['twin']) for r in items}; unique_ok={(r['site'],r['twin']) for r in ok}
    reasons=Counter(r['status'] for r in items)
    recs={(r['site'],r['recording']) for r in ok}
    result=dict(site=site,official_night=n_official,without_twin=n_official-matched,matched=matched,included=len(ok),retained_pct=100*len(ok)/matched,eligible_recordings=len(recs),unique_twins=len(uniq),eligible_unique_twins=len(unique_ok),eligible_reuse=len(ok)-len(unique_ok),no_positive_both=reasons['no_positive_both'],no_positive_real=reasons['no_positive_real'],no_positive_twin=reasons['no_positive_twin'],translation_p50_m=np.median(d),translation_p95_m=np.percentile(d,95),translation_max_m=d.max(),view_axis_p50_deg=np.median(a),view_axis_p95_deg=np.percentile(a,95),view_axis_max_deg=a.max(),gallery_min=min(int(r['candidate_count']) for r in ok),gallery_max=max(int(r['candidate_count']) for r in ok))
    for g in GENS:
        checked=[x for x in imgs if x['generator']==g]
        assert len(checked)==len(uniq)
        result[g+'_readable']=sum(x['status']=='readable' for x in checked)
        result[g+'_missing']=sum(x['status']=='missing' for x in checked)
        result[g+'_invalid']=sum(x['status']=='decode_or_mode_error' for x in checked)
        result[g+'_readable_pct']=100*result[g+'_readable']/len(checked)
    return result
def compare_figure(site,r,gen):
    base=b2.image_dir(site);t=r['twin'];q=r['query'];p=ROOT/'outputs/synth'/gen/site/t
    synth=cvread(p);treatments=factors(synth,site,t,gen)
    imgs=[cvread(base/t),cvread(base/q),synth,treatments[1],treatments[4]]
    heads=['Day twin','Real night',labels[gen],'Synthetic + noise','Synthetic + blur']
    fig,axes=plt.subplots(1,5,figsize=(16,4.1))
    fig.subplots_adjust(left=.015,right=.985,top=.79,bottom=.18,wspace=.035)
    fig.suptitle(site.replace('-',' ').title()+'   /   '+labels[gen],x=.016,y=.975,ha='left',fontsize=20,color='#172B37',fontweight='bold')
    for ax,im,title in zip(axes,imgs,heads):
        ax.imshow(np.rot90(im,-1));ax.axis('off');ax.set_title(title,fontsize=12)
    fig.text(.016,.06,f"Matched pose offset  {float(r['twin_distance_m']):.2f} m, {float(r['twin_angle_deg']):.1f}°     •     Noise SD 1×     •     Motion length 8 px at 1,408 px     •     Same synthetic source for both interventions",fontsize=11,color='#354955')
    name=f'{site}_{gen}.png'
    (out/'panels').mkdir(exist_ok=True)
    fig.savefig(out/'panels'/name,dpi=140);plt.close(fig)
    panels.append(dict(site=site,pair_id=r['pair_id'],generator=gen,real_source=str((base/q).relative_to(ROOT)),day_source=str((base/t).relative_to(ROOT)),synthetic_source=str(p.relative_to(ROOT)),noise_multiplier=1,blur_length_at_1408=8,seed=seed_for(site,t),panel='panels/'+name))
for site in b2.SCENES:
    meta=json.loads((ROOT/'outputs/twins'/f'{site}.json').read_text())
    candidates=[r for r in rows if r['site']==site]; pool[site]=candidates
    official=set(b2.read_list(site,'query_night')); official_counts[site]=len(official)
    twins={r['name']:r['twin']['name'] for r in meta if r['query'] and 'twin' in r}
    assert {r['name'] for r in meta if r['query']}==official
    assert twins=={r['query']:r['twin'] for r in candidates}
    imroot=b2.image_dir(site)
    for r in candidates:
        assert (imroot/r['query']).is_file() and (imroot/r['twin']).is_file()
    names=sorted(set(twins.values()))
    with ThreadPoolExecutor(4) as executor: these=list(executor.map(inspect_file,[(site,g,n) for g in GENS for n in names]))
    images.extend(these); counts.append(summary(site,candidates,len(official),these))
    for rec in sorted({b2.session_of(n) for n in official}):
        records=[r for r in candidates if int(r['recording'])==rec]
        recordings.append(dict(site=site,night_recording=rec,official=sum(b2.session_of(n)==rec for n in official),matched=len(records),included=sum(r['status']=='included' for r in records)))
    for g in GENS: compare_figure(site,lookup[example_ids[site]],g)
    print(site,counts[-1],flush=True)
total=summary('ALL',rows,sum(official_counts.values()),images)
assert total['matched']==2860 and total['included']==2596
writecsv(out/'site_quality.csv',[total,*counts]);writecsv(out/'recording_quality.csv',recordings)
writecsv(out/'generated_image_audit.csv',images);writecsv(out/'panel_manifest.csv',panels)
writecsv(out/'pair_quality.csv',rows)
fig,ax=plt.subplots(figsize=(14.8,4.6));ax.axis('off')
fig.suptitle('Oxford night queries and matched-pair quality',x=.025,y=.955,ha='left',fontsize=21,color='#172B37',fontweight='bold')
columns=['Site','Official\nnight queries','With a\nday twin','Eligible\npairs','Unique eligible\nday twins','Median offset\n(m)','Median view\noffset (°)']
tabdata=[[r['site'].replace('-',' ').title(),r['official_night'],r['matched'],r['included'],r['eligible_unique_twins'],f"{r['translation_p50_m']:.2f}",f"{r['view_axis_p50_deg']:.2f}"] for r in [*counts,total]]
table=ax.table(cellText=tabdata,colLabels=columns,cellLoc='right',colWidths=[.22,.13,.13,.1,.16,.13,.13],bbox=[0,.095,1,.85]);table.auto_set_font_size(False);table.set_fontsize(11)
for (i,j),cell in table.get_celld().items():
    cell.set_edgecolor('white');cell.set_facecolor('#172B37' if i==0 else '#d8eeea' if i==6 else '#f0f4f3' if i%2 else '#fafbf9')
    cell.get_text().set_color('white' if i==0 else '#172B37')
    if j==0: cell.get_text().set_ha('left')
    if i in (0,6):cell.get_text().set_fontweight('bold')
fig.subplots_adjust(left=.025,right=.98,top=.84,bottom=.115)
fig.text(.025,.04,'Pose medians use eligible pairs. Each real query and its day twin must retain a positive after removing the source recording and exact source duplicates.',fontsize=11,color='#354955')
fig.savefig(out/'site_quality.png',dpi=150);plt.close(fig)
(out/'report.md').write_text(f"""# Data quality and five-image comparisons

The official lists contain {total['official_night']:,} night queries. The original pose matcher found {total['matched']:,} twins. The shared-gallery rule retains {total['included']:,} pairs across five sites and {total['eligible_recordings']} night recordings. The {total['eligible_unique_twins']:,} distinct eligible daytime sources imply {total['eligible_reuse']} extra uses of a source. Pooled median translation is {total['translation_p50_m']:.3f} m and median viewing-axis offset is {total['view_axis_p50_deg']:.2f} degrees. Pose percentiles refer to eligible pairs.

The original matcher minimizes distance in metres plus viewing-axis angle divided by ten among daytime frames within 1 m and under 10 degrees, excluding official gallery frames. B2 excludes the twin's entire daytime recording and any byte-identical source copies from every variant's gallery. Both actual query poses must retain a positive within 5 m and 30 degrees. Among matched queries, {total['no_positive_both']} lost positives for both poses, {total['no_positive_real']} for the real pose alone and {total['no_positive_twin']} for the twin alone.

We checked one file per distinct matched source and generator, including pairs excluded later. CycleGAN has {total['cyclegan_readable']:,}/{total['unique_twins']:,} readable RGB images and InstructPix2Pix has {total['ip2p_readable']:,}/{total['unique_twins']:,}. See generated_image_audit.csv for missing files, decoding errors and image dimensions. These figures describe saved outputs. Historical generation attempts, retries and visual realism cannot be inferred from file readability.

Each of the five B5 representative pair IDs has one panel per generator, for ten panels. Day, real night, clean synthetic, medium noise and medium blur appear in that order. All five views rotate 90 degrees clockwise for display. The last two columns use the exact medium-strength image transforms used by the retrieval sweep. Selection and source paths are in panel_manifest.csv. The earlier outcome-based selection covers five sites and need not reflect typical visual quality.
""")
print('AUDIT COMPLETE',total,flush=True)
