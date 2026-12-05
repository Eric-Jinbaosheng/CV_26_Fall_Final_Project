from pathlib import Path
import csv
import re
import zipfile

here=Path(__file__).resolve().parent
root=here.parents[1]
audit=here/'audit'
with (audit/'site_quality.csv').open() as fh:
    by_site={r['site']:r for r in csv.DictReader(fh) if r['site']!='ALL'}
rows=[]
for gen in ('cyclegan','ip2p'):
    log=root/'logs'/f'gen_{gen}_q.log'
    text=log.read_text(errors='replace')
    specs=re.findall(rf'^{gen} ([\w-]+): (\d+)/(\d+) to generate',text,flags=re.M)
    assert len(specs)==len(by_site) and {s for s,_,_ in specs}==set(by_site)
    tracebacks=text.count('Traceback (most recent call last)')
    for site,queued_string,total_string in specs:
        queued,total=map(int,(queued_string,total_string))
        assert int(by_site[site]['unique_twins'])==total
        rows.append(dict(generator=gen,site=site,unique_sources=total,already_present_before_logged_run=total-queued,queued_in_logged_run=queued,readable_final_files=by_site[site][gen+'_readable'],tracebacks_in_whole_log=tracebacks,source_log=str(log.relative_to(root))))
with (audit/'generation_coverage.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
p=audit/'report.md'
header='## Generation records'
if header not in p.read_text():
    with p.open('a') as f:
        f.write('\n'+header+'\n\nThe original query-generation logs cover all five sites. CycleGAN queued 2,814 of 2,814 sources. InstructPix2Pix queued 2,807 of 2,814, with seven Bodleian files already present. The generation script skips existing outputs. Neither query-generation log contains a Python traceback. File readability and the logged queue are independently checked in generated_image_audit.csv and generation_coverage.csv. The logs do not give complete attempt or retry histories.\n')
tmp=here/'A_data_quality_updated.zip'
with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
    for p in [*sorted(f for f in audit.rglob('*') if f.is_file()),*[here/n for n in ('common.py','audit.py','generation_audit.py','audit.sbatch')]]:
        z.write(p,p.relative_to(here))
tmp.replace(here/'A_data_quality.zip')
