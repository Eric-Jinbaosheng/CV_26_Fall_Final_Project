import argparse
import gzip
import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset
from common import *
from megaloc_model import MegaLoc

class Images(Dataset):
    def __init__(self,site,gen,names):
        self.site,self.gen,self.names=site,gen,names
    def __len__(self): return len(self.names)
    def __getitem__(self,i):
        name=self.names[i]
        file=ROOT/'outputs/synth'/self.gen/self.site/name
        bgr=cv2.imread(str(file),cv2.IMREAD_COLOR| cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None: raise ValueError(str(file))
        img=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        variants=factors(img,self.site,name,self.gen)
        # Re-extract controls along with the six changed images.
        h,w=img.shape[:2]
        size=(int(round(w*1024/max(h,w))),int(round(h*1024/max(h,w))))
        def preprocess(x):
            x=x.astype(np.float32)
            return cv2.resize(x,size,interpolation=cv2.INTER_AREA) if max(h,w)>1024 else x
        return np.stack([preprocess(x) for x in [img,*variants]])

def scoreset(site,rows):
    gallery=b2.read_list(site,'db')
    sessions=np.array([b2.session_of(n) for n in gallery])
    twins=[r['twin'] for r in rows]
    dupe=b2.duplicate_exclusions(b2.image_dir(site),twins,gallery,sessions)
    frames=b2.load_frames(site)
    gc,ga=b2.poses(frames,gallery)
    tc,ta=b2.poses(frames,twins)
    ids_list=[];pos_list=[]
    for i,r in enumerate(rows):
        valid=sessions!=int(r['twin_recording'])
        valid[dupe[twins[i]]]=False
        ids=np.flatnonzero(valid)
        pos=b2.positives(tc[i],ta[i],gc[ids],ga[ids])
        assert len(ids)==int(r['candidate_count']) and pos.sum()==int(r['n_positive_twin'])>0
        ids_list.append(ids);pos_list.append(pos)
    return b2.descriptors(ROOT/'outputs/e1'/site/'gfeat-db.h5',gallery),ids_list,pos_list

def run(site):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    results=HERE/'runs'/site
    results.mkdir(exist_ok=True,parents=True)
    rows=[r for r in readcsv(B2/'pair_eligibility.csv') if r['status']=='included' and r['site']==site]
    assert rows
    names=list(dict.fromkeys(r['twin'] for r in rows))
    index={n:i for i,n in enumerate(names)}
    indices=np.array([index[r['twin']] for r in rows])
    old={(r['pair_id'],r['variant']):int(r['first_positive_rank']) for r in readcsv(B2/'per_query.csv') if r['site']==site}
    db,ids,positives=scoreset(site,rows)
    weights=ROOT/'weights/model.safetensors'
    model=MegaLoc();model.load_state_dict(load_file(str(weights)));model.eval().cuda()
    mean=torch.tensor([.485,.456,.406],device='cuda').view(1,3,1,1)
    std=torch.tensor([.229,.224,.225],device='cuda').view(1,3,1,1)
    print(site,len(rows),'pairs,',len(names),'sources',torch.cuda.get_device_name(),flush=True)
    config=strength_metadata()
    for g in GENS:
        manifest=results/(g+'.json')
        if manifest.exists() and (results/(g+'.csv')).exists(): continue
        data=Images(site,g,names)
        ck=results/(g+'.checkpoint')
        ck.mkdir(exist_ok=True)
        offset=0
        saved=sorted(ck.glob('batch-*.npy'))
        for f in saved:
            start=int(f.stem.split('-')[-1])
            assert start==offset
            offset+=len(np.load(f,mmap_mode='r'))
        loader=DataLoader(torch.utils.data.Subset(data,range(offset,len(names))),batch_size=1,num_workers=3,prefetch_factor=1,pin_memory=True)
        cache=b2.descriptors(ROOT/'outputs/e1'/site/f'gfeat-{g}.h5',names)
        output=np.empty((len(names),7,db.shape[1]),np.float16)
        for f in saved:
            part=np.load(f)
            start=int(f.stem.split('-')[-1])
            output[start:start+len(part)]=part
        print('Resume',g,'at',offset,flush=True)
        with torch.inference_mode():
            for i,batch in enumerate(loader,offset):
                images=batch[0].permute(0,3,1,2).cuda(non_blocking=True).float()/255
                if max(images.shape[-2:])>1024: raise ValueError('Synthetic image exceeds original E1 resize limit')
                images=(images-mean)/std
                pred=torch.cat([model(x) for x in images.split(4)]).cpu().numpy()
                output[i]=pred.astype(np.float16)
                if i==0:
                    cosine=float(np.dot(pred[0],cache[0])/(np.linalg.norm(pred[0])*np.linalg.norm(cache[0])))
                    print(g,'first clean cosine',cosine,'input',list(images.shape),flush=True)
                    if cosine<.999: raise ValueError('Clean descriptor diverges from B2')
                if (i+1)%32==0 or i+1==len(names):
                    start=i//32*32
                    temp=ck/'saving.npy'
                    np.save(temp,output[start:i+1])
                    temp.replace(ck/f'batch-{start:05d}.npy')
                    print(g,i+1,'/',len(names),flush=True)
        clean=output[:,0].astype(np.float32)
        cos=np.sum(clean*cache,axis=1)/(np.linalg.norm(clean,axis=1)*np.linalg.norm(cache,axis=1))
        assert cos.min()>.999 and np.isfinite(output).all()
        records=[];rank_diffs=0;hit_diffs=0
        for j,(factor,level) in enumerate([('clean',0),*VARIANTS]):
            feat=output[:,j].astype(np.float32)
            for start in range(0,len(rows),32):
                score=feat[indices[start:start+32]]@db.T
                for ix,sc in enumerate(score,start):
                    order=np.argsort(-sc[ids[ix]],kind='stable')
                    rank=int(np.flatnonzero(positives[ix][order])[0]+1)
                    if j==0:
                        expected=old[(rows[ix]['pair_id'],g)]
                        rank_diffs+=expected!=rank
                        hit_diffs+=any((rank<=k)!=(expected<=k) for k in (1,5,10))
                    records.append(dict(pair_id=rows[ix]['pair_id'],site=site,recording=rows[ix]['recording'],generator=g,factor=factor,level=level,first_positive_rank=rank))
        writecsv(results/(g+'.csv'),records)
        manifest.write_text(json.dumps(dict(**config,site=site,generator=g,unique=len(names),pairs=len(rows),clean_min_cos=float(cos.min()),rank_diffs=rank_diffs,hit_diffs=hit_diffs,job_id=os.environ.get('SLURM_JOB_ID')),indent=2))
        print('DONE',g,'min cosine',cos.min(),'different clean hit indicators',hit_diffs,flush=True)
if __name__=='__main__':
    run(b2.SCENES[int(sys.argv[1])])
