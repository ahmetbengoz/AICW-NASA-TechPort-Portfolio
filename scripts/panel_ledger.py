"""An example decision record. No evaluation ballots enter the proposals."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from panel_audit import (read_block, hamilton, SEED, freeze, ordered,
                         decide, OUT, LIMIT, split, publish)


def example(folder):
    files=sorted(Path(folder).glob('poland_warszawa_2023_?*.pb'))
    assert len(files)==18
    labels=[next(x.split(';',1)[1] for x in f.read_text(encoding='utf-8-sig').splitlines()
                 if x.startswith('subunit;')) for f in files]
    ids0,blocks=zip(*(read_block(f,'warszawa') for f in files))
    ids=np.concatenate(ids0)
    sizes=np.array(list(map(len,ids0)))
    g=np.repeat(np.arange(len(files)),sizes)
    k=int(np.ceil(len(ids)*.2))
    q=hamilton(sizes,k,sizes)
    pilot,val,_,n,m,samples=split(blocks,[SEED,2023,0],10,30)
    a,add,drop,_,lv,mo=freeze(ids,g,q,pilot,val,n,m,samples,LIMIT['warszawa'],None)
    j,c=ordered(lv,mo,.01)
    assert decide(j,c,24)=='open' and j==24 and c==33
    result=dict(area=labels,project_count=sizes,start=q)
    for count,key in [(24,'cap_24'),(c,'proposed_33'),(len(add),'reference')]:
        x=a.copy()
        x[add[:count]],x[drop[:count]]=True,False
        seats=np.bincount(g[x],minlength=len(q))
        assert seats.sum()==k and np.abs(seats-q).sum()==2*count
        result[key]=seats
    result['change_from_start']=result['proposed_33']-q
    result['extra_vs_cap']=result['proposed_33']-result['cap_24']
    publish(pd.DataFrame(result),'example_ledger')


if __name__=='__main__':
    example(sys.argv[1])

