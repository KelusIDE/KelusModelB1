import sys
from pathlib import Path
import numpy as np
from shape3_geometry import samples
source,target=map(Path,sys.argv[1:])
data,stats=samples(source)
temporary=target.with_suffix('.tmp.npz')
np.savez_compressed(temporary,**data)
temporary.replace(target)
print(stats,flush=True)
