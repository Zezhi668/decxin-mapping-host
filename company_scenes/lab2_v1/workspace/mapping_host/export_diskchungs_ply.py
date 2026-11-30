#!/usr/bin/env python3
"""Stream DiskChunGS v1 CPU chunks into a standard 3DGS binary PLY."""
import argparse
import json
from pathlib import Path
import struct
import numpy as np

PREFIX=struct.Struct('<IIqI')
HEADER=struct.Struct('<10IQ')  # x86_64 TensorHeader: dims, sizes[8], dtype, bytes

def prefix(path):
    with path.open('rb') as f:
        magic,version,chunk_id,n=PREFIX.unpack(f.read(PREFIX.size))
    if magic!=0x43484E4B or version!=1:raise ValueError('Unsupported chunk: '+str(path))
    return chunk_id,n

def tensor(f):
    h=HEADER.unpack(f.read(HEADER.size));dims=h[0];shape=tuple(h[1:1+dims]);dtype=h[9];size=h[10]
    if dims>8 or dtype!=6 or size!=int(np.prod(shape))*4:raise ValueError('Expected packed Float32 Gaussian parameters')
    data=f.read(size)
    if len(data)!=size:raise ValueError('Truncated tensor')
    value=np.frombuffer(data,dtype='<f4').reshape(shape)
    if not np.isfinite(value).all():raise ValueError('Nonfinite Gaussian parameters')
    return value

def chunks(scene):
    manifest=json.loads((scene/'chunk_manifest.json').read_text())
    expected=dict(zip(manifest['chunks_on_disk'],manifest['chunk_gaussian_counts']))
    result=[]
    for path in sorted((scene/'chunks').glob('*.bin')):
        chunk_id,n=prefix(path)
        if chunk_id not in expected or n!=expected.pop(chunk_id):raise ValueError('Chunk does not match manifest: '+str(path))
        result.append((path,n))
    if expected:raise ValueError('Missing chunks')
    if not result:raise ValueError('Empty map')
    return result

def export(scene,output):
    records=chunks(scene);total=sum(n for _,n in records)
    with records[0][0].open('rb') as f:
        f.seek(PREFIX.size);tensor(f);tensor(f);rest=tensor(f);n_rest=rest.shape[1]*rest.shape[2]
    names=['x','y','z','nx','ny','nz']+['f_dc_'+str(i) for i in range(3)]+['f_rest_'+str(i) for i in range(n_rest)]+['opacity']+['scale_'+str(i) for i in range(3)]+['rot_'+str(i) for i in range(4)]
    with output.open('xb') as out:
        header='ply\nformat binary_little_endian 1.0\ncomment native_ORB_map_coordinates\nelement vertex '+str(total)+'\n'
        header+=''.join('property float '+name+'\n' for name in names)+'end_header\n'
        out.write(header.encode())
        for path,n in records:
            with path.open('rb') as f:
                f.seek(PREFIX.size)
                xyz,dc,rest,scale,rotation,opacity=[tensor(f) for _ in range(6)]
            if xyz.shape!=(n,3) or dc.shape!=(n,1,3) or rest.shape!=(n,n_rest//3,3) or scale.shape!=(n,3) or rotation.shape!=(n,4) or opacity.shape!=(n,1):raise ValueError('Invalid Gaussian shapes: '+str(path))
            rows=np.concatenate([xyz,np.zeros_like(xyz),dc.transpose(0,2,1).reshape(n,3),rest.transpose(0,2,1).reshape(n,n_rest),opacity,scale,rotation],axis=1).astype('<f4')
            out.write(rows.tobytes())
    return {'points':total,'chunks':len(records),'sh_degree':int(np.sqrt(n_rest//3+1))-1,'properties':len(names),'bytes':output.stat().st_size}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    print(json.dumps(export(a.scene,a.output),indent=2))
