"""Extract official FireCube chunks with HTTP ranges, without the 23.5 GB file.

The derived NetCDF preserves source values losslessly and includes provenance.
No synthetic rows or other wildfire datasets are substituted for FireCube.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import threading
import time
from typing import TypedDict
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

SOURCE_URL = 'https://zenodo.org/records/6475592/files/dataset_greece.nc?download=1'
SOURCE_DOI = '10.5281/zenodo.6475592'
SOURCE_BYTES = 23_501_672_194
SOURCE_MD5 = 'f76aa1373995f374f1a24c18aecb1a65'
FEATURES = ('avg_t2m','avg_rh','avg_u10','avg_v10','avg_tp','ndvi')
VARIABLES = ('burned_areas','ignition_points') + FEATURES
DEFAULT_SUBSET = Path('data/raw/firecube/attica_evia_summer.nc')
_REQUEST_LOCK = threading.Lock()
_LAST_REQUEST = 0.0


class ByteRangeHash(TypedDict):
    start: int
    end_exclusive: int
    sha256: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda:source.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def fetch_range(start: int, end: int) -> bytes:
    """Reject an ignored Range header instead of downloading the entire cube."""
    global _LAST_REQUEST
    for attempt in range(8):
        try:
            with _REQUEST_LOCK:
                time.sleep(max(0,.6-(time.monotonic()-_LAST_REQUEST)))
                _LAST_REQUEST = time.monotonic()
            request = Request(SOURCE_URL,headers={'Range':f'bytes={start}-{end-1}'})
            with urlopen(request,timeout=60) as response:
                expected = f'bytes {start}-{end-1}/{SOURCE_BYTES}'
                if response.status != 206 or response.headers.get('Content-Range') != expected:
                    raise ValueError('Official server did not honor the requested byte range')
                data = response.read(end-start+1)
                if len(data) != end-start:
                    raise ValueError('Incomplete FireCube byte range')
                return data
        except HTTPError as error:
            if error.code not in (429,500,502,503,504) or attempt==7:
                raise
            delay = max(10,min(float(error.headers.get('Retry-After',60)),120))
            print(f'Source HTTP {error.code}; backing off {delay:g}s',flush=True)
            time.sleep(delay)
        except (OSError,TimeoutError):
            if attempt == 7:
                raise
            time.sleep(2**attempt)
    raise RuntimeError('Range retrieval failed')


class CachedRangeFile(io.RawIOBase):
    """Seekable, bounded disk cache; HDF5 metadata requests survive interruptions."""
    def __init__(self, cache: Path, block_size: int = 4*1024*1024):
        self.cache = cache
        cache.mkdir(parents=True,exist_ok=True)
        self.block_size = block_size
        self.position = 0
        self.total_requested_bytes = 0
        self.last_block: tuple[int,bytes] | None = None

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence==0 else self.position+offset if whence==1 else SOURCE_BYTES+offset
        return self.position

    def read(self, size=-1):
        if size<0:
            raise ValueError('Unbounded reads of the full FireCube file are disabled')
        result = bytearray()
        remaining = min(size,SOURCE_BYTES-self.position)
        while remaining>0:
            start = self.position//self.block_size*self.block_size
            end = min(start+self.block_size,SOURCE_BYTES)
            if self.last_block is not None and self.last_block[0]==start:
                block = self.last_block[1]
            else:
                path = self.cache/f'{start}-{end}.bin'
                if path.exists() and path.stat().st_size==end-start:
                    block = path.read_bytes()
                else:
                    if sum(p.stat().st_size for p in self.cache.glob('*.bin'))+end-start>2*1024**3:
                        raise ValueError('FireCube range cache reached its 2 GiB bound')
                    block = fetch_range(start,end)
                    path.write_bytes(block)
                    self.total_requested_bytes += len(block)
                self.last_block = (start,block)
            offset = self.position-start
            length = min(remaining,len(block)-offset)
            result.extend(block[offset:offset+length])
            self.position += length
            remaining -= length
        return bytes(result)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def extract_subset(output: Path = DEFAULT_SUBSET) -> dict:
    import h5netcdf
    import h5py

    output.parent.mkdir(parents=True,exist_ok=True)
    manifest_path = output.with_suffix('.provenance.json')
    if output.exists():
        raise FileExistsError(f'Preserving existing subset: {output}')
    partial = output.with_suffix('.partial.nc')
    # Fixed geographic window, selected independently of observed labels.
    y0,y1,x0,x1 = 416,572,560,700
    with CachedRangeFile(output.parent/'range-cache') as remote:
        with h5py.File(remote,'r') as source, h5netcdf.File(partial,'w') as target:
            if source.attrs['title'].decode() != 'FireCube: A Daily Datacube for the Modeling and Analysis of Wildfires in Greece':
                raise ValueError('Unexpected source dataset title')
            if source['ignition_points'].shape != (4560,983,1253):
                raise ValueError('Unexpected official cube dimensions')
            original_time = source['time'][:]
            dates = np.datetime64('2009-03-06T10:00:00') + original_time.astype('timedelta64[D]')
            starts = sorted({i//4*4 for i,d in enumerate(dates)
                             if 2017<=int(str(d)[:4])<=2021 and '07-01'<=str(d)[5:10]<='08-28'})
            indices = np.array([i+j for i in starts for j in range(4)],dtype=int)
            target.dimensions = {'time':len(indices),'y':y1-y0,'x':x1-x0}
            target.attrs.update({'title':'Verified-source FireCube geographic/time subset',
                                 'source_doi':SOURCE_DOI,'source_url':SOURCE_URL,
                                 'license':'CC BY 4.0','crs':'EPSG:4326',
                                 'scope':'Attica / Evia window; 2017–2021 July–August; chunk boundary padding included'})
            for name,values,unit in (('time',original_time[indices],'days since 2009-03-06 10:00:00'),
                                      ('y',source['y'][y0:y1],'degrees_north'),
                                      ('x',source['x'][x0:x1],'degrees_east')):
                coordinate = target.create_variable(name,(name,),dtype='f8',data=values)
                coordinate.attrs['units'] = unit
            for name in VARIABLES:
                src = source[name]
                if src.chunks != (4,52,70) or src.dtype != np.dtype('float32'):
                    raise ValueError(f'Unexpected chunk layout for {name}')
                dst = target.create_variable(name,('time','y','x'),dtype=src.dtype,fillvalue=np.nan,
                                              chunks=src.chunks,compression=src.compression,
                                              compression_opts=src.compression_opts,shuffle=src.shuffle,
                                              fletcher32=src.fletcher32)
                for key in ('units','long_name','title'):
                    if key in src.attrs:
                        value = src.attrs[key]
                        dst.attrs[key] = value.decode() if isinstance(value,bytes) else value
                for local_t,original_t in enumerate(starts):
                    # Native hyperslab reads use HDF5's efficient chunk lookup.
                    # Preserve float32 source values without interpolation.
                    values = src[original_t:original_t+4,y0:y1,x0:x1]
                    dst[local_t*4:local_t*4+4,:,:] = values
                    if (local_t+1)%16==0:
                        print(f'{name}: {local_t+1}/{len(starts)} time blocks',flush=True)
                target.flush()
                print(f'Extracted {name}',flush=True)
            new_range_bytes = remote.total_requested_bytes
            range_hashes: list[ByteRangeHash] = [{'start':int(p.stem.split('-')[0]),
                             'end_exclusive':int(p.stem.split('-')[1]),
                             'sha256':sha256_file(p)} for p in remote.cache.glob('*.bin')]
            transfer_bytes = sum(r['end_exclusive']-r['start'] for r in range_hashes)
            source_times = [str(dates[indices[0]]),str(dates[indices[-1]])]
            bounds = [float(source['x'][x0]),float(source['y'][y1-1]),float(source['x'][x1-1]),float(source['y'][y0])]
    # Exercise HDF5's decompression/checks on all extracted arrays before promoting.
    with h5netcdf.File(partial,'r') as subset:
        for name in VARIABLES:
            data = subset.variables[name][:]
            if not np.isfinite(data).any():
                raise ValueError(f'Extracted {name} is empty')
            if name in ('ignition_points','burned_areas') and not set(np.unique(data[np.isfinite(data)])).issubset({0,1}):
                raise ValueError('Unexpected fire labels')
    partial.replace(output)
    manifest = {'source_doi':SOURCE_DOI,'source_url':SOURCE_URL,'source_bytes':SOURCE_BYTES,
                'source_md5_published':SOURCE_MD5,'full_source_md5_recomputed':False,
                'extracted_at_utc':datetime.now(timezone.utc).isoformat(),
                'source_index_window':{'y':[y0,y1],'x':[x0,x1]},'time_window':source_times,
                'requested_years':[2017,2018,2019,2020,2021],'requested_season':'July 1–August 28',
                'chunk_padding_days':True,'bounds_wsen':bounds,'variables':list(VARIABLES),
                'selection':'Fixed geographic/season subset, not selected by target values',
                'range_bytes':transfer_bytes,'new_range_bytes_this_run':new_range_bytes,
                'transfer_accounting':'Union of cached source byte ranges, including HDF5 metadata; not the full source file size.',
                'subset_bytes':output.stat().st_size,'subset_sha256':sha256_file(output),
                'ranges':sorted(range_hashes,key=lambda r:r['start']),
                'verification':'Official HTTPS source, exact HTTP Content-Range and size, source HDF5 identity/schema, original HDF5 values read with native decoding and recompressed losslessly, derived-file SHA-256. Full source checksum not recomputed.',
                'license':'CC BY 4.0','creators':['Ioannis Prapas','Spyros Kondylatos','Ioannis Papoutsis']}
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def add_burned_target(output: Path = DEFAULT_SUBSET) -> dict:
    """Add the publisher's burned-footprint hazard target to an existing subset."""
    import h5netcdf
    import h5py

    manifest_path = output.with_suffix('.provenance.json')
    manifest = json.loads(manifest_path.read_text())
    old_hash = sha256_file(output)
    if old_hash != manifest['subset_sha256']:
        raise ValueError('Existing subset checksum mismatch')
    with h5netcdf.File(output,'r') as existing:
        if 'burned_areas' in existing.variables:
            return manifest
    backup = output.with_name(output.stem+'-ignition-original.nc')
    if not backup.exists():
        shutil.copyfile(output,backup)
        backup.with_suffix('.provenance.json').write_text(manifest_path.read_text())
    partial = output.with_suffix('.augment.partial.nc')
    shutil.copyfile(output,partial)
    with CachedRangeFile(output.parent/'range-cache') as remote:
        with h5py.File(remote,'r') as source, h5netcdf.File(partial,'a') as target:
            original_times = source['time'][:]
            selected_times = target.variables['time'][:]
            indices = np.searchsorted(original_times,selected_times)
            if not np.array_equal(original_times[indices],selected_times):
                raise ValueError('Subset dates do not match original FireCube dates')
            y0,y1 = manifest['source_index_window']['y']
            x0,x1 = manifest['source_index_window']['x']
            src = source['burned_areas']
            dst = target.create_variable('burned_areas',('time','y','x'),dtype=src.dtype,fillvalue=np.nan,
                                         chunks=src.chunks,compression=src.compression,
                                         compression_opts=src.compression_opts,shuffle=src.shuffle,
                                         fletcher32=src.fletcher32)
            for key in ('units','long_name','title'):
                value = src.attrs[key]
                dst.attrs[key] = value.decode() if isinstance(value,bytes) else value
            for local in range(0,len(indices),4):
                original = int(indices[local])
                values = src[original:original+4,y0:y1,x0:x1]
                dst[local:local+4,:,:] = values
                if (local//4+1)%16==0:
                    print(f'burned_areas: {local//4+1}/{len(indices)//4} time blocks',flush=True)
            target.flush()
    with h5netcdf.File(partial,'r') as check:
        labels = check.variables['burned_areas'][:]
        if not set(np.unique(labels[np.isfinite(labels)])).issubset({0,1}):
            raise ValueError('Unexpected burned-footprint labels')
        print('Burned-footprint positive cells:',int(np.nansum(labels)),flush=True)
    partial.replace(output)
    manifest['variables'] = list(VARIABLES)
    manifest['subset_bytes'] = output.stat().st_size
    manifest['subset_sha256'] = sha256_file(output)
    manifest['target_added_at_utc'] = datetime.now(timezone.utc).isoformat()
    manifest['previous_ignition_only_sha256'] = old_hash
    manifest['ranges'] = sorted([{'start':int(p.stem.split('-')[0]),
                                  'end_exclusive':int(p.stem.split('-')[1]),
                                  'sha256':sha256_file(p)} for p in (output.parent/'range-cache').glob('*.bin')],
                                key=lambda r:int(str(r['start'])))
    manifest['target_definition_reference'] = 'https://doi.org/10.1029/2022GL099368'
    manifest['range_bytes'] = sum(r['end_exclusive']-r['start'] for r in manifest['ranges'])
    manifest.pop('metadata_bytes',None)
    temporary_manifest = manifest_path.with_suffix('.partial.json')
    temporary_manifest.write_text(json.dumps(manifest,indent=2)+'\n')
    temporary_manifest.replace(manifest_path)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_SUBSET)
    parser.add_argument('--add-burned-target',action='store_true')
    args = parser.parse_args()
    result = add_burned_target(args.output) if args.add_burned_target else extract_subset(args.output)
    print(json.dumps({k:v for k,v in result.items() if k!='ranges'},indent=2))
