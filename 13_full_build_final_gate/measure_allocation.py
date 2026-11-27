"""Read-only Windows allocation measurement for one bounded output directory."""
import argparse
import ctypes
import json
import os
from pathlib import Path
from collections import Counter

def volume_cluster_bytes(path):
    root=Path(path).resolve().anchor
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    sectors=ctypes.c_ulong();bytes_per=ctypes.c_ulong()
    free=ctypes.c_ulong();total=ctypes.c_ulong()
    kernel.GetDiskFreeSpaceW.argtypes=[ctypes.c_wchar_p,ctypes.POINTER(ctypes.c_ulong),
        ctypes.POINTER(ctypes.c_ulong),ctypes.POINTER(ctypes.c_ulong),ctypes.POINTER(ctypes.c_ulong)]
    if not kernel.GetDiskFreeSpaceW(root,ctypes.byref(sectors),ctypes.byref(bytes_per),
                                    ctypes.byref(free),ctypes.byref(total)):
        raise ctypes.WinError(ctypes.get_last_error())
    return sectors.value*bytes_per.value

def file_system_name(path):
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    name=ctypes.create_unicode_buffer(256)
    fs=ctypes.create_unicode_buffer(256)
    serial=ctypes.c_ulong();max_component=ctypes.c_ulong();flags=ctypes.c_ulong()
    kernel.GetVolumeInformationW.argtypes=[ctypes.c_wchar_p,ctypes.c_wchar_p,ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_ulong),ctypes.POINTER(ctypes.c_ulong),ctypes.POINTER(ctypes.c_ulong),
        ctypes.c_wchar_p,ctypes.c_ulong]
    if not kernel.GetVolumeInformationW(Path(path).resolve().anchor,name,256,
        ctypes.byref(serial),ctypes.byref(max_component),ctypes.byref(flags),fs,256):
        raise ctypes.WinError(ctypes.get_last_error())
    return fs.value

def allocated_bytes(path):
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.CreateFileW.argtypes=[ctypes.c_wchar_p,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_void_p,
                                 ctypes.c_ulong,ctypes.c_ulong,ctypes.c_void_p]
    kernel.CreateFileW.restype=ctypes.c_void_p
    kernel.GetFileInformationByHandleEx.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_ulong]
    kernel.GetFileInformationByHandleEx.restype=ctypes.c_int
    kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    class FileStandardInfo(ctypes.Structure):
        _fields_=[('AllocationSize',ctypes.c_longlong),('EndOfFile',ctypes.c_longlong),
                  ('NumberOfLinks',ctypes.c_ulong),('DeletePending',ctypes.c_ubyte),
                  ('Directory',ctypes.c_ubyte)]
    handle=kernel.CreateFileW(str(path),0,7,None,3,0,None)
    if handle==ctypes.c_void_p(-1).value:raise ctypes.WinError(ctypes.get_last_error())
    try:
        info=FileStandardInfo()
        if not kernel.GetFileInformationByHandleEx(handle,1,ctypes.byref(info),ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        return info.AllocationSize,info.EndOfFile
    finally:kernel.CloseHandle(handle)

def measure(run):
    if os.name!='nt':raise RuntimeError('Windows allocation API required')
    run=Path(run).resolve();cluster=volume_cluster_bytes(run)
    files=Counter();logical=Counter();allocated=Counter();png_sizes=Counter();png_alloc=Counter()
    for path in run.rglob('*'):
        if not path.is_file():continue
        group='PNG' if path.suffix.lower()=='.png' else 'manifest' if path.name=='manifest.jsonl' else 'other'
        alloc,length=allocated_bytes(path)
        if length!=path.stat().st_size:raise RuntimeError(f'file size changed during measurement: {path}')
        files[group]+=1;logical[group]+=length;allocated[group]+=alloc
        if group=='PNG':png_sizes[length]+=1;png_alloc[alloc]+=1
    return {'run_path':str(run),'file_system':file_system_name(run),
            'allocation_unit_bytes':cluster,'file_counts':dict(files),
            'logical_bytes':dict(logical),'allocated_bytes':dict(allocated),
            'png_logical_size_min_max':[min(png_sizes),max(png_sizes)],
            'png_allocated_size_min_max':[min(png_alloc),max(png_alloc)],
            'png_logical_size_mean':logical['PNG']/files['PNG'],
            'png_allocated_size_mean':allocated['PNG']/files['PNG'],
            'note':'FileStandardInfo AllocationSize counts data allocation. Small resident files may be below one cluster; directory and MFT metadata are additional.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run_dir');a=p.parse_args()
    print(json.dumps(measure(a.run_dir),indent=2))
