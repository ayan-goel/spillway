"""Read physical memory counters on the local Darwin host."""

import ctypes as c
from functools import cache
import os
import sys


@cache
def interfaces():
    if sys.platform != "darwin":
        raise RuntimeError("GGUF benchmarks need Darwin memory accounting")
    system = c.CDLL("/usr/lib/libSystem.B.dylib")
    proc = c.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    return system, system.mach_host_self(), proc, os.sysconf("SC_PAGESIZE")


def host_bytes():
    system, host, _, page = interfaces()
    # HOST_VM_INFO64 counts physical compressor pages, including them only
    # once. Clean file cache is reclaimable and has a separate process RSS check.
    stats = (c.c_uint32 * 128)()
    count = c.c_uint32(len(stats))
    if system.host_statistics64(host, 4, c.byref(stats), c.byref(count)) or count.value < 36:
        raise RuntimeError("Missing host VM counters")
    wired, compressor, anonymous = stats[3], stats[32], stats[35]
    return (wired + compressor + anonymous) * page


def process_bytes(pid):
    _, _, proc, _ = interfaces()
    # Darwin's rusage_info_v4 starts with a 16-byte UUID. Use its lifetime
    # footprint high water to include short peaks between resident samples.
    info = (c.c_uint64 * 37)()
    if proc.proc_pid_rusage(pid, 4, c.byref(info)):
        error = c.get_errno()
        raise OSError(error, os.strerror(error))
    return info[8], max(info[9], info[30])
