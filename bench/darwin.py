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


@cache
def power_interfaces():
    io = c.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
    cf = c.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    io.IOPSCopyPowerSourcesInfo.restype = c.c_void_p
    io.IOPSGetProvidingPowerSourceType.argtypes = [c.c_void_p]
    io.IOPSGetProvidingPowerSourceType.restype = c.c_void_p
    cf.CFStringGetCString.argtypes = [c.c_void_p, c.c_char_p, c.c_long, c.c_uint32]
    cf.CFStringGetCString.restype = c.c_bool
    cf.CFRelease.argtypes = [c.c_void_p]
    cf.CFRelease.restype = None
    return io, cf


def on_ac():
    io, cf = power_interfaces()
    snapshot = io.IOPSCopyPowerSourcesInfo()
    if not snapshot:
        return False
    try:
        source = io.IOPSGetProvidingPowerSourceType(snapshot)
        text = c.create_string_buffer(32)
        return bool(source and cf.CFStringGetCString(source, text, len(text), 0x08000100)
                    and text.value == b"AC Power")
    finally:
        cf.CFRelease(snapshot)


def conditions():
    # Query native counters at the memory sampling cadence. Spawning sysctl
    # and pmset for every sample would compete with the timed processes.
    system = interfaces()[0]
    level = c.c_int()
    swap = (c.c_uint64 * 4)()
    for key, data in ((b"kern.memorystatus_vm_pressure_level", level), (b"vm.swapusage", swap)):
        size = c.c_size_t(c.sizeof(data))
        if system.sysctlbyname(key, c.byref(data), c.byref(size), None, 0) or size.value != c.sizeof(data):
            raise RuntimeError("Missing pressure or swap reading")
    # Darwin xsw_usage stores total, available and used bytes in that order.
    return on_ac(), level.value, swap[2]/2**20
