#!/usr/bin/env python3
"""
refire_chain_v9.py — MONOLITHIC driverless CMP 170HX unlock, 610.43.02-AWARE. No local-module imports.

v9 == v8 + CONFIG4 refresh rate fix for 80GB stability
  Big Ptoughneigh found the HBM refresh knob: NV_PFB_FBPA_CONFIG4 @ 0x9A02A0.
  Refresh interval (bits[14:0]) does not scale with capacity. 80GB uses
  the same 2GB/ch rate, so half the rows miss retention. Fix: halve tREFI.
  CONFIG4 is PLM-gated, fired via HS ROP run().
  Stock: 0xC4030033 (tREFI=51), Target: 0xC403001A (tREFI=26, 2x rate).

v8 == v7 + LTC decode programmer added to fire_memory/fire_all.
  The decode register (LTC_CTRL 0x17e2a0) was left at 0x60000300 (2GB/ch) in v7
  because fire_memory() never wrote it. The decode programmer (previously only in
  the legacy geometry_chain_80_v5 path) is now called from fire_memory() after
  CFG1+LMR are set, so the LTC decode matches the new HBM geometry.
  Target: decode=0x10000300 (4GB/ch field=1) instead of 0x60000300 (field=6, 2GB/ch).

v7 == v6 (identical booter-overflow fire engine) + the 610.43.02 driver flow.

*** 610.43.02 SUPPORT (HW-CONFIRMED 2026-07-24): all 3 unlocks work driverlessly on 610. ***
  The SAME `--all` fire (compute SS0 + memory 40GB + PCIe Gen2 cap) that works on the 580 stock
  driver ALSO works on the dartraiden-patched 610.43.02 driver -- WITH ONE RULE:
    * Load 610 in GSP-RM mode (NVreg_EnableGpuFirmware=1), NOT CPU-RM.
      610 CPU-RM (EnableGpuFirmware=0) fails RmInitAdapter(0x25) on the fired 40GB state; 610 GSP-RM
      boots it cleanly (WPR2_HI=0 -> kgspIsWpr2Up_TU102 returns false -> the NV_ERR_INVALID_STATE
      path amogh patches in-driver is never hit). The fire engine itself needs NO change for 610.
  Verified on 610 GSP-RM: compute 12.08 TF/s (unlocked), memory 40GB dense-verified REAL (no fold),
  PCIe Gen2 link 5GT/s. Use `--all` to fire, then `--drive-610` to load the driver + retrain.
  (For the graphics/Vulkan path use the dartraiden-patched 610.43.02; see README-LINUX -> driver 610.43.02.)

v6 base: v5 (compute / memory 40|64|80 / pcie-gen2 / pcie-retrain / geometry80) with the entire
stack inlined: the SEC2 booter-overflow DELIVERY primitives (was refire_chain.py) + the re-entrant
write ENGINE (was refire_chain_v2.py) + the unlock LOGIC (was refire_chain_v5.py) are all in this
one file. Only stdlib is used (os, sys, mmap, ctypes, struct, time, subprocess).

The only NON-module inputs are the two signed-booter DATA files (image + sig) and the card itself:
  * root; GPU UNBOUND from any nvidia driver
  * signed SEC2 booter_load HS ucode (GA100; sig baked at 0x8900) -- default paths in prepare()
  * hugepages:      echo 16 | sudo tee /proc/sys/vm/nr_hugepages
  * kernel cmdline: intel_iommu=off (or iommu=pt) so DMA phys addrs are host-physical

Usage:  sudo python3 refire_chain_v6.py [--memory 40|64|80 | --pcie-gen2 | --pcie-retrain | --compute | --geometry80]
   or:   import refire_chain_v6 as V; bar,ctx=V.prepare(); V.run(bar,ctx,[(addr,val),...])
"""
import sys, os, mmap, ctypes, struct, time

# =====================================================================================================
# LAYER 1 — DELIVERY PRIMITIVES (BAR0 map, SEC2 falcon, hugepage DMA, booter overflow fire)
# =====================================================================================================
BAR0_SIZE = 16 << 20; SEC2 = 0x00840000; PAGE = 4096; HUGE = 2 << 20; MAP_HUGETLB = 0x40000
IRQSCLR, MB0, MB1, CPUCTL, BOOTVEC, DMACTL, CPUCTL_ALIAS = 0x004, 0x040, 0x044, 0x100, 0x104, 0x10c, 0x130
IMEMC, IMEMD, IMEMT, DMEMC, DMEMD, SCTL, SFTRESET, ENGINE = 0x180, 0x184, 0x188, 0x1c0, 0x1c4, 0x240, 0x07c, 0x3c0
SCP_P2PRX, KFUSE_CTL, FBIF_CTL, FBIF_TCFG = 0x530, 0x11ec, 0x624, 0x600
AINCW, SEC, START, HALTED, STOPPED, ALIAS_EN, HSMODE, AUTH_EN, SCRUB = \
    1 << 24, 1 << 28, 1 << 1, 1 << 4, 1 << 5, 1 << 6, 1 << 1, 1 << 14, 0x6
PATCHLOC = 0x8900; DMA_SIZE = 0xF800

# WprMeta template (256 B) captured from a real 10GB boot; only sig/radix3/BL fields overridden.
WPRM = [0x371a60b3, 0xdc3aae21, 0x00000001, 0, 0xfc000000, 0, 0x01d09ea0, 0, 0xffe8e000, 0, 0x00001000, 0, 0, 0, 0, 0,
        0, 0, 0xffe8d000, 0, 0x00001000, 0, 0x77600000, 2, 0x77600000, 2, 0x00100000, 0, 0x77700000, 2, 0x77800000, 2,
        0x06900000, 0, 0x7e1f0000, 2, 0x7feff000, 2, 0x7ff00000, 2, 0, 0, 0x7ff00000, 2, 0x80000000, 2, 0x7ff00000, 2,
        0x00100000, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00000100, 0, 0, 0]
SYS_LO, SIGSZ_LO, RADIX_LO, RADIXSZ_LO, BL_LO, BLSZ_LO = 0x48, 0x50, 0x10, 0x18, 0x20, 0x28

class Bar0:
    def __init__(s, bdf):
        s.mm = mmap.mmap(os.open(f"/sys/bus/pci/devices/{bdf}/resource0", os.O_RDWR), BAR0_SIZE,
                         mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        s.a = ctypes.addressof(ctypes.c_char.from_buffer(s.mm))
    def rd(s, o): return ctypes.c_uint32.from_address(s.a + o).value
    def wr(s, o, v): ctypes.c_uint32.from_address(s.a + o).value = v & 0xFFFFFFFF
    def fr(s, o): return s.rd(SEC2 + o)
    def fw(s, o, v): s.wr(SEC2 + o, v)

_libc = ctypes.CDLL("libc.so.6", use_errno=True)
def alloc(size):  # one physically-contiguous hugepage; returns (mm, va, phys)
    n = (size + HUGE - 1) & ~(HUGE - 1)
    mm = mmap.mmap(-1, n, mmap.MAP_ANONYMOUS | mmap.MAP_SHARED | MAP_HUGETLB, mmap.PROT_READ | mmap.PROT_WRITE)
    va = ctypes.addressof(ctypes.c_char.from_buffer(mm)); ctypes.memset(va, 0, n)
    if _libc.mlock(ctypes.c_void_p(va), ctypes.c_size_t(n)) != 0: raise RuntimeError("mlock failed")
    with open("/proc/self/pagemap", "rb") as f:
        f.seek((va // PAGE) * 8); e = struct.unpack("<Q", f.read(8))[0]
        if not (e >> 63): raise RuntimeError("page not present (need hugepages)")
        return mm, va, (e & ((1 << 55) - 1)) * PAGE

_FL = None
def flush(va, size):  # clflush+mfence: sig-DMA is NONCOHERENT, must hit RAM not CPU cache
    global _FL
    if _FL is None:
        code = bytes([0x0F, 0xAE, 0x3F, 0x48, 0x83, 0xC7, 0x40, 0x48, 0x83, 0xEE, 0x40, 0x7F, 0xF3, 0x0F, 0xAE, 0xF0, 0xC3])
        eb = mmap.mmap(-1, len(code), mmap.MAP_ANONYMOUS | mmap.MAP_PRIVATE, mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
        eb.write(code); ad = ctypes.addressof(ctypes.c_char.from_buffer(eb))
        _FL = (eb, ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_size_t)(ad))
    _FL[1](ctypes.c_void_p(va), ctypes.c_size_t((size + 0x3F) & ~0x3F))

def imm_before(ns, mk):  # read `mov $r9 imm24` (89 b1 b2 b3) 4 bytes before marker
    i = ns.find(mk)
    if i < 4 or ns[i - 4] != 0x89: return None
    return ns[i - 3] | (ns[i - 2] << 8) | (ns[i - 1] << 16)
def geometry(img):  # (NSend, DMEMoff) from the ACR NS-stub, no disassembler
    ns = bytes(img[:0x100])
    base = imm_before(ns, bytes.fromhex("ff9f04"))
    dmem = imm_before(ns, bytes.fromhex("fd9e04bb9002b69410"))
    if base is None or dmem is None or dmem <= base: raise RuntimeError("not an ACR booter image")
    return base, dmem

def reset_sec2(bar, to=10.0):
    if bar.fr(SCTL) & HSMODE: bar.fw(SFTRESET, 1); time.sleep(1e-4); bar.fr(SFTRESET)
    bar.fw(ENGINE, 1); time.sleep(1e-5); bar.fr(ENGINE); bar.fw(ENGINE, 0); time.sleep(1e-5)
    dl = time.time() + to
    while time.time() < dl:
        d = bar.fr(DMACTL)
        if d == 0xffffffff: time.sleep(5e-6); continue
        if not (d & SCRUB): break
        time.sleep(5e-6)
    else: raise RuntimeError("scrub timeout")
    bar.fr(KFUSE_CTL); dl = time.time() + to
    while time.time() < dl:
        p2, kf = bar.fr(SCP_P2PRX), bar.fr(KFUSE_CTL)
        if ((p2 >> 3) & 1) and (kf & 1) and not ((kf >> 1) & 1): break
        time.sleep(1e-3)
    bar.fw(SCTL, bar.fr(SCTL) | AUTH_EN)

def _limem(bar, data, dst, tag, sec):
    bar.fw(IMEMC, ((dst >> 8) << 8) | (dst & 0xfc) | AINCW | (SEC if sec else 0))
    for i in range((len(data) + 3) // 4):
        if ((dst + i * 4) & 0xff) == 0: bar.fw(IMEMT, tag); tag += 1
        bar.fw(IMEMD, int.from_bytes(data[i * 4:i * 4 + 4].ljust(4, b"\0"), "little"))
def _ldmem(bar, data, dst):
    bar.fw(DMEMC, ((dst >> 8) << 8) | (dst & 0xfc) | AINCW)
    for i in range((len(data) + 3) // 4): bar.fw(DMEMD, int.from_bytes(data[i * 4:i * 4 + 4].ljust(4, b"\0"), "little"))
def load_booter(bar, img, ns, dmem):
    _limem(bar, bytes(img[0:ns]), 0, 0, False)            # NS  -> IMEM 0 (unsecure)
    _limem(bar, bytes(img[ns:dmem]), ns, ns >> 8, True)   # HS  -> IMEM[ns] secure
    _ldmem(bar, bytes(img[dmem:]), 0)                     # DMEM (sig baked) -> DMEM 0

def start_wait(bar, mb0, mb1, to=5.0):
    bar.fw(IRQSCLR, 0xFFFFFFFF); bar.fw(DMACTL, 0); bar.fw(BOOTVEC, 0); bar.fw(MB0, mb0); bar.fw(MB1, mb1)
    c = bar.fr(CPUCTL)
    bar.fw(CPUCTL_ALIAS, START) if (c & ALIAS_EN) else bar.fw(CPUCTL, c | START)
    t = time.time()
    while time.time() - t < to:
        if bar.fr(CPUCTL) & (HALTED | STOPPED): break
        time.sleep(0.003)

def stage_radix3():   # minimal valid radix3 3-level PT + BL so pre-sig DMAs complete (else cause-0x9)
    mm, va, ph = alloc(0x6000)
    b = (ctypes.c_char * 0x6000).from_address(va)
    struct.pack_into("<Q", b, 0x0000, ph + 0x1000); struct.pack_into("<Q", b, 0x1000, ph + 0x2000)
    struct.pack_into("<Q", b, 0x2000, ph + 0x3000)   # pde2->pde1->pde0->data; data+BL left zero
    flush(va, 0x6000); return mm, ph, 0x1000, ph + 0x4000, 0x100

# --- per-card FB size (WPRM template is a 10GB capture; other SKUs shift the WPR addresses) ---
FBSIZE_10GB = 0x280000000                                   # WPRM fbSize field (byte 0xb0) = 10240 MiB
SKU_FBSIZE = {0x2082: 0x280000000, 0x20c2: 0x200000000}     # 170HX: 0x2082=10GB, 0x20c2=8GB
# 64-bit FB-address fields in GspFwWprMeta that scale with fbSize (byte offsets):
#   gspFwRsvdStart 0x58, nonWprHeapOffset 0x60, gspFwWprStart 0x70, gspFwHeapOffset 0x78,
#   gspFwOffset 0x88, bootBinOffset 0x90, frtsOffset 0x98, gspFwWprEnd 0xa8, fbSize 0xb0, vgaWorkspace 0xb8
_WPRM_ADDR_OFFS = [0x58, 0x60, 0x70, 0x78, 0x88, 0x90, 0x98, 0xa8, 0xb0, 0xb8]

def wpr_meta(sig, rx, rxsz, bl, blsz, fbsize=FBSIZE_10GB):
    m = bytearray()
    for w in WPRM: m += struct.pack("<I", w)
    shift = FBSIZE_10GB - fbsize        # shift the WPR region to the target FB top (8GB card -> -2GB)
    if shift:
        for off in _WPRM_ADDR_OFFS:
            struct.pack_into("<Q", m, off, struct.unpack_from("<Q", m, off)[0] - shift)
    struct.pack_into("<Q", m, SYS_LO, sig); struct.pack_into("<Q", m, SIGSZ_LO, DMA_SIZE)
    struct.pack_into("<Q", m, RADIX_LO, rx); struct.pack_into("<Q", m, RADIXSZ_LO, rxsz)
    struct.pack_into("<Q", m, BL_LO, bl);  struct.pack_into("<Q", m, BLSZ_LO, blsz)
    return bytes(m)

def fire(bar, img, ns, dmem, pl, fbsize=FBSIZE_10GB):
    pm, pv, pp = alloc(len(pl)); ctypes.memmove(pv, pl, len(pl)); flush(pv, len(pl))
    rm, rp, rsz, bp, bsz = stage_radix3()
    w = wpr_meta(pp, rp, rsz, bp, bsz, fbsize); wm, wv, wpp = alloc(0x1000); ctypes.memmove(wv, w, len(w)); flush(wv, len(w))
    reset_sec2(bar); load_booter(bar, img, ns, dmem)
    for ap, t in ((0, 0x4), (1, 0x5), (2, 0x6)): bar.fw(FBIF_TCFG + ap * 4, t)   # apertures physical
    bar.fw(FBIF_CTL, bar.fr(FBIF_CTL) | 0x80)                                    # ALLOW_PHYS_NO_CTX
    start_wait(bar, wpp & 0xFFFFFFFF, (wpp >> 32) & 0xFFFFFFFF)
    del pm, rm, wm   # buffers stayed mapped through the DMA

# =====================================================================================================
# LAYER 2 — RE-ENTRANT WRITE ENGINE (generic (addr,val) fires with WPR housekeeping, no FLR)
# =====================================================================================================
SIZE = 0xF800; TAIL0 = 0x815a
WPR1_LO, WPR1_HI, WPR2_LO, WPR2_HI = 0x1FA81C, 0x1FA820, 0x1FA824, 0x1FA828
TEARDOWN_LO, TEARDOWN_HI = 0x1FFFFE00, 0x00000000       # start>end => empty WPR
# FB-geo PLMs opened to make per-FBPA CFG1 host-writable
FB_GEO_PLMS = [0x00100b10, 0x009a0148, 0x009a014c, 0x009a0008, 0x009a000c]
# clean-exit tail relative to the terminator slot (HW-proven)
_TAIL = {0x00: 0x815a, 0x04: 0x8e18, 0x08: 0, 0x0c: 0x815a, 0x10: 0, 0x14: 0, 0x18: 0x1fbd, 0x24: 0xffbc,
         0x2c: 0x582d, 0x38: 0, 0x3c: 0xcbd, 0x4c: 0x3, 0x54: 0x1fbd, 0x68: 0xccb, 0x6c: 0x7f2f}
_TAIL_END = 0x70

def build_payload(writes):
    """writes = [(addr,val)] up to 2 -> 0xF800 payload. Pure (addr,val), no geometry/WprMeta."""
    if not (1 <= len(writes) <= 2):
        raise ValueError("<=2 writes/fire (full mutex tail caps DMEM at stock SP)")
    buf = bytearray(SIZE)
    def p(o, v): struct.pack_into("<I", buf, o, v & 0xFFFFFFFF)
    (a0, v0) = writes[0]
    p(63312, v0); p(63316, a0); p(63324, 0x10b9)          # write#1 via 0x4d4 $r6
    base_v, ra = 63336, 63348
    for a, v in writes[1:]:
        p(base_v, v); p(base_v + 4, a); p(ra, 0x10b9); base_v += 0x18; ra += 0x18
    p(ra, TAIL0)
    if ra + _TAIL_END > SIZE:
        raise ValueError("tail overflows DMEM 0x10000")
    for off, val in _TAIL.items(): p(ra + off, val)
    p(0x1100, 0x7)                                         # -> 0x1d3b -> resetPLM CLEAN
    return bytes(buf)

# ---- portable config: BDF + booter paths from CLI/env/autodetect; bridge derived from sysfs ----
DEFAULT_BDF = "0000:65:00.0"
_BOOTER_DEFAULT = ("/home/test/cmpunlocker-master (updated)/cmp170hx_boot_bins/verified_hs/booter_load_580_image.bin",
                   "/home/test/cmpunlocker-master (updated)/cmp170hx_boot_bins/verified_hs/booter_load_580_sig.bin")

def resolve_bdf(bdf=None):
    """Full PCI BDF: explicit arg -> $CMP_BDF -> autodetect first NVIDIA 3D/display ctrl -> DEFAULT_BDF."""
    if bdf: return bdf
    if os.environ.get("CMP_BDF"): return os.environ["CMP_BDF"]
    try:
        for d in sorted(os.listdir("/sys/bus/pci/devices")):
            b = f"/sys/bus/pci/devices/{d}"
            if open(f"{b}/vendor").read().strip() == "0x10de" and open(f"{b}/class").read().strip().startswith("0x030"):
                return d
    except OSError:
        pass
    return DEFAULT_BDF

def find_booter():
    """(image, sig): $CMP_BOOTER_IMG/$CMP_BOOTER_SIG -> alongside this script -> known default."""
    img, sig = os.environ.get("CMP_BOOTER_IMG"), os.environ.get("CMP_BOOTER_SIG")
    if img and sig: return img, sig
    d = os.path.dirname(os.path.abspath(__file__))
    local = (os.path.join(d, "booter_load_580_image.bin"), os.path.join(d, "booter_load_580_sig.bin"))
    return local if os.path.exists(local[0]) and os.path.exists(local[1]) else _BOOTER_DEFAULT

def bridge_bdf(gpu):
    """Upstream bridge BDF from sysfs topology (parent function of the GPU); None if not found."""
    parent = os.path.basename(os.path.dirname(os.path.realpath(f"/sys/bus/pci/devices/{gpu}")))
    return parent if len(parent.split(":")) == 3 else None

def prepare(bdf=None, imgpath=None, sigpath=None):
    bdf = resolve_bdf(bdf)
    if imgpath is None or sigpath is None:
        di, ds = find_booter(); imgpath = imgpath or di; sigpath = sigpath or ds
    img = bytearray(open(imgpath, "rb").read())
    sig = open(sigpath, "rb").read()
    img[PATCHLOC:PATCHLOC + len(sig)] = sig
    ns, dmem = geometry(img)
    bar = Bar0(bdf)
    devid = bar.rd(0x8204d8) & 0xffff                    # OPT_PCIE_DEVIDA -> SKU -> native FB size
    fbsize = SKU_FBSIZE.get(devid, FBSIZE_10GB)
    print(f"[prepare] SKU DEVIDA=0x{devid:04x} native fbSize={fbsize / (1 << 30):.0f}GiB "
          f"(WprMeta {'shifted -%dMiB' % ((FBSIZE_10GB - fbsize) >> 20) if fbsize != FBSIZE_10GB else '10GB template'})")
    return bar, {"img": img, "ns": ns, "dmem": dmem, "bdf": bdf, "fbsize": fbsize, "devid": devid}

def fire_writes(bar, ctx, writes):
    """One fire landing 1-2 writes; returns resetPLM after."""
    fire(bar, ctx["img"], ctx["ns"], ctx["dmem"], build_payload(writes), ctx.get("fbsize", FBSIZE_10GB))
    return bar.fr(0x3c4)

def run(bar, ctx, useful_writes, clear_wpr1=True, verbose=True):
    """Land arbitrary useful (addr,val) writes, each paired with WPR2 teardown for re-fireability.
    Then clear WPR1_LO/HI so a clean driver boots with NO FLR. Returns count landed."""
    landed = 0
    for a, v in useful_writes:
        rp = fire_writes(bar, ctx, [(a, v), (WPR2_LO, TEARDOWN_LO)])
        got = bar.rd(a) == (v & 0xFFFFFFFF)
        landed += got
        if verbose: print(f"  write {a:#08x}={bar.rd(a):#010x} {'OK' if got else '~'}  resetPLM={rp:#06x}")
    if clear_wpr1:
        for a, v in [(WPR1_LO, TEARDOWN_LO), (WPR1_HI, TEARDOWN_HI)]:
            fire_writes(bar, ctx, [(a, v), (WPR2_LO, TEARDOWN_LO)])
        if verbose: print(f"  WPR1 cleared=[{bar.rd(WPR1_LO):#010x},{bar.rd(WPR1_HI):#010x}]")
    return landed

# =====================================================================================================
# LAYER 3 — UNLOCK LOGIC (v5): compute / memory 40|64|80 / pcie-gen2 / pcie-retrain / geometry80
# =====================================================================================================
LMR_80GB  = 0x0000028b   # 80GiB: MAG=40 (bits[9:4]), SCALE=11 (bits[3:0])  (HW-verified 80GB)
CFG1_80GB = 0x02779000   # per-FBPA density tier 0x77 = 4 GB/channel
CSTATUS_4GBCH = 0x1000   # trained marker for 4GB/ch (0x800 = 2GB/ch)
LTC_DECODE_PLM = 0x0017e3d8
DECODE_VAL = 0x10000300  # field=1, 4GB/ch (+0x300 low bits)
LTC_BASE, BCAST, STRIDE = 0x140000, 0x17e000, 0x2000
# A100-80GB companions captured in v3 (co-program the decode). 0x17e22c is a MIRROR — deliberately NOT written.
DECODE_COMPANIONS = {0x0017e2fc: 0xca0007ff, 0x0017e20c: 0xfb2f0010, 0x0017e27c: 0x0e000014}

def _live_ltcs(bar):
    live = []
    for i in range(16):
        v = bar.rd(LTC_BASE + i * STRIDE + 0x2a0)
        if (v & 0xffff0000) != 0xBADF0000 and v != 0xFFFFFFFF:
            live.append(i)
    return live

def geometry_chain_80_v5(bar, ctx, write_decode=True, verbose=True):
    """Legacy: the decode-writing correct-ordering 80GB fire (CFG1=0x77 FIRST, then LMR/decode, WPR2_HI last)."""
    if verbose:
        print(f"PRE : CFG1={bar.rd(0x9a0204):#010x} LMR={bar.rd(0x100ce0):#010x} "
              f"decode={bar.rd(0x17e2a0):#010x} resetPLM={bar.fr(0x3c4):#06x}")
    # 1) open FB-geo PLMs + LTC decode PLM, clear WPR1 (HS fires — proven)
    run(bar, ctx, [(plm, 0xffffffff) for plm in FB_GEO_PLMS], clear_wpr1=True, verbose=verbose)
    run(bar, ctx, [(LTC_DECODE_PLM, 0xffffffff)], clear_wpr1=False, verbose=verbose)
    # 2) host per-FBPA CFG1 = 80GB tier FIRST (the ordering fix)
    bar.wr(0x9a0204, CFG1_80GB)
    for n in range(24):
        bar.wr(0x00900204 + n * 0x4000, CFG1_80GB)
    if verbose:
        print(f"  host CFG1={bar.rd(0x9a0204):#010x} (broadcast + 24 FBPA)")
    # 3) HS-fire LMR=80GB (on the now-0x77 CFG1)
    run(bar, ctx, [(0x00100ce0, LMR_80GB)], clear_wpr1=False, verbose=verbose)
    # 4) decode programmer as HOST writes (PLM open + CFG1=0x77): companion 0x2A4 + per-LTC 0x2A0 + bcast + companions
    if write_decode:
        live = _live_ltcs(bar)
        bar.wr(BCAST + 0x2a4, DECODE_VAL)                       # companion 0x2A4, broadcast
        for i in live:
            bar.wr(LTC_BASE + i * STRIDE + 0x2a0, DECODE_VAL)   # per-LTC unicast 0x2A0
        bar.wr(BCAST + 0x2a0, DECODE_VAL)                       # broadcast 0x2A0
        for a, v in DECODE_COMPANIONS.items():
            bar.wr(a, v)
        if verbose:
            ok = sum(1 for i in live if bar.rd(LTC_BASE + i * STRIDE + 0x2a4) & 1)
            stick = sum(1 for i in live if bar.rd(LTC_BASE + i * STRIDE + 0x2a0) == DECODE_VAL)
            print(f"  decode: live LTCs={live} | bcast 0x17e2a0={bar.rd(0x17e2a0):#010x} "
                  f"0x17e2a4={bar.rd(0x17e2a4):#010x} | per-LTC 0x2a0 stuck {stick}/{len(live)} | verify bit0 {ok}/{len(live)}")
    # 5) clear WPR2_HI LAST (after host CFG1) so a STOCK driver boots NO-FLR
    run(bar, ctx, [(WPR2_HI, 0x00000000)], clear_wpr1=False, verbose=verbose)

    tr = sum(1 for n in range(24) if bar.rd(0x0090020C + n * 0x4000) in (CSTATUS_4GBCH, 0x800))
    tr4 = sum(1 for n in range(24) if bar.rd(0x0090020C + n * 0x4000) == CSTATUS_4GBCH)
    state = {
        "cfg1": bar.rd(0x9a0204), "lmr": bar.rd(0x100ce0), "decode": bar.rd(0x17e2a0),
        "cstatus_trained": tr, "cstatus_4gbch": tr4,
        "wpr1": (bar.rd(WPR1_LO), bar.rd(WPR1_HI)),
        "wpr2": (bar.rd(WPR2_LO), bar.rd(WPR2_HI)),
        "resetplm": bar.fr(0x3c4),
    }
    if verbose:
        print(f"POST: CFG1={state['cfg1']:#010x} LMR={state['lmr']:#010x} decode={state['decode']:#010x} "
              f"CSTATUS trained={tr}/24 (4GB/ch={tr4}/24)")
        print(f"      WPR1={[hex(x) for x in state['wpr1']]} WPR2={[hex(x) for x in state['wpr2']]} "
              f"resetPLM={state['resetplm']:#06x}")
        ready = state["cfg1"] == CFG1_80GB and state["resetplm"] == 0xff and state["wpr2"][1] == 0
        print(f"  => {'READY for NO-FLR clean-driver load (80GB, correct ordering)' if ready else 'STATE NOT CLEAN — FLR + re-fire'}")
    return state

# amogh's memory PLM set (0001-sec2-postbl-plm-ss-cfg.patch plmTable[])
MEM_PLMS = [(0x001fa7cc, 0xfffff0ff), (0x009a0148, 0xffffffff), (0x001fa7c4, 0xffffffff),
            (0x00823804, 0xffffffff), (0x00088ff4, 0xffffffff), (0x00088ab4, 0xffffffff),
            (0x00088ff8, 0xffffffff), (0x00823b00, 0xffffffff), (0x008200fc, 0xffffffff)]
# additional PLMs opened for PCIe (0007-pcie-gen2.patch)
PCIE_EXTRA_PLMS = [(0x0008e1b0, 0xffffffff), (0x0008e1b4, 0xffffffff), (0x0008e1b8, 0xffffffff),
                   (0x0008e1bc, 0xffffffff), (0x00088fe8, 0xffffffff), (0x00088fec, 0xffffffff),
                   (0x00088ff0, 0xffffffff), (0x008200d0, 0xffffffff), (0x008200d4, 0xffffffff),
                   (0x008200d8, 0xffffffff), (0x008200dc, 0xffffffff), (0x008200e0, 0xffffffff),
                   (0x008200e4, 0xffffffff), (0x008200e8, 0xffffffff), (0x008200ec, 0xffffffff),
                   (0x008200f0, 0xffffffff), (0x008200f4, 0xffffffff), (0x00823800, 0xffffffff)]
# profile -> (CFG1 tier, LMR, reported MiB). 10GB card: 40GB stable / 80GB marginal; 8GB card: 64GB.
# NV_PFB_FBPA_CONFIG4: HBM refresh interval (bits[14:0] = tREFI)
# PLM-gated -- must be fired via run() (HS ROP), not bar.wr() (host PL0)
FBPA_CONFIG4 = 0x009A02A0
CONFIG4_2X_REFRESH = 0xC403001A  # 2x refresh rate (tREFI=26)
CONFIG4_STOCK = 0xC4030033       # stock (tREFI=51, 2GB/ch rate)
CONFIG4_TARGETS = {"40": None, "64": CONFIG4_2X_REFRESH, "80": CONFIG4_2X_REFRESH}
# Allow env var override: CMP_CONFIG4_TREFI=39
if "CMP_CONFIG4_TREFI" in os.environ:
    _override = int(os.environ["CMP_CONFIG4_TREFI"])
    CONFIG4_TARGETS = {"40": None, "64": (0xC4030000 | _override), "80": (0xC4030000 | _override)}

PROFILES = {"40": (0x02669000, 0x0000028A, 40960),
            "64": (0x02779000, 0x0000020B, 65536),
            "80": (0x02779000, 0x0000028B, 81920)}
SS0, SS1 = 0x0082381C, 0x00823820

def _open_plms(bar, ctx, plms, verbose):
    closed = [(a, v) for a, v in plms if bar.rd(a) != v]
    if closed:
        run(bar, ctx, closed, clear_wpr1=False, verbose=False)
    nopen = sum(1 for a, v in plms if bar.rd(a) == v)
    if verbose:
        print(f"  PLMs: {nopen}/{len(plms)} open (fired {len(closed)} closed)")
    return nopen == len(plms)

def fire_compute(bar, ctx, verbose=True):
    """Compute throttle-off: open FEAT PLM 0x823804 -> PL0-write SS0/SS1 (AON, FLR-sticky)."""
    _open_plms(bar, ctx, [(0x00823804, 0xffffffff)], verbose)
    bar.wr(SS0, 0x88888888); bar.wr(SS1, 0x00000008)
    ok = bar.rd(SS0) == 0x88888888
    if verbose:
        print(f"[compute] SS0={bar.rd(SS0):#010x} SS1={bar.rd(SS1):#010x} -> {'OK' if ok else 'FAILED'}")
    return ok

def fire_memory(bar, ctx, profile="80", verbose=True):
    """Memory unlock via amogh's PLM set (NOT the old FB-geo output PLMs). Open WPR_CFG/WPR/FEAT/FBPA/XVE,
    PL0-write SS0/SS1 + CFG1 + LMR + LTC decode, clear WPR2_HI last so a stock driver boots NO-FLR at the target size."""
    cfg1, lmr, mib = PROFILES[profile]
    if verbose:
        print(f"[memory {profile}GB -> {mib} MiB] CFG1={cfg1:#010x} LMR={lmr:#06x}  (amogh PLM set)")
        print(f"PRE : CFG1={bar.rd(0x9a0204):#010x} LMR={bar.rd(0x100ce0):#010x} "
              f"decode={bar.rd(0x17e2a0):#010x} resetPLM={bar.fr(0x3c4):#06x}")
    # 1) open amogh's PLM set + LTC decode PLM + clear WPR1
    run(bar, ctx, MEM_PLMS + [(LTC_DECODE_PLM, 0xffffffff)], clear_wpr1=True, verbose=False)
    _open_plms(bar, ctx, MEM_PLMS + [(LTC_DECODE_PLM, 0xffffffff)], verbose)
    # 2) compute overrides (FEAT PLM now open)
    bar.wr(SS0, 0x88888888); bar.wr(SS1, 0x00000008)
    # 3) geometry: CFG1 broadcast + per-FBPA, then LMR (PL0 sticks with amogh PLMs open; HS-fire LMR if not)
    bar.wr(0x009a0204, cfg1)
    for n in range(24):
        bar.wr(0x00900204 + n * 0x4000, cfg1)
    bar.wr(0x00100ce0, lmr)
    if bar.rd(0x00100ce0) != lmr:
        run(bar, ctx, [(0x00100ce0, lmr)], clear_wpr1=False, verbose=False)
    # 4) LTC decode programmer (v8 ADDITION): set decode to 4GB/ch on all live LTCs
    live = _live_ltcs(bar)
    bar.wr(BCAST + 0x2a4, DECODE_VAL)                       # companion 0x2A4, broadcast
    for i in live:
        bar.wr(LTC_BASE + i * STRIDE + 0x2a0, DECODE_VAL)   # per-LTC unicast 0x2A0
    bar.wr(BCAST + 0x2a0, DECODE_VAL)                       # broadcast 0x2A0
    for a, v in DECODE_COMPANIONS.items():
        bar.wr(a, v)
    if verbose:
        stick = sum(1 for i in live if bar.rd(LTC_BASE + i * STRIDE + 0x2a0) == DECODE_VAL)
        ok = sum(1 for i in live if bar.rd(LTC_BASE + i * STRIDE + 0x2a4) & 1)
        print(f"  decode: live LTCs={live} | bcast 0x17e2a0={bar.rd(0x17e2a0):#010x} "
              f"0x17e2a4={bar.rd(0x17e2a4):#010x} | per-LTC 0x2a0 stuck {stick}/{len(live)} | verify bit0 {ok}/{len(live)}")
    # 5) CONFIG4 refresh fix (v9): fire via HS ROP run() (PLM-gated)
    config4_target = CONFIG4_TARGETS.get(profile)
    if config4_target is not None:
        run(bar, ctx, [(FBPA_CONFIG4, config4_target)], clear_wpr1=False, verbose=False)
    config4_val = bar.rd(FBPA_CONFIG4)
    if verbose:
        print(f"  CONFIG4=0x{config4_val:08x} (refresh={config4_val & 0x7FFF})")
    # 6) clear WPR2_HI LAST (stock driver boots no-FLR)
    run(bar, ctx, [(WPR2_HI, 0x00000000)], clear_wpr1=False, verbose=False)
    tr = sum(1 for n in range(24) if bar.rd(0x0090020C + n * 0x4000) in (0x1000, 0x800))
    st = {"cfg1": bar.rd(0x9a0204), "lmr": bar.rd(0x100ce0), "decode": bar.rd(0x17e2a0),
          "config4": bar.rd(FBPA_CONFIG4),
          "cstatus": tr, "wpr2": (bar.rd(WPR2_LO), bar.rd(WPR2_HI)), "resetplm": bar.fr(0x3c4)}
    if verbose:
        print(f"POST: CFG1={st['cfg1']:#010x} LMR={st['lmr']:#010x} decode={st['decode']:#010x} CONFIG4={st['config4']:#010x} "
              f"CSTATUS={tr}/24 WPR2={[hex(x) for x in st['wpr2']]} resetPLM={st['resetplm']:#06x}")
        ready = st["cfg1"] == cfg1 and st["lmr"] == lmr and st["resetplm"] == 0xff and st["wpr2"][1] == 0
        print(f"  => {'READY for NO-FLR stock-driver load (%d MiB)' % mib if ready else 'STATE NOT CLEAN — FLR + re-fire'}")
    return st

def fire_pcie_gen2(bar, ctx, verbose=True):
    """PCIe Gen1->Gen2: open the 3 XVE cap PLMs (0x88ff4/ab4/ff8) + XP3G + OPTB, then the full combined
    write (GEN23_DIS/XP3G OVR-VAL/MAGIC/PL_LINK_RATE/PRIV_MISC_1/target). HW-confirmed: LnkCap2 0x2->0x6."""
    if verbose:
        print(f"[pcie-gen2] PRE LnkCap={bar.rd(0x88084):#010x} LnkCap2={bar.rd(0x880a4):#010x}")
    _open_plms(bar, ctx, MEM_PLMS + PCIE_EXTRA_PLMS, verbose)
    for o, v in [(0x0082057c, 0), (0x0008e120, 0), (0x0008e110, 1), (0x0008e12c, 0x00200000),
                 (0x0008e11c, 4), (0x00820520, 0x00200000), (0x0008c1c0, 0x00240036)]:
        bar.wr(o, v)
    m = bar.rd(0x0008841c)
    bar.wr(0x0008841c, (m | ((1 << 11) | (1 << 13))) & ~((1 << 12) | (1 << 14)))  # PRIV_MISC_1
    bar.wr(0x000880a8, 0x00000002)   # TARGET_LINK_SPEED = Gen2
    bar.wr(0x0008872c, 0x00000006)   # LTSSM retrain
    time.sleep(0.2)
    cap2 = bar.rd(0x880a4)
    if verbose:
        print(f"[pcie-gen2] POST LnkCap={bar.rd(0x88084):#010x} LnkCap2={cap2:#010x} "
              f"({'Gen2 CAP UNLOCKED' if cap2 & 0x4 else 'vector unchanged'})")
        print("  NOTE: retrain link from the root port to raise LnkSta:")
        print("    setpci -s 64:00.0 CAP_EXP+0x30.L=2 ; setpci -s 64:00.0 CAP_EXP+0x10.w=$((LnkCtl|0x20))")
    return cap2 & 0x4

def fire_pcie_retrain(bar, bdf=None, verbose=True):
    """HOST retrain to LnkSta=Gen2 (amogh tools/retrain.sh). CONFIRMED on-card 2026-07-24 -> LnkSta 5GT/s.
    REQUIRES: driver loaded with NVreg_RegistryDwords="RmForceEnableGen2=1;RMPcieLinkSpeed=0x1" (else the
    RM re-clamps Gen1 every retrain). Run AFTER fire_pcie_gen2 (cap up) + that driver load."""
    import subprocess
    GPUs = resolve_bdf(bdf); BRs = bridge_bdf(GPUs)
    if BRs is None:
        if verbose: print(f"[pcie-retrain] no upstream bridge found for {GPUs}")
        return False
    lnk = lambda: int(subprocess.check_output(["setpci", "-s", GPUs, "CAP_EXP+12.w"]).strip(), 16) & 0xf
    bar.wr(0x8C2C0, bar.rd(0x8C2C0) & ~(1 << 2))                    # clear CYA DIS_GEN2
    bar.wr(0x8C040, (bar.rd(0x8C040) & ~0xC0000) | (2 << 18))       # LTSSM SPEED = Gen2
    bar.wr(0x8872C, 0x6); time.sleep(0.05)                          # LTSSM retrain
    for bdf in (BRs, GPUs):                                         # TargetLinkSpeed=Gen2 both ends
        c2 = int(subprocess.check_output(["setpci", "-s", bdf, "CAP_EXP+0x30.w"]).strip(), 16)
        subprocess.run(["setpci", "-s", bdf, "CAP_EXP+0x30.w=%04x" % ((c2 & ~0xf) | 0x2)], check=True)
    ctl = int(subprocess.check_output(["setpci", "-s", BRs, "CAP_EXP+0x10.w"]).strip(), 16)
    subprocess.run(["setpci", "-s", BRs, "CAP_EXP+0x10.w=%04x" % (ctl | 0x20)], check=True)  # upstream retrain
    time.sleep(1.5)
    g = lnk()
    if verbose:
        print(f"[pcie-retrain] LnkSta = gen{g}  {'>>> GEN2 LINK ACHIEVED <<<' if g == 2 else 'still gen%d (regkey loaded?)' % g}")
    return g == 2

def fire_all(bar, ctx, mem_profile="40", verbose=True):
    """Compute + memory + PCIe-Gen2 cap in ONE exploit session. Order matters: memory (sets SS0/SS1 compute
    AND CFG1/LMR) -> pcie cap -> re-clear WPR2_HI LAST (the pcie fire re-carves it) so a stock/CPU-RM driver
    boots NO-FLR. LnkSta=Gen2 still needs the driver up w/ RmForceEnableGen2=1 then fire_pcie_retrain."""
    fire_memory(bar, ctx, mem_profile, verbose=verbose)
    fire_pcie_gen2(bar, ctx, verbose=verbose)
    run(bar, ctx, [(WPR2_HI, 0)], clear_wpr1=False, verbose=False)     # WPR2_HI clear AFTER the pcie fire
    cfg1 = PROFILES[mem_profile][0]
    ready = bar.rd(0x9a0204) == cfg1 and bar.fr(0x3c4) == 0xff and bar.rd(WPR2_HI) == 0
    if verbose:
        print(f"[all] compute SS0={bar.rd(0x82381c):#010x} | memory CFG1={bar.rd(0x9a0204):#010x} "
              f"LMR={bar.rd(0x100ce0):#06x} | pcie LnkCap2={bar.rd(0x880a4):#010x} | "
              f"resetPLM={bar.fr(0x3c4):#06x} => {'READY (NO-FLR load; then --pcie-retrain)' if ready else 'NOT CLEAN'}")
    return ready

def fire_drive_610(bdf=None, verbose=True):
    """610.43.02: load the driver in GSP-RM mode (+Gen2 regkey) then retrain -> all 3 unlocks live.
    Run AFTER `--all`. 610 MUST be GSP-RM (EnableGpuFirmware=1); CPU-RM(=0) fails RmInitAdapter(0x25)
    on the fired 40GB state. No booter fire here (driver load + host retrain only)."""
    import subprocess
    bdf = resolve_bdf(bdf)
    subprocess.run(["modprobe", "nvidia", "NVreg_EnableGpuFirmware=1",
                    "NVreg_RegistryDwords=RmForceEnableGen2=1;RMPcieLinkSpeed=0x1"], check=False)
    time.sleep(3)
    subprocess.run(["modprobe", "nvidia-modeset"], check=False)
    subprocess.run(["modprobe", "nvidia-drm"], check=False)
    bar = Bar0(bdf)
    ok = fire_pcie_retrain(bar, bdf, verbose=verbose)
    if verbose:
        try:
            mt = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total,pcie.link.gen.current",
                                          "--format=csv,noheader"]).decode().strip()
            print(f"[drive-610] driver up: mem/gen = {mt}; compute SS0={bar.rd(0x82381c):#010x}; "
                  f"pcie LnkSta gen{2 if ok else 1}")
        except Exception:
            pass
    return ok

def fire_drive_610_cpurm(bdf=None, verbose=True):
    """610.43.02 CPU-RM (fast-graphics path) with ALL 3 unlocks. Run AFTER `--all`.
    610 CPU-RM (EnableGpuFirmware=0) CANNOT init the fired 40GB state directly -> RmInitAdapter(0x25);
    it MUST be GSP-primed first (exactly like the 580 CPU-RM handoff). Sequence:
      GSP-prime (load 610 GSP-RM -> boots the fired 40GB -> unload) -> CPU-RM + Gen2 regkey -> retrain.
    Gives 40GB + compute + Gen2 AND CPU-RM's faster graphics (GravityMark ~16 vs GSP-RM ~9 FPS)."""
    import subprocess
    bdf = resolve_bdf(bdf)
    def mods_out():
        for m in ("nvidia_drm", "nvidia_modeset", "nvidia_uvm", "nvidia"):
            subprocess.run(["rmmod", m], check=False, stderr=subprocess.DEVNULL)
    def poll_mem(want_mib, timeout):
        """Poll nvidia-smi memory.total until it reaches want_mib (the fired FB has fully
        booted), or timeout. Returns the last MiB seen. 64GB boots slower than 40GB, so a
        fixed sleep rmmod'd mid-boot -> disturbed handoff -> CPU-RM 'No devices found'."""
        last = 0
        for _ in range(int(timeout / 0.5)):
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL).decode().split()
                last = int(out[0])
                if last >= want_mib - 64: return last   # within one 64MiB granule
            except Exception:
                pass
            time.sleep(0.5)
        return last
    # target = the fired FB size (read it back from the geometry we just programmed)
    want = ({0x028A: 40960, 0x020B: 65536, 0x028B: 81920}.get(Bar0(bdf).rd(0x100ce0) & 0xffff, 40960))
    if verbose: print("[drive-610-cpurm] 1/3 GSP-prime (boot fired FB, then unload)...")
    subprocess.run(["modprobe", "nvidia", "NVreg_EnableGpuFirmware=1"], check=False)
    seen = poll_mem(want, timeout=30)
    if verbose: print(f"[drive-610-cpurm]     GSP-primed FB = {seen} MiB (target {want}); unloading")
    mods_out(); time.sleep(1)
    if verbose: print("[drive-610-cpurm] 2/3 hand off to CPU-RM + Gen2 regkey...")
    subprocess.run(["modprobe", "nvidia", "NVreg_EnableGpuFirmware=0",
                    "NVreg_RegistryDwords=RmForceEnableGen2=1;RMPcieLinkSpeed=0x1"], check=False)
    cpurm_mib = poll_mem(want, timeout=30)
    if verbose: print(f"[drive-610-cpurm]     CPU-RM FB = {cpurm_mib} MiB (target {want})")
    for m in ("nvidia-uvm", "nvidia-modeset", "nvidia-drm"):
        subprocess.run(["modprobe", m], check=False)
    if verbose: print("[drive-610-cpurm] 3/3 retrain Gen2...")
    bar = Bar0(bdf)
    ok = fire_pcie_retrain(bar, bdf, verbose=verbose)
    if verbose:
        try:
            mt = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader"]).decode().strip()
            gsp_off = b"N/A" in subprocess.check_output(["nvidia-smi", "-q"])
            print(f"[drive-610-cpurm] mem={mt}; compute SS0={bar.rd(0x82381c):#010x}; "
                  f"pcie gen{2 if ok else 1}; GSP {'OFF (CPU-RM)' if gsp_off else 'ON'}")
        except Exception:
            pass
    return ok

if __name__ == "__main__":
    a = sys.argv
    bdf = a[a.index("--bdf") + 1] if ("--bdf" in a and a.index("--bdf") + 1 < len(a)) else None
    if "--drive-610-cpurm" in a:     # 610 CPU-RM (fast graphics) flow: GSP-prime -> CPU-RM+regkey -> retrain
        sys.exit(0 if fire_drive_610_cpurm(bdf) else 1)
    if "--drive-610" in a:           # 610 GSP-RM flow: load GSP-RM driver + regkey + retrain (run AFTER --all)
        sys.exit(0 if fire_drive_610(bdf) else 1)
    prof = next((a[i + 1] for i, x in enumerate(a) if x == "--memory" and i + 1 < len(a)), None)
    if "--pcie-retrain" in a:        # host retrain; driver must be up w/ RmForceEnableGen2=1 (no booter fire needed)
        sys.exit(0 if fire_pcie_retrain(Bar0(resolve_bdf(bdf)), bdf) else 1)
    bar, ctx = prepare(bdf)
    if "--all" in a:                 # compute + memory + pcie-gen2 cap in one session (WPR2 re-cleared)
        sys.exit(0 if fire_all(bar, ctx, prof or "40") else 1)
    elif "--pcie-gen2" in a:
        sys.exit(0 if fire_pcie_gen2(bar, ctx) else 1)
    elif "--compute" in a:
        sys.exit(0 if fire_compute(bar, ctx) else 1)
    elif "--memory" in a:
        p = prof or "80"
        st = fire_memory(bar, ctx, profile=p)
        cfg1, lmr, _ = PROFILES[p]
        sys.exit(0 if (st["cfg1"] == cfg1 and st["resetplm"] == 0xff and st["wpr2"][1] == 0) else 1)
    elif "--geometry80" in a:        # legacy: the decode-writing correct-ordering 80GB fire
        st = geometry_chain_80_v5(bar, ctx, write_decode="--no-decode" not in a)
        sys.exit(0 if st["cfg1"] == CFG1_80GB and st["resetplm"] == 0xff and st["wpr2"][1] == 0 else 1)
    else:
        print("usage: sudo python3 refire_chain_v9.py [--all | --memory 40|64|80 | --pcie-gen2 | --pcie-retrain | --compute | --geometry80] [--bdf DDDD:BB:DD.F]")
        print("  --all          compute + memory(40) + pcie-gen2 cap in one session (add --memory 80 to change tier)")
        print("  --drive-610       [610] after --all: load GSP-RM driver + regkey + retrain (all 3 unlocks)")
        print("  --drive-610-cpurm [610] after --all: GSP-prime -> CPU-RM+regkey -> retrain (all 3 + fast graphics)")
        print("  --memory 80    amogh PLM-set geometry fire (then GSP prime -> CPU-RM -> dense verify)")
        print("  --pcie-gen2    unlock LnkCap2 to Gen2 (then --pcie-retrain with driver up)")
        print("  --pcie-retrain host retrain to LnkSta=Gen2 (driver must be loaded w/ RmForceEnableGen2=1)")
        print("  --compute      SS0/SS1 throttle-off (AON, FLR-sticky)")
        print("  BDF: --bdf, else $CMP_BDF, else autodetect NVIDIA GPU.  Booter: $CMP_BOOTER_IMG/$CMP_BOOTER_SIG or script dir.")
        sys.exit(2)
