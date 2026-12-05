# CMP 170HX (GA100, 10GB 0x2082) — 120-SM unlock package

The complete, verified method for unlocking the swept GPCs on the CMP 170HX 10GB:
**70 SM stock → 120 SM, schedulable, smid-verified.** Built and proven on live hardware
(2026-09-20). All state is volatile — a cold power cycle returns the card to stock.

## 1. What this accomplishes

- Exposes the three SKU-swept GPCs (0, 2, 4 — `OPT_GPC_DISABLE=0x15`) and clears the swept
  TPC masks, keeping the three marked-defective TPCs (GPC1/3/6 bit0) off.
- Result on our die: 60 TPC = **120 SM** (from 70). GPC7's RECONFIG soft bit is still held
  (no window room) — recover it at runtime for the full 122.
- The mechanism: an IFF (Init-From-Fuse) record window in the fuse SRAM, executed by the
  fuse machine at an FLR, with `EN_SW_OVERRIDE` **armed** so the machine reads the software
  window instead of the OTP.

## 2. Requirements

- A driverless cold boot on the target card (blacklist nvidia in `/etc/modprobe.d/`,
  and make sure NOTHING else loads the driver during the test — see §6 traps).
- The 580.159.03-era booter image + signature (`booter_load_580_image.bin`,
  `booter_load_580_sig.bin`) alongside `refire_chain_v9.py` (the fire machinery).
- Root on the host. The GSP driver for the post-FLR boot (580 open or any
  `NVreg_EnableGpuFirmware=1` load).
- Per-die data: read your own OPT marks before trusting any record set
  (the three keep-bits are OUR die's marked TPCs — re-derive for yours).

## 3. The working sequence

```
1. Cold boot, driverless. Verify: lsmod shows no nvidia, nothing else touched the card.
2. setpci -s <bdf> 04.w=0x0006                      # bus master + memory decode
3. python3 fire_hardwin122_v1.py                    # install the window (below)
4. setpci -s <bdf> CAP_EXP+08.w=0xa937              # the FLR (EN stays ARMED)
5. PCI remove + rescan:
     echo 1 > /sys/bus/pci/devices/<bdf>/remove
     echo 1 > /sys/bus/pci/rescan
     setpci -s <bdf> 04.w=0x0006
6. modprobe nvidia NVreg_EnableGpuFirmware=1 (+ uvm/modeset/drm)
7. Verify: python3 smid_proof3.py                   # all SMs scheduled?
```

### What fire_hardwin122_v1.py does
Writes **[EN + 10 GPC records] = exactly 20 rows** into the fuse SRAM at rows **488–507**
(the machine's hard execution window — the power-on `IFF_RECORD` range), one row per
booter-fire triple (`FUSEADDR`, `FUSEWDATA`, `IFF_SW_FUSING=1`), then verifies via a
fire-triggered `CMD_READ`. It leaves **EN_SW_OVERRIDE armed** — this is essential.

The record set (our die):
```
0x820040 = 0x00000001   # EN_SW_OVERRIDE=1        (arms the SW view for the machine)
0x820350 = 0x00000000   # OPT_GPC_DISABLE: expose all 8 GPCs
0x820690 = 0x00000000   # PES partner/coherency floorsweep
0x820760 = 0x00000000   # GPC0 TPC mask: all on
0x820764 = 0x00000001   # GPC1: KEEP TPC0 (marked)
0x820768 = 0x00000000   # GPC2: all on
0x82076c = 0x00000001   # GPC3: KEEP TPC0 (marked)
0x820770 = 0x00000000   # GPC4: all on
0x820778 = 0x00000001   # GPC6: KEEP TPC0 (marked)
0x82079c = 0x00000000   # RECONFIG GPC5 clear
```
The IFF instruction encoding (WRITE_DW): `row = ((addr>>2)<<6) | 0x3d`, followed by the
data row. Rows live in the 20-row window 488–507; the machine executes them at the next
FLR **only while EN_SW_OVERRIDE is armed** (de-armed → the machine reads the OTP → stock).

## 4. Why the two non-obvious steps matter

- **EN armed at the FLR**: with EN de-armed, the fuse machine reads the OTP window at the
  reset and your SRAM rows never execute (verified twice — two clean stock boots with the
  window installed and perfect row verification).
- **PCI remove + rescan**: an FLR leaves the card on-bus but the driver bind fails
  (`osInitNvMapping`); a warm remove/rescan re-enumerates and the GSP driver boots the
  card cleanly. Without this, every FLR looks like "card fell off the bus" — it didn't.

## 5. Verification (enumeration proves nothing — check schedulability)

`smid_proof3.py`: PTX JIT via the driver API, launches 64 blocks per SM, every block
stores its `%smid`. PASS = smids 0..N-1 all hit, work spread evenly, 3 repetitions.
Expected on our die: `SM=120`, all 120 smids scheduled, no missing.

## 6. Traps (each cost real time — read before running)

- **NEVER issue an SBR through a PLX switch bridge** (setpci BRIDGE_CONTROL bit 6) —
  platform-fatal, kills even a virgin untouched card. FLR + remove/rescan is the way.
- **The execution window is exactly 20 rows (488–507).** The `IFF_RECORD` register resets
  at the FLR; repointing it extends the *writable* range (useful for installs) but the
  machine still reads 488–507. The stock stream fills those rows exactly — replacing it
  with your records is fine (the boot re-derives what the stock records set).
- **Nothing else may touch the card during the flow**: hold/disable the production chain
  unit, mask docker (GPU containers call nvidia-modprobe, which ignores blacklists), hold
  any fan-controller service that queries the GPU.
- **Unattended drivers loading at boot** mask every test: check `lsmod` and the journal
  before each run, not just the blacklist file.
- **Deploy scripts with md5 verification** (out-of-order/zero-byte transfers happen on
  flaky links); use unique filenames per deploy iteration.
- **The FLR resets volatile registers** — memory geometry (LMR/CFG1), SM-speed (SS0/SS1)
  and VF unlocks applied before the FLR do not survive it. Re-apply after (§7).
- gk_hun's operational rules apply in full: never wrap GPU ops in external timeouts, no
  host-bridge retrains, single-module rmmod only, pin devices by BDF and verify serials.

## 7. Remaining work (the integration)

- **122 SM**: GPC7's RECONFIG bit (`0x820B90`) didn't fit the 20-row window; write it
  post-boot via the runtime OVR path (`RECONF_OVR` at L0 with the fuse PLMs opened by a
  fire) — the production chain's `tpc_recover()` already does exactly this for both
  RECONFIG bits.
- **Memory/VF/compute post-FLR**: the FLR resets the volatile unlocks (40GB LMR, SS0/SS1,
  VF offset). Re-fire them after the rescan (the booter is reloadable post-rescan on the
  same boot — untested as of this package) or fold the memory/site-E records into the
  window (the FBPA records: 0x820364/368/36c/2c4 = 0, per Humvee's recipe — the same
  window mechanism, budget permitting).
- **Chain v4**: fires → window install → armed FLR → remove/rescan → GSP driver →
  post-FLR re-application of memory/VF/SM-speed → verify (smid proof + a full VRAM
  sweep per gk_hun §4: two-pass write-all-verify-all, every boot — unlocked cards have
  no ECC and no error witness).

## 8. File manifest

- `refire_chain_v9.py` — the booter-fire machinery (prepare/run/PLM gates; REQUIRED)
- `booter_load_580_image.bin` / `booter_load_580_sig.bin` — the booter image + signature
- `fire_hardwin122_v1.py` — the winning window installer (the method in code)
- `smid_proof3.py` — the schedulability verification
- `vf-boot-chain.sh` — the production boot chain v3.2 (VF+memory+74SM; the v4 target)
- `inj_vbios_6d_full` — the 512KB VBIOS blob for the CPU-RM registry race (VF tables)
- `MANIFEST.md5` — checksums

Written 2026-09-20 after the S93o breakthrough. The earlier "walls" (ring enumeration,
SRAM poisoning, stock-subset necessity, fire-count poison) were all artifacts of the
de-armed FLR + the broken driver bind — retracted in that order.