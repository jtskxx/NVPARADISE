<img width="2560" height="640" alt="nvparadise-x2" src="https://github.com/user-attachments/assets/3f2eff5c-3e9a-4a23-9d33-9e3d3aa61484" />

# NVParadise

Advanced tweaker for NVIDIA GPU: unlock SM count, fusing and more

> **Experimental.** NVParadise installs patched NVIDIA kernel modules and edits
> boot configuration. A bad change can leave a GPU without a driver, and CMP
> driver changes affect **every NVIDIA GPU in the host**. Preview with
> `--dry-run` first, stop GPU workloads before applying anything, and use it at
> your own risk.

## Supported GPUs

| Family | Models |
| --- | --- |
| GeForce RTX 20 | 2070, 2070 SUPER, 2080, 2080 Ti |
| GeForce RTX 30 | 3050 (GA106), 3050 6GB, 3060, 3060 Ti, 3070, 3070 Ti, 3080, 3080 Ti, 3090, 3090 Ti |
| GeForce RTX 40 | 4060, 4060 Ti, 4070, 4070 SUPER, 4070 Ti, 4070 Ti SUPER, 4080, 4080 SUPER, 4090, 4090 D |
| Laptop | RTX 3070 Ti (HP Omen 16-k0620ng only), RTX 4070 Laptop |
| CMP | 170HX 10 GB, 40HX, 50HX, 90HX, 100-210 |



## Requirements

- x86_64 Debian/Ubuntu-based Linux, including HiveOS
- Python 3.10+
- NVIDIA driver loaded, recommended `610.43.03`
- Root for any change or benchmark

## Usage

<img width="756" height="574" alt="nvparadise-menu" src="https://github.com/user-attachments/assets/82e0053d-a7ec-498a-b4f5-6db015dea924" />

```bash
nvparadise                         # interactive menu
nvparadise overview                # GPUs, readiness and next step (read-only)
nvparadise unlock --all --dry-run  # preview changes for the whole rig
sudo nvparadise unlock --all       # apply after confirmation
```

Many changes need a **full power cycle**: GPU power must actually be lost, a warm
reboot is not enough. On a CMP 170HX 10 GB, run `unlock --all` again after the
power cycle to continue SM tuning. Note that SM tuning writes permanent,
one-way repair records to the card.

| Command | Arguments | Purpose |
| --- | --- | --- |
| `overview` | `[--pci PCI] [--details]` | GPU status and next steps |
| `unlock` | `--all [--dry-run] [--yes] [--ecc]` | Unlock every compatible GPU in the rig |
| `enable` | `--pci PCI` | Enable the supported unlock for one GPU |
| `disable` | `--pci PCI` | Remove that GPU's managed unlock |
| `benchmark` | `--pci PCI` | Measure and save current performance |
| `supported` | `[--all]` | List detected, or all, supported profiles |
| `advanced` | `<command>` | Specialist tools |


## Build from source

NVParadise builds into a single native executable that embeds everything it
needs. There is no prebuilt download: a fresh clone builds it with Make,
Python 3.10+, a C compiler, `musl-tools`, a network connection and about 5 GiB
free:

```bash
git clone https://github.com/jtskxx/NVPARADISE
cd NVPARADISE
make executable
make check-release
sudo install -Dm0755 dist/nvparadise /usr/local/bin/nvparadise
```


## Development

```bash
make test    # unit tests; ones that need the build inputs or root skip themselves
make lint    # ruff check and format check; CI pins ruff==0.17.6
```

CI runs lint on Python 3.10 and tests on 3.10 and 3.12.

| Path | Contents |
| --- | --- |
| `nvparadise/` | The application |
| `driver/` | Patches and sources for the maintained CMP driver. `manifest.json` pins the NVIDIA versions and upstream revisions |
| `vendor/` | Plain third-party sources and license texts used by the build |
| `tools/` | Build, packaging and release checks |
| `tests/` | Unit tests |

Pull requests are welcome, especially new unlocks and findings. Include the PCI ID and your evidence (benchmarks, logs), and run make lint and make test first: a PR has to pass these CI checks to be merged.

## Credits

NVParadise exists because of comunity research and code. Thank you to:

| Project | What NVParadise uses it for |
| --- | --- |
| [NVIDIA open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules) | The driver source the CMP patches apply to, and the sources behind the EFI boot files |
| [amoghmunikote/cmpunlocker](https://github.com/amoghmunikote/cmpunlocker) (Amogh Munikote) | The base of the maintained CMP driver, and the ECC recipe |
| [asm64-hooligan/cmpunlocker](https://github.com/asm64-hooligan/cmpunlocker) | CMP 170HX GPU-to-GPU P2P and full-size BAR1 |
| [Cyridd/cmpunlocker](https://github.com/Cyridd/cmpunlocker) | The CMP 40HX unlock and its Vulkan/MME validation |
| [xrip/cmp50hx-unlock](https://github.com/xrip/cmp50hx-unlock), [RomanKern89/cmp50hx-unlock](https://github.com/RomanKern89/cmp50hx-unlock) | The CMP 50HX unlock and PLX Gen2 patch, and the Turing boot image (xrip) |
| [WildFlash1st/cmp90hx-unlock](https://github.com/WildFlash1st/cmp90hx-unlock) | The CMP 90HX unlock |
| [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock) | The Tensor Core unlock module behind the Ampere, Ada and Turing backends |
| [TOTORONG/AD103_win_unlocker](https://huggingface.co/TOTORONG/AD103_win_unlocker) | The AD102 payload and debug-booter analysis for the Ada backend |
| [Goldlionren/gpu-unlock-4080s](https://github.com/Goldlionren/gpu-unlock-4080s), [A-XIANGQAQ/rtx4070tis-ad103-tensor-unlock](https://github.com/A-XIANGQAQ/rtx4070tis-ad103-tensor-unlock) | Published RTX 4080 SUPER and 4070 Ti SUPER evidence |
| [Brazzo978/CmpUnlocker-100-210](https://github.com/Brazzo978/CmpUnlocker-100-210), [mintoriakamoto/cmp100-unlock](https://github.com/mintoriakamoto/cmp100-unlock), [duggasco/CMP100-210](https://github.com/duggasco/CMP100-210) | The CMP 100-210 boot unlock and its PCIe Gen3 research |
| [6Robert123/cmp100-100-unlock](https://github.com/6Robert123/cmp100-100-unlock) | The CMP 100-100 12 GiB memory unlock |
| [physicsdolphin/nv-uefi-unlocker](https://github.com/physicsdolphin/nv-uefi-unlocker) | The EFI loader and firmware generator |
| [cachenetics/170tune](https://github.com/cachenetics/170tune) | CMP 170HX clock and memory tuning |
| [FBR-ROM/FBR-RAM-Downloader](https://github.com/FBR-ROM/FBR-RAM-Downloader) | The Tesla V100 memory-clock agent |


Thank you also to the community behind the CMP 170HX and the other GPUs: 
CUTE, Mello, Kate, Mr.Pec, Amogh, Blacksun and others...

---

<p align="center"><sub> JETSKIPOOL.AI </sub></p>




