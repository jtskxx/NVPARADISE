"""Auditable changes to the pinned GPL CMP100 boot runner."""

from .host import HostError


def adapt(source: bytes) -> bytes:
    text = source.decode()
    replacements = {
        "LOGDIR=${CMP100_LOGDIR:-/var/log/cmp100-unlock}\n": "",
        'mkdir -p "$LOGDIR" "$STATE_DIR"\nLOG=$LOGDIR/run-$(date -u +%Y%m%dT%H%M%SZ).log\nexec > >(tee -a "$LOG") 2>&1': 'mkdir -p "$STATE_DIR"',
        "Inspect dmesg and $LOG, then reboot.": "Power off and on before recovery.",
        "Check $LOGDIR and dmesg; rerun with --force or delete the marker.": "Cold boot with cmp100.skip, then run nvparadise cmp100 recover.",
        'say "PASS; log $LOG"': 'say "Boot unlock passed"',
        "MANIFEST=$STATE_DIR/manifest.env": "MANIFEST=$LIB_DIR/kernels/$(uname -r)/manifest.env",
        "HOOK=$LIB_DIR/gv100_nouveau_acr_hook.ko": "HOOK=$LIB_DIR/kernels/$(uname -r)/gv100_nouveau_acr_hook.ko",
        "LOCK=/run/lock/cmp100-unlock.lock": "LOCK=/run/lock/nvparadise-cmp100.lock",
        "    warn 'stale in-progress marker found; continuing'": "    die 'unfinished run; use nvparadise cmp100 recover after a cold boot'",
        '[[ -r $MANIFEST ]] || die "missing $MANIFEST; run install.sh"': '[[ -r $MANIFEST ]] || die "missing $MANIFEST; rebuild with nvparadise cmp100 enable"',
        "trap cleanup EXIT\nMUTATED=1": "MUTATED=1",
        "# ---- quiesce ----": "# ---- quiesce ----\ntrap cleanup EXIT\ntrap 'exit 143' TERM\ntrap 'exit 130' INT",
        '    exit "$rc"\n}': """    # Services stopped before MUTATED was set still need restoration.
    if (( ! MUTATED )); then
        (( PERSISTENCED_WAS_ACTIVE )) && systemctl start --no-block nvidia-persistenced.service 2>/dev/null
        for unit in "${STOPPED_SERVICES[@]}"; do systemctl start --no-block "$unit" 2>/dev/null; done
    fi
    exit "$rc"
}""",
    }
    for old, new in replacements.items():
        if text.count(old) != 1:
            raise HostError("pinned CMP100 runner adaptation mismatch")
        text = text.replace(old, new)
    return text.encode()
