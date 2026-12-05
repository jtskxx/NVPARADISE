/*
 * NVParadise CMP 170HX P2P adapter, 2026.
 * Default-off module parameter, 10GB device boundary,
 * capability gating on opened PLM, integration with the retained recovery stack.
 */
#include "gpu/nvparadise/p2p.h"
#include "os/os.h"

#define CMP_REG_TRAP31_MATCH         0x0012247cU
#define CMP_REG_TRAP31_MASK          0x001224fcU
#define CMP_REG_TRAP31_DATA1         0x0012257cU
#define CMP_REG_TRAP31_DATA2         0x001225fcU
#define CMP_REG_TRAP31_ACTION        0x0012267cU
#define CMP_REG_TRAP31_CFG           0x001226fcU
#define CMP_REG_TRAP31_PLM           0x0012277cU

/* Match writes from any PRI source at L0/L1/L2 in 0x139000..0x139fff. */
#define CMP_TRAP31_P2P_MATCH         0x00139000U
#define CMP_TRAP31_P2P_MASK          0xfc000fffU
#define CMP_TRAP31_P2P_DATA1         0xc0000000U
#define CMP_TRAP31_P2P_CFG           0x0001c010U
#define CMP_TRAP31_SET_PRIV_LEVEL    0x00100000U

NvBool nvparadiseP2PRequested(OBJGPU *pGpu)
{
    NvU32 enabled = 0;
    return pGpu != NULL && (pGpu->idInfo.PCIDeviceID >> 16) == 0x2082U &&
           osReadRegistryDword(pGpu, "NVParadiseP2P", &enabled) == NV_OK && enabled == 1;
}

void nvparadiseP2PForceCaps(OBJGPU *pGpu)
{
    if (!nvparadiseP2PRequested(pGpu))
        return;
    if (GPU_REG_RD32(pGpu, CMP_REG_TRAP31_PLM) != 0xffffffffU)
    {
        NV_PRINTF(LEVEL_ERROR, "NVPARADISE: P2P gate unavailable; retaining firmware capabilities\n");
        return;
    }
    pGpu->pcieP2PReadCaps = 0;
    pGpu->pcieP2PWriteCaps = 0;
    NV_PRINTF(LEVEL_ERROR, "NVPARADISE: CMP P2P enabled; transfer verification required\n");
}

void
cmpUnlockP2PTrapRestore
(
    OBJGPU *pGpu,
    CMPUNLOCK_P2P_TRAP_STATE *pState
)
{
    if (pState == NULL || !pState->valid)
        return;

    /* Stop acting first, restore the payload, then restore ACTION last. */
    GPU_REG_WR32(pGpu, CMP_REG_TRAP31_ACTION, 0);
    GPU_REG_WR32(pGpu, CMP_REG_TRAP31_CFG,    pState->cfg);
    GPU_REG_WR32(pGpu, CMP_REG_TRAP31_DATA2,  pState->data2);
    GPU_REG_WR32(pGpu, CMP_REG_TRAP31_DATA1,  pState->data1);
    GPU_REG_WR32(pGpu, CMP_REG_TRAP31_MASK,   pState->mask);
    GPU_REG_WR32(pGpu, CMP_REG_TRAP31_MATCH,  pState->match);
    GPU_REG_WR32(pGpu, CMP_REG_TRAP31_ACTION, pState->action);
    pState->valid = NV_FALSE;

}

NvBool
cmpUnlockP2PTrapArm
(
    OBJGPU *pGpu,
    CMPUNLOCK_P2P_TRAP_STATE *pState
)
{
    NvU32 plm;
    NvBool armed;

    /*
     * Nothing to do is not a failure. Returning NV_TRUE here keeps mailbox
     * setup working normally for any GPU this driver does not target.
     */
    if (!nvparadiseP2PRequested(pGpu))
        return NV_TRUE;

    if (pState == NULL)
        return NV_FALSE;

    pState->match  = GPU_REG_RD32(pGpu, CMP_REG_TRAP31_MATCH);
    pState->mask   = GPU_REG_RD32(pGpu, CMP_REG_TRAP31_MASK);
    pState->data1  = GPU_REG_RD32(pGpu, CMP_REG_TRAP31_DATA1);
    pState->data2  = GPU_REG_RD32(pGpu, CMP_REG_TRAP31_DATA2);
    pState->action = GPU_REG_RD32(pGpu, CMP_REG_TRAP31_ACTION);
    pState->cfg    = GPU_REG_RD32(pGpu, CMP_REG_TRAP31_CFG);
    pState->valid  = NV_TRUE;

    plm = GPU_REG_RD32(pGpu, CMP_REG_TRAP31_PLM);
    if (plm != 0xffffffffU)
    {
        NV_PRINTF(LEVEL_ERROR,
                  "NVPARADISE: P2P trap31 unavailable gpuId=0x%x PLM=0x%08x\n",
                  pGpu->gpuId, plm);
        pState->valid = NV_FALSE;
        return NV_FALSE;
    }

    GPU_REG_WR32(pGpu, CMP_REG_TRAP31_ACTION, 0);
    GPU_REG_WR32(pGpu, CMP_REG_TRAP31_DATA1, CMP_TRAP31_P2P_DATA1);
    GPU_REG_WR32(pGpu, CMP_REG_TRAP31_DATA2, 0);
    GPU_REG_WR32(pGpu, CMP_REG_TRAP31_CFG, CMP_TRAP31_P2P_CFG);
    GPU_REG_WR32(pGpu, CMP_REG_TRAP31_MATCH, CMP_TRAP31_P2P_MATCH);
    GPU_REG_WR32(pGpu, CMP_REG_TRAP31_MASK, CMP_TRAP31_P2P_MASK);
    GPU_REG_WR32(pGpu, CMP_REG_TRAP31_ACTION, CMP_TRAP31_SET_PRIV_LEVEL);

    armed =
        GPU_REG_RD32(pGpu, CMP_REG_TRAP31_MATCH) == CMP_TRAP31_P2P_MATCH &&
        GPU_REG_RD32(pGpu, CMP_REG_TRAP31_MASK) == CMP_TRAP31_P2P_MASK &&
        GPU_REG_RD32(pGpu, CMP_REG_TRAP31_DATA1) == CMP_TRAP31_P2P_DATA1 &&
        GPU_REG_RD32(pGpu, CMP_REG_TRAP31_DATA2) == 0 &&
        GPU_REG_RD32(pGpu, CMP_REG_TRAP31_CFG) == CMP_TRAP31_P2P_CFG &&
        GPU_REG_RD32(pGpu, CMP_REG_TRAP31_ACTION) == CMP_TRAP31_SET_PRIV_LEVEL;

    if (!armed)
        cmpUnlockP2PTrapRestore(pGpu, pState);

    return armed;

}

