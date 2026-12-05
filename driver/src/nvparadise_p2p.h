/*
 * NVParadise CMP 170HX P2P trap state, 2026.
 */
#ifndef NVPARADISE_P2P_H
#define NVPARADISE_P2P_H
#include "gpu/gpu.h"
NvBool nvparadiseP2PRequested(OBJGPU *pGpu);
void nvparadiseP2PForceCaps(OBJGPU *pGpu);
typedef struct CMPUNLOCK_P2P_TRAP_STATE
{
    NvU32 match, mask, data1, data2, action, cfg;
    NvBool valid;
} CMPUNLOCK_P2P_TRAP_STATE;
NvBool cmpUnlockP2PTrapArm(OBJGPU *pGpu, CMPUNLOCK_P2P_TRAP_STATE *pState);
void cmpUnlockP2PTrapRestore(OBJGPU *pGpu, CMPUNLOCK_P2P_TRAP_STATE *pState);
#endif
