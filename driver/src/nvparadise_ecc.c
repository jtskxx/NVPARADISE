/*
 * NVParadise experimental ECC opt-in. Maintained 10 GB / 40 GB SKU only.
 */
#include "gpu/nvparadise/ecc.h"
#include "os/os.h"
NvBool nvparadiseECCRequested(OBJGPU *pGpu)
{
    NvU32 enabled = 0;
    return pGpu != NULL && (pGpu->idInfo.PCIDeviceID >> 16) == 0x2082U &&
           osReadRegistryDword(pGpu, "NVParadiseECC", &enabled) == NV_OK && enabled == 1;
}
