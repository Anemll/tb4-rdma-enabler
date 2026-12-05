#include <IOKit/IOService.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOMemoryDescriptor.h>
#include <IOKit/IODMACommand.h>
#include <IOKit/IOMapper.h>
#include <libkern/c++/OSData.h>
#include <libkern/c++/OSNumber.h>
#include <libkern/c++/OSIterator.h>
#include <ptrauth.h>
#include <sys/errno.h>
#include <stdint.h>
#include <string.h>

#define LOG(fmt, ...) IOLog("RDMAEnabler: " fmt "\n", ##__VA_ARGS__)

#define kIOThunderboltPortClass             "IOThunderboltPort"
#define kIOThunderboltLocalNodeClass        "IOThunderboltLocalNode"
#define kAppleThunderboltRDMAPortClass      "AppleThunderboltRDMAPort"
#define kAppleThunderboltRDMAInterfaceClass "AppleThunderboltRDMAInterface"
#define kSupportedLinkSpeedKey              "Supported Link Speed"

#define SPEED_GEN2 (1 << 3)     // 10 Gb/s per lane
#define SPEED_GEN3 (1 << 2)     // 20 Gb/s per lane, TB4
#define SPEED_GEN4 (1 << 1)     // 40 Gb/s per lane, TB5

// Verified offsets in AppleThunderboltRDMA / IORDMAFamily (arm64e, macOS 27.x)
static constexpr size_t kIfaceIBDeviceOffset   = 0x98;   // AppleThunderboltRDMAInterface::getIBDevice()
static constexpr size_t kIBDevModifyQPOffset   = 0x178;  // struct ib_device::ops.modify_qp
static constexpr size_t kIBDevDestroyQPOffset  = 0x188;  // struct ib_device::ops.destroy_qp
static constexpr size_t kIBDevRegUserMROffset  = 0x1b8;  // struct ib_device::ops.reg_user_mr
static constexpr size_t kIBDevDeregMROffset    = 0x1d0;  // struct ib_device::ops.dereg_mr

static constexpr size_t kIBPDDeviceOffset      = 0x08;   // struct ib_pd::device
static constexpr size_t kIBPDUObjectOffset     = 0x10;   // struct ib_pd::uobject
static constexpr size_t kIBUObjectCtxOffset    = 0x10;   // struct ib_uobject::context

static constexpr size_t kIBMRDeviceOffset      = 0x00;   // struct ib_mr::device
static constexpr size_t kIBMRLKeyOffset        = 0x10;   // struct ib_mr::lkey
static constexpr size_t kIBMRRKeyOffset        = 0x14;   // struct ib_mr::rkey
static constexpr size_t kIBMRPageSizeOffset    = 0x28;   // struct ib_mr::page_size
static constexpr size_t kIBMRSize              = 0x98;   // actual struct ib_mr is 0x88; padded for safety

static constexpr int    kIBQPAttrMaskState     = 1 << 0; // IB_QP_STATE
static constexpr uint32_t kIBQPSReset          = 0;
static constexpr uint32_t kIBQPSInit           = 1;
static constexpr uint32_t kIBQPSErr            = 6;

static constexpr uint32_t kMaxHookedDevs       = 8;
static constexpr uint32_t kMaxDynamicMRs       = 1024;

// PAC-matched function pointer types (verified against IORDMAFamily arm64e)
typedef int (* __ptrauth(ptrauth_key_function_pointer, 0, 0x0e2e) ib_modify_qp_fn)(
	void *qp, void *attr, int attr_mask, void *udata);
typedef int (* __ptrauth(ptrauth_key_function_pointer, 0, 0xe4fe) ib_destroy_qp_fn)(
	void *qp, void *udata);
typedef int (* __ptrauth(ptrauth_key_function_pointer, 0, 0xd725) ib_reg_user_mr_fn)(
	void *pd, uint64_t start, uint64_t length, uint64_t hca_va,
	int access_flags, void *udata, void **mr_out);
typedef int (* __ptrauth(ptrauth_key_function_pointer, 0, 0xe4fe) ib_dereg_mr_fn)(
	void *mr, void *udata);

struct k_ib_udata {
	user_addr_t inbuf;
	user_addr_t outbuf;
	size_t      inlen;
	size_t      outlen;
};

extern "C" {
	task_t ib_ucontext_get_task(void *ucontext);
}

struct SingleSIDDevice;

struct DynamicMR {
	alignas(16) uint8_t ibmr[kIBMRSize];  // MUST be first (returned as ib_mr*)
	SingleSIDDevice    *dev;
	IOMemoryDescriptor *md;
	IODMACommand       *dmaCmd;
	uint64_t            dva;
	uint32_t            mrId;
};

struct SingleSIDDevice {
	IOService        *iface;
	void             *ibdev;
	IOMapper         *mapper;
	uint64_t          pageSize;
	ib_reg_user_mr_fn origRegUserMR;
	ib_dereg_mr_fn    origDeregMR;
	ib_modify_qp_fn   origModifyQP;
	ib_destroy_qp_fn  origDestroyQP;
	void             *activeQP;
	DynamicMR        *mrs[kMaxDynamicMRs];
};

static IOLock          *gHookLock = nullptr;
static SingleSIDDevice  gDevs[kMaxHookedDevs] = {};

static SingleSIDDevice *
findDevByIBDevLocked(void *ibdev)
{
	if (!ibdev) {
		return nullptr;
	}
	for (uint32_t i = 0; i < kMaxHookedDevs; i++) {
		if (gDevs[i].ibdev == ibdev) {
			return &gDevs[i];
		}
	}
	return nullptr;
}

static SingleSIDDevice *
findDevByIfaceLocked(IOService *iface)
{
	if (!iface) {
		return nullptr;
	}
	for (uint32_t i = 0; i < kMaxHookedDevs; i++) {
		if (gDevs[i].iface == iface) {
			return &gDevs[i];
		}
	}
	return nullptr;
}

// ---------------------------------------------------------------------------
// Single-SID (AppleT6000DART / M1-family) dynamic-DVA MR hooks
// ---------------------------------------------------------------------------
// On M1-family Macs, acio has a single-entry iommu-parent (mode 0) backed by a
// 32-bit AppleT6000DART without AppleThunderboltNHIDARTVMAllocator. Stock
// AppleThunderboltRDMA expects a fixed DVA in [0x10800000000, 0x11000000000),
// causing DARTMapping to fail QP->INIT with -EFAULT (14).
//
// Because every TX/RX ring on a single-SID controller shares the exact same
// IOMapper (mapper-acioN@1) and userspace libthunderboltrdma.dylib accepts any
// non-zero 64-bit DVA when lkey&1==1, we map each MR once dynamically onto that
// shared IOMapper at reg_user_mr time and return its real 32-bit DVA in udata.
static int
hookRegUserMR(void *pd, uint64_t start, uint64_t length, uint64_t hca_va,
    int access_flags, void *udataRaw, void **mr_out)
{
	(void)access_flags;

	if (!pd || !mr_out || length == 0) {
		return -EINVAL;
	}
	if (start != hca_va) {
		return -EOPNOTSUPP;
	}

	void *ibdev = *(void **)((uint8_t *)pd + kIBPDDeviceOffset);
	SingleSIDDevice *dev = nullptr;
	IOMapper *mapper = nullptr;
	uint64_t pageSize = 16384;

	IOLockLock(gHookLock);
	dev = findDevByIBDevLocked(ibdev);
	if (dev && dev->mapper) {
		mapper = dev->mapper;
		mapper->retain();
		pageSize = dev->pageSize;
	}
	IOLockUnlock(gHookLock);

	if (!dev || !mapper) {
		return -EINVAL;
	}

	if ((start & (pageSize - 1)) != 0) {
		LOG("reg_user_mr: unaligned start 0x%llx (pageSize=%llu)", start, pageSize);
		mapper->release();
		return -EINVAL;
	}

	void *uobject = *(void **)((uint8_t *)pd + kIBPDUObjectOffset);
	void *ucontext = uobject ? *(void **)((uint8_t *)uobject + kIBUObjectCtxOffset) : nullptr;
	task_t task = ucontext ? ib_ucontext_get_task(ucontext) : nullptr;
	if (!task) {
		LOG("reg_user_mr: failed to resolve task from ib_pd %p", pd);
		mapper->release();
		return -EINVAL;
	}

	DynamicMR *entry = IONewZero(DynamicMR, 1);
	if (!entry) {
		mapper->release();
		return -ENOMEM;
	}

	// Reserve an mr_id slot (small indices keep userspace pd->mr_table compact)
	uint32_t mrId = kMaxDynamicMRs;
	IOLockLock(gHookLock);
	if (dev->ibdev == ibdev) {
		for (uint32_t i = 0; i < kMaxDynamicMRs; i++) {
			if (dev->mrs[i] == nullptr) {
				dev->mrs[i] = entry;
				mrId = i;
				break;
			}
		}
	}
	IOLockUnlock(gHookLock);

	if (mrId >= kMaxDynamicMRs) {
		LOG("reg_user_mr: MR table full (%u)", kMaxDynamicMRs);
		IODelete(entry, DynamicMR, 1);
		mapper->release();
		return -ENOMEM;
	}

	IOMemoryDescriptor *md = IOMemoryDescriptor::withAddressRange(
		start, length, kIODirectionInOut, task);
	if (!md) {
		LOG("reg_user_mr: withAddressRange(0x%llx, %llu) failed", start, length);
		IOLockLock(gHookLock);
		if (dev->mrs[mrId] == entry) dev->mrs[mrId] = nullptr;
		IOLockUnlock(gHookLock);
		IODelete(entry, DynamicMR, 1);
		mapper->release();
		return -ENOMEM;
	}

	IOReturn kr = md->prepare();
	if (kr != kIOReturnSuccess) {
		LOG("reg_user_mr: md->prepare failed (0x%x)", kr);
		md->release();
		IOLockLock(gHookLock);
		if (dev->mrs[mrId] == entry) dev->mrs[mrId] = nullptr;
		IOLockUnlock(gHookLock);
		IODelete(entry, DynamicMR, 1);
		mapper->release();
		return -EFAULT;
	}

	UInt64 mdLen = md->getLength();
	IODMACommand *dmaCmd = IODMACommand::withSpecification(
		IODMACommand::OutputHost64,
		64,
		mdLen,
		(IODMACommand::MappingOptions)(IODMACommand::kMapped | IODMACommand::kIterateOnly),
		mdLen,
		(UInt32)pageSize,
		mapper,
		nullptr);
	if (!dmaCmd) {
		LOG("reg_user_mr: IODMACommand::withSpecification failed");
		md->complete();
		md->release();
		IOLockLock(gHookLock);
		if (dev->mrs[mrId] == entry) dev->mrs[mrId] = nullptr;
		IOLockUnlock(gHookLock);
		IODelete(entry, DynamicMR, 1);
		mapper->release();
		return -ENOMEM;
	}

	kr = dmaCmd->setMemoryDescriptor(md, true);
	if (kr != kIOReturnSuccess) {
		LOG("reg_user_mr: setMemoryDescriptor failed (0x%x)", kr);
		dmaCmd->release();
		md->complete();
		md->release();
		IOLockLock(gHookLock);
		if (dev->mrs[mrId] == entry) dev->mrs[mrId] = nullptr;
		IOLockUnlock(gHookLock);
		IODelete(entry, DynamicMR, 1);
		mapper->release();
		return -EFAULT;
	}

	UInt64 offset = 0;
	IODMACommand::Segment64 segs[2] = {};
	UInt32 numSegs = 2;
	kr = dmaCmd->gen64IOVMSegments(&offset, segs, &numSegs);
	if (kr != kIOReturnSuccess || numSegs != 1 || segs[0].fLength < length || segs[0].fIOVMAddr == 0) {
		LOG("reg_user_mr: gen64IOVMSegments failed (kr=0x%x numSegs=%u dva=0x%llx segLen=%llu want=%llu)",
		    kr, numSegs, segs[0].fIOVMAddr, segs[0].fLength, length);
		dmaCmd->clearMemoryDescriptor(true);
		dmaCmd->release();
		md->complete();
		md->release();
		IOLockLock(gHookLock);
		if (dev->mrs[mrId] == entry) dev->mrs[mrId] = nullptr;
		IOLockUnlock(gHookLock);
		IODelete(entry, DynamicMR, 1);
		mapper->release();
		return -EFAULT;
	}

	uint64_t dva = segs[0].fIOVMAddr;

	k_ib_udata *udata = static_cast<k_ib_udata *>(udataRaw);
	if (udata && udata->outlen > 0) {
		if (!udata->outbuf || udata->outlen < sizeof(uint64_t) ||
		    copyout(&dva, udata->outbuf, sizeof(uint64_t)) != 0) {
			LOG("reg_user_mr: copyout DVA to userspace failed (outbuf=0x%llx outlen=%zu)",
			    (unsigned long long)udata->outbuf, udata->outlen);
			dmaCmd->clearMemoryDescriptor(true);
			dmaCmd->release();
			md->complete();
			md->release();
			IOLockLock(gHookLock);
			if (dev->mrs[mrId] == entry) dev->mrs[mrId] = nullptr;
			IOLockUnlock(gHookLock);
			IODelete(entry, DynamicMR, 1);
			mapper->release();
			return -EFAULT;
		}
	}

	// Non-SID-partitioned lkey encoding: bit 0 = 1, bits [31:1] = mr_id
	uint32_t lkey = (mrId << 1) | 1u;
	uint32_t rkey = mrId;
	*(uint32_t *)(entry->ibmr + kIBMRLKeyOffset)     = lkey;
	*(uint32_t *)(entry->ibmr + kIBMRRKeyOffset)     = rkey;
	*(uint32_t *)(entry->ibmr + kIBMRPageSizeOffset) = (uint32_t)pageSize;

	entry->dev    = dev;
	entry->md     = md;
	entry->dmaCmd = dmaCmd;
	entry->dva    = dva;
	entry->mrId   = mrId;

	mapper->release();
	*mr_out = entry->ibmr;

	LOG("single-SID reg_user_mr: id=%u va=0x%llx len=%llu -> dva=0x%llx lkey=0x%x",
	    mrId, start, length, dva, lkey);
	return 0;
}

static int
hookDeregMR(void *mr, void *udata)
{
	if (!mr) {
		return -EINVAL;
	}

	void *ibdev = *(void **)((uint8_t *)mr + kIBMRDeviceOffset);
	DynamicMR *found = nullptr;
	ib_dereg_mr_fn origFn = nullptr;

	IOLockLock(gHookLock);
	SingleSIDDevice *dev = findDevByIBDevLocked(ibdev);
	if (dev) {
		origFn = dev->origDeregMR;
		for (uint32_t i = 0; i < kMaxDynamicMRs; i++) {
			if (dev->mrs[i] && (void *)dev->mrs[i]->ibmr == mr) {
				found = dev->mrs[i];
				dev->mrs[i] = nullptr;
				break;
			}
		}
	}
	IOLockUnlock(gHookLock);

	if (found) {
		LOG("single-SID dereg_mr: id=%u dva=0x%llx", found->mrId, found->dva);
		if (found->dmaCmd) {
			found->dmaCmd->clearMemoryDescriptor(true);
			found->dmaCmd->release();
		}
		if (found->md) {
			found->md->complete();
			found->md->release();
		}
		IODelete(found, DynamicMR, 1);
		return 0;
	}

	if (origFn) {
		return origFn(mr, udata);
	}
	return -EINVAL;
}

// ---------------------------------------------------------------------------
// Single-SID multi-QP panic guard (prevents IODART.cpp:1343 REQUIRE failed)
// ---------------------------------------------------------------------------
// Stock AppleThunderboltRDMAReceiveQueue::start() always registers an exclusive
// DARTErrorHandler (flags=0x2) on the shared mapper without checking
// isSIDPartitioned(). A 2nd concurrent QP entering INIT panics IODART.
static int
hookModifyQP(void *qp, void *attr, int attr_mask, void *udata)
{
	if (!qp) {
		return -EINVAL;
	}

	void *ibdev = *(void **)qp;
	ib_modify_qp_fn origFn = nullptr;
	SingleSIDDevice *dev = nullptr;

	bool hasState = (attr_mask & kIBQPAttrMaskState) && attr;
	uint32_t targetState = hasState ? *(uint32_t *)attr : 0xffffffffu;
	bool toInit = hasState && (targetState == kIBQPSInit);
	bool toStop = hasState && (targetState == kIBQPSReset || targetState == kIBQPSErr);
	bool reserved = false;

	IOLockLock(gHookLock);
	dev = findDevByIBDevLocked(ibdev);
	if (dev) {
		origFn = dev->origModifyQP;
		if (toInit) {
			if (dev->activeQP != nullptr && dev->activeQP != qp) {
				IOLockUnlock(gHookLock);
				LOG("single-SID modify_qp: blocking 2nd concurrent QP->INIT (active=%p req=%p) to prevent IODART panic",
				    dev->activeQP, qp);
				return -EBUSY;
			}
			dev->activeQP = qp;
			reserved = true;
		}
	}
	IOLockUnlock(gHookLock);

	if (!origFn) {
		return -EINVAL;
	}

	int rc = origFn(qp, attr, attr_mask, udata);

	if (dev && ((reserved && rc != 0) || (toStop && rc == 0))) {
		IOLockLock(gHookLock);
		if (dev->activeQP == qp) {
			dev->activeQP = nullptr;
		}
		IOLockUnlock(gHookLock);
	}

	return rc;
}

static int
hookDestroyQP(void *qp, void *udata)
{
	if (!qp) {
		return -EINVAL;
	}

	void *ibdev = *(void **)qp;
	ib_destroy_qp_fn origFn = nullptr;
	SingleSIDDevice *dev = nullptr;

	IOLockLock(gHookLock);
	dev = findDevByIBDevLocked(ibdev);
	if (dev) {
		origFn = dev->origDestroyQP;
	}
	IOLockUnlock(gHookLock);

	int rc = origFn ? origFn(qp, udata) : -EINVAL;

	if (dev) {
		IOLockLock(gHookLock);
		if (dev->activeQP == qp) {
			dev->activeQP = nullptr;
		}
		IOLockUnlock(gHookLock);
	}

	return rc;
}

// ---------------------------------------------------------------------------
// RDMAEnabler IOService
// ---------------------------------------------------------------------------
#define super IOService

class RDMAEnabler : public IOService {
	OSDeclareDefaultStructors(RDMAEnabler)

public:
	bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
	void stop(IOService *provider) APPLE_KEXT_OVERRIDE;

private:
	IONotifier *fPortNotifier        {nullptr};
	IONotifier *fRdmaPubNotifier     {nullptr};
	IONotifier *fRdmaTermNotifier    {nullptr};

	static bool portPublished(void *target, void *refCon,
	    IOService *service, IONotifier *notifier);
	static bool rdmaInterfacePublished(void *target, void *refCon,
	    IOService *service, IONotifier *notifier);
	static bool rdmaInterfaceTerminated(void *target, void *refCon,
	    IOService *service, IONotifier *notifier);

	bool patchPort(IOService *port);
	void hookSingleSIDInterface(IOService *iface);
	void unhookInterface(IOService *iface);
	void reregister(const char *className);
	void reregisterProviders(void);
};

OSDefineMetaClassAndStructors(RDMAEnabler, IOService)

bool
RDMAEnabler::patchPort(IOService *port)
{
	OSNumber *num = OSDynamicCast(OSNumber, port->getProperty(kSupportedLinkSpeedKey));
	if (!num) {
		return false;
	}

	uint32_t speed = num->unsigned32BitValue();
	if (speed & SPEED_GEN4) {
		return false;
	}

	port->setProperty(kSupportedLinkSpeedKey, speed | SPEED_GEN4, 32);
	LOG("%s: %s %u -> %u", port->getName(), kSupportedLinkSpeedKey,
	    speed, speed | SPEED_GEN4);
	return true;
}

void
RDMAEnabler::hookSingleSIDInterface(IOService *iface)
{
	if (!iface || !gHookLock) {
		return;
	}

	// Walk up IOService plane to find the ACIO device with "iommu-parent"
	IORegistryEntry *cur = iface;
	IOService *acio = nullptr;
	for (int depth = 0; cur && depth < 16; depth++) {
		OSData *iommu = OSDynamicCast(OSData, cur->getProperty("iommu-parent"));
		if (iommu) {
			if (iommu->getLength() == 4) {
				acio = OSDynamicCast(IOService, cur);
			} else {
				LOG("%s: multi-SID acio (%s iommu-parent len=%u); leaving stock ops",
				    iface->getName(), cur->getName(), iommu->getLength());
			}
			break;
		}
		cur = cur->getParentEntry(gIOServicePlane);
	}

	if (!acio) {
		return;
	}

	void *ibdev = *(void **)((uint8_t *)iface + kIfaceIBDeviceOffset);
	if (!ibdev) {
		LOG("%s: ib_device is NULL, skipping hook", iface->getName());
		return;
	}

	IOMapper *mapper = IOMapper::copyMapperForDevice(acio);
	if (!mapper) {
		LOG("%s: IOMapper::copyMapperForDevice(%s) returned NULL",
		    iface->getName(), acio->getName());
		return;
	}

	uint64_t pageSize = mapper->getPageSize();
	if (pageSize == 0) {
		pageSize = 16384;
	}

	auto *pRegMR     = (ib_reg_user_mr_fn *)((uint8_t *)ibdev + kIBDevRegUserMROffset);
	auto *pDeregMR   = (ib_dereg_mr_fn    *)((uint8_t *)ibdev + kIBDevDeregMROffset);
	auto *pModifyQP  = (ib_modify_qp_fn   *)((uint8_t *)ibdev + kIBDevModifyQPOffset);
	auto *pDestroyQP = (ib_destroy_qp_fn  *)((uint8_t *)ibdev + kIBDevDestroyQPOffset);

	IOLockLock(gHookLock);
	if (findDevByIfaceLocked(iface) || findDevByIBDevLocked(ibdev)) {
		IOLockUnlock(gHookLock);
		mapper->release();
		return;
	}

	SingleSIDDevice *slot = nullptr;
	for (uint32_t i = 0; i < kMaxHookedDevs; i++) {
		if (gDevs[i].ibdev == nullptr) {
			slot = &gDevs[i];
			break;
		}
	}
	if (!slot) {
		IOLockUnlock(gHookLock);
		LOG("%s: no free SingleSIDDevice slot", iface->getName());
		mapper->release();
		return;
	}

	memset(slot, 0, sizeof(*slot));
	slot->iface         = iface;
	slot->ibdev         = ibdev;
	slot->mapper        = mapper;
	slot->pageSize      = pageSize;
	slot->origRegUserMR = *pRegMR;
	slot->origDeregMR   = *pDeregMR;
	slot->origModifyQP  = *pModifyQP;
	slot->origDestroyQP = *pDestroyQP;

	if (slot->origRegUserMR && slot->origDeregMR && slot->origModifyQP && slot->origDestroyQP) {
		*pRegMR     = &hookRegUserMR;
		*pDeregMR   = &hookDeregMR;
		*pModifyQP  = &hookModifyQP;
		*pDestroyQP = &hookDestroyQP;
		IOLockUnlock(gHookLock);
		LOG("%s: hooked single-SID ops on %s (ibdev=%p mapper=%s pageSize=%llu)",
		    iface->getName(), acio->getName(), ibdev, mapper->getName(), pageSize);
	} else {
		slot->iface = nullptr;
		slot->ibdev = nullptr;
		slot->mapper = nullptr;
		IOLockUnlock(gHookLock);
		mapper->release();
		LOG("%s: unexpected NULL op pointer on ibdev=%p, skipping hook", iface->getName(), ibdev);
	}
}

void
RDMAEnabler::unhookInterface(IOService *iface)
{
	if (!iface || !gHookLock) {
		return;
	}

	IOMapper *mapperToRelease = nullptr;
	IOLockLock(gHookLock);
	SingleSIDDevice *slot = findDevByIfaceLocked(iface);
	if (slot && slot->ibdev) {
		uint8_t *base = (uint8_t *)slot->ibdev;
		*(ib_reg_user_mr_fn *)(base + kIBDevRegUserMROffset)  = slot->origRegUserMR;
		*(ib_dereg_mr_fn    *)(base + kIBDevDeregMROffset)    = slot->origDeregMR;
		*(ib_modify_qp_fn   *)(base + kIBDevModifyQPOffset)   = slot->origModifyQP;
		*(ib_destroy_qp_fn  *)(base + kIBDevDestroyQPOffset)  = slot->origDestroyQP;
		mapperToRelease = slot->mapper;
		memset(slot, 0, sizeof(*slot));
	}
	IOLockUnlock(gHookLock);

	if (mapperToRelease) {
		mapperToRelease->release();
		LOG("%s: unhooked single-SID ops", iface->getName());
	}
}

void
RDMAEnabler::reregisterProviders(void)
{
	// 27.x AppleThunderboltRDMAPort::start (provider IOThunderboltLocalNode)
	reregister(kIOThunderboltLocalNodeClass);

	// 26.x AppleThunderboltRDMAInterface::start (provider AppleThunderboltRDMAPort)
	reregister(kAppleThunderboltRDMAPortClass);
}

void
RDMAEnabler::reregister(const char *className)
{
	OSDictionary *matching = IOService::serviceMatching(className);
	OSIterator *it = IOService::getMatchingServices(matching);
	OSSafeReleaseNULL(matching);
	if (!it) {
		return;
	}

	IOService *node;
	unsigned n = 0;
	while ((node = OSDynamicCast(IOService, it->getNextObject()))) {
		node->registerService();
		n++;
	}
	OSSafeReleaseNULL(it);
	LOG("re-registered %u %s", n, className);
}

bool
RDMAEnabler::portPublished(void *target, void *refCon,
    IOService *service, IONotifier *notifier)
{
	(void)refCon;
	(void)notifier;
	RDMAEnabler *self = (RDMAEnabler *)target;
	if (self->patchPort(service)) {
		self->reregisterProviders();
	}
	return true;
}

bool
RDMAEnabler::rdmaInterfacePublished(void *target, void *refCon,
    IOService *service, IONotifier *notifier)
{
	(void)refCon;
	(void)notifier;
	RDMAEnabler *self = (RDMAEnabler *)target;
	self->hookSingleSIDInterface(service);
	return true;
}

bool
RDMAEnabler::rdmaInterfaceTerminated(void *target, void *refCon,
    IOService *service, IONotifier *notifier)
{
	(void)refCon;
	(void)notifier;
	RDMAEnabler *self = (RDMAEnabler *)target;
	self->unhookInterface(service);
	return true;
}

bool
RDMAEnabler::start(IOService *provider)
{
	if (!super::start(provider)) {
		return false;
	}

	if (!gHookLock) {
		gHookLock = IOLockAlloc();
		if (!gHookLock) {
			return false;
		}
	}

	OSDictionary *portMatch = IOService::serviceMatching(kIOThunderboltPortClass);
	fPortNotifier = IOService::addMatchingNotification(
		gIOPublishNotification,
		portMatch,
		&RDMAEnabler::portPublished,
		this);
	OSSafeReleaseNULL(portMatch);

	if (!fPortNotifier) {
		LOG("could not register the %s notification", kIOThunderboltPortClass);
		return false;
	}

	OSDictionary *rdmaMatch = IOService::serviceMatching(kAppleThunderboltRDMAInterfaceClass);
	fRdmaPubNotifier = IOService::addMatchingNotification(
		gIOPublishNotification,
		rdmaMatch,
		&RDMAEnabler::rdmaInterfacePublished,
		this);
	OSSafeReleaseNULL(rdmaMatch);

	OSDictionary *rdmaTermMatch = IOService::serviceMatching(kAppleThunderboltRDMAInterfaceClass);
	fRdmaTermNotifier = IOService::addMatchingNotification(
		gIOTerminatedNotification,
		rdmaTermMatch,
		&RDMAEnabler::rdmaInterfaceTerminated,
		this);
	OSSafeReleaseNULL(rdmaTermMatch);

	LOG("watching for %s and %s", kIOThunderboltPortClass, kAppleThunderboltRDMAInterfaceClass);
	registerService();
	return true;
}

void
RDMAEnabler::stop(IOService *provider)
{
	if (fPortNotifier) {
		fPortNotifier->remove();
		fPortNotifier = nullptr;
	}
	if (fRdmaPubNotifier) {
		fRdmaPubNotifier->remove();
		fRdmaPubNotifier = nullptr;
	}
	if (fRdmaTermNotifier) {
		fRdmaTermNotifier->remove();
		fRdmaTermNotifier = nullptr;
	}
	if (gHookLock) {
		for (uint32_t i = 0; i < kMaxHookedDevs; i++) {
			if (gDevs[i].iface) {
				unhookInterface(gDevs[i].iface);
			}
		}
		IOLockFree(gHookLock);
		gHookLock = nullptr;
	}
	super::stop(provider);
}

extern "C" {
#include <mach/mach_types.h>

extern kern_return_t _start(kmod_info_t *ki, void *data);
extern kern_return_t _stop(kmod_info_t *ki, void *data);

__attribute__((visibility("default")))
KMOD_EXPLICIT_DECL(li.zhaofeng.RDMAEnabler, "1.0", _start, _stop)

__private_extern__ kmod_start_func_t *_realmain = 0;
__private_extern__ kmod_stop_func_t *_antimain = 0;
__private_extern__ int _kext_apple_cc = __APPLE_CC__;
}
