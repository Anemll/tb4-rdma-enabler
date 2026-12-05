# RDMA Enabler for Thunderbolt 4 Macs

> [!NOTE]
> **This is a fork of [zhaofengli/tb4-rdma-enabler](https://github.com/zhaofengli/tb4-rdma-enabler) by
> [Zhaofeng Li](https://github.com/zhaofengli).** The kext (`RDMAEnabler.cpp`), the method, the original guide and the
> [Explanation](#explanation) below are his work. The kext keeps its bundle ID, `li.zhaofeng.RDMAEnabler`.
>
> This fork adds:
> - [`rdma-setup.sh`](#quick-install-rdma-setupsh), a one-shot installer: it fetches the KDK, extracts the Apple RDMA
>   kexts, builds the AuxKC, and can verify and uninstall;
> - corrected recoveryOS steps (Startup Security Utility has no Permissive option on Apple silicon), suggested minimal
>   SIP changes (`--without kext`, plus `--without fs` for GPU access to the ANE's weights), and notes for macOS 27.3
>   and for macOS updates;
> - [notes on Apple's RDMA verbs](#notes-for-rdma-programmers) found while writing code against it;
> - [Neural Engine benchmarks over RDMA](#benchmarks-ane-tensor-parallel-over-rdma) in `bench/`, including a
>   tensor-parallel (TP=2) MLP split across two Macs.

Apple only officially supports [RDMA over Thunderbolt 5](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt), which is available on some Pro/Max/Ultra variants of Apple silicon. The functionality is physically present on the Thunderbolt 4 controller but is intentionally disabled in AppleThunderboltRDMA.kext. This repo explains how to enable RDMA on those Macs at 40Gbps.

Tested on macOS 27.2 (upstream). This fork was tested on **two M6 Mac minis** (Mac18,5) and an **M1 Max MacBook Pro**
(MacBookPro18,2), joined by Thunderbolt 4 cables, on several macOS builds. M1-family Macs need the single-SID support
in RDMAEnabler. The Neural Engine hangs seen during testing turned out to be an Apple bug in bonded-only Core AI
models, not the RDMA kexts. See [Tested configurations](#tested-configurations) and
[ane-bonded-guard](https://github.com/Anemll/ane-bonded-guard) before relying on the ANE.

> [!WARNING]
> This is unsupported and will weaken the security of your system! **For research purposes only.** The
> benchmarks in `bench/` also use private, undocumented Apple interfaces that can change or break with any macOS update.

## Prerequisites

```console
# Kext signing must be disabled
$ csrutil status | grep "Kext"
	Kext Signing: disabled

# Security mode must be Permissive and AuxKC must be enabled
$ sudo bputil -d | grep "smb[012]"
Security Mode:               Permissive (smb0 && smb1): 1
3rd Party Kexts Status:      Enabled    (smb2): 1

# RDMA must be enabled (normally has no effect on TB4 Macs)
$ rdma_ctl status
enabled

# ... and yes, please get Xcode
$ xcode-select -p
/Applications/Xcode.app/Contents/Developer
```

If not, the following needs to be done in recoveryOS, in this order:

1. **Enter recoveryOS.** Power off the Mac, then press and **hold** the power button until "Options" appears, and
   click Continue. A double press starts fallback recoveryOS instead, where `csrutil` cannot make these changes.
2. **Utilities > Startup Security Utility.** Select the startup disk, then Security Policy:
    - choose **Reduced Security**;
    - check **"Allow user management of kernel extensions from identified developers"**.

   On Apple silicon this utility only offers Full and Reduced. Permissive is set by the next step.
3. **Utilities > Terminal:** turn off only the parts of SIP you need (see the table below):
   ```bash
   csrutil enable --without kext                # RDMA only
   csrutil enable --without kext --without fs   # RDMA + GPU access to the ANE's weights (this fork's setup)
   ```
   Changing SIP this way is also what switches the security mode to **Permissive**. `csrutil` warns that this is an
   unsupported configuration, which is expected.
4. **Utilities > Terminal:** `rdma_ctl enable`.
5. **Restart without reopening Startup Security Utility.** Changing the policy there afterwards can undo step 3.

Suggested minimal SIP changes. Everything not listed stays on, including the sealed system volume.

| Command (recoveryOS Terminal) | Turns off | Use it for |
|---|---|---|
| `csrutil enable --without kext` | kext signing | RDMAEnabler and the ad-hoc-signed Apple RDMA kexts. This is the minimum. |
| `csrutil enable --without kext --without fs` | kext signing, filesystem protections | The above, plus GPU access to the ANE's weights. aned keeps the compiled ANE programs and their weights in `/Library/Caches/com.apple.aned`, which is protected by `com.apple.rootless` and the `datavault` flag. `--without fs` lifts both. The folder is owned by root, so you may still need `sudo`. |
| `csrutil disable` | all of SIP | Not needed. |

Both Macs in this fork run the second line. Their `csrutil status` shows `Kext Signing`, `Filesystem Protections` and
`Kernel Integrity Protections` disabled, and everything else enabled.

## Quick install (`rdma-setup.sh`)

After the recoveryOS steps above:

```bash
sudo ./rdma-setup.sh install                   # downloads the KDK for this build if needed (~1.2 GB)
sudo ./rdma-setup.sh install --kdk-dmg PATH    # ... or use a KDK .dmg you already downloaded
```

Then click **Allow** in System Settings > Privacy & Security > Security (there is no time limit) and reboot. Check
the result with:

```bash
./rdma-setup.sh verify
sudo ./rdma-setup.sh uninstall                 # removes all three kexts and rebuilds the AuxKC
```

What `install` does:

- **Preflight.** Checks the security mode, kext policy and SIP. If anything is missing, it prints only the
  recoveryOS steps still needed and changes nothing.
- **RDMAEnabler.** Builds it and installs it in `/Library/Extensions`.
- **AppleThunderboltRDMA and IORDMAFamily.** Skipped if the boot kernelcache already has them. Otherwise it
  downloads the KDK for the running build from [dortania/KdkSupportPkg](https://github.com/dortania/KdkSupportPkg),
  checks its SHA-256 and that the package is signed by Apple, extracts the two kexts, marks them `Auxiliary` and
  ad-hoc signs them. This is step 2 of the guide below. It records which build the kexts came from, so after a macOS
  update it extracts them again.
- **AuxKC.** Queues the auxiliary kernel collection with `kmutil load`, which leaves the approval waiting in System
  Settings. `kmutil rebuild` waits only 60 seconds and is easy to miss.

`verify` lists:
- the kexts in the booted auxiliary collection (all three should be there);
- the loaded RDMA kexts;
- this boot's RDMAEnabler log;
- the Thunderbolt ports' "Supported Link Speed" (12 = TB4 only, 14 = patched);
- the RDMA devices.

## Guide

### 1. Build and install RDMAEnabler

```bash
make install

# ... or if you prefer doing this manually
make
sudo cp -R ./build/RDMAEnabler.kext /Library/Extensions/
sudo chown -R root:wheel /Library/Extensions/RDMAEnabler.kext

kmutil print-diagnostics -p /Library/Extensions/RDMAEnabler.kext
```

`Bad code signature` is okay (reminder that you have to disable kext signing), but if you see the following, follow the next step:

```
Error: Unable to resolve dependencies: 'li.zhaofeng.RDMAEnabler' names a dependency on 'com.apple.iokit.IORDMAFamily', which was not found.
```

### 2. (Certain Macs Only) Install AppleThunderboltRDMA and IORDMAFamily

Some TB4 Macs (e.g., M4 Mac mini, and the M6 Mac18,5 used for this fork) don't ship AppleThunderboltRDMA or IORDMAFamily in the kernelcache, so you will need to pull them from a KDK:

```bash
# Check whether AppleThunderboltRDMA or IORDMAFamily are in the BootKC
# If so, skip the rest of this
kmutil showloaded --collection boot | grep -i rdma

# Get the corresponding KDK for your build:
# - https://github.com/dortania/KdkSupportPkg/releases
# - https://developer.apple.com/download/all/?q=Kernel%20Debug%20Kit
cd /Library/Developer/KDKs/KDK_27.2_26B5091g.kdk/System/Library/Extensions

sudo cp -R AppleThunderboltRDMA.kext IORDMAFamily.kext /Library/Extensions/

# com.apple. kexts have to opt into being included in the AuxKC
sudo plutil -replace OSBundleRequired -string Auxiliary /Library/Extensions/AppleThunderboltRDMA.kext/Contents/Info.plist
sudo plutil -replace OSBundleRequired -string Auxiliary /Library/Extensions/IORDMAFamily.kext/Contents/Info.plist

sudo codesign -f -s - /Library/Extensions/AppleThunderboltRDMA.kext /Library/Extensions/IORDMAFamily.kext
```

The KDK must match the running build exactly (`sw_vers -buildVersion`). Kexts from another build go stale.

### 3. Rebuild AuxKC and reboot

Note that if you skipped step 2, only `li.zhaofeng.RDMAEnabler` will be listed.

```console
$ sudo kmutil rebuild
Checking the auxiliary kernel collection...
Attempting to add the following extensions (3):
[+] com.apple.driver.AppleThunderboltRDMA	0.0.1	/Library/Extensions/AppleThunderboltRDMA.kext
[+] li.zhaofeng.RDMAEnabler	1.0	/Library/Extensions/RDMAEnabler.kext
[+] com.apple.iokit.IORDMAFamily	1.0	/Library/Extensions/IORDMAFamily.kext
Requesting user approval (times out in 60 seconds)...
A system reboot is required for the operation to take effect
```

`kmutil rebuild` gives you 60 seconds to approve. If it times out, use this instead. It leaves an **Allow** waiting
in System Settings > Privacy & Security with no time limit ("not approved to load" is the expected output):

```bash
sudo kmutil load -p /Library/Extensions/RDMAEnabler.kext -r /Library/Extensions
```

On recent macOS the booted AuxKC lives in Preboot, so `/Library/KernelCollections/AuxiliaryKernelExtensions.kc` may
not exist. `kmutil inspect` shows the collection that actually booted.

### 4. Verify

> [!NOTE]
> The first time two Macs are cabled together, macOS shows a popup asking whether to allow the connected device.
> Click **Allow**; the connection needs this authorization. Check both Macs for the popup. On Mac laptops,
> System Settings › Privacy & Security › "Allow accessories to connect" controls when macOS asks.

Connect a Thunderbolt 5 cable between two Macs (a Thunderbolt 4 cable works too). `ibv_devinfo -v` will report the unconnected ports as having `8X` and `10.0 Gbps`, but the connected ones will correctly report 40Gbps:

```console
$ ibv_devinfo -v | grep -E "hca_id|state|active_width|active_speed"
hca_id:    rdma_en2
                        state:                     PORT_DOWN (1)
                        active_width:              8X (4)
                        active_speed:              10.0 Gbps (4)
hca_id:    rdma_en3
                        state:                     PORT_DOWN (1)
                        active_width:              8X (4)
                        active_speed:              10.0 Gbps (4)
hca_id:    rdma_en4
                        state:                     PORT_ACTIVE (4)
                        active_width:              4X (2)
                        active_speed:              10.0 Gbps (4)
```

On the other Mac, find the corresponding port and start a `ibv_uc_pingpong` server (macOS sets up a Thunderbolt bridge by default):

```console
$ ibv_devinfo -v | grep -E "hca_id|state|active_width|active_speed"
[...]
hca_id: rdma_en9
                        state:                  PORT_ACTIVE (4)
                        active_width:           4X (2)
                        active_speed:           10.0 Gbps (4)
[...]

$ ifconfig bridge0 | grep inet6
        inet6 fe80::8ad:a6c6:6857:65f6%bridge0 prefixlen 64 secured scopeid 0x11

# Latency
$ ibv_uc_pingpong -d rdma_en9 --size=128 --iters=1000000
  local address:  LID 0x0002, QPN 0x000910, PSN 0xc01924, GID ::
  
# Throughput
$ ibv_uc_pingpong -d rdma_en4 --size=4190208 --iters=512 --rx-depth=1
```

On the TB4 Mac, connect with the same parameters (`--size`, `--iters`, `--rx-depth`):

```console
# Latency
$ ibv_uc_pingpong -d rdma_en4 'fe80::8ad:a6c6:6857:65f6%bridge0' --size=128 --iters=1000000
  local address:  LID 0x0004, QPN 0x000930, PSN 0xc57b11, GID ::
  remote address: LID 0x0002, QPN 0x000910, PSN 0xc01924, GID ::
256000000 bytes in 5.97 seconds = 342.97 Mbit/sec
1000000 iters in 5.97 seconds = 5.97 usec/iter

# Throughput
$ ibv_uc_pingpong -d rdma_en4 'fe80::8ad:a6c6:6857:65f6%bridge0' --size=4190208 --iters=512 --rx-depth=1
  local address:  LID 0x0004, QPN 0x000930, PSN 0xc8013d, GID ::
  remote address: LID 0x0002, QPN 0x000910, PSN 0x804b16, GID ::
4290772992 bytes in 0.92 seconds = 37403.20 Mbit/sec
512 iters in 0.92 seconds = 1792.45 usec/iter
```

For reference, here's what an officially supported configuration gets over Thunderbolt 5. I got the following between an M4 Pro MacBook Pro (client) and an M5 Max Mac Studio (server):

```console
# For comparison only: The following are TB5 numbers!

$ ibv_uc_pingpong -d rdma_en1 'fe80::8ad:a6c6:6857:65f6%bridge0' --size=128 --iters=1000000
  local address:  LID 0x0001, QPN 0x000900, PSN 0xc0c475, GID ::
  remote address: LID 0x0002, QPN 0x000910, PSN 0x2fc97f, GID ::
256000000 bytes in 6.50 seconds = 315.00 Mbit/sec
1000000 iters in 6.50 seconds = 6.50 usec/iter

$ ibv_uc_pingpong -d rdma_en1 'fe80::8ad:a6c6:6857:65f6%bridge0' --size=4190208 --iters=512 --rx-depth=1
  local address:  LID 0x0001, QPN 0x000900, PSN 0xd75347, GID ::
  remote address: LID 0x0002, QPN 0x000910, PSN 0xbf4855, GID ::
4290772992 bytes in 0.47 seconds = 72807.18 Mbit/sec
512 iters in 0.47 seconds = 920.83 usec/iter
```

**This fork's TB4 Macs (macOS 27.3 on the M6 Macs).** TB4 Macs need all three kexts. They used a static IPv4 address
on each Thunderbolt interface instead of the bridge. `PEER_IP` below is the other Mac's address on that link:

| Link | 128 B latency | 4 MB throughput (rx-depth 1) | 64 KB `--chk` |
|---|---|---|---|
| M6 Mac mini to M6 Mac mini | 5.41-5.93 µs | 37.3-37.4 Gbit/s | 28.1 Gbit/s, data OK |
| M6 Mac mini to M1 Max MacBook Pro | 6.50-6.58 µs | 37.3 Gbit/s | 27.9 Gbit/s, data OK |

```bash
ibv_uc_pingpong -d rdma_en2 --size=128 --iters=1000000                 # server
ibv_uc_pingpong -d rdma_en3 PEER_IP --size=128 --iters=1000000         # client
```

For the 64 KB check, use `--size=65536 --iters=2000 --rx-depth=32 --chk`: with more receives posted, their buffers
reach 4 MiB and the QP fails to move to RTR.

## After a macOS update

A macOS update rebuilds the auxiliary collection from the Apple kexts already staged in `/Library/Extensions`, which
are now from the old build, and leaves RDMAEnabler out. RDMA is then gone after the update even though the files are
still there. To restore it:

1. Get a KDK for the new build. `rdma-setup.sh` downloads it from dortania/KdkSupportPkg when one is published.
   Otherwise download it from developer.apple.com and pass `--kdk-dmg`.
2. Run `sudo ./rdma-setup.sh install`. It sees that the staged kexts are from another build and extracts new ones.
3. Click Allow, reboot, and run `./rdma-setup.sh verify`.

## Tested configurations

**Macs tested with this fork:**

| Mac | Model | Chip | Memory | Port | macOS builds | Notes |
|---|---|---|---|---|---|---|
| m6 | Mac mini (Mac18,5) | Apple M6: 12-core CPU, 12-core GPU, dual ANE | 32 GB | TB4 | 27.2 (26B123), 27.3 (26C5035r, 26C5047e) | All three kexts. |
| m6b | Mac mini (Mac18,5) | Apple M6: 12-core CPU, 12-core GPU, dual ANE | 24 GB | TB4 | 27.2.1 (26B131), 27.3 (26C5047e, 26C5056a) | All three kexts. |
| M1 Max | MacBook Pro 16-inch, 2021 (MacBookPro18,2) | Apple M1 Max: 10-core CPU, 32-core GPU | 64 GB | TB4 | 27.2.1 (26B131) | RDMAEnabler with single-SID support (below). |

Other TB4 Macs are untested.

**M1-family Macs (single-SID Thunderbolt DART).** Their Thunderbolt DMA translation has a single stream ID and a 32-bit
address space (the acio node's `iommu-parent` is 4 bytes, against 96 on M6). RDMAEnabler detects this and hooks the
RDMA verbs there; on M6 it leaves the stock ops alone. A second QP brought up at the same time on the same port
panicked in IODART on the M1 Max, so on these Macs RDMAEnabler refuses it with `EBUSY`: one active QP per
Thunderbolt port. `ibv_uc_pingpong` and `bench/tp2` use one QP at a time and work, including repeated connections.

**ANE and RDMA by build.** The "ANE" column is what was observed while the RDMA kexts were loaded. The cause turned
out to be unrelated to the kexts (see below).

| macOS | Build | Mac | RDMA | ANE observed with the RDMA kexts loaded |
|---|---|---|---|---|
| 27.2 | 26B123 | m6 | works (37.4 Gbit/s) | Fine at first. From the day after the install, bonded Core AI programs hung. Unloading RDMAEnabler seemed to clear it. |
| 27.3 | 26C5035r | m6 | kexts load | Hung again after reboots. Unloading RDMAEnabler no longer cleared it. |
| 27.2.1 | 26B131 | m6b | works | Every Core AI ANE call hung, also right after a fresh boot. CoreML and the private ANE API worked at the same time. |
| 27.3 | **26C5047e** | m6, m6b | works: 5.41 µs at 128 B, 37.4 Gbit/s | Core AI, CoreML and the private ANE API all ran with all three kexts loaded and RDMA active, including every TP2 test (25-26 Nov 2026). |
| 27.3 | 26C5056a | m6b | works | CoreML (ANE and GPU) and Metal ran with RDMA active in the three-Mac tests (5 Dec 2026). |
| 27.2.1 | 26B131 | M1 Max | works (single-SID RDMAEnabler): 6.5 µs at 128 B, 37.3 Gbit/s | CoreML on its ANE and Metal on its GPU ran in the three-Mac tests (5 Dec 2026). |

Use 26C5047e or later for RDMA. After every macOS update, run `./rdma-setup.sh verify` (an update can rebuild the
AuxKC from the old staged kexts) and run something on the ANE.

**The ANE hang is an Apple bug, not the RDMA kexts.**
[ane-bonded-guard](https://github.com/Anemll/ane-bonded-guard) later reproduced it on stock M6 Macs with Full
Security, SIP enabled, no AuxKC and `rdma_ctl` disabled, on 26C5047e and 26C5056a. Reported to Apple as
FB25845721.

What triggers it:
- A **bonded-only** compiled ANE model: Core AI with `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2`, which holds only the
  dual-ANE variant.
- The ANE load balancer (`AppleH16ANEInterface`, `H1xANELoadBalancer`) wanting a single-ANE variant, which such a model
  doesn't have. The kernel then retries every 5 ms for 100 s. Afterwards the request can stay stuck in the kernel until
  a reboot.
- It happens in these cases:
  - the first minutes after a boot (5 of 5 reboots);
  - every time at `TaskPriority.background` (QoS 9);
  - while another process holds one ANE at a higher QoS.

Models that carry both variants fall back to one ANE and don't hang. Those are the default `mode=0`, CoreML, and the
private API's default compile. That fits the table: on 26B131 only Core AI hung. The kext correlations above were
most likely coincidence with reboots and warm-up.

**Workaround:** run `python ane_bonded_guard.py` from ane-bonded-guard once per boot, before the first bonded-only
model.
- It warms up the load balancer with a small `mode=0` model, then checks a `mode=2` probe.
- Later runs in the same boot return in under 5 ms.
- On m6 (26C5047e, all three kexts loaded, 3 Dec 2026), the guard's first bonded-only call still spent about 0.6 s in
  "not able to select correct variant" retries. Then it ran bonded and nothing stayed stuck.

**Signs of the hang.** The call fails after 100 s with
`ANEProgramProcessRequestDirect() status=0xf statusType=0x9: Request cancelled`. The kernel logs a steady stream of
`schedule: not able to select correct variant for request` and `scheduling fast retry in 5 ms` (about 2,000 lines/s).
It may also log `waitForSynchronousCompletion: SyncRequest timed out after 100000 ms`. To check:

```bash
/usr/bin/log show --last 10m --predicate 'process == "kernel"' | grep -c "SyncRequest timed out"
# with nothing using the ANE: 0 = clean
/usr/bin/log show --last 30s --predicate 'process == "kernel"' | grep -c "scheduling fast retry"
```

The retry lines also appear in large numbers during runs that work. They mean a stuck request only if they keep
coming while no process is using the ANE. Only a reboot clears a stuck request.

## Notes for RDMA programmers

These are behaviours of Apple's `librdma` (unreliable-connected queue pairs) over the TB4 ports, found while writing
[`bench/tp2/tp2_mlp.c`](bench/tp2/tp2_mlp.c):

- **4 MiB receive limit.** `QP -> RTR` fails with `-12` (ENOMEM) once the posted receive buffers total 4 MiB or more.
  3.5 MiB works. `ibv_uc_pingpong`'s 4,190,208-byte test is just under the limit.
- **Exact-size receives.** A UC receive completes with `local length error` unless the message exactly fills the
  posted buffer. Use one QP per message size, with receives posted at exactly that size.
- **Path MTU.** 1024 (`ibv_uc_pingpong`'s default) was used. The port reports `active_mtu` 4096, which was not tested.
- **[JACCL](https://github.com/ml-explore/mlx)** (MLX's RDMA collectives, `libjaccl.dylib` in the MLX wheel) works over
  these ports. `all_sum` of a 10 KB fp16 vector (one token at hidden size 5120) takes about 12.5 µs.

## Benchmarks: ANE tensor parallel over RDMA

[`bench/tp2/TP2_RESULTS.md`](bench/tp2/TP2_RESULTS.md) splits one transformer MLP across the Neural Engines of two M6
Macs: each Mac runs half, and the halves are summed over RDMA. It also has a three-Mac run (M1 Max MacBook Pro and
both M6 Mac minis) on the GPUs through Metal, in fp16, int8 and MXFP4. Speedup is the full MLP on one Mac divided by
one TP2 step:

| MLP (one layer) | Weights | T=1 (decode) | T=64 |
|---|---|---|---|
| Llama-3-8B size, fp16 | 352 MB | 1.80x | 1.64x |
| Qwen3.8-27B size, fp16 | 535 MB | 1.87x | 2.27x |
| Qwen3.8-27B size, VQ3 (2x64 + pcs) | 100 MB | 1.56-1.58x | 1.78-1.79x |

The all-reduce of one token takes 12-26 µs, which is 1-5% of a step. The limit is the ANE's fixed per-call cost
(launch about 62 µs on one ANE, more if bonded across both). The same folder has the measurements behind that
decomposition, and `bench/ane_*.m` are the probes used for the private AppleNeuralEngine API.

## Explanation

AppleThunderboltRDMA effectively does the following check on the "Supported Link Speed" property and bails if the port does not support Gen4/80Gbps:

```c
#define SPEED_GEN2 (1 << 3)
#define SPEED_GEN3 (1 << 2)
#define SPEED_GEN4 (1 << 1)

#define kSupportedLinkSpeedKey "Supported Link Speed"

bool
isSupportedThunderboltSpeed(unsigned int speed)
{
	bool supported = isDarwinOSBootEnvironment() || ((speed & SPEED_GEN4) != 0);
	if (!supported) {
		os_log(OS_LOG_DEFAULT, "AppleThunderboltRDMA::isSupportedThunderboltSpeed(%d) - Thunderbolt controller does not support Thunderbolt 5, RDMA not supported. Exiting..\n", speed);
	}
	return supported;
}

bool AppleThunderboltRDMAPort::start(IOService *provider)
{
	// ...
	OSNumber *speed = OSDynamicCast(OSNumber, port->getProperty(kSupportedLinkSpeedKey));
	if (speed) {
		if (isSupportedThunderboltSpeed(speed->unsigned16BitValue())) {
			// ...
		}
		// ...
	}
	// ...
}
```

Instead of patching AppleThunderboltRDMA itself, I made a simple kext, RDMAEnabler, to set the "Supported Link Speed" property and re-trigger AppleThunderboltRDMA initialization.

## Credits

- **[Zhaofeng Li](https://github.com/zhaofengli):** RDMAEnabler, the method, and the original guide and explanation
  ([upstream](https://github.com/zhaofengli/tb4-rdma-enabler)).
- **[dortania/KdkSupportPkg](https://github.com/dortania/KdkSupportPkg):** the KDK mirror `rdma-setup.sh` downloads
  from.
- **[MLX](https://github.com/ml-explore/mlx) (JACCL)** and **[ANEMLL forge](https://github.com/Anemll/anemll-forge)**
  (the Core AI bridge and VQ formats): both used by `bench/tp2`.
- **[ane-bonded-guard](https://github.com/Anemll/ane-bonded-guard):** found the real cause of the ANE hang and
  provides the once-per-boot workaround.

## License

Research purposes only. The fork's own files are under the MIT License: `rdma-setup.sh`, everything in `bench/`, and
the fork's additions to this README. See [LICENSE](LICENSE). Upstream ships without a license file, so the upstream
files (`RDMAEnabler.cpp`, `Info.plist`, `Makefile` and the original README text) keep their author's copyright and
are not covered by it.
