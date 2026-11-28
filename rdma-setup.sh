#!/bin/bash
# One-shot installer for RDMAEnabler on Thunderbolt 4 Macs.
# RDMAEnabler and the method are by Zhaofeng Li: https://github.com/zhaofengli/tb4-rdma-enabler
#
#   sudo ./rdma-setup.sh install [--kdk-dmg PATH]   build + install everything, build AuxKC
#   ./rdma-setup.sh verify                          after reboot: check that RDMA came up
#   sudo ./rdma-setup.sh uninstall                  remove the kexts and rebuild AuxKC
#
# The only step this cannot do is the one-time recoveryOS change (Apple requires
# physical presence); it checks for it first and tells you exactly what to click.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
LE=/Library/Extensions
APPLE_KEXTS=(IORDMAFamily AppleThunderboltRDMA)
AUXKC=/Library/KernelCollections/AuxiliaryKernelExtensions.kc
STAMP=/var/db/rdma-enabler/kdk-build   # macOS build the staged Apple kexts came from
BUILD="$(sw_vers -buildVersion)"
CACHE="${KDK_CACHE:-/var/tmp/rdma-enabler-kdk}"
KDK_URL="https://github.com/dortania/KdkSupportPkg/releases/download/$BUILD"

say()  { printf '\033[1m==> %s\033[0m\n' "$*"; }
die()  { printf '\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }
need_root() { [ "$(id -u)" -eq 0 ] || die "run with sudo: sudo $0 $*"; }

# pbzx (pkg Payload) -> raw cpio on stdout
PBZX_PY='
import lzma, struct, sys
out = sys.stdout.buffer
with open(sys.argv[1], "rb") as f:
    if f.read(4) != b"pbzx": sys.exit("not a pbzx stream")
    f.read(8)
    while True:
        hdr = f.read(16)
        if len(hdr) < 16: break
        _, n = struct.unpack(">QQ", hdr)
        c = f.read(n)
        out.write(lzma.decompress(c) if c[:6] == b"\xfd7zXZ\x00" else c)
'

preflight() {
	say "Preflight (macOS $(sw_vers -productVersion), build $BUILD)"
	xcrun --show-sdk-path >/dev/null 2>&1 || die "Xcode is required (xcode-select -p)"
	local bp policy=0 sip=0
	bp="$(bputil -d 2>/dev/null || true)"
	echo "$bp" | grep -q "Security Mode: *Permissive" || { policy=1; echo "    blocked: security mode is not Permissive"; }
	echo "$bp" | grep -q "3rd Party Kexts Status: *Enabled" || { policy=1; echo "    blocked: 3rd-party kexts are disabled"; }
	csrutil status | grep -qE "Kext Signing: disabled|status: disabled" || { sip=1; echo "    blocked: kext signing is enforced (SIP)"; }
	[ $((policy + sip)) -eq 0 ] && { echo "    security policy OK"; return; }
	recovery_help $policy $sip "$(rdma_off)"
}

# 1 if Apple's RDMA switch is off. Not a blocker for installing the kexts,
# but RDMA won't come up until it is turned on (recoveryOS only).
rdma_off() { [ "$(rdma_ctl status 2>/dev/null)" = enabled ] && echo 0 || echo 1; }

recovery_help() {
	local policy=$1 sip=$2 rdma=$3 n=2
	{
		echo
		echo "One-time recoveryOS setup needed (only the steps below):"
		echo "  1. Shut down. Press and HOLD the power button until \"Options\" appears, click Continue"
		echo "     (a double press starts fallback recoveryOS, where csrutil cannot make these changes)."
		if [ "$policy" = 1 ]; then
			echo "  $n. Utilities > Startup Security Utility > select the disk > Security Policy:"
			echo "       - Reduced Security (there is no Permissive option here; the csrutil step sets it)"
			echo "       - [x] Allow user management of kernel extensions from identified developers"
			n=$((n + 1))
		fi
		if [ "$policy" = 1 ] || [ "$sip" = 1 ] || [ "$rdma" = 1 ]; then
			echo "  $n. Utilities > Terminal:"
			if [ "$policy" = 1 ] || [ "$sip" = 1 ]; then
				echo "       csrutil enable --without kext    (this also switches the mode to Permissive)"
				echo "         add --without fs if the GPU needs to read the ANE's weights in /Library/Caches/com.apple.aned"
			fi
			[ "$rdma" = 1 ] && echo "       rdma_ctl enable"
			n=$((n + 1))
		fi
		echo "  $n. Restart without reopening Startup Security Utility (changing the policy there can undo csrutil),"
		echo "     then run again: sudo $0 install${KDK_DMG:+ --kdk-dmg $KDK_DMG}"
		echo "Nothing has been changed on this Mac."
	} >&2
	exit 1
}

have_apple_kexts() {
	# Already in the boot kernelcache, or staged in /Library/Extensions from the KDK
	# of *this* macOS build (kexts from an older build go stale after a macOS update).
	kmutil showloaded --collection boot 2>/dev/null | grep -q com.apple.iokit.IORDMAFamily && return 0
	[ -f "$LE/IORDMAFamily.kext/Contents/MacOS/IORDMAFamily" ] &&
	[ -f "$LE/AppleThunderboltRDMA.kext/Contents/MacOS/AppleThunderboltRDMA" ] || return 1
	local staged; staged="$(cat "$STAMP" 2>/dev/null || echo unknown)"
	[ "$staged" = "$BUILD" ] && return 0
	echo "    staged kexts are from build $staged, this Mac runs $BUILD: re-extracting"
	return 1
}

fetch_kdk_dmg() {
	# Prints the path of a KDK dmg matching this build, downloading it if necessary.
	local dmg="$CACHE/Kernel_Debug_Kit_${BUILD}.dmg"
	if [ -n "${KDK_DMG:-}" ]; then dmg="$KDK_DMG"; [ -f "$dmg" ] || die "no such file: $dmg"; fi
	mkdir -p "$CACHE"
	if [ ! -f "$dmg" ]; then
		local name
		name="$(curl -fsSL "https://api.github.com/repos/dortania/KdkSupportPkg/releases/tags/$BUILD" |
			python3 -I -c 'import json,sys; print(next(a["name"] for a in json.load(sys.stdin)["assets"] if a["name"].endswith(".dmg")))')" ||
			die "no KDK for build $BUILD on dortania/KdkSupportPkg; download it from developer.apple.com and pass --kdk-dmg"
		say "Downloading $name (~1.2 GB) to $CACHE" >&2
		curl -fL --progress-bar -C - -o "$dmg.part" "$KDK_URL/$name" >&2
		mv "$dmg.part" "$dmg"
	fi
	if [ -z "${KDK_DMG:-}" ]; then
		local want got
		want="$(curl -fsSL "$KDK_URL/SHA256SUM" | awk '{print $1}')"
		got="$(shasum -a 256 "$dmg" | awk '{print $1}')"
		[ "$want" = "$got" ] || { rm -f "$dmg"; die "KDK checksum mismatch (deleted); rerun to re-download"; }
		echo "    checksum OK" >&2
	fi
	echo "$dmg"
}

install_apple_kexts() {
	if have_apple_kexts; then say "AppleThunderboltRDMA/IORDMAFamily already available"; return; fi
	say "Extracting AppleThunderboltRDMA + IORDMAFamily from the KDK"
	local dmg work mnt pkg
	dmg="$(fetch_kdk_dmg)"
	work="$(mktemp -d "$CACHE/work.XXXX")"; mnt="$work/mnt"; mkdir "$mnt"
	# RETURN traps outlive the function in bash, so the trap clears itself.
	trap 'hdiutil detach "$mnt" -quiet 2>/dev/null || true; rm -rf "$work"; trap - RETURN' RETURN
	hdiutil attach -readonly -nobrowse -mountpoint "$mnt" "$dmg" >/dev/null
	pkg="$(ls "$mnt"/*.pkg | head -1)"
	pkgutil --check-signature "$pkg" | grep -q "signed Apple Software" || die "KDK package is not signed by Apple"
	pkgutil --expand "$pkg" "$work/x"
	( cd "$work" && python3 -I -c "$PBZX_PY" "$work/x/KDK.pkg/Payload" |
		cpio -idm --quiet './System/Library/Extensions/IORDMAFamily.kext*' './System/Library/Extensions/AppleThunderboltRDMA.kext*' )
	for k in "${APPLE_KEXTS[@]}"; do
		local src="$work/System/Library/Extensions/$k.kext"
		[ -f "$src/Contents/MacOS/$k" ] || die "$k.kext not found in KDK"
		rm -rf "$LE/$k.kext"
		cp -R "$src" "$LE/"
		plutil -replace OSBundleRequired -string Auxiliary "$LE/$k.kext/Contents/Info.plist"
		chown -R root:wheel "$LE/$k.kext"; chmod -R go-w "$LE/$k.kext"
		codesign -f -s - "$LE/$k.kext" 2>/dev/null
		echo "    installed $k.kext"
	done
	mkdir -p "$(dirname "$STAMP")"; echo "$BUILD" > "$STAMP"
}

install_enabler() {
	say "Building and installing RDMAEnabler.kext"
	sudo -u "${SUDO_USER:-$(stat -f %Su "$HERE")}" make -C "$HERE" >/dev/null
	rm -rf "$LE/RDMAEnabler.kext"
	cp -R "$HERE/build/RDMAEnabler.kext" "$LE/"
	chown -R root:wheel "$LE/RDMAEnabler.kext"; chmod -R go-w "$LE/RDMAEnabler.kext"
}

# The booted AuxKC lives in Preboot; the copy at $AUXKC is often missing (e.g. after an OS update).
have_auxkc() { [ -f "$AUXKC" ] || kmutil inspect 2>/dev/null | grep -q "^auxiliary kext collection"; }

build_auxkc() {
	say "Building the auxiliary kernel collection"
	# 'load' works with or without an existing AuxKC and leaves an approval pending in System Settings
	# with no time limit ("not approved to load" is the expected result). 'rebuild' instead waits only
	# 60 s for approval and is easy to miss.
	kmutil load -p "$LE/RDMAEnabler.kext" -r "$LE" || true
	cat <<EOF

$(printf '\033[1m%s\033[0m' "Almost done:")
  1. System Settings > Privacy & Security > Security: click "Allow" for the blocked system
     software (reopen the pane if it isn't shown). No time limit.
  2. Reboot (macOS asks for it after you allow).
  3. Run: $0 verify   (the booted auxiliary collection must list all three kexts)
EOF
	if [ "$(rdma_off)" = 1 ]; then
		cat <<EOF

Note: RDMA over Thunderbolt is switched off, so the kexts will load but no RDMA
device will come up. To turn it on: recoveryOS > Utilities > Terminal: rdma_ctl enable
EOF
	fi
}

cmd_install() {
	need_root install
	[ -n "${KDK_DMG:-}" ] && KDK_DMG="$(cd "$(dirname "$KDK_DMG")" && pwd)/$(basename "$KDK_DMG")"
	preflight
	install_enabler
	install_apple_kexts
	build_auxkc
}

cmd_uninstall() {
	need_root uninstall
	say "Removing kexts"
	for k in RDMAEnabler "${APPLE_KEXTS[@]}"; do
		[ -d "$LE/$k.kext" ] && rm -rf "$LE/$k.kext" && echo "    removed $k.kext"
	done
	rm -f "$STAMP"
	have_auxkc && kmutil rebuild || true
	echo "Reboot to finish."
}

cmd_verify() {
	say "Booted auxiliary collection (should list all three kexts)"
	kmutil inspect 2>/dev/null | sed -n '/^auxiliary kext collection/,/^$/p' | grep -iE "rdma" || echo "    no RDMA kexts in the booted AuxKC"
	say "Loaded kexts"
	kmutil showloaded 2>/dev/null | grep -iE "rdma" || echo "    none loaded (did you approve + reboot?)"
	say "RDMAEnabler log (this boot)"
	local boot; boot="$(sysctl -n kern.boottime | sed -E 's/^\{ sec = ([0-9]+),.*/\1/')"
	log show --style compact --start "$(date -r "$boot" '+%Y-%m-%d %H:%M:%S')" \
		--predicate 'process == "kernel" AND (eventMessage CONTAINS "RDMAEnabler:" OR eventMessage CONTAINS "isSupportedThunderboltSpeed")' 2>/dev/null |
		grep -v "^Timestamp" | tail -15 || echo "    no RDMAEnabler messages this boot (not loaded, or unloaded early)"
	say "Thunderbolt port speeds (12 = TB4 only, 14 = patched)"
	ioreg -r -c IOThunderboltPort -l 2>/dev/null | grep '"Supported Link Speed"' | sort | uniq -c || true
	say "RDMA devices"
	ibv_devinfo -v 2>&1 | grep -E "hca_id|state|active_width|active_speed|No IB" || true
}

case "${1:-}" in
	install)
		shift
		while [ $# -gt 0 ]; do
			case "$1" in --kdk-dmg) KDK_DMG="$2"; shift 2 ;; *) die "unknown option $1" ;; esac
		done
		cmd_install ;;
	verify)    cmd_verify ;;
	uninstall) cmd_uninstall ;;
	*) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 1 ;;
esac
