#!/usr/bin/env bash
set -euo pipefail

jni_dir=$1
licenses=$2
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

# Termux's build uses Android EGL/GLES without a DRM render node.
virgl_pkg=pool/main/v/virglrenderer-bin/virglrenderer-bin_1.3.0-3_aarch64.deb
virgl_sha=d181b1f318fa23fa7826b476a6a11ca7892f345643f4de1df9b66f1f55face5b
epoxy_pkg=pool/main/libe/libepoxy/libepoxy_1.5.10-3_aarch64.deb
epoxy_sha=89cec877ca34febc20dd62eaa07e95871c3c005e006fcc9fc155e09b4f61449b

fetch() {
    local rel=$1 sha=$2 out=$3
    for base in https://packages-cf.termux.dev/apt/termux-main https://packages.termux.dev/apt/termux-main; do
        if curl -fsSL --retry 2 --retry-all-errors --connect-timeout 20 -o "$out" "$base/$rel"; then
            printf '%s  %s\n' "$sha" "$out" | sha256sum -c -
            return 0
        fi
    done
    return 1
}

fetch "$virgl_pkg" "$virgl_sha" "$scratch/virgl.deb"
fetch "$epoxy_pkg" "$epoxy_sha" "$scratch/epoxy.deb"
dpkg-deb -x "$scratch/virgl.deb" "$scratch"
dpkg-deb -x "$scratch/epoxy.deb" "$scratch"
prefix="$scratch/data/data/com.termux/files/usr"
server=libdroiddeck_tegra_vtest.so
renderer=libdroiddeck_tegra_virgl.so
epoxy=libdroiddeck_tegra_epoxy.so

# Keep this server and its dependencies separate from the Venus component in the APK.
install -m755 "$prefix/libexec/virglrenderer/virgl_test_server" "$scratch/$server"
install -m755 "$prefix/libexec/virglrenderer/libvirglrenderer.so" "$scratch/$renderer"
install -m755 "$prefix/lib/libepoxy.so" "$scratch/$epoxy"
patchelf --page-size 16384 --remove-rpath --replace-needed libvirglrenderer.so "$renderer" \
    "$scratch/$server"
patchelf --page-size 16384 --remove-rpath --set-soname "$renderer" \
    "$scratch/$renderer"
patchelf --page-size 16384 --remove-rpath --set-soname "$epoxy" "$scratch/$epoxy"
mkdir -p "$jni_dir" "$licenses"
install -m755 "$scratch/$server" "$scratch/$renderer" "$scratch/$epoxy" "$jni_dir/"
install -m644 "$prefix/share/doc/virglrenderer"/COPYING-* "$licenses/"