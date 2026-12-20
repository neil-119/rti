#!/usr/bin/env bash
set -euo pipefail

DISTRO="${DISTRO:?DISTRO env var is required}"
VERSION="${VERSION:-0.1.0}"
OUT_DIR="${OUT_DIR:-/workspace/dist}"
MANIFEST="/workspace/runner/src-tauri/Cargo.toml"

export CARGO_TARGET_DIR="/tmp/rti-target"
export DEBIAN_FRONTEND=noninteractive

# Sanitize versions for deb and rpm packaging
RAW_VER="${VERSION#v}"
if [[ "$RAW_VER" =~ ^[0-9] ]]; then
  DEB_VERSION="$RAW_VER"
  RPM_VERSION="${RAW_VER//-/\~}"
else
  DEB_VERSION="0.1.0"
  RPM_VERSION="0.1.0"
fi

mkdir -p "$OUT_DIR"

install_rust() {
  if ! command -v cargo >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
  fi
  export PATH="${HOME}/.cargo/bin:${PATH}"
}

write_desktop_entry() {
  local dest="$1"
  mkdir -p "$(dirname "$dest")"
  cat > "$dest" <<'EOF'
[Desktop Entry]
Name=RTI Runner
Comment=Real-Time Imagination local GPU runner
Exec=/usr/bin/rti-runner-desktop
Terminal=false
Type=Application
Categories=AudioVideo;Graphics;
EOF
}

package_tar_gz() {
  local bin_src="$1"
  local bin_name="$2"
  local archive_path="$3"
  local stage
  stage="$(mktemp -d)"
  cp "$bin_src" "$stage/$bin_name"
  chmod 0755 "$stage/$bin_name"
  if [[ -f /workspace/LICENSE ]]; then
    cp /workspace/LICENSE "$stage/LICENSE"
  fi
  tar -czf "$archive_path" -C "$stage" .
  rm -rf "$stage"
}

package_deb() {
  local pkg_name="$1"
  local arch="$2"
  local bin_src="$3"
  local bin_name="$4"
  local desc="$5"
  local depends="$6"
  local recommends="$7"
  local include_desktop="${8:-false}"
  local out_file="$9"

  local stage
  stage="$(mktemp -d)"
  mkdir -p "$stage/DEBIAN" "$stage/usr/bin"
  chmod 0755 "$stage/DEBIAN"
  cp "$bin_src" "$stage/usr/bin/$bin_name"
  chmod 0755 "$stage/usr/bin/$bin_name"

  if [[ "$include_desktop" == "true" ]]; then
    write_desktop_entry "$stage/usr/share/applications/rti-runner.desktop"
  fi

  {
    echo "Package: $pkg_name"
    echo "Version: $DEB_VERSION"
    echo "Section: video"
    echo "Priority: optional"
    echo "Architecture: $arch"
    echo "Maintainer: RTI <https://github.com/neil-119/rti>"
    if [[ -n "$depends" ]]; then
      echo "Depends: $depends"
    fi
    if [[ -n "$recommends" ]]; then
      echo "Recommends: $recommends"
    fi
    echo "Description: $desc"
  } > "$stage/DEBIAN/control"

  dpkg-deb --root-owner-group --build "$stage" "$out_file"
  rm -rf "$stage"
}

package_rpm() {
  local pkg_name="$1"
  local arch="$2"
  local dist_tag="$3"
  local bin_src="$4"
  local bin_name="$5"
  local summary="$6"
  local requires="$7"
  local include_desktop="${8:-false}"

  local topdir
  topdir="$(mktemp -d)"
  mkdir -p "$topdir"/{BUILD,RPMS,SOURCES,SPECS,SRPMS}

  cp "$bin_src" "$topdir/SOURCES/$bin_name"
  if [[ "$include_desktop" == "true" ]]; then
    write_desktop_entry "$topdir/SOURCES/rti-runner.desktop"
  fi

  local spec="$topdir/SPECS/${pkg_name}.spec"
  {
    echo "%global debug_package %{nil}"
    echo "%define _build_id_links none"
    echo "Name: $pkg_name"
    echo "Version: $RPM_VERSION"
    echo "Release: 1.${dist_tag}"
    echo "Summary: $summary"
    echo "License: MIT"
    echo "URL: https://github.com/neil-119/rti"
    echo "Source0: $bin_name"
    if [[ "$include_desktop" == "true" ]]; then
      echo "Source1: rti-runner.desktop"
    fi
    if [[ -n "$requires" ]]; then
      echo "Requires: $requires"
    fi
    echo ""
    echo "%description"
    echo "$summary"
    echo ""
    echo "%install"
    echo "mkdir -p %{buildroot}/usr/bin"
    echo "install -m 0755 %{SOURCE0} %{buildroot}/usr/bin/$bin_name"
    if [[ "$include_desktop" == "true" ]]; then
      echo "mkdir -p %{buildroot}/usr/share/applications"
      echo "install -m 0644 %{SOURCE1} %{buildroot}/usr/share/applications/rti-runner.desktop"
    fi
    echo ""
    echo "%files"
    echo "/usr/bin/$bin_name"
    if [[ "$include_desktop" == "true" ]]; then
      echo "/usr/share/applications/rti-runner.desktop"
    fi
  } > "$spec"

  rpmbuild -bb --target "$arch" --define "_topdir $topdir" "$spec"
  cp "$topdir/RPMS/$arch/"*.rpm "$OUT_DIR/"
  rm -rf "$topdir"
}

case "$DISTRO" in
  ubuntu-24.04)
    apt-get update
    apt-get install -y --no-install-recommends \
      build-essential curl ca-certificates pkg-config dpkg-dev tar gzip \
      libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev libssl-dev
    install_rust

    # Headless CLI
    cargo build --release --locked --manifest-path "$MANIFEST" --no-default-features --bin rti-runner
    BIN_CLI="$CARGO_TARGET_DIR/release/rti-runner"
    cp "$BIN_CLI" /tmp/rti-runner-cli
    strip /tmp/rti-runner-cli || true
    package_tar_gz /tmp/rti-runner-cli rti-runner "$OUT_DIR/rti-runner-ubuntu-24.04-amd64-cli.tar.gz"
    package_deb rti-runner amd64 /tmp/rti-runner-cli rti-runner \
      "RTI headless CLI runner (portable CPU)" "" "ffmpeg, ca-certificates" false \
      "$OUT_DIR/rti-runner_${DEB_VERSION}_ubuntu24.04_amd64.deb"

    # Desktop GUI
    cargo build --release --locked --manifest-path "$MANIFEST" --no-default-features --features desktop --bin rti-runner
    BIN_DESK="$CARGO_TARGET_DIR/release/rti-runner"
    cp "$BIN_DESK" /tmp/rti-runner-desktop
    strip /tmp/rti-runner-desktop || true
    package_tar_gz /tmp/rti-runner-desktop rti-runner-desktop "$OUT_DIR/rti-runner-ubuntu-24.04-amd64-desktop.tar.gz"
    package_deb rti-runner-desktop amd64 /tmp/rti-runner-desktop rti-runner-desktop \
      "RTI desktop GUI runner" "libwebkit2gtk-4.1-0, libgtk-3-0" "ffmpeg, ca-certificates" true \
      "$OUT_DIR/rti-runner-desktop_${DEB_VERSION}_ubuntu24.04_amd64.deb"
    ;;

  debian-12)
    apt-get update
    apt-get install -y --no-install-recommends \
      build-essential curl ca-certificates pkg-config dpkg-dev tar gzip
    install_rust

    cargo build --release --locked --manifest-path "$MANIFEST" --no-default-features --bin rti-runner
    BIN_CLI="$CARGO_TARGET_DIR/release/rti-runner"
    cp "$BIN_CLI" /tmp/rti-runner-cli
    strip /tmp/rti-runner-cli || true
    package_tar_gz /tmp/rti-runner-cli rti-runner "$OUT_DIR/rti-runner-debian-12-amd64-cli.tar.gz"
    package_deb rti-runner amd64 /tmp/rti-runner-cli rti-runner \
      "RTI headless CLI runner (portable CPU)" "" "ffmpeg, ca-certificates" false \
      "$OUT_DIR/rti-runner_${DEB_VERSION}_debian12_amd64.deb"
    ;;

  debian-12-arm64)
    apt-get update
    apt-get install -y --no-install-recommends \
      build-essential curl ca-certificates pkg-config dpkg-dev tar gzip \
      gcc-aarch64-linux-gnu g++-aarch64-linux-gnu libc6-dev-arm64-cross binutils-aarch64-linux-gnu
    install_rust
    rustup target add aarch64-unknown-linux-gnu

    export CC_aarch64_unknown_linux_gnu="aarch64-linux-gnu-gcc"
    export CXX_aarch64_unknown_linux_gnu="aarch64-linux-gnu-g++"
    export AR_aarch64_unknown_linux_gnu="aarch64-linux-gnu-ar"
    export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="aarch64-linux-gnu-gcc"
    export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C target-feature=+fp16"

    cargo build --release --locked --manifest-path "$MANIFEST" \
      --target aarch64-unknown-linux-gnu --no-default-features --bin rti-runner
    BIN_CLI="$CARGO_TARGET_DIR/aarch64-unknown-linux-gnu/release/rti-runner"
    cp "$BIN_CLI" /tmp/rti-runner-cli
    aarch64-linux-gnu-strip /tmp/rti-runner-cli || true
    package_tar_gz /tmp/rti-runner-cli rti-runner "$OUT_DIR/rti-runner-debian-12-arm64-cli.tar.gz"
    package_deb rti-runner arm64 /tmp/rti-runner-cli rti-runner \
      "RTI headless CLI runner (portable CPU, arm64)" "" "ffmpeg, ca-certificates" false \
      "$OUT_DIR/rti-runner_${DEB_VERSION}_debian12_arm64.deb"
    ;;

  fedora-41)
    dnf install -y --setopt=install_weak_deps=False \
      gcc gcc-c++ make curl ca-certificates pkg-config rpm-build tar gzip \
      webkit2gtk4.1-devel gtk3-devel libappindicator-gtk3-devel librsvg2-devel openssl-devel
    install_rust

    # Headless CLI
    cargo build --release --locked --manifest-path "$MANIFEST" --no-default-features --bin rti-runner
    BIN_CLI="$CARGO_TARGET_DIR/release/rti-runner"
    cp "$BIN_CLI" /tmp/rti-runner-cli
    strip /tmp/rti-runner-cli || true
    package_tar_gz /tmp/rti-runner-cli rti-runner "$OUT_DIR/rti-runner-fedora-41-x86_64-cli.tar.gz"
    package_rpm rti-runner x86_64 fc41 /tmp/rti-runner-cli rti-runner \
      "RTI headless CLI runner (portable CPU)" "" false

    # Desktop GUI
    cargo build --release --locked --manifest-path "$MANIFEST" --no-default-features --features desktop --bin rti-runner
    BIN_DESK="$CARGO_TARGET_DIR/release/rti-runner"
    cp "$BIN_DESK" /tmp/rti-runner-desktop
    strip /tmp/rti-runner-desktop || true
    package_tar_gz /tmp/rti-runner-desktop rti-runner-desktop "$OUT_DIR/rti-runner-fedora-41-x86_64-desktop.tar.gz"
    package_rpm rti-runner-desktop x86_64 fc41 /tmp/rti-runner-desktop rti-runner-desktop \
      "RTI desktop GUI runner" "webkit2gtk4.1, gtk3" true
    ;;

  rockylinux-9)
    # Keep preinstalled curl-minimal to avoid conflict with curl
    dnf install -y --setopt=install_weak_deps=False \
      gcc gcc-c++ make ca-certificates pkg-config rpm-build tar gzip
    install_rust

    cargo build --release --locked --manifest-path "$MANIFEST" --no-default-features --bin rti-runner
    BIN_CLI="$CARGO_TARGET_DIR/release/rti-runner"
    cp "$BIN_CLI" /tmp/rti-runner-cli
    strip /tmp/rti-runner-cli || true
    package_tar_gz /tmp/rti-runner-cli rti-runner "$OUT_DIR/rti-runner-rockylinux-9-x86_64-cli.tar.gz"
    package_rpm rti-runner x86_64 el9 /tmp/rti-runner-cli rti-runner \
      "RTI headless CLI runner (portable CPU)" "" false
    ;;

  archlinux)
    pacman -Syu --noconfirm --needed base-devel curl ca-certificates pkgconf tar gzip
    install_rust

    cargo build --release --locked --manifest-path "$MANIFEST" --no-default-features --bin rti-runner
    BIN_CLI="$CARGO_TARGET_DIR/release/rti-runner"
    cp "$BIN_CLI" /tmp/rti-runner-cli
    strip /tmp/rti-runner-cli || true
    package_tar_gz /tmp/rti-runner-cli rti-runner "$OUT_DIR/rti-runner-archlinux-x86_64-cli.tar.gz"
    ;;

  ubuntu-24.04-cuda)
    apt-get update
    apt-get install -y --no-install-recommends \
      build-essential curl ca-certificates git pkg-config dpkg-dev tar gzip
    export CUDA_COMPUTE_CAP=80
    export CUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda
    export CUDA_PATH=/usr/local/cuda
    export CUDARC_CUDA_VERSION=13000
    export PATH="/usr/local/cuda/bin:${PATH}"
    install_rust

    cargo build --release --locked --manifest-path "$MANIFEST" --no-default-features --features cuda --bin rti-runner
    BIN_CUDA="$CARGO_TARGET_DIR/release/rti-runner"
    cp "$BIN_CUDA" /tmp/rti-runner-cuda
    strip /tmp/rti-runner-cuda || true
    package_tar_gz /tmp/rti-runner-cuda rti-runner "$OUT_DIR/rti-runner-linux-x86_64-cuda-cli.tar.gz"
    package_deb rti-runner-cuda amd64 /tmp/rti-runner-cuda rti-runner \
      "RTI headless CLI runner (NVIDIA CUDA 13.0)" "" "ffmpeg, ca-certificates" false \
      "$OUT_DIR/rti-runner-cuda_${DEB_VERSION}_ubuntu24.04_amd64.deb"
    ;;

  *)
    echo "Unknown DISTRO: $DISTRO" >&2
    exit 1
    ;;
esac

echo "[ok] Built artifacts for $DISTRO:"
ls -lh "$OUT_DIR"
