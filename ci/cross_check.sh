#!/usr/bin/env bash
# Type-checks the crate for a target this host is not, so an OS- or arch-specific call that slips
# past `core/os` fails on the pull request. C dependencies build with zig (`pip install ziglang`).
# usage: ci/cross_check.sh <rust target> <zig target>
set -euo pipefail
target=$1 zig_target=$2
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
zig=$(python3 -c 'import os, ziglang; print(os.path.join(os.path.dirname(ziglang.__file__), "zig"))')
# cc-rs passes Rust's triple as --target, which zig does not parse.
cat > "$work/cc" <<SH
#!/usr/bin/env bash
args=(); for a in "\$@"; do case "\$a" in --target=*) ;; *) args+=("\$a");; esac; done
exec "$zig" cc -target $zig_target "\${args[@]}"
SH
printf '#!/bin/sh\nexec "%s" ar "$@"\n' "$zig" > "$work/ar"
chmod +x "$work/cc" "$work/ar"
var=${target//-/_}
export "CC_$var=$work/cc" "AR_$var=$work/ar" PYO3_CROSS_PYTHON_VERSION=3.12
cargo check --target "$target" --no-default-features
cargo check --target "$target" --all-targets --features cuda,parity
