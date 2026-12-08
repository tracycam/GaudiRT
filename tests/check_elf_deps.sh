#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Strict ELF shared-library dependency guard for GaudiRT.
# Fails non-zero on:
#   - ldd or readelf invocation failure or empty output
#   - any forbidden transitive dependency in ldd output
#   - any forbidden direct DT_NEEDED dependency in readelf -d output
#   - any missing required direct DT_NEEDED dependency
set -eu

check_streams() {
  ldd_out="$1"
  needed_out="$2"
  forbid_ldd="$3"
  forbid_needed="$4"
  require_needed="$5"

  if [ -z "$ldd_out" ]; then
    echo "FAIL: ldd produced empty output" >&2
    return 1
  fi
  if [ -z "$needed_out" ]; then
    echo "FAIL: readelf -d produced empty DT_NEEDED output" >&2
    return 1
  fi

  if [ -n "$forbid_ldd" ]; then
    if printf '%s\n' "$ldd_out" | grep -iE "$forbid_ldd" >/dev/null 2>&1; then
      echo "FAIL: forbidden transitive dependency matched ($forbid_ldd):" >&2
      printf '%s\n' "$ldd_out" | grep -iE "$forbid_ldd" >&2
      return 1
    fi
  fi

  if [ -n "$forbid_needed" ]; then
    if printf '%s\n' "$needed_out" | grep -iE "$forbid_needed" >/dev/null 2>&1; then
      echo "FAIL: forbidden direct DT_NEEDED matched ($forbid_needed):" >&2
      printf '%s\n' "$needed_out" | grep -iE "$forbid_needed" >&2
      return 1
    fi
  fi

  if [ -n "$require_needed" ]; then
    if ! printf '%s\n' "$needed_out" | grep -E "$require_needed" >/dev/null 2>&1; then
      echo "FAIL: required direct DT_NEEDED missing ($require_needed)" >&2
      return 1
    fi
  fi

  return 0
}

run_self_test() {
  good_ldd="	libgaudirt.so => /tmp/libgaudirt.so (0x1)
	libhl-thunk.so => /usr/lib/habanalabs/libhl-thunk.so (0x2)
	libscal.so => /usr/lib/habanalabs/libscal.so (0x3)
	libc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x4)"
  good_needed=" 0x0000000000000001 (NEEDED) Shared library: [libgaudirt.so]
 0x0000000000000001 (NEEDED) Shared library: [libc.so.6]"
  forbid_all="libSynapse|libhcl|libTPCFuser|libComplexGuid|libtorch"
  forbid_dir="libscal|libhl-thunk"

  # 1. Valid input must pass
  check_streams "$good_ldd" "$good_needed" "$forbid_all" "$forbid_dir" "libgaudirt\.so"

  # 2. Synthetic libSynapse.so in ldd MUST fail
  if check_streams "$good_ldd
	libSynapse.so => /usr/lib/libSynapse.so" "$good_needed" "$forbid_all" "$forbid_dir" "libgaudirt\.so" 2>/dev/null; then
    echo "SELF-TEST FAIL: libSynapse.so was not rejected" >&2
    exit 1
  fi

  # 3. Synthetic libtorch.so in ldd MUST fail
  if check_streams "$good_ldd
	libtorch.so => /usr/lib/libtorch.so" "$good_needed" "$forbid_all" "$forbid_dir" "libgaudirt\.so" 2>/dev/null; then
    echo "SELF-TEST FAIL: libtorch.so was not rejected" >&2
    exit 1
  fi

  # 4. Synthetic direct DT_NEEDED libscal.so MUST fail
  if check_streams "$good_ldd" "$good_needed
 0x0000000000000001 (NEEDED) Shared library: [libscal.so]" "$forbid_all" "$forbid_dir" "libgaudirt\.so" 2>/dev/null; then
    echo "SELF-TEST FAIL: direct libscal.so was not rejected" >&2
    exit 1
  fi

  # 5. Empty ldd or empty NEEDED MUST fail
  if check_streams "" "$good_needed" "$forbid_all" "$forbid_dir" "libgaudirt\.so" 2>/dev/null; then
    echo "SELF-TEST FAIL: empty ldd output was not rejected" >&2
    exit 1
  fi
  if check_streams "$good_ldd" "" "$forbid_all" "$forbid_dir" "libgaudirt\.so" 2>/dev/null; then
    echo "SELF-TEST FAIL: empty NEEDED output was not rejected" >&2
    exit 1
  fi

  # 6. Missing required libgaudirt.so MUST fail
  if check_streams "$good_ldd" " 0x0000000000000001 (NEEDED) Shared library: [libc.so.6]" "$forbid_all" "$forbid_dir" "libgaudirt\.so" 2>/dev/null; then
    echo "SELF-TEST FAIL: missing required libgaudirt.so was not rejected" >&2
    exit 1
  fi

  echo "check_elf_deps.sh --self-test PASSED (all 6 positive/negative assertions)"
  exit 0
}

if [ "${1:-}" = "--self-test" ]; then
  run_self_test
fi

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <elf_path> [--forbid-ldd REGEX] [--forbid-needed REGEX] [--require-needed REGEX]" >&2
  exit 2
fi

elf_path="$1"
shift
forbid_ldd=""
forbid_needed=""
require_needed=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --forbid-ldd)
      forbid_ldd="$2"
      shift 2
      ;;
    --forbid-needed)
      forbid_needed="$2"
      shift 2
      ;;
    --require-needed)
      require_needed="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [ ! -f "$elf_path" ]; then
  echo "FAIL: ELF file not found: $elf_path" >&2
  exit 1
fi

ldd_out="$(ldd "$elf_path")"
needed_out="$(readelf -d "$elf_path" | grep '(NEEDED)')"

printf '=== ldd %s ===\n%s\n' "$elf_path" "$ldd_out"
printf '=== Direct DT_NEEDED ===\n%s\n' "$needed_out"

check_streams "$ldd_out" "$needed_out" "$forbid_ldd" "$forbid_needed" "$require_needed"
echo "ELF dependency guard PASSED for $elf_path"
