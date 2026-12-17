#!/usr/bin/env bash
# Build an isolated OpenSeesSP 3.8.0 for Linux x86-64 MegaTall experiments.
set -euo pipefail

if [[ ${1:-} == --help ]]; then
    cat <<'EOF'
Usage: build_sp.sh OUTPUT_DIRECTORY
Creates a fresh build directory inside OUTPUT_DIRECTORY and prints the binary path.
Requires the locked OpenSees environment from scripts/setup_opensees.py, GCC and Git.
Optional environment variables:
  OPENSEES_SP_NODAL_GRAPH  Set to 0 to reproduce the upstream assembly error.
  OPENSEES_SP_JOBS       Compile jobs (default 4, maximum 8).
  OPENSEES_SP_TARBALL    Local copy of the verified v3.8.0 source archive.
  OPENSEES_SP_TOOLCHAIN  Existing conda-forge toolchain prefix. By default the
                        script installs its own CMake, Ninja, Eigen and Fortran.
EOF
    exit 0
fi
if [[ $# != 1 || $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    echo "Usage: build_sp.sh OUTPUT_DIRECTORY (Linux x86-64 only)" >&2
    exit 2
fi
jobs=${OPENSEES_SP_JOBS:-4}
if [[ ! "$jobs" =~ ^[1-8]$ ]]; then
    echo "OPENSEES_SP_JOBS must be between 1 and 8." >&2
    exit 2
fi

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
# shellcheck source=scripts/opensees_env.sh
source "$repo_root/scripts/opensees_env.sh"
if ! pinned=$(strut_opensees_ready_prefix); then
    strut_opensees_install_hint
    exit 1
fi

mkdir -p -- "$1"
build_root=$(mktemp -d "$(cd -- "$1" && pwd)/opensees-sp-3.8.0.XXXXXXXX")
printf 'Building in %s\n' "$build_root" >&2
archive=${OPENSEES_SP_TARBALL:-"$build_root/OpenSees-3.8.0.tar.gz"}
if [[ -z ${OPENSEES_SP_TARBALL:-} ]]; then
    curl --fail --location --retry 3 \
        https://codeload.github.com/OpenSees/OpenSees/tar.gz/refs/tags/v3.8.0 \
        --output "$archive"
fi
printf '%s  %s\n' 395d89f97ad0fe2a857e31b045c96badf23ad19ba8ce38f21c5a5d7891091810 "$archive" \
    | sha256sum --check --status
tar -xzf "$archive" -C "$build_root"
src="$build_root/OpenSees-3.8.0"
if [[ ${OPENSEES_SP_NODAL_GRAPH:-1} == 1 ]]; then
    (cd "$src" && GIT_CEILING_DIRECTORIES="$build_root" git apply "$repo_root/benchmark/OpenSees/sp-nodal-graph.patch")
fi

if [[ -n ${OPENSEES_SP_TOOLCHAIN:-} ]]; then
    toolchain=$(cd -- "$OPENSEES_SP_TOOLCHAIN" && pwd)
else
    toolchain="$build_root/toolchain"
    micromamba=$(cd "$repo_root" && uv run python -c \
        'import sys; sys.path.insert(0, "scripts"); from setup_opensees import ensure_micromamba; print(ensure_micromamba())')
    "$micromamba" --no-rc create -y -r "$build_root/mamba" -p "$toolchain" \
        --override-channels -c conda-forge \
        'cmake=3.31.11=h971dffa_0' 'ninja=1.13.2=h171cf75_1' \
        'gfortran_linux-64=16.2.0=hf502a2e_4' 'eigen=3.4.0=h54a6638_2' >&2
fi

# The bundled MUMPS headers describe an older ABI. Use the headers and shared
# libraries from the same locked installation.
mv "$src/OTHER/MUMPS/include" "$build_root/mumps-includes-upstream"
mkdir "$src/OTHER/MUMPS/include"
cp "$pinned/include/"*mumps*.h "$src/OTHER/MUMPS/include/"
sed -i -E 's/(lib(dmumps|mumps_common|pord))\.a/\1.so/g' "$src/CMakeLists.txt"
# Match the conda-forge fix for the SDM-UC Fortran output array.
sed -i '1287s/oths(10)/oths(12)/' "$src/SRC/material/nD/stressDensityModel/SDM-UC.f"
# Separate the bundled METIS 4 symbols from the METIS 5 library used by MUMPS.
sed -i -E 's/\bMETIS_(PartGraphKway|PartGraphRecursive|NodeND)\b/OPS4_METIS_\1/g' \
    "$src"/OTHER/METIS/*.{c,h} "$src/SRC/graph/partitioner/MetisWrapper.cpp"
sed -i '/frename.c/d' "$src/OTHER/METIS/CMakeLists.txt"
cat >> "$src/CMakeLists.txt" <<'CMAKE'
set_target_properties(OPS_Api PROPERTIES LINKER_LANGUAGE CXX)
target_link_libraries(OpenSeesSP "${MUMPS_DIR}/libmetis.so")
CMAKE

export PATH="$toolchain/bin:$pinned/bin:/usr/bin:$PATH"
export OMPI_FC="$toolchain/bin/x86_64-conda-linux-gnu-gfortran"
export OMPI_CC=/usr/bin/gcc OMPI_CXX=/usr/bin/g++
export FC="$OMPI_FC" CC="$OMPI_CC" CXX="$OMPI_CXX"
export LIBRARY_PATH="$pinned/lib:$toolchain/lib"
cmake -G Ninja -S "$src" -B "$build_root/build" \
    -DCMAKE_PREFIX_PATH="$pinned;$toolchain" -DCMAKE_BUILD_TYPE=Release -DOPENMPI=ON \
    -DMUMPS_DIR="$pinned/lib" -DTCL_LIBRARY="$pinned/lib/libtcl8.6.so" \
    -DTCL_INCLUDE_PATH="$pinned/include" -DSCALAPACK_LIBRARIES="$pinned/lib/libscalapack.so" \
    "-DCMAKE_CXX_FLAGS=-fpermissive -Wno-write-strings -Wno-error=narrowing -isystem $toolchain/include/eigen3" \
    "-DCMAKE_CXX_FLAGS_RELEASE=-O2 -DNDEBUG" "-DCMAKE_C_FLAGS_RELEASE=-O2 -DNDEBUG" \
    "-DCMAKE_BUILD_RPATH=$pinned/lib;$toolchain/lib" \
    -DCMAKE_Fortran_FLAGS=-fallow-argument-mismatch \
    -DBLAS_LIBRARIES="$pinned/lib/libblas.so" -DLAPACK_LIBRARIES="$pinned/lib/liblapack.so" >&2
cmake --build "$build_root/build" --target OpenSeesSP --parallel "$jobs" >&2
printf '%s\n' "$build_root/build/OpenSeesSP"
