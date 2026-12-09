#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 || $1 != *.onnx || ! -f $1 ]]; then
    printf 'Usage: %s path/to/depthpro2-s-SIZE.onnx\n' "${0##*/}" >&2
    exit 2
fi

image=ghcr.io/luxonis/modelconverter-rvc4@sha256:9781ba50d89eb739c6bcfa7d471b320422ec72649cf8ed5d6d757b8415a5f9ca
work_dir=$(cd -- "$(dirname -- "$1")" && pwd -P)
model_name=$(basename -- "$1" .onnx)
sdk=/opt/snpe
docker_args=(
    --rm --platform linux/amd64 --network none --user "$(id -u):$(id -g)"
    --env HOME=/work --env OPENBLAS_NUM_THREADS=2
    --env "QAIRT_SDK_ROOT=$sdk" --env "SNPE_ROOT=$sdk"
    --env "PYTHONPATH=$sdk/lib/python"
    --env "LD_LIBRARY_PATH=$sdk/lib/x86_64-linux-clang"
    --mount "type=bind,src=$work_dir,dst=/work"
    --workdir /work
)
emulator=()
if [[ $(uname -m) != x86_64 ]]; then
    if [[ ! -x ${QEMU_X86_64:-} ]]; then
        printf 'Set QEMU_X86_64 to the absolute path of qemu-x86_64-static on this host.\n' >&2
        exit 2
    fi
    qemu_path=$(realpath -- "$QEMU_X86_64")
    docker_args+=(--mount "type=bind,src=$qemu_path,dst=/qemu,readonly")
    emulator=(/qemu)
fi

run_sdk() {
    local command=("${emulator[@]}" "$@")
    docker run "${docker_args[@]}" --entrypoint "${command[0]}" "$image" "${command[@]:1}"
}
sdk_bin="$sdk/bin/x86_64-linux-clang"
run_sdk /usr/local/bin/python3 -u "$sdk_bin/snpe-onnx-to-dlc" \
    --input_network "/work/$model_name.onnx" --output_path "/work/$model_name.dlc"
run_sdk "$sdk_bin/snpe-dlc-graph-prepare" \
    --input_dlc "/work/$model_name.dlc" --output_dlc "/work/$model_name-float-htp.dlc" \
    --htp_socs sm8550 --optimization_level 2 --set_output_tensors inverse_depth \
    --use_float_io --htp_advanced_activation_fusion=false
