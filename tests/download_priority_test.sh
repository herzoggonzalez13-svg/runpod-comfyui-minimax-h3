#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

export MINIMAX_H3_SETUP_LIB_ONLY=1
export MINIMAX_H3_STATUS_FILE="$tmp/minimax-h3-download.status"
source "$repo_root/minimax_h3_download_setup.sh"

GPU_FAMILY=ada
init_model_manifest
# Ahora solo deben ser 4 archivos: Ref2VA, TE, VAE Audio, VAE Video
[ "${#DOWNLOAD_OUTPUTS[@]}" = "4" ]
[ "${#SEED_HUNTER_DOWNLOADS[@]}" = "0" ]

# Verificar que el modelo correcto está en el índice 0
[[ "${DOWNLOAD_OUTPUTS[0]}" = */models/diffusion_models/h3/minimax_h3_ref2va_pruned_int8_convrot.safetensors ]]

# Probar la nueva lógica de prioridad
select_model_priority >/dev/null
[ "$FIRST_MODEL_INDEX" = "0" ]
[ "$FIRST_MODEL_NAME" = "REF2VA" ]
[ -z "$DEFERRED_MODEL_INDEX" ]
[ -z "$DEFERRED_MODEL_NAME" ]

# Simular descarga para probar la validación de archivos
"${PYTHON_TEST_BIN:-python3}" - "$tmp/source.safetensors" <<'PY'
import json
import struct
import sys

header = json.dumps({"tensor": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}).encode()
with open(sys.argv[1], "wb") as handle:
    handle.write(struct.pack("<Q", len(header)))
    handle.write(header)
    handle.write(b"test")
PY

mkdir -p "$tmp/models"
DOWNLOAD_KINDS=("MODEL")
DOWNLOAD_URLS=("file://$tmp/source.safetensors")
DOWNLOAD_OUTPUTS=("$tmp/models/ref2va.safetensors")
DOWNLOAD_SIZES=("$(stat -c '%s' "$tmp/source.safetensors")")
DOWNLOAD_SHA256=("$(sha256_file "$tmp/source.safetensors")")
FIRST_MODEL_NAME="REF2VA"

download_group() {
  cp "$tmp/source.safetensors" "${DOWNLOAD_OUTPUTS[0]}"
}

validate_model_file "${DOWNLOAD_OUTPUTS[0]}" "${DOWNLOAD_SIZES[0]}" "${DOWNLOAD_SHA256[0]}"

echo "Download-priority tests passed."
