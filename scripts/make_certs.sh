#!/usr/bin/env bash
# Generate a self signed TLS certificate for the WebXR page.
# WebXR requires a secure context (https), so the headset will only connect to
# the capture server over TLS. This makes a local dev cert valid for the host's
# LAN IP. For production use a real certificate.
set -euo pipefail

OUT_DIR="${1:-.}"
HOST_IP="${2:-$(hostname -I 2>/dev/null | awk '{print $1}')}"
HOST_IP="${HOST_IP:-127.0.0.1}"

echo "Generating self signed cert for ${HOST_IP} in ${OUT_DIR}"
openssl req -x509 -nodes -newkey rsa:2048 \
  -keyout "${OUT_DIR}/key.pem" \
  -out "${OUT_DIR}/cert.pem" \
  -days 365 \
  -subj "/CN=${HOST_IP}" \
  -addext "subjectAltName=IP:${HOST_IP},IP:127.0.0.1,DNS:localhost"

echo "Wrote ${OUT_DIR}/cert.pem and ${OUT_DIR}/key.pem"
echo "On the Quest, open https://${HOST_IP}:8012 and accept the certificate."
