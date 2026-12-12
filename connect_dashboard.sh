#!/usr/bin/env bash
# Auto-reconnecting USB-C NCM SSH tunnel to the Coralboard SL2619 dashboard.
# Automatically detects USB unplug / power cycles and reconnects http://127.0.0.1:8090.

set -u

PORT="${1:-8090}"
USER_NAME="${CORAL_SSH_USER:-root}"

find_ncm_iface() {
  if command -v networksetup >/dev/null 2>&1; then
    networksetup -listallhardwareports | awk '/Hardware Port: NCM Device/{getline; print $2; exit}'
  else
    ip -o link show | awk -F': ' '/usb0|enx/{print $2; exit}'
  fi
}

discover_peer_ipv6() {
  local iface="$1"
  local peer=""
  if command -v ping6 >/dev/null 2>&1; then
    ping6 -c 2 "ff02::1%${iface}" >/dev/null 2>&1 || true
  else
    ping -6 -c 2 -W 1 "ff02::1%${iface}" >/dev/null 2>&1 || true
  fi

  if command -v ndp >/dev/null 2>&1; then
    peer=$(ndp -an 2>/dev/null | awk -v i="$iface" '$0 ~ "%"i && $0 !~ /permanent/ {print $1; exit}')
  else
    peer=$(ip -6 neigh show dev "$iface" 2>/dev/null | awk '/^fe80:/ {print $1"%"dev; exit}' dev="$iface")
  fi
  echo "$peer"
}

echo "[coral-tunnel] Auto-reconnecting dashboard tunnel -> http://127.0.0.1:${PORT}"
echo "[coral-tunnel] Press Ctrl+C to stop."

while true; do
  IFACE=$(find_ncm_iface)
  if [ -z "$IFACE" ]; then
    echo "[$(date +%H:%M:%S)] Waiting for Coralboard USB-C (NCM Device)..."
    sleep 1.5
    continue
  fi

  PEER=$(discover_peer_ipv6 "$IFACE")
  if [ -z "$PEER" ]; then
    echo "[$(date +%H:%M:%S)] Found ${IFACE}, waiting for Coralboard to finish booting..."
    sleep 1.5
    continue
  fi

  echo "[$(date +%H:%M:%S)] Connected to ${USER_NAME}@${PEER} -> http://127.0.0.1:${PORT}"
  ssh -N \
    -L "127.0.0.1:${PORT}:127.0.0.1:${PORT}" \
    -o BatchMode=yes \
    -o ConnectTimeout=3 \
    -o ServerAliveInterval=3 \
    -o ServerAliveCountMax=2 \
    -o ExitOnForwardFailure=yes \
    -o StrictHostKeyChecking=no \
    -o UserKnownHostsFile=/dev/null \
    "${USER_NAME}@${PEER}" 2>/dev/null

  echo "[$(date +%H:%M:%S)] Connection lost (USB unplugged or rebooting) — reconnecting..."
  sleep 1.5
done
