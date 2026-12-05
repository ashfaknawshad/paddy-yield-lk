#!/usr/bin/env bash
# Host the app on a fresh Ubuntu/Debian VPS, or update an existing install.
#
#   curl -fsSL https://raw.githubusercontent.com/ashfaknawshad/paddy-yield-lk/main/deploy/bootstrap.sh | bash
#
# Set DOMAIN=paddy.example.com to use your own domain (point its A record at the server first).
# Without it, a free <server-ip>.sslip.io name is used. Ports 80 and 443 must be open and unused.
set -euo pipefail

REPO="${REPO:-https://github.com/ashfaknawshad/paddy-yield-lk.git}"
DIR="${DIR:-$HOME/paddy-yield-lk}"
SUDO=""
[ "$(id -u)" -eq 0 ] || SUDO="sudo"

if ! command -v git >/dev/null || ! command -v curl >/dev/null; then
  $SUDO apt-get update && $SUDO apt-get install -y git curl ca-certificates
fi
command -v docker >/dev/null || curl -fsSL https://get.docker.com | $SUDO sh

if [ -d "$DIR/.git" ]; then
  git -C "$DIR" pull --ff-only
else
  git clone "$REPO" "$DIR"
fi
cd "$DIR/deploy"

# A domain given once is remembered in deploy/.env.
if [ -n "${DOMAIN:-}" ]; then
  echo "DOMAIN=$DOMAIN" > .env
elif [ -f .env ]; then
  . ./.env
else
  ip="$(curl -4 -fsS https://api.ipify.org)"
  DOMAIN="${ip//./-}.sslip.io"
fi
export DOMAIN

if [ -z "$($SUDO env DOMAIN="$DOMAIN" docker compose ps -q caddy)" ] && $SUDO ss -tln | grep -qE ':(80|443)\s'; then
  echo "Port 80 or 443 is already in use. Stop that web server, then run this again." >&2
  exit 1
fi

$SUDO env DOMAIN="$DOMAIN" docker compose up -d --build --remove-orphans

echo "Waiting for https://$DOMAIN ..."
for _ in $(seq 1 60); do
  if curl -fsS "https://$DOMAIN/_stcore/health" >/dev/null 2>&1; then
    echo "Live at https://$DOMAIN"
    exit 0
  fi
  sleep 3
done
echo "The app did not answer over HTTPS. Check: cd $DIR/deploy && sudo DOMAIN=$DOMAIN docker compose logs" >&2
exit 1
