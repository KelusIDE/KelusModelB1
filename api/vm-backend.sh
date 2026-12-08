#!/bin/zsh
# Runs the Kani API backend on a 64-bit Linux machine with systemd: Raspberry Pi OS (64-bit) on a Raspberry Pi 4 or 5,
# Ubuntu 24.04, or a cloud VM. Node 24 has no 32-bit ARM build, so a Pi needs the 64-bit OS.
# Same design as mac-backend.sh: the backend listens on 127.0.0.1:7861 and cloudflared carries the gateway's requests in
# through the Cloudflare Tunnel "kani-api-backend" (Workers VPC service "kani-api-backend"). The VM needs no inbound port
# besides SSH. Run it from the Mac:
#
#   zsh api/vm-backend.sh HOST            copy the backend (models in api/models.json) and both secrets, install Node 24 and
#                                         cloudflared, then (re)start both services
#   zsh api/vm-backend.sh HOST status     services, health and the last log lines
#   zsh api/vm-backend.sh HOST stop       stop both services and keep them from starting at boot
#
# HOST is the machine's address (a Pi's home network IP works: the tunnel only dials out). Logs in as ubuntu with
# ~/.ssh/kani_oracle; KANI_VM_USER and KANI_VM_KEY change that. The login user needs sudo without a password.
# Secrets come from ~/.config/kani/backend-secret and ~/.config/kani/tunnel-token, go over SSH on stdin (never in a command
# line) and land in /etc/kani-api/ readable by root only; systemd hands them to the services as credentials.
set -eu
cd "${0:A:h}/.."
host=${1:?Usage: zsh api/vm-backend.sh HOST [start|status|stop]}
action=${2-start}
user=${KANI_VM_USER-ubuntu}
key=${KANI_VM_KEY-$HOME/.ssh/kani_oracle}
ssh_opts=(-i "$key" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o BatchMode=yes -a -x)
remote() { ssh "${ssh_opts[@]}" "$user@$host" "$@"; }

case $action in
  status)
    remote 'systemctl is-active kani-api-backend kani-api-tunnel; curl -s -m 5 http://127.0.0.1:7861/health; echo;
      sudo journalctl -u kani-api-backend -u kani-api-tunnel -n 8 --no-pager -o short-iso'
    exit 0 ;;
  stop)
    remote 'sudo systemctl disable --now kani-api-backend kani-api-tunnel'
    echo 'Stopped on the VM.'
    exit 0 ;;
  start) ;;
  *) echo 'Usage: zsh api/vm-backend.sh HOST [start|status|stop]'; exit 1 ;;
esac

for file in ~/.config/kani/backend-secret ~/.config/kani/tunnel-token; do [[ -s $file ]] || { echo "Missing $file"; exit 1; }; done

echo '1/4 Node 24 and cloudflared'
remote 'sudo bash -s' <<'SETUP'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
case $(uname -m) in aarch64) arch=arm64 ;; x86_64) arch=x64 ;; *) echo "Needs a 64-bit OS (this one is $(uname -m)); on a Pi, install Raspberry Pi OS (64-bit)"; exit 1 ;; esac
if ! /opt/node/bin/node --version 2>/dev/null | grep -q '^v24\.'; then
  work=$(mktemp -d)
  cd "$work"
  base=https://nodejs.org/dist/latest-v24.x
  curl -fsSLO "$base/SHASUMS256.txt"
  file=$(grep -oE "node-v24\.[0-9.]+-linux-$arch\.tar\.xz" SHASUMS256.txt | head -1)
  curl -fsSLO "$base/$file"
  grep " $file\$" SHASUMS256.txt | sha256sum -c --quiet -
  rm -rf /opt/node
  mkdir -p /opt/node
  tar -xJf "$file" -C /opt/node --strip-components=1
  cd /
  rm -rf "$work"
fi
if ! command -v cloudflared >/dev/null; then
  install -d -m 0755 /usr/share/keyrings
  curl -fsSL https://pkg.cloudflare.com/cloudflare-public-v2.gpg -o /usr/share/keyrings/cloudflare-public-v2.gpg
  echo 'deb [signed-by=/usr/share/keyrings/cloudflare-public-v2.gpg] https://pkg.cloudflare.com/cloudflared any main' > /etc/apt/sources.list.d/cloudflared.list
  apt-get update -qq
  apt-get install -y -qq cloudflared
fi
command -v rsync >/dev/null || apt-get install -y -qq rsync
echo "node $(/opt/node/bin/node --version), $(cloudflared --version)"
SETUP

echo '2/4 Secrets'
remote 'sudo install -d -m 700 /etc/kani-api && sudo sh -c "umask 077; cat > /etc/kani-api/backend-secret"' < ~/.config/kani/backend-secret
remote 'sudo sh -c "umask 077; cat > /etc/kani-api/tunnel-token"' < ~/.config/kani/tunnel-token

echo '3/4 Backend and weights'
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
node api/make_space.mjs "$build/app"
rsync -a --delete --progress -e "ssh ${ssh_opts[*]}" "$build/app/" "$user@$host:kani-api-staging/"
remote 'sudo rsync -a --delete --chown=root:root --chmod=D755,F644 ~/kani-api-staging/ /opt/kani-api-backend/'

echo '4/4 Services'
remote 'sudo bash -s' <<'UNITS'
set -euo pipefail
# Both run as throwaway users with no home, a read-only system and only network access; the secrets arrive as credentials.
cat > /etc/systemd/system/kani-api-backend.service <<'UNIT'
[Unit]
Description=Kani API backend (answers only the gateway, through the tunnel)
After=network-online.target
Wants=network-online.target

[Service]
ExecStart=/opt/node/bin/node /opt/kani-api-backend/api/backend/server.mjs
WorkingDirectory=/opt/kani-api-backend
Environment=HOST=127.0.0.1 PORT=7861 KANI_BACKEND_SECRET_FILE=%d/backend-secret NODE_ENV=production
LoadCredential=backend-secret:/etc/kani-api/backend-secret
DynamicUser=yes
Restart=always
RestartSec=5
NoNewPrivileges=yes
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes
PrivateDevices=yes
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectControlGroups=yes
RestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX
LockPersonality=yes
MemoryMax=12G

[Install]
WantedBy=multi-user.target
UNIT
cat > /etc/systemd/system/kani-api-tunnel.service <<'UNIT'
[Unit]
Description=Cloudflare Tunnel kani-api-backend (the gateway's only way to the backend)
After=network-online.target
Wants=network-online.target

[Service]
ExecStart=/usr/bin/cloudflared tunnel --no-autoupdate --loglevel info run
Environment=TUNNEL_TOKEN_FILE=%d/tunnel-token
LoadCredential=tunnel-token:/etc/kani-api/tunnel-token
DynamicUser=yes
Restart=always
RestartSec=5
NoNewPrivileges=yes
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes
PrivateDevices=yes
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectControlGroups=yes
LockPersonality=yes

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable -q kani-api-backend kani-api-tunnel
systemctl restart kani-api-backend kani-api-tunnel
for i in $(seq 1 40); do curl -s -m 2 http://127.0.0.1:7861/health >/dev/null && break; sleep 0.5; done
curl -s -m 5 http://127.0.0.1:7861/health; echo
systemctl is-active kani-api-backend kani-api-tunnel
UNITS
echo "Done. While the Mac backend also runs, Cloudflare may send requests to either; stop it with: zsh api/mac-backend.sh stop"
