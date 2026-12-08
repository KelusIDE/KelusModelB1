#!/bin/zsh
# Runs the Kani API backend on this Mac. Only the gateway Worker reaches it: the backend listens on 127.0.0.1:7861, and
# cloudflared carries the gateway's requests in through the Cloudflare Tunnel "kani-api-backend" (Workers VPC service
# "kani-api-backend", bound as BACKEND in gateway/wrangler.jsonc). No port is opened on this Mac or the router.
#
#   zsh api/mac-backend.sh          build the backend folder from the repo (models in api/models.json), then (re)start both services
#   zsh api/mac-backend.sh status   show whether both services run, and the backend's last log lines
#   zsh api/mac-backend.sh stop     stop both services and remove them from login
#
# Needs ~/.config/kani/backend-secret (the gateway's BACKEND_SECRET) and ~/.config/kani/tunnel-token, both chmod 600.
# The API is offline while this Mac sleeps, is shut down or has no internet.
set -eu
cd "${0:A:h}/.."
APP="$HOME/Library/Application Support/Kelus/kani-api-backend"
LOGS="$HOME/Library/Logs/kani-api"
AGENTS="$HOME/Library/LaunchAgents"
NODE=/opt/homebrew/bin/node
CLOUDFLARED=/opt/homebrew/bin/cloudflared
SECRET="$HOME/.config/kani/backend-secret"
TOKEN="$HOME/.config/kani/tunnel-token"
PORT=7861
domain="gui/$(id -u)"

stop() {
  for name in tunnel backend; do launchctl bootout "$domain/org.kelus.kani-api-$name" 2>/dev/null || true; done
}

case "${1-start}" in
  stop)
    stop
    rm -f "$AGENTS/org.kelus.kani-api-backend.plist" "$AGENTS/org.kelus.kani-api-tunnel.plist"
    echo 'Stopped. The API answers "Kani is offline right now" until this runs again.'
    exit 0 ;;
  status)
    for name in backend tunnel; do
      launchctl print "$domain/org.kelus.kani-api-$name" 2>/dev/null | grep -E '^\s+(state|pid|last exit code) =' | sed "s/^/$name: /" || echo "$name: not loaded"
    done
    curl -s -m 5 "http://127.0.0.1:$PORT/health" && echo
    tail -n 5 "$LOGS/backend.log" 2>/dev/null || true
    exit 0 ;;
  start) ;;
  *) echo "Usage: zsh api/mac-backend.sh [start|status|stop]"; exit 1 ;;
esac

for file in "$SECRET" "$TOKEN"; do
  [[ -s "$file" ]] || { echo "Missing $file"; exit 1; }
  chmod 600 "$file"
done
[[ -x "$NODE" && -x "$CLOUDFLARED" ]] || { echo "Needs $NODE and $CLOUDFLARED (brew install node cloudflared)"; exit 1; }

# A copy, so edits to site/ or api/ in the repo change nothing until this script runs again. Weights are APFS clones: no extra disk.
stop
rm -rf "$APP.new"
mkdir -p "${APP:h}"
"$NODE" api/make_space.mjs "$APP.new"
rm -rf "$APP"
mv "$APP.new" "$APP"
mkdir -p "$LOGS" "$AGENTS"

agent() {  # label, log name, then the program and its arguments; environment variables come from $env_xml
  local label=$1 log=$2; shift 2
  local args="" arg
  for arg in "$@"; do args+="    <string>${arg}</string>"$'\n'; done
  cat > "$AGENTS/$label.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$label</string>
  <key>ProgramArguments</key>
  <array>
$args  </array>
  <key>WorkingDirectory</key><string>$APP</string>
  <key>EnvironmentVariables</key>
  <dict>
$env_xml  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>ProcessType</key><string>Standard</string>
  <key>StandardOutPath</key><string>$LOGS/$log.log</string>
  <key>StandardErrorPath</key><string>$LOGS/$log.log</string>
</dict>
</plist>
PLIST
  plutil -lint -s "$AGENTS/$label.plist"
  launchctl bootstrap "$domain" "$AGENTS/$label.plist"
}

# The backend logs model, source, token counts and time per request; never message text.
env_xml="    <key>HOST</key><string>127.0.0.1</string>
    <key>PORT</key><string>$PORT</string>
    <key>KANI_BACKEND_SECRET_FILE</key><string>$SECRET</string>
"
agent org.kelus.kani-api-backend backend "$NODE" "$APP/api/backend/server.mjs"

env_xml="    <key>TUNNEL_TOKEN_FILE</key><string>$TOKEN</string>
"
agent org.kelus.kani-api-tunnel tunnel "$CLOUDFLARED" tunnel --no-autoupdate --loglevel info run

for i in {1..40}; do curl -s -m 2 "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 0.5; done
curl -s -m 5 "http://127.0.0.1:$PORT/health" && echo
echo "Logs: $LOGS"
