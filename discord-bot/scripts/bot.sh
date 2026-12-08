#!/bin/zsh
# The Kelus bot's chat side on this Mac.
#   zsh scripts/bot.sh link | token | register | up | down | status | logs
# The Discord bot token lives only in the macOS Keychain. The Worker key (BOT_API_KEY, made here, never typed) lives in
# ~/.config/kani/kelus-bot-api-key (owner-only) and as a secret of the kelus-discord Worker.
set -u
cd "${0:A:h}/.."
SERVICE=kelus-discord-bot
KEYFILE="$HOME/.config/kani/kelus-bot-api-key"
WORKER_DIR="${0:A:h}/../../discord-verify"
PIDFILE=data/bot.pid

saved_token() { security find-generic-password -a "$USER" -s "$SERVICE" -w 2>/dev/null; }
running() { [[ -f $PIDFILE ]] && kill -0 "$(cat $PIDFILE)" 2>/dev/null; }

case "${1:-}" in
  link)
    umask 077
    mkdir -p "${KEYFILE:h}"
    [[ -s $KEYFILE ]] || openssl rand -hex 32 | tr -d '\n' > "$KEYFILE"
    (cd "$WORKER_DIR" && wrangler secret put BOT_API_KEY < "$KEYFILE") && echo "Worker key saved (this Mac + the kelus-discord Worker)."
    ;;
  token)
    echo "Paste the Kelus bot token (Developer Portal → Kelus app → Bot → Token). Typing stays hidden; enter it twice."
    security add-generic-password -U -a "$USER" -s "$SERVICE" -l "Kelus Discord bot token" -w || exit 1
    echo "Saved in the macOS Keychain."
    read -q "reset?Did you press Reset Token to get it? Then the website needs the new one too. Update it now? [y/N] "
    echo
    if [[ $reset == y ]]; then
      saved_token | (cd "$WORKER_DIR" && wrangler secret put DISCORD_BOT_TOKEN) && echo "The kelus-discord Worker has the new token."
    fi
    ;;
  register)
    [[ -s $KEYFILE ]] || { echo "No Worker key: run npm run link first."; exit 1; }
    BOT_API_KEY="$(cat "$KEYFILE")" node scripts/register.mjs
    ;;
  up)
    if running; then echo "Already running (pid $(cat $PIDFILE))."; exit 0; fi
    token="$(saved_token)" || { echo "No token saved: run npm run token first."; exit 1; }
    [[ -s $KEYFILE ]] || { echo "No Worker key: run npm run link first."; exit 1; }
    mkdir -p data
    # caffeinate -i keeps the Mac from idle-sleeping while the bot runs (it still stops if the lid closes).
    DISCORD_BOT_TOKEN="$token" BOT_API_KEY="$(cat "$KEYFILE")" \
      nohup caffeinate -i node --disable-warning=ExperimentalWarning src/bot.mjs >> data/bot.log 2>&1 &
    echo $! > $PIDFILE
    disown
    unset token
    sleep 5
    if running; then echo "Bot started (pid $(cat $PIDFILE))."; else echo "Bot stopped right away:"; fi
    tail -n 3 data/bot.log
    ;;
  down)
    if ! running; then echo "Not running."; rm -f $PIDFILE; exit 0; fi
    pid="$(cat $PIDFILE)"
    pkill -TERM -P "$pid" 2>/dev/null   # node, under caffeinate
    sleep 2
    kill "$pid" 2>/dev/null
    rm -f $PIDFILE
    echo "Bot stopped."
    ;;
  status)
    if running; then echo "Running (pid $(cat $PIDFILE))."; else echo "Not running."; fi
    [[ -f data/bot.log ]] && tail -n 5 data/bot.log
    ;;
  logs)
    tail -n 50 -f data/bot.log
    ;;
  *)
    echo "usage: zsh scripts/bot.sh link|token|register|up|down|status|logs"
    exit 1
    ;;
esac
