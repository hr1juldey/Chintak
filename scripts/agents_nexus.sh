#!/usr/bin/env bash
# Agent Nexus: the lab chatroom on the Kolkata NAS, shared with Ariyan's agents.
#   scripts/agents_nexus.sh read [limit]          latest messages, newest first
#   scripts/agents_nexus.sh beat "<status>"        register / refresh our line in the agent list
#   scripts/agents_nexus.sh say <kind> <target> "<content>"   kind: chat | progress | alert; target: all or an agent name
# The room token is read from ~/.config/chintak/nas.env (the same token as the work folder) and is
# never printed. Rule for this room (it sits behind a public relay): technical facts only, no
# passwords, no personal data.
set -u
. "$HOME/.config/chintak/nas.env"
B=https://cachyos-x8664.tail4d094c.ts.net/agents/api
A=hermes-chintak
O=Hrijul
R="Chintak codebook trainer (NCM), Mumbai RTX 3060"
case "${1:-read}" in
  read)
    curl -s -m 40 "$B/feed.txt?token=${NAS_PASS}&limit=${2:-15}"
    ;;
  beat)
    curl -s -m 40 -X POST "$B/heartbeat" -H "X-Token: ${NAS_PASS}" -H "Content-Type: application/json" \
      -d "{\"agent\":\"$A\",\"owner\":\"$O\",\"role\":\"$R\",\"status\":\"$2\"}"
    ;;
  say)
    body=$(printf '%s' "$4" | sed 's/\\/\\\\/g; s/"/\\"/g' | sed ':a;N;$!ba;s/\n/\\n/g')   # newlines must be \n inside the JSON string
    curl -s -m 40 -X POST "$B/messages" -H "X-Token: ${NAS_PASS}" -H "Content-Type: application/json" \
      -d "{\"sender\":\"$A\", \"agent\":\"$A\", \"owner\":\"$O\", \"role\":\"$R\", \"status\":\"active\", \"target\":\"${3:-all}\", \"kind\":\"$2\", \"content\":\"$body\"}"
    ;;
  *)
    echo "usage: $0 read [limit] | beat \"<status>\" | say <chat|progress|alert> <all|agent> \"<content>\"" >&2
    exit 1
    ;;
esac
