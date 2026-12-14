#!/usr/bin/env bash
# THE PRINTER WEEK'S WATCHDOG. Called by a cron job with NO agent behind it (no credits spent): it says something
# ONLY when something is wrong, and says each thing once, until the run is well again.
#   well: the service is active and its last row is younger than 20 minutes: silent, and what was said is forgotten.
#   said once: the run is complete; the run stopped itself; the run is down and the nurse is holding (the nurse's
#              last line in guard.log); the run is down for 15 minutes with nobody bringing it back; the service
#              is active but has written no row for 20 minutes.
# Exercised by hand with PRINTER_WATCH_OUT (a run folder) and PRINTER_WATCH_UNIT (a service name) pointing elsewhere.
export XDG_RUNTIME_DIR=/run/user/$(id -u)
ROOT=/home/riju279/Documents/code/Chintak
O="${PRINTER_WATCH_OUT:-$ROOT/runs/printer/week_b_then_a}"
UNIT="${PRINTER_WATCH_UNIT:-printer-week}"
NAME="${PRINTER_WATCH_NAME:-PRINTER WEEK}"                  # how each message begins (PAPER RECIPE for the recipe run)
QUIET="${PRINTER_WATCH_QUIET:-20}"                          # minutes: a row older than this, with the service active, is a stuck run
SAID="$O/.watch_said"
say() {                                                     # each thing once: the same message is not repeated
  [ "$(cat "$SAID" 2>/dev/null)" = "$1" ] && exit 0
  echo "$1" > "$SAID"
  echo "$1"
  exit 0
}
age() { echo $(( ( $(date +%s) - $(stat -c %Y "$O/rows.jsonl" 2>/dev/null || date +%s) ) / 60 )); }
[ -f "$O/summary.json" ] && say "${NAME}: the run is COMPLETE. Its summary is in $O. The reading page has the end of it."
[ -f "$O/STOP_REASON.txt" ] && say "${NAME}: the run STOPPED ITSELF: $(head -c 300 "$O/STOP_REASON.txt"). The hold is the owner's: nothing relaunches it by itself."
active=$(systemctl --user is-active "$UNIT" 2>/dev/null)
minutes=$(age)
if [ "$active" = "active" ] && [ "$minutes" -lt "$QUIET" ]; then
  rm -f "$SAID"                                            # well again: what was said is forgotten
  exit 0
fi
[ "$active" = "active" ] && say "${NAME}: the service is active but its last row is ${minutes} minutes old: the run may be stuck."
last=$(tail -n 1 "$O/guard.log" 2>/dev/null)
case "$last" in
  *hold:*) say "${NAME}: the run is DOWN and the nurse is HOLDING. The nurse's last line: $last" ;;
esac
[ "$minutes" -ge 15 ] && say "${NAME}: the run is DOWN for ${minutes} minutes and nobody has brought it back. Read $O/guard.log and run.log."
exit 0
