# ponytail: logs memory each minute; kills the biggest trainer if the Mac runs short or one process balloons past 8 GB
cd "$(dirname "$0")/.."
while [ ! -f logs/net_big.done ]; do
  free=$(memory_pressure -Q | awk -F': ' '/percentage/{print $2+0}')
  rows=$(ps -axo pid=,rss=,command= | grep -E "net.py|examtest.py" | grep -v grep)
  echo "$(date +%H:%M) free=${free}% $(echo "$rows" | awk '{printf "pid%s=%.1fGB ", $1, $2/1048576}')" >> logs/mem_watch.log
  big=$(echo "$rows" | sort -k2 -rn | head -1)
  if [ -n "$big" ] && { [ "$free" -lt 10 ] || [ "$(echo "$big" | awk '{print $2}')" -gt 9437184 ]; }; then
    echo "$(date +%H:%M) KILLED $(echo "$big" | cut -c1-60)" >> logs/mem_watch.log
    kill "$(echo "$big" | awk '{print $1}')"
  fi
  sleep 60
done
