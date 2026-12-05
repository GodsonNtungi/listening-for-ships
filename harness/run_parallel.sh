cd "$(dirname "$0")/.."
PY=${PY:-python3}
run() { tag=$1; shift; env "$@" V8_TAG=$tag $PY src/v8.py local --rich > logs/v8_local_$tag.log 2>&1; }
run tiled SA_WINDOWS=sa_windows_tiled.npz &
run phys V8_SPACE='{"p_phys":[0.3,0.7]}' &
wait
run tiled_phys SA_WINDOWS=sa_windows_tiled.npz V8_SPACE='{"p_phys":[0.3,0.7]}'
echo ALLDONE $(date) >> logs/run_rebuild.done
