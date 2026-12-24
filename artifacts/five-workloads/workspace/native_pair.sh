set -eu
test "$(cat logs/tt-raw.exit)" = 0
bash queue.sh tt-fp32 bash native_four.sh four tt reference || echo "see tt-fp32.log"
bash queue.sh A-four-ak bash native_four.sh four ak A
bash queue.sh A-four-ap bash native_four.sh four ap A-ap ap2
bash queue.sh B-four-ap bash native_four.sh four ap B-ap ap2
bash queue.sh B-four-ak bash native_four.sh four ak B
