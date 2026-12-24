set -e
cd "$(dirname "$0")/.."
sub=timing-20261222-2029
bash queue.sh timing-A-ak bash accumulated.sh accumulated benchmark
bash queue.sh timing-A-ap bash "$sub/ap.sh" A-ap
bash queue.sh timing-A-tp bash "$sub/tt_time.sh" eight_tp
bash queue.sh timing-A-async bash "$sub/tt_time.sh" eight_async
bash queue.sh timing-B-async bash "$sub/tt_time.sh" eight_async
bash queue.sh timing-B-tp bash "$sub/tt_time.sh" eight_tp
bash queue.sh timing-B-ap bash "$sub/ap.sh" B-ap
bash queue.sh timing-B-ak bash accumulated.sh accumulated benchmark
