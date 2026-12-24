set -eu
cd "$(dirname "$0")/.."
sub=expert-20261222-2335
for cfg in cp8 cp2 async tp;do
    bash queue.sh ex2-B-events-$cfg bash "$sub/tt.sh" "four_$cfg" tt_events
done
