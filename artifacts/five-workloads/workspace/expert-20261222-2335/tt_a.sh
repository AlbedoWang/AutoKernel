set -eu
cd "$(dirname "$0")/.."
sub=expert-20261222-2335
for cfg in tp async cp2 cp8;do
    bash queue.sh ex2-A-events-$cfg bash "$sub/tt.sh" "four_$cfg" tt_events
done
