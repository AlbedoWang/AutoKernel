set -eu
case_name="$1"
bash queue.sh "A-$case_name-ak" bash mla_measure.sh "$case_name" A
bash queue.sh "A-$case_name-ap" bash restore_mla.sh "$case_name" A-ap
bash queue.sh "B-$case_name-ap" bash restore_mla.sh "$case_name" B-ap
bash queue.sh "B-$case_name-ak" bash mla_measure.sh "$case_name" B
