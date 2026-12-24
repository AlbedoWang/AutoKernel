set -eu
case_name="$1"
frozen="$2"
bash queue.sh "A-$case_name-ak" bash four_measure.sh "$case_name" ak A
bash queue.sh "A-$case_name-ap" bash four_measure.sh "$case_name" ap A-ap "$frozen"
bash queue.sh "B-$case_name-ap" bash four_measure.sh "$case_name" ap B-ap "$frozen"
bash queue.sh "B-$case_name-ak" bash four_measure.sh "$case_name" ak B
