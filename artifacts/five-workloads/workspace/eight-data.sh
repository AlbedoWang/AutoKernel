set -ex
source env.sh
cd eight
export PYTHONPATH="$PWD/src:$PYTHONPATH" OMP_NUM_THREADS=16
head -2 data.sha256 | sha256sum -c -
python -u data.py
sha256sum tokenizer.json data.json weights.pt rotary.pt tokens.pt > actual.sha256
cat actual.sha256
sha256sum -c data.sha256
