# Keep the original four-layer timing and separate output-ready replay.
patch -s --batch --fuzz=0 -p1 -d src < "$workload/../meter-training.patch"
cp "$workload"/../{rotary.py,central.py} "$workload"/*.py .
python -u rotary.py
mkdir layers
cp "$run/search/winner.json" layers/
cd layers
CUDA_VISIBLE_DEVICES="" python ../trace.py
