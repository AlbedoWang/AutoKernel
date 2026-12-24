set -eux
source env.sh
n=$1
cd "$root/absorbed-20261223-0131/n$n/$2"
export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((n-1))) PYTHONPATH="$PWD/..:$PWD/metered:$PYTHONPATH"
script=native_four
if [[ $2 = lora ]];then script=four_measure;fi
sha256sum case.pkl.gz ../{c8-rotary.pt,four_measure.py,four_inputs.py,native_four.py,native_inputs.py,ap_measure.py}
mkdir "$3-$4"
python -m torch.distributed.run --standalone --nproc_per_node=$n "../$script.py" "$3-$4" "$3" ap-A
