home=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
cd "$HOME/ak-efa-env"
source base-env.sh
cd "$home"
root=$home
export PYTHONPATH="$root/deps:$root/titan:$root/src:$HOME/ak-efa-env/ap:$root"
export HF_HOME="$root/hf" TORCHINDUCTOR_CACHE_DIR="$root/inductor" TRITON_CACHE_DIR="$root/triton"
