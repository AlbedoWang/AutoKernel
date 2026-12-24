set -eux
fetch() {
  path=$1
  repo=$2
  pin=$3
  mkdir "$path"
  curl --retry 2 -fsSL "https://codeload.github.com/$repo/tar.gz/$pin" -o "$path.tgz"
  sha256sum "$path.tgz"
  tar -xf "$path.tgz" -C "$path" --strip-components=1
}
fetch titan pytorch/torchtitan d517bb37168456950619f2b8c302a3447721f6e6
fetch ap meta-pytorch/autoparallel 2bac0ef59652abf5204f3b72502398bff7ffcb54
fetch mcore NVIDIA/Megatron-LM 4d0b5b50bcb0eb9e07cf677fbadd605a750faade
