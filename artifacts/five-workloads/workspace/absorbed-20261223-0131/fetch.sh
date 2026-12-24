set -ex
cd "$(dirname "$0")/.."
source env.sh
dir=absorbed-20261223-0131
mkdir -p "$dir"
rev=$(sed -n 's|^source = { git = "https://github.com/deepseek-ai/FlashMLA?rev=nv_dev#\([0-9a-f]*\)" }|\1|p' mcore/uv.lock)
test "$rev" = b7643bd54521f563b839b98289b5cd048c062ba2
cd "$dir"
git init FlashMLA
cd FlashMLA
git remote add origin https://github.com/deepseek-ai/FlashMLA.git
git fetch --depth=1 origin "$rev"
git checkout --detach FETCH_HEAD
git rev-parse HEAD
cat .gitmodules
git submodule update --init --recursive --depth=1
git submodule status --recursive
