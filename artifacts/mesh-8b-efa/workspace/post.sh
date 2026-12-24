set -eu
cd "$(dirname "$0")"
cp "$1"/{exterior.pkl.gz,case.pkl.gz,full8.json} "$2/eight/$3/"
sha256sum "$2/eight/$3/"{exterior.pkl.gz,case.pkl.gz,full8.json} > "logs/$1.gpu.sha256"
