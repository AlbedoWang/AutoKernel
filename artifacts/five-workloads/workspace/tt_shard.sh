set -ex
cd eight
cp model.safetensors.index.json ../logs/unnumbered.index.json
mv model.safetensors model-00001-of-00001.safetensors
sed -i 's/"model.safetensors"/"model-00001-of-00001.safetensors"/g' model.safetensors.index.json
cp model.safetensors.index.json ../logs/
sha256sum config.json model*.safetensors model.safetensors.index.json
