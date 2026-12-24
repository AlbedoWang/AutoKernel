set -eu
bash install.sh >install.log 2>&1 || { echo $? >install.exit;tail -12 install.log;exit 1; }
echo 0 >install.exit
bash fa-build.sh >fa.log 2>&1 || { echo $? >fa.exit;tail -15 fa.log;exit 1; }
echo 0 >fa.exit
tools/bin/uv pip freeze --python training/bin/python >env.txt
