# On the VM: ncnn versions of the candidates, in nc/
cd ~/kslimit; mkdir -p nc; export PATH=$PWD/v/bin:$PATH
one() { # NAME ONNX SIZE
  cp $2 nc/$1.onnx; (cd nc; pnnx $1.onnx "inputshape=[1,3,$3,$3]f32" > $1.log 2>&1; rm -f $1.onnx $1.pnnx* ${1}_pnnx* ${1}_ncnn.py; ls -la $1.ncnn.* 2>&1 | awk '{print $5,$9}'; grep -c "^pnnx\|^aten\|^torch\|^F\." $1.ncnn.param); }
for s in 192 224 256; do one S0_$s clip/S0/vision_model.onnx $s; one S2_$s clip/S2/vision_model.onnx $s; one S3_$s clip/S3/vision_model.onnx $s; done
for s in 320 480 640; do one f05_$s $(find face/sc -name det_500m.onnx) $s; one f25_$s $(find face/m -name det_2.5g.onnx) $s; done
one f10_640 $(find face/l -name det_10g.onnx) 640
one r50 $(find face -name "w600k_r50.onnx" | head -1) 112
for s in 416 512 640; do one plate_$s lpr/plate_tiny.onnx $s; done
one yn det/yolox_nano.onnx 416; one yt det/yolox_tiny.onnx 416; one ys det/yolox_s.onnx 640
