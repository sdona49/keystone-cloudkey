cd ~/kslimit; export PATH=$PWD/v/bin:$PATH; rm -rf clip/S?x* clip/S?_*.onnx nc/S*
for s in 192 224 256 320; do for m in S0 S2 S3; do d=clip/${m}x$s; mkdir -p $d; python r2/lab/clip_size.py clip/$m/vision_model.onnx $d/vision_model.onnx $s 2>&1 | tail -1; [ -e $d/vision_model.onnx ] || continue; ln -sf ../$m/text_model.onnx $d/
  python r2/lab/clipq.py 500 ${m}x$s@$s 2>&1 | grep right
  cp $d/vision_model.onnx nc/${m}_$s.onnx; (cd nc; pnnx ${m}_$s.onnx "inputshape=[1,3,$s,$s]f32" > /tmp/pnnx.log 2>&1; rm -f ${m}_$s.onnx ${m}_$s.pnnx* ${m}_${s}_*.py; grep -c "^pnnx\|^aten\|^torch\|^F\.\|^Tensor" ${m}_$s.ncnn.param); done; done; echo ALLDONE
