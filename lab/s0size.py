"""On the Cloud Key: time and check the installed search model at other sizes, through Keystone's own code: s0size.py FOLDER PICTURE..."""
import sys, time, numpy as np, onnxruntime as ort
sys.path.insert(0, "/opt/keystone"); from pathlib import Path; from PIL import Image
from keystone import ncnn_runtime as R
import inspect; print([n for n in dir(R) if "ession" in n], inspect.signature(getattr(R, [n for n in dir(R) if "ession" in n and n[0] != "_"][0])))
