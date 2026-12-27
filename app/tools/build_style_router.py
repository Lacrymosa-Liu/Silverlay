"""Build the local style router from pinned Apache-2.0 Open Model Zoo weights.

Build-only dependencies are onnx==1.18.0 and (for verification) openvino==2025.2.0.
Pass previously downloaded FP32 IR files. This utility does not download them.
The editor uses its existing OpenCV DNN backend and needs neither build package.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree
import numpy as np

ID="age-gender-recognition-retail-0013"
BASE="https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/"+ID+"/FP32/"+ID
MANIFEST="https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/"+ID+"/model.yml"
EXPECTED=("ab3efa2de0566ceba6e1b3c55774ad9e93e71f9be81506df90d4e7a8055aa98673211af6ef91d848d78849c0cdcb72bc",
          "a84d760d1d287b7105879c5e93cf5ebd6cbbd34fa809068b118c6adefc62448fefd8d06322dd2266f5ed98b8dd3901fc")
DOC=("Derived from Intel Open Model Zoo "+ID+" (Apache License 2.0). "
     "Converted to ONNX with a variable batch. The age branch was removed. "
     "Only the two-way prob output is used for editable portrait style suggestions.")


def build(xml_file,weights):
    import onnx
    from onnx import helper as h,numpy_helper as n
    if tuple(hashlib.sha384(v).hexdigest() for v in (xml_file,weights))!=EXPECTED:
        raise ValueError("Source must match the FP32 Open Model Zoo release")
    root=ElementTree.fromstring(xml_file)
    layers={int(e.get("id")):e for e in root.find("layers")}
    def attr(i):
        return layers[i].find("data").attrib
    def nums(a):
        return [int(s) for s in a.split(",")]
    def tensor(i):
        cfg=attr(i)
        return np.frombuffer(weights,dtype="<f4",count=int(cfg["size"])//4,
                             offset=int(cfg["offset"])).reshape(nums(cfg["shape"]))
    source="data"
    arrays=[]
    graph=[]
    # IR layers 29..43 form the unused branch. Do not even load its tensors.
    for k,i in enumerate((2,8,14,20,25,45,50,55),1):
        assert layers[i].get("type")=="Convolution"
        config=attr(i)
        w=tensor(i-1)
        b=tensor(i+1).ravel()
        wn,bn=f"w{k}",f"b{k}"
        arrays.extend((n.from_array(w,wn),n.from_array(b,bn)))
        conv=f"conv{k}"
        graph.append(h.make_node("Conv",[source,wn,bn],[conv],name=conv,
                   kernel_shape=list(w.shape[-2:]),strides=nums(config["strides"]),
                   dilations=nums(config["dilations"]),pads=nums(config["pads_begin"]+","+config["pads_end"])))
        source=conv
        if k<=3:
            config=attr(i+3)
            out=f"pool{k}"
            graph.append(h.make_node("MaxPool",[source],[out],name=out,kernel_shape=nums(config["kernel"]),
                         strides=nums(config["strides"]),ceil_mode=1))
            source=out
        if k!=8:
            out=f"relu{k}"
            graph.append(h.make_node("Relu",[source],[out],name=out))
            source=out
    graph.append(h.make_node("Softmax",[source],["prob"],axis=1,name="prob"))
    f=onnx.TensorProto.FLOAT
    model=h.make_model(h.make_graph(graph,"SilverlayPortraitRouting",
              [h.make_tensor_value_info("data",f,["batch",3,62,62])],
              [h.make_tensor_value_info("prob",f,["batch",2,1,1])],initializer=arrays),
              producer_name="Silverlay",doc_string=DOC,opset_imports=[h.make_opsetid("",13)],ir_version=8)
    onnx.checker.check_model(model,full_check=True)
    return model.SerializeToString(deterministic=True)


def check(xml,weights,content):
    import openvino as ov
    import cv2
    core=ov.Core()
    model=core.read_model(str(xml),str(weights))
    net=core.compile_model(model,"CPU",{"INFERENCE_PRECISION_HINT":"f32","INFERENCE_NUM_THREADS":2})
    # Reference only the remaining output when comparing engines.
    ref=next(out for out in net.outputs if int(np.prod(out.shape))==2)
    cv_net=cv2.dnn.readNetFromONNX(np.frombuffer(content,np.uint8))
    rng=np.random.default_rng(714266)
    inputs=np.vstack([np.full((1,3,62,62),value,np.float32) for value in (0,55,125,209,255)]
                     +[rng.uniform(0.,255.,size=(14,3,62,62)).astype(np.float32)])
    truth=np.stack([net([x[None]])[ref].reshape(2) for x in inputs])
    def run(frames):
        cv_net.setInput(frames)
        return cv_net.forward().reshape(-1,2)
    errors=[float(abs(run(inputs[i:i+n])-truth[i:i+n]).max())
            for n in (1,2,4,6) for i in range(0,len(inputs),n)]
    if not np.isfinite(errors).all() or max(errors)>.0001:
        raise ValueError("Reference mismatch "+str(max(errors)))
    return dict(openvino=ov.__version__,opencv=cv2.__version__,samples=len(inputs),batches=[1,2,4,6],
                max_absolute_error=max(errors))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("xml",type=Path)
    p.add_argument("bin",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--verify",type=Path)
    a=p.parse_args()
    content=build(a.xml.read_bytes(),a.bin.read_bytes())
    manifest=dict(file="style_router.onnx",name=ID,author="Intel Corporation / Open Model Zoo",
         source=[BASE+".xml",BASE+".bin"],documentation=MANIFEST,source_sha384=EXPECTED,
         size_bytes=len(content),sha256=hashlib.sha256(content).hexdigest(),license="Apache-2.0",
         license_file="LICENSE-open-model-zoo.txt",modifications=DOC,
         limitations="Adult portraits only. A suggestion, never an identity record.")
    if a.verify:
        data=check(a.xml,a.bin,content)
        data.update(status="passed",sha256=manifest["sha256"])
        a.verify.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
        print(data)
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/manifest["file"]).write_bytes(content)
    (a.output/"style_router_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8")
    print(len(content),manifest["sha256"])


if __name__=="__main__":
    main()
