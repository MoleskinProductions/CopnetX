from PIL import Image, ImageDraw
from copnetx.tools.ui_track import detect_rois, crop
from copnetx.tools.node_tracker import detect_nodes_and_wires
import os




# os.makedirs(".copnetx/debug", exist_ok=True)
# for i,f in enumerate(sorted(x for x in os.listdir(".copnetx/frames") if x.endswith(".png"))[660:696]):
#     im=Image.open(".copnetx/frames/"+f)
#     rois=detect_rois(im); net=crop(im, rois.get("network",(0,0,im.width,im.height))).convert("RGB")
#     nodes,_=detect_nodes_and_wires(net); d=ImageDraw.Draw(net)
#     for n in nodes:
#         x,y,w,h = n.bbox; d.rectangle([x,y,x+w,y+h], outline=255, width=2); d.text((x,y-10), f"{n.label_text} {int(n.confidence)}", fill=255)
#     net.save(f".copnetx/debug/net_{i:03d}.png")
# print("Wrote overlays to .copnetx/debug/")      



# import os
# from PIL import Image
# from copnetx.tools.ui_track import detect_rois, crop
# p=".copnetx/frames/"
# f=sorted(x for x in os.listdir(p) if x.endswith(".png"))[0]
# im=Image.open(p+f); rois=detect_rois(im)
# print("frame size:", im.size, "network:", rois["network"], "params:", rois.get("params"))
# net=crop(im, rois["network"]); print("net size:", net.size)



# from PIL import Image, ImageDraw
# from copnetx.tools.ui_track import detect_rois, crop
# from copnetx.tools.node_tracker import detect_nodes_and_wires
# import os
# os.makedirs(".copnetx/debug", exist_ok=True)
# frames = sorted(x for x in os.listdir(".copnetx/frames") if x.endswith(".png"))[300:355]
# for i,f in enumerate(frames):
#     im=Image.open(".copnetx/frames/"+f)
#     rois=detect_rois(im)
#     net=crop(im, rois.get("network",(0,0,im.width,im.height))).convert("RGB")
#     nodes,_=detect_nodes_and_wires(net); d=ImageDraw.Draw(net)
#     for n in nodes:
#         x,y,w,h = n.bbox
#         d.rectangle([w/2,h/2,w,h], outline=255, width=2)
#         d.text((x,y-12), f"{n.label_text} {int(n.confidence)}", fill=255)
#     net.save(f".copnetx/debug/net_{i:03d}.png")
# print("Wrote .copnetx/debug/*.png — open and check labels/boxes.")




# import os
# from PIL import Image
# from copnetx.tools.ui_track import detect_rois, crop
# from copnetx.tools.node_tracker import detect_nodes_and_wires

# frames = sorted([f for f in os.listdir(".copnetx/frames") if f.endswith(".png")])[50:150]
# for i,f in enumerate(frames):
#     im = Image.open(os.path.join(".copnetx/frames", f))
#     rois = detect_rois(im)
#     net = crop(im, rois.get("network",(0,0,im.width,im.height)))
#     nodes,_ = detect_nodes_and_wires(net)
#     print(f"{i:02d} {f}: nodes={len(nodes)}", [(n.label_text,int(n.confidence)) for n in nodes[:5]])



import os, json
from PIL import Image
from copnetx.tools.ui_track import load_rois_from_json
im = Image.open(".copnetx/frames/"+ (sorted([f for f in os.listdir(".copnetx/frames") if f.endswith(".png")])[88]))
rois = load_rois_from_json("rois.json", im)
print("Frame size:", im.size, "Loaded ROIs:", rois)
