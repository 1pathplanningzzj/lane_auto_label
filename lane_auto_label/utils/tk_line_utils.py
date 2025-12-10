from trunk_lane_devkit.data_type import *


LineCatsAll = [
    "lane_lines", 
    "cross_points",
    "curbs",
    "stop_lines",
    "cross_walks",
]
LineCat2ClassName = {
    "lane_lines": LaneLine, 
    "cross_points": CrossPoint,
    "curbs": Curb,
    "stop_lines": StopLine,
    "cross_walks": CrossWalk,
}
LineClassName2Cat = {v: k for (k, v) in LineCat2ClassName.items()}

def collet_insts_from_frameinfo(frameinfo: FrameInfo, line_cats=None):
    
    if line_cats is None:
        line_cats = LineCatsAll
    
    insts = []
    for cat in line_cats:
        assert cat in LineCatsAll, f"{cat} is not supported in FrameInfo!"
        insts += frameinfo.get(cat)
        
    return insts

def assemble_frameinfo_from_insts(insts: List[TrafficLine], line_cats=None):
    """
        Inverse process of collet_insts_from_frameinfo
    """
    if line_cats is None:
        line_cats = LineCatsAll
    
    insts_dict = {x: [] for x in LineCatsAll}
    for inst in insts:
        cat = LineClassName2Cat[type(inst)]
        assert cat in LineCatsAll, f"{cat} is not supported in FrameInfo!"
        if cat not in line_cats:
            continue
        insts_dict[cat].append(inst)
    
    frameinfo = FrameInfo(**insts_dict)
    return frameinfo