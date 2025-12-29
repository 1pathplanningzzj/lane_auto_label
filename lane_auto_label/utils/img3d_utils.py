from img3d import IMG3D

def pack_img3d_pose_dummy(pose):
        """ 
        Pack a dummy img3d, following the rule that 
        global=img3d's car, ego=img3d's cam, and pose=img3d's cam extrinsic 
        """
        params = {}
        params.update(pose)
        params.update(dict(
            fx=0, fy=0, cx=0, cy=0, coeff=[0]*5
        ))
        img3d_pose_dummy = IMG3D(params)
        return img3d_pose_dummy
    
def transform_pts_global2ego(gloabl_pts, ego_pose):
        """ 
            Tansform points from gloabl coord to ego coord by pose info
            global_pts: [N, 3] array
        """
        img3d_pose_dummmy = pack_img3d_pose_dummy(ego_pose)
        ego_pts = img3d_pose_dummmy.car2cam(gloabl_pts)
        return ego_pts