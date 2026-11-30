"""Geometric route simplification must retain ordered turns and revisits."""
import unittest
import numpy as np
from mapping_host.mission.extract_demo_route import select_points,segment_error

class RouteTest(unittest.TestCase):
    def test_corners_revisits_and_shortcut_bound(self):
        corners=np.array([[0.,0,0],[3,0,0],[3,3,0],[0,3,0],[0,0,0],[3,0,0]])
        p=np.concatenate([np.linspace(a,b,31)[:-1] for a,b in zip(corners,corners[1:])]+[corners[-1:]])
        f=np.tile([1.,0,0],(len(p),1))
        ids=select_points(p,f,1.5,.05,np.pi/4)
        self.assertEqual(ids[0],0);self.assertEqual(ids[-1],len(p)-1)
        self.assertTrue(np.all(np.diff(ids)>0))
        self.assertTrue(any(np.allclose(p[i],[0,0,0]) for i in ids[1:]))
        self.assertLessEqual(max(np.linalg.norm(p[j]-p[i]) for i,j in zip(ids,ids[1:])),1.5+1e-9)
        self.assertLessEqual(max(segment_error(p[i:j+1]) for i,j in zip(ids,ids[1:])),.05+1e-9)
    def test_rotation_in_place_keeps_heading_samples(self):
        a=np.linspace(0,np.pi,31);p=np.zeros((31,3));f=np.stack([np.cos(a),np.sin(a),np.zeros_like(a)],1)
        ids=select_points(p,f,2.,.15,np.pi/4)
        self.assertGreaterEqual(len(ids),5)
        self.assertEqual(ids[-1],30)
    def test_unobserved_large_pose_jump_rejected(self):
        with self.assertRaisesRegex(ValueError,'pose gap'):
            select_points(np.array([[0.,0,0],[3,0,0]]),np.array([[1.,0,0],[1,0,0]]),2.,.15,np.pi/4)

if __name__=='__main__':unittest.main()
