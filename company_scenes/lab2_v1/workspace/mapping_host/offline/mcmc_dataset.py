"""Frozen metric stereo input for gsplat's unmodified example trainer.

Only the input interface is replaced. No world normalization, independent SfM,
camera refinement, invented feature tracks or per-image appearance fitting.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from geometry import CV_FROM_GL, right_camera


class Parser:
    def __init__(self, data_dir, factor=1, normalize=False, test_every=8):
        if factor != 1 or normalize:
            raise ValueError('Reference mapping requires full resolution and unchanged metric coordinates')
        self.data_dir = Path(data_dir)
        meta = json.loads((self.data_dir/'transforms.json').read_text())
        selection = json.loads((self.data_dir/'selection.json').read_text())
        self.frames = meta['frames']
        self.image_names = [f['file_path'] for f in self.frames]
        if len(set(self.image_names)) != len(self.image_names):
            raise ValueError('Duplicate exposure names')
        train, val = set(meta['train_filenames']), set(meta['val_filenames'])
        if not train or not val or train & val or train | val != set(self.image_names):
            raise ValueError('Train and validation exposures must form a disjoint complete partition')
        expected = {}
        for frame in selection['frames']:
            sides = []
            for side in ('left', 'right'):
                name = 'images/'+frame['id']+'_'+side+'.png'
                pose = np.array(frame['Twc_cv'])
                if side == 'right':
                    pose = right_camera(pose, selection['baseline_m'])
                expected[name] = pose
                sides.append(name in train)
            if sides[0] != sides[1]:
                raise ValueError('Stereo pairs must be held out together')
        if set(expected) != set(self.image_names):
            raise ValueError('Dataset does not cover the selected reference keyframes')
        self.camtoworlds = np.stack([np.asarray(f['transform_matrix']) @ CV_FROM_GL for f in self.frames])
        self.max_camera_matrix_difference = max(float(np.max(np.abs(pose-expected[name])))
            for name, pose in zip(self.image_names, self.camtoworlds))
        if not np.isfinite(self.camtoworlds).all() or self.max_camera_matrix_difference > 2e-6:
            raise ValueError('Parsed camera poses differ from final native ORB poses')
        K = np.array([[meta['fl_x'], 0, meta['cx']], [0, meta['fl_y'], meta['cy']], [0, 0, 1]], dtype=np.float32)
        if not np.allclose(K, selection['K'], atol=2e-5):
            raise ValueError('Dataset intrinsics differ from native rectified camera')
        self.image_paths = [str(self.data_dir/name) for name in self.image_names]
        self.camera_ids = [1]*len(self.frames)
        self.Ks_dict, self.imsize_dict = {1: K}, {1: (meta['w'], meta['h'])}
        self.params_dict, self.mask_dict = {1: np.empty(0)}, {1: None}
        self.splits = {'train': train, 'val': val, 'test': val}
        center = np.mean(self.camtoworlds[:, :3, 3], axis=0)
        self.scene_scale = max(.01, float(np.max(np.linalg.norm(self.camtoworlds[:, :3, 3]-center, axis=1))))
        self.transform = np.eye(4)
        self.extconf, self.bounds = {}, np.array([.01, 10.])
        from plyfile import PlyData
        vertices = PlyData.read(self.data_dir/'seed_points.ply')['vertex'].data
        self.points = np.stack([vertices[n] for n in ('x', 'y', 'z')], -1).astype(np.float32)
        self.points_rgb = np.stack([vertices[n] for n in ('red', 'green', 'blue')], -1).astype(np.uint8)
        if len(self.points) < 100 or not np.isfinite(self.points).all():
            raise ValueError('Invalid metric seed cloud')
        # A parent-process uint8 cache is shared with the trainer's loader workers.
        self.images = []
        for path in self.image_paths:
            image = cv2.imread(path)
            if image is None or image.shape[:2] != (meta['h'], meta['w']):
                raise ValueError('Missing image or unexpected image dimensions: '+path)
            self.images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


class Dataset:
    def __init__(self, parser, split='train', patch_size=None, load_depths=False):
        if patch_size is not None:
            raise ValueError('Reference training uses full RGB images')
        self.parser = parser
        self.indices = [i for i, name in enumerate(parser.image_names) if name in parser.splits[split]]
        self.depth_samples = {}
        self.stereo_only_depth_views = []
        if load_depths:
            for i in self.indices:
                depth = np.load(parser.data_dir/parser.frames[i]['depth_file_path'])
                valid = np.flatnonzero(np.isfinite(depth) & (depth > 0))
                if len(valid) < 16:
                    # Stationary keyframes can lack temporal parallax. Their
                    # raw predictions still passed independent left/right
                    # disparity consistency. Do not invent temporal support.
                    name = Path(parser.frames[i]['file_path']).with_suffix('.npy').name
                    depth = np.load(parser.data_dir/'raw_depth'/name)
                    valid = np.flatnonzero(np.isfinite(depth) & (depth > 0))
                    self.stereo_only_depth_views.append(parser.image_names[i])
                if len(valid) < 16:
                    raise ValueError('Too little independently supported stereo depth: '+parser.image_names[i])
                chosen = np.random.default_rng(42+i).choice(valid, 2048, replace=len(valid)<2048)
                y, x = np.unravel_index(chosen, depth.shape)
                self.depth_samples[i] = (np.stack([x, y], axis=-1).astype(np.float32), depth.reshape(-1)[chosen].astype(np.float32))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        import torch
        i = self.indices[item]
        result = dict(K=torch.from_numpy(self.parser.Ks_dict[1].copy()),
            camtoworld=torch.from_numpy(self.parser.camtoworlds[i].astype(np.float32)),
            image=torch.from_numpy(self.parser.images[i]), image_id=torch.tensor(item))
        if i in self.depth_samples:
            points, depths = self.depth_samples[i]
            result.update(points=torch.from_numpy(points), depths=torch.from_numpy(depths))
        return result
