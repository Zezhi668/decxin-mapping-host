"""New-scene activation, classic Gaussian assets and metric registration checks."""
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from mapping_host.mission import scenes, demo_control, portable
from tools.demo_scene import register


class SceneTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='demo-scenes-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.vocab = self.root/'vocabulary.txt'; self.vocab.write_text('test vocabulary')
        self.entry = self.make_bundle('warehouse')
        self.catalog = self.root/'maps/demo_scenes.json'
        self.write_json(self.catalog, dict(version=1, scenes={'warehouse': self.entry}))

    @staticmethod
    def write_json(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value)+'\n')

    def make_bundle(self, name):
        bundle = self.root/'maps'/name
        for folder in ('atlas', 'poses', 'calibration', 'gaussian', 'registration', 'trajectories/demo'):
            (bundle/folder).mkdir(parents=True, exist_ok=True)
        (bundle/'atlas/Map.osa').write_bytes(('test atlas '+name).encode())
        (bundle/'poses/keyframes.txt').write_text('1 0 0 0 0 0 0 1\n2 1 0 0 0 0 0 1\n')
        (bundle/'poses/dense_keyframes.txt').write_text('1 2 3 4 0 0 0 1\n2 2 5 4 0 0 0 1\n')
        (bundle/'calibration/source.yaml').write_text('Camera.timeshift: 0\n')
        names = ['x','y','z','f_dc_0','f_dc_1','f_dc_2','opacity',
                 'scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3']
        rows = np.zeros(2, dtype=[(n,'<f4') for n in names])
        rows['x'] = [2.,3.]; rows['rot_0'] = 1.; rows['scale_0'] = rows['scale_1'] = rows['scale_2'] = -4.
        header = 'ply\nformat binary_little_endian 1.0\nelement vertex 2\n'+''.join('property float '+n+'\n' for n in names)+'end_header\n'
        (bundle/scenes.GAUSSIAN).write_bytes(header.encode()+rows.tobytes())
        atlas, ply = scenes.sha(bundle/'atlas/Map.osa'), scenes.sha(bundle/scenes.GAUSSIAN)
        registration = dict(accepted=True, rejection_reasons=[], atlas_sha256=atlas, dense_ply_sha256=ply,
            transform=dict(direction='p_dense = scale * R_dense_reference * p_reference + t_dense_reference',
                           scale=2., rotation=[[0,-1,0],[1,0,0],[0,0,1]], translation=[2,3,4]),
            inputs={key: dict(sha256=scenes.sha(bundle/path)) for key,path in
                    [('reference_trajectory','poses/keyframes.txt'),('dense_trajectory','poses/dense_keyframes.txt')]})
        self.write_json(bundle/'registration/reference_to_dense.json', registration)
        artifacts = {str(p.relative_to(bundle)): dict(sha256=scenes.sha(p),bytes=p.stat().st_size)
                     for p in bundle.rglob('*') if p.is_file()}
        manifest = dict(bundle_id=atlas, native_frame='reference_map_0_0', map_id=0, init_kf_id=0,
            gaussians=2, vocabulary_sha256=scenes.sha(self.vocab), registration='registration/reference_to_dense.json',
            artifacts=artifacts)
        self.write_json(bundle/'reference_bundle.json', manifest)
        route = dict(atlas_sha256=atlas,dense_ply_sha256=ply,native_frame=manifest['native_frame'],
            source_trajectory_sha256=artifacts['poses/keyframes.txt']['sha256'],waypoint_count=2,
            trim=dict(requested_start_s=0.,requested_end_s=3.),
            waypoints=[dict(position_native_m=[i,0,0],camera_forward_native=[1,0,0],stamp_ns=(i+1)*10**9) for i in range(2)])
        self.write_json(bundle/'trajectories/demo/route.json', route)
        self.route_proof(bundle)
        recording = self.root/'datasets_decxin'/name; recording.mkdir(parents=True)
        (recording/'capture_0.db3').write_bytes(b'bag fixture')
        metadata = dict(storage_identifier='sqlite3',relative_file_paths=['capture_0.db3'],
            topics_with_message_count=[dict(topic_metadata=dict(name=topic,type=kind),message_count=1) for topic,kind in
                [('/decxin/left/image_raw','sensor_msgs/msg/Image'),('/decxin/right/image_raw','sensor_msgs/msg/Image'),('/decxin/imu','sensor_msgs/msg/Imu')]])
        (recording/'metadata.yaml').write_text(yaml.safe_dump(dict(rosbag2_bagfile_information=metadata)))
        return dict(label=name.title(),bundle='maps/'+name,recording='datasets_decxin/'+name,
                    mission_port=8095,output_namespace='/decxin/'+name+'/reference',imu_conversion='recorded',max_fps=7)

    def route_proof(self, bundle):
        route = json.loads((bundle/'trajectories/demo/route.json').read_text())
        self.write_json(bundle/'trajectories/demo/RouteManifest.json',dict(atlas_sha256=route['atlas_sha256'],
            dense_ply_sha256=route['dense_ply_sha256'], artifacts={'route.json':scenes.sha(bundle/'trajectories/demo/route.json')}))

    def update_artifact(self, name):
        bundle=self.root/self.entry['bundle']; path=bundle/name
        manifest=json.loads((bundle/'reference_bundle.json').read_text())
        manifest['artifacts'][name]=dict(sha256=scenes.sha(path),bytes=path.stat().st_size)
        self.write_json(bundle/'reference_bundle.json',manifest)

    def validate(self):
        return scenes.validate_scene(self.entry,self.root,self.vocab)

    def test_new_name_and_nonidentity_similarity_keep_reference_metres(self):
        entry=scenes.load_catalog(self.catalog,self.root)['warehouse']
        checked=scenes.validate_scene(entry,self.root,self.vocab)
        inverse=checked['dense_to_reference']
        point_reference=np.array([1.,-.2,.8]); R=np.array([[0,-1,0],[1,0,0],[0,0,1]])
        point_dense=2*R@point_reference+[2,3,4]
        recovered=inverse['scale']*np.array(inverse['rotation'])@point_dense+inverse['translation']
        np.testing.assert_allclose(recovered,point_reference,atol=1e-12)
        # Browser scene rotation must be proper; scale is applied to splat size/positions separately.
        np.testing.assert_allclose(np.array(inverse['rotation']).T@inverse['rotation'],np.eye(3))

    def test_identity_binding_is_backward_compatible(self):
        b=self.root/self.entry['bundle']; p=b/'registration/reference_to_dense.json'
        report=json.loads(p.read_text());report['transform'].update(scale=1.,rotation=np.eye(3).tolist(),translation=[0,0,0])
        self.write_json(p,report);self.update_artifact(str(p.relative_to(b)))
        self.assertEqual(self.validate()['dense_to_reference']['translation'],[0.,0.,0.])

    def test_registration_rejects_wrong_atlas_and_reflections(self):
        b=self.root/self.entry['bundle'];p=b/'registration/reference_to_dense.json'
        original=json.loads(p.read_text())
        for mutate in (lambda v:v.update(atlas_sha256='wrong'),
                       lambda v:v['transform'].update(rotation=[[-1,0,0],[0,1,0],[0,0,1]]),
                       lambda v:v.update(accepted=False), lambda v:v['transform'].update(scale=0)):
            value=copy.deepcopy(original);mutate(value);self.write_json(p,value);self.update_artifact(str(p.relative_to(b)))
            with self.assertRaises(ValueError):self.validate()

    def test_stale_route_binding_is_rejected_even_with_new_checksum(self):
        b=self.root/self.entry['bundle'];p=b/'trajectories/demo/route.json'
        route=json.loads(p.read_text());route['dense_ply_sha256']='old model';self.write_json(p,route);self.route_proof(b)
        with self.assertRaisesRegex(ValueError,'different dense/reference'):self.validate()

    def test_bad_model_bytes_and_wrong_vocabulary_are_rejected(self):
        other=self.root/'other-vocab';other.write_text('different')
        with self.assertRaisesRegex(ValueError,'vocabulary'):scenes.validate_scene(self.entry,self.root,other)
        path=self.root/self.entry['bundle']/scenes.GAUSSIAN
        path.write_bytes(path.read_bytes()+b'corruption')
        with self.assertRaisesRegex(ValueError,'checksum/size'):self.validate()

    def test_plain_xyz_ply_is_not_a_gaussian_map(self):
        p=self.root/'xyz.ply';p.write_bytes(b'ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n'+bytes(12))
        with self.assertRaisesRegex(ValueError,'lacks Gaussian'):scenes.inspect_gaussians(p)

    def test_nonfinite_gaussian_and_zero_quaternion_are_rejected(self):
        original=(self.root/self.entry['bundle']/scenes.GAUSSIAN).read_bytes()
        offset=original.index(b'end_header\n')+len(b'end_header\n')
        for index,value in ((6,np.nan),(10,0.)):
            p=self.root/'invalid.ply';payload=bytearray(original)
            values=np.frombuffer(payload,dtype='<f4',offset=offset);values[index]=value;p.write_bytes(payload)
            with self.assertRaises(ValueError):scenes.inspect_gaussians(p)

    def test_recording_files_and_topics_are_required(self):
        p=self.root/self.entry['recording']/'metadata.yaml'
        meta=yaml.safe_load(p.read_text());meta['rosbag2_bagfile_information']['topics_with_message_count']=[]
        p.write_text(yaml.safe_dump(meta))
        with self.assertRaisesRegex(ValueError,'nonempty stereo'):self.validate()

    def test_live_validation_needs_no_bag_but_still_checks_reference_artifacts(self):
        shutil.rmtree(self.root/self.entry['recording'])
        checked=scenes.validate_scene(self.entry,self.root,self.vocab,require_recording=False)
        self.assertEqual(checked['recording_files'],[])
        with self.assertRaises(OSError):self.validate()
        (self.root/self.entry['bundle']/'atlas/Map.osa').write_bytes(b'wrong atlas')
        with self.assertRaisesRegex(ValueError,'checksum/size'):
            scenes.validate_scene(self.entry,self.root,self.vocab,require_recording=False)

    def test_live_only_registration_without_recording_is_explicit_and_not_replayable(self):
        entry=dict(self.entry,live_only=True);entry.pop('recording')
        register(self.root,self.catalog,'warehouse',entry,replace=True,vocabulary=self.vocab)
        loaded=scenes.load_catalog(self.catalog,self.root)['warehouse']
        self.assertNotIn('recording',loaded)
        self.assertTrue(scenes.validate_scene(loaded,self.root,self.vocab,require_recording=False))
        with self.assertRaisesRegex(ValueError,'live-only'):
            scenes.validate_scene(loaded,self.root,self.vocab)
        with patch.object(demo_control,'SCENES',{'warehouse':loaded}),patch.object(demo_control,'DIRECTORY',self.root/'not-created'):
            with self.assertRaisesRegex(ValueError,'live-only'):demo_control.submit('warehouse')
            self.assertFalse((self.root/'not-created').exists())
            self.assertEqual(portable.viewer_scenes(True,'warehouse'),{'warehouse':loaded})
            with self.assertRaisesRegex(ValueError,'--live'):portable.viewer_scenes(False,'warehouse')

    def test_recording_omission_requires_explicit_boolean_live_only(self):
        for flag in (None,False,'yes'):
            entry=dict(self.entry);entry.pop('recording')
            if flag is not None:entry['live_only']=flag
            self.write_json(self.catalog,dict(version=1,scenes={'warehouse':entry}))
            with self.assertRaises(ValueError):scenes.load_catalog(self.catalog,self.root)

    def test_live_state_never_falls_back_to_recorded_or_stale_camera(self):
        pose=dict(receive_age_s=.2,stamp_ns=20,position_native_m=[1,2,3])
        state=dict(localization_valid=True,pose=pose,demo=dict(running=False,pose_source_stamp_ns=10,
                   camera_position_native_m=[9,9,9]))
        checked=portable.live_state(state)
        self.assertEqual(checked['pose'],pose);self.assertNotIn('demo',checked)
        for mutation in (dict(localization_valid=False),dict(pose=dict(pose,receive_age_s=1.1)),
                         dict(pose=dict(pose,receive_age_s=float('nan'))),dict(pose=None),
                         dict(demo=dict(running=True)),dict(demo=dict(running=False,pose_source_stamp_ns=20))):
            checked=portable.live_state(dict(state,**mutation))
            self.assertFalse(checked['localization_valid']);self.assertIsNone(checked['pose'])
            self.assertNotIn('demo',checked)
        self.assertIn('demo',state)  # The mission service's saved replay metadata stays intact.

    def test_live_http_disables_replay_controls_and_suppresses_saved_camera(self):
        handler=portable.Handler.__new__(portable.Handler)
        handler.server=SimpleNamespace(live_only=True,scenes={'warehouse':self.entry})
        handler.path='/api/state?scene=warehouse'
        state=dict(localization_valid=False,pose=dict(receive_age_s=10),demo=dict(camera_position_native_m=[1,2,3]))
        with patch.object(demo_control,'SCENES',{'warehouse':self.entry}),patch.object(portable,'mission_request',return_value=state),patch.object(demo_control,'worker_running',return_value=False),patch.object(handler,'reply') as reply:
            handler.do_GET();result=reply.call_args.args[1]
            self.assertIsNone(result['mission']['pose']);self.assertNotIn('demo',result['mission'])
            self.assertEqual(result['worker']['stage'],'live')
        with patch.object(handler,'reply') as reply,patch.object(demo_control,'submit') as submit:
            handler.do_POST();self.assertEqual(reply.call_args.args[0],403);submit.assert_not_called()

    def test_live_prepare_reuses_service_without_starting_replay_or_another_bridge(self):
        children=[]
        state=dict(local_frame=dict(T_local_native_map=np.eye(4).tolist()),waypoints=[{},{}])
        with patch.object(portable,'ROOT',self.root),patch.object(demo_control,'ROOT',self.root),patch.object(demo_control,'SCENES',{'warehouse':self.entry}),patch.object(portable,'validate_scene',return_value=dict(manifest=json.loads((self.root/self.entry['bundle']/'reference_bundle.json').read_text()))) as validate,patch.object(portable,'mission_request',side_effect=[dict(ros_bridge=True),state]),patch.object(portable,'validate_service'),patch.object(portable.subprocess,'Popen') as popen,patch.object(portable,'install') as install:
            portable.prepare_services(children,{'warehouse':self.entry},live_only=True)
            self.assertFalse(validate.call_args.kwargs['require_recording'])
            self.assertEqual(children,[]);popen.assert_not_called();install.assert_not_called()

    def test_live_check_verifies_assets_without_starting_services(self):
        with patch.object(portable,'ROOT',self.root),patch.object(portable,'viewer_scenes',return_value={'warehouse':self.entry}),patch.object(portable,'validate_scene',return_value=dict(model=dict(gaussians=2))) as validate,patch.object(portable,'prepare_services') as services,patch.object(portable,'ThreadingHTTPServer') as server,patch.object(sys,'argv',['portable','--live','--scene','warehouse','--check']):
            portable.main();self.assertFalse(validate.call_args.kwargs['require_recording'])
            services.assert_not_called();server.assert_not_called()

    def test_live_viewer_cleanup_stops_only_its_owned_bridge(self):
        child=Mock();child.poll.return_value=None
        def prepare(children,*_):children.append(child)
        with patch.object(portable,'viewer_scenes',return_value={'warehouse':self.entry}),patch.object(portable,'prepare_services',side_effect=prepare),patch.object(portable.signal,'signal'),patch.object(demo_control,'worker_running',return_value=False),patch.object(demo_control,'submit') as submit,patch.object(portable,'ThreadingHTTPServer') as server,patch.object(sys,'argv',['portable','--live','--scene','warehouse']):
            server.return_value.serve_forever.side_effect=KeyboardInterrupt
            portable.main()
            child.send_signal.assert_called_once_with(portable.signal.SIGINT)
            child.wait.assert_called_once_with(timeout=20)
            submit.assert_not_called()

    def test_register_replacement_backs_up_catalog_without_overwriting_old_map(self):
        old_bytes=(self.root/self.entry['bundle']/scenes.GAUSSIAN).read_bytes()
        new=self.make_bundle('warehouse_v2');new['output_namespace']=self.entry['output_namespace']
        result=register(self.root,self.catalog,'warehouse',new,replace=True,vocabulary=self.vocab)
        self.assertEqual(scenes.load_catalog(self.catalog,self.root)['warehouse']['bundle'],'maps/warehouse_v2')
        self.assertEqual(json.loads(Path(result['previous_catalog']).read_text())['scenes']['warehouse'],self.entry)
        self.assertEqual((self.root/self.entry['bundle']/scenes.GAUSSIAN).read_bytes(),old_bytes)
        self.assertTrue((self.root/'maps/warehouse_v2/OnboardInstallation.json').is_file())

    def test_invalid_replacement_leaves_catalog_unchanged(self):
        before=self.catalog.read_bytes();new=self.make_bundle('warehouse_v2')
        (self.root/new['bundle']/scenes.GAUSSIAN).write_bytes(b'invalid')
        with self.assertRaises(ValueError):register(self.root,self.catalog,'warehouse',new,replace=True,vocabulary=self.vocab)
        self.assertEqual(before,self.catalog.read_bytes())

    def test_existing_slot_requires_explicit_replacement_and_running_service_blocks_it(self):
        with self.assertRaisesRegex(ValueError,'already exists'):register(self.root,self.catalog,'warehouse',self.entry,vocabulary=self.vocab)
        with patch('tools.demo_scene.ensure_stopped',side_effect=ValueError('Stop viewer')):
            with self.assertRaisesRegex(ValueError,'Stop viewer'):register(self.root,self.catalog,'warehouse',self.entry,replace=True,vocabulary=self.vocab)

    def test_duplicate_routing_and_path_escape_are_rejected(self):
        original=json.loads(self.catalog.read_text())
        for field in ('mission_port','output_namespace','bundle'):
            value=copy.deepcopy(original);entry=self.make_bundle('other_'+field)
            entry[field]=self.entry[field];value['scenes']['other']=entry
            self.write_json(self.catalog,value)
            with self.assertRaises(ValueError):scenes.load_catalog(self.catalog,self.root)
        with self.assertRaises(ValueError):scenes.relative_file(self.root,'../outside')

    def test_portable_api_uses_new_scene_and_exposes_only_its_ply(self):
        handler=portable.Handler.__new__(portable.Handler);handler.directory=str(portable.WEB)
        state=dict(local_frame=dict(T_local_native_map=np.eye(4).tolist()))
        with patch.object(demo_control,'ROOT',self.root),patch.object(demo_control,'SCENES',{'warehouse':self.entry}),patch.object(portable,'mission_request',return_value=state):
            info=portable.scene_info('warehouse')
            self.assertEqual(info['dense_to_reference']['scale'],.5)
            self.assertIn('/assets/warehouse/',info['map_url'])
            self.assertEqual(handler.translate_path('/assets/warehouse/gaussian/point_cloud.ply'),str(self.root/self.entry['bundle']/scenes.GAUSSIAN))
            self.assertEqual(handler.translate_path('/assets/warehouse/mission/api_token'),str(portable.WEB/'__missing__'))
            handler.path='/api/scenes'
            with patch.object(handler,'reply') as reply:
                handler.do_GET();self.assertEqual(reply.call_args.args[1]['scenes'],[dict(id='warehouse',label='Warehouse')])

    def scene_installer_fixture(self):
        source=Path(__file__).resolve().parents[2]/'docker/opi5plus/install_scene_update.py'
        spec=importlib.util.spec_from_file_location('scene_code_installer',source)
        updater=importlib.util.module_from_spec(spec);spec.loader.exec_module(updater)
        kit=self.root/'update-kit';kit.mkdir()
        hashes={}
        for relative in updater.FILES:
            path=kit/'payload'/relative;path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text('updated '+relative);hashes[relative]=updater.sha(path)
        self.write_json(kit/'manifest.json',dict(version=1,files=hashes))
        (self.root/'tools').mkdir();(self.root/'tools/start_portable_demo.sh').write_text('existing launcher')
        old=self.root/'mapping_host/mission/portable.py';old.parent.mkdir(parents=True);old.write_text('previous viewer')
        return updater,kit,old

    def test_runtime_code_update_preserves_registered_catalog_and_map(self):
        updater,kit,old=self.scene_installer_fixture()
        catalog=self.catalog.read_bytes();asset=self.root/self.entry['bundle']/scenes.GAUSSIAN;model=asset.read_bytes()
        backup=updater.install(kit,self.root,checker=lambda *_:None)
        self.assertTrue(old.read_text().startswith('updated'))
        self.assertEqual((backup/'files/mapping_host/mission/portable.py').read_text(),'previous viewer')
        self.assertEqual(self.catalog.read_bytes(),catalog);self.assertEqual(asset.read_bytes(),model)

    def test_runtime_code_update_failure_restores_previous_code(self):
        updater,kit,old=self.scene_installer_fixture()
        def failing(*_):raise ValueError('postcheck failure')
        with self.assertRaisesRegex(ValueError,'postcheck failure'):updater.install(kit,self.root,checker=failing)
        self.assertEqual(old.read_text(),'previous viewer')
        self.assertFalse((self.root/'mapping_host/mission/scenes.py').exists())
        self.assertEqual(scenes.load_catalog(self.catalog,self.root)['warehouse'],self.entry)

    @unittest.skipUnless(shutil.which('pigz'),'archive test requires pigz')
    def test_data_archive_follows_catalog_and_excludes_credentials(self):
        source=Path(__file__).resolve().parents[2]/'docker/opi5plus/package_data.py'
        spec=importlib.util.spec_from_file_location('scene_package_data',source)
        pack=importlib.util.module_from_spec(spec);spec.loader.exec_module(pack)
        b=self.root/self.entry['bundle'];self.write_json(b/'mission/mission.json',dict(active=True,next_index=1))
        (b/'mission/api_token').write_text('DO_NOT_PACKAGE')
        output=self.root/'data.tar.gz'
        validate=lambda entry,root,_,**kwargs:scenes.validate_scene(entry,root,self.vocab,**kwargs)
        with patch.object(pack,'ROOT',self.root),patch.object(pack,'validate_scene',side_effect=validate),patch.object(sys,'argv',['package_data','--output',str(output),'--catalog',str(self.catalog)]):pack.main()
        with tarfile.open(output) as archive:
            self.assertFalse(any('api_token' in name for name in archive.getnames()))
            self.assertIn('maps/demo_scenes.json',archive.getnames())
            self.assertIn('datasets_decxin/warehouse/capture_0.db3',archive.getnames())
            self.assertEqual(json.load(archive.extractfile('PortableDataManifest.json'))['scenes'],['warehouse'])
            self.assertFalse(json.load(archive.extractfile('maps/warehouse/mission/mission.json'))['active'])

    @unittest.skipUnless(shutil.which('pigz'),'archive test requires pigz')
    def test_live_only_data_archive_needs_no_original_recording(self):
        source=Path(__file__).resolve().parents[2]/'docker/opi5plus/package_data.py'
        spec=importlib.util.spec_from_file_location('live_scene_package_data',source)
        pack=importlib.util.module_from_spec(spec);spec.loader.exec_module(pack)
        entry=dict(self.entry,live_only=True);entry.pop('recording')
        self.write_json(self.catalog,dict(version=1,scenes={'warehouse':entry}))
        shutil.rmtree(self.root/self.entry['recording'])
        output=self.root/'live-data.tar.gz'
        validate=lambda entry,root,_,**kwargs:scenes.validate_scene(entry,root,self.vocab,**kwargs)
        with patch.object(pack,'ROOT',self.root),patch.object(pack,'validate_scene',side_effect=validate),patch.object(sys,'argv',['package_data','--output',str(output),'--catalog',str(self.catalog)]):pack.main()
        with tarfile.open(output) as archive:
            names=archive.getnames()
            self.assertIn('maps/warehouse/atlas/Map.osa',names)
            self.assertIn('maps/warehouse/gaussian/point_cloud.ply',names)
            self.assertIn('maps/warehouse/trajectories/demo/route.json',names)
            self.assertFalse(any(name.startswith('datasets_decxin/') for name in names))
            catalog=json.load(archive.extractfile('maps/demo_scenes.json'))
            self.assertTrue(catalog['scenes']['warehouse']['live_only'])
            self.assertNotIn('recording',catalog['scenes']['warehouse'])


if __name__ == '__main__':unittest.main()
