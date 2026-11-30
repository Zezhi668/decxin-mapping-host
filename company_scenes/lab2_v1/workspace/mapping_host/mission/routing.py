"""Explicit scene routing shared by launchers and the mission bridge."""
import re


DEFAULT_OUTPUT_NAMESPACE = '/decxin/reference'


def output_namespace(value):
    """Accept an absolute ROS namespace with ordinary, unambiguous name tokens."""
    if not isinstance(value, str) or not re.fullmatch(r'(?:/[A-Za-z_][A-Za-z0-9_]*)+', value):
        raise ValueError('Output namespace must be an absolute ROS namespace, without a trailing slash')
    return value


def output_routes(namespace):
    namespace = output_namespace(namespace)
    # Keep historical frame names only for the explicit legacy namespace.
    frame_prefix = '' if namespace == DEFAULT_OUTPUT_NAMESPACE else namespace.lstrip('/')+'/'
    return dict(output_namespace=namespace,
        output_topics={name: namespace+'/'+name for name in
            ('mission', 'pose_enu', 'position_neu', 'next_waypoint')},
        output_frames=dict(enu=frame_prefix+'local_enu', neu=frame_prefix+'local_neu_position_only'))


def validate_service(info, *, map_id, namespace, ros_domain_id):
    """A planning API or a bridge in another ROS graph cannot serve live SLAM."""
    if info.get('map_id') != map_id:
        raise ValueError('The existing mission service uses a different reference map')
    if info.get('ros_bridge') is not True:
        raise ValueError('The existing mission service is not a ready ROS bridge (it may use --no-ros)')
    expected = output_routes(namespace)
    if any(info.get(key) != value for key, value in expected.items()):
        raise ValueError('The existing mission service uses a different ROS output namespace or routing')
    if info.get('ros_domain_id') != int(ros_domain_id):
        raise ValueError('The existing mission service uses a different ROS_DOMAIN_ID')
