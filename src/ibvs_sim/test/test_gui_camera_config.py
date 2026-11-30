"""Regression checks for the manually controlled Gazebo user camera."""

from pathlib import Path
import xml.etree.ElementTree as ET

import pytest


@pytest.mark.parametrize('filename', [
    'camera_first_person.config', 'camera_3d_and_first_person.config',
])
def test_camera_overlay_uses_raw_images_and_separate_detections(filename) -> None:
    text = (Path(__file__).parents[1] / 'config' / filename).read_text()
    root = ET.fromstring('<config>' + text.split('?>', 1)[-1] + '</config>')
    camera = root.find("plugin[@name='IBVS Camera First Person']")
    assert camera.attrib['filename'] == 'IbvsCameraView'
    assert camera.findtext('topic').endswith('/camera_link/sensor/camera/image')
    assert camera.findtext('detections_topic') == '/interception/vision/detections'


def test_third_person_camera_remains_under_interactive_mouse_control() -> None:
    config = (
        Path(__file__).parents[1]
        / 'config'
        / 'camera_3d_and_first_person.config'
    ).read_text(encoding='utf-8')

    assert '<view_controller>orbit</view_controller>' in config
    assert 'filename="InteractiveViewControl"' in config
    assert 'filename="CameraTracking"' not in config


def test_px4_start_instructions_disable_automatic_camera_follow() -> None:
    instructions = (
        Path(__file__).parents[3] / '启动.md'
    ).read_text(encoding='utf-8')

    assert 'export PX4_GZ_NO_FOLLOW=1' in instructions
