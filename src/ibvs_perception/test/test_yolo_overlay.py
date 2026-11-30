"""Check GUI metadata without loading YOLO or starting a ROS node."""

import json
from types import SimpleNamespace

import pytest
from sensor_msgs.msg import Image

from ibvs_perception.yolo_detection import TargetBox
from ibvs_perception.yolo_target_detector import YoloTargetDetector


@pytest.mark.parametrize('selected, expected_box, confidence', [
    (TargetBox(128, 192, 512, 576, 0.95, 0), [0.1, 0.2, 0.3, 0.4], 0.95),
    (None, [], 0.0),
])
def test_detection_metadata_uses_original_image_coordinates(
    selected, expected_box, confidence,
) -> None:
    messages = []
    detector = SimpleNamespace(
        target_class='balloon',
        detection_pub=SimpleNamespace(publish=messages.append),
    )
    source = Image(width=1280, height=960)
    source.header.stamp.sec = 3
    source.header.stamp.nanosec = 7

    YoloTargetDetector._publish_detection(detector, source, selected, 20.0)

    assert len(messages) == 1
    payload = json.loads(messages[0].data)
    assert payload['box'] == pytest.approx(expected_box)
    assert payload['confidence'] == pytest.approx(confidence)
    assert payload['capture_ns'] == 3_000_000_007
    assert payload['label'] == 'balloon'
    assert payload['fps'] == 20.0
