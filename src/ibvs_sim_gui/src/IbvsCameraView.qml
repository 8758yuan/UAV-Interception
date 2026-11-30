import QtQuick 2.9
import QtQuick.Layouts 1.3

Rectangle {
  id: view
  color: "black"
  anchors.fill: parent
  Layout.minimumWidth: 250
  Layout.minimumHeight: 200
  property string uniqueName: ""
  property var observation: IbvsCameraView.detection
  property var box: observation.box || []
  property bool hasBox: box.length === 4

  onParentChanged: {
    if (parent)
      uniqueName = parent.card().objectName + "ibvscamera";
  }

  Connections {
    target: IbvsCameraView
    function onNewImage() {
      cameraImage.sequence += 1;
      cameraImage.source = "image://" + view.uniqueName + "/" + cameraImage.sequence;
    }
  }

  Image {
    id: cameraImage
    objectName: "cameraImage"
    anchors.fill: parent
    fillMode: Image.PreserveAspectFit
    cache: false
    property int sequence: 0
  }

  Item {
    anchors.centerIn: cameraImage
    width: cameraImage.paintedWidth
    height: cameraImage.paintedHeight

    Rectangle {
      id: targetBox
      objectName: "targetBox"
      visible: view.hasBox
      // Keep the stroke outside the detection so small targets remain visible.
      x: view.hasBox ? view.box[0] * parent.width - border.width : 0
      y: view.hasBox ? view.box[1] * parent.height - border.width : 0
      width: view.hasBox ? view.box[2] * parent.width + 2 * border.width : 0
      height: view.hasBox ? view.box[3] * parent.height + 2 * border.width : 0
      color: "transparent"
      border.color: "#00ff00"
      border.width: 1
    }

    Text {
      x: view.hasBox ? targetBox.x : 10
      y: view.hasBox ? Math.max(0, targetBox.y - height) : 32
      text: view.hasBox
            ? view.observation.label + " " + Number(view.observation.confidence).toFixed(2)
            : (view.observation.label || "Target") + ": not detected"
      color: view.hasBox ? "#00ff00" : "red"
      font.pixelSize: 15
      style: Text.Outline
      styleColor: "black"
    }
  }

  Text {
    x: 10
    y: 10
    text: "YOLO " + Number(view.observation.fps || 0).toFixed(1) + " Hz"
    color: "cyan"
    font.pixelSize: 16
    style: Text.Outline
    styleColor: "black"
  }
}
