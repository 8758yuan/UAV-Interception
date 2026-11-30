#include <gz/gui/Application.hh>
#include <gz/common/Console.hh>
#include <gz/gui/Plugin.hh>
#include <gz/msgs/image.pb.h>
#include <gz/msgs/stringmsg.pb.h>
#include <gz/transport/Node.hh>
#include <QQuickImageProvider>
#include <cassert>
#include <chrono>
#include <cmath>
#include <functional>
#include <iostream>
#include <thread>

void WaitUntil(const std::function<bool()> &ready)
{
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!ready() && std::chrono::steady_clock::now() < deadline)
  {
    QCoreApplication::processEvents();
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  assert(ready());
}

int main(int argc, char **argv)
{
  assert(argc == 3);
  gz::common::Console::SetVerbosity(3);
  gz::gui::Application app(argc, argv, gz::gui::WindowType::kMainWindow);
  app.AddPluginPath(argv[1]);
  QString pluginName;
  QObject::connect(&app, &gz::gui::Application::PluginAdded,
      [&](const QString &name) { pluginName = name; });
  assert(app.LoadConfig(argv[2]));
  const auto plugin = app.PluginByName(pluginName.toStdString());
  assert(plugin);
  auto *provider = dynamic_cast<QQuickImageProvider *>(
      app.Engine()->imageProvider(pluginName + "ibvscamera"));
  assert(provider);
  auto *imageItem = plugin->PluginItem()->findChild<QQuickItem *>("cameraImage");
  auto *boxItem = plugin->PluginItem()->findChild<QQuickItem *>("targetBox");
  assert(imageItem && boxItem);

  gz::transport::Node node;
  auto camera = node.Advertise<gz::msgs::Image>(
      "/world/default/model/x500_mono_cam_0/link/camera_link/sensor/camera/image");
  auto detections = node.Advertise<gz::msgs::StringMsg>("/interception/vision/detections");
  WaitUntil([&]() { return camera.HasConnections() && detections.HasConnections(); });

  gz::msgs::Image image;
  image.set_width(1280);
  image.set_height(960);
  image.set_step(1280 * 3);
  image.set_pixel_format_type(gz::msgs::PixelFormatType::RGB_INT8);
  auto pixel = [&]() {
    QSize size;
    return provider->requestImage("test", &size, QSize()).pixelColor(0, 0);
  };
  image.set_data(std::string(1280 * 960 * 3, char(40)));
  camera.Publish(image);
  WaitUntil([&]() {
    QSize size;
    return provider->requestImage("test", &size, QSize()).width() == 1280;
  });
  assert(pixel() == QColor(40, 40, 40));
  assert(!boxItem->isVisible());

  gz::msgs::StringMsg detection;
  detection.set_data(R"({"box":[0.1,0.2,0.3,0.4],"label":"balloon","confidence":0.95,"fps":20.0})");
  detections.Publish(detection);
  WaitUntil([&]() {
    return boxItem->isVisible() && imageItem->property("paintedWidth").toDouble() > 0;
  });
  const double paintedWidth = imageItem->property("paintedWidth").toDouble();
  const double paintedHeight = imageItem->property("paintedHeight").toDouble();
  assert(std::abs((boxItem->x() + 1) / paintedWidth - 0.1) < 1e-6);
  assert(std::abs((boxItem->y() + 1) / paintedHeight - 0.2) < 1e-6);
  assert(std::abs((boxItem->width() - 2) / paintedWidth - 0.3) < 1e-6);
  assert(std::abs((boxItem->height() - 2) / paintedHeight - 0.4) < 1e-6);

  // Camera frames continue to change without another detection.
  const int firstSequence = imageItem->property("sequence").toInt();
  for (int value = 41; value <= 52; ++value)
  {
    image.set_data(std::string(1280 * 960 * 3, char(value)));
    camera.Publish(image);
    WaitUntil([&]() { return pixel() == QColor(value, value, value); });
  }
  WaitUntil([&]() {
    return imageItem->property("sequence").toInt() >= firstSequence + 12;
  });
  assert(boxItem->isVisible());

  // Detection coordinates can also update without another image.
  detection.set_data(R"({"box":[0.4,0.2,0.3,0.4],"label":"balloon","confidence":0.9,"fps":20.0})");
  detections.Publish(detection);
  WaitUntil([&]() { return std::abs((boxItem->x() + 1) / paintedWidth - 0.4) < 1e-6; });
  assert(pixel() == QColor(52, 52, 52));

  detection.set_data(R"({"box":[],"label":"balloon","confidence":0,"fps":20.0})");
  detections.Publish(detection);
  WaitUntil([&]() { return !boxItem->isVisible(); });
  assert(pixel() == QColor(52, 52, 52));
  std::cout << "PASS: original-resolution frames and boxes update independently; "
               "box scaling and lost-target clearing verified" << std::endl;
  return 0;
}
