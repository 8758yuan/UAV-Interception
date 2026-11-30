#include "IbvsCameraView.hh"

#include <gz/common/Console.hh>
#include <gz/gui/Application.hh>
#include <gz/plugin/Register.hh>
#include <QJsonDocument>
#include <QJsonObject>

CameraImageProvider::CameraImageProvider()
  : QQuickImageProvider(QQuickImageProvider::Image)
{
}

QImage CameraImageProvider::requestImage(
    const QString &, QSize *size, const QSize &)
{
  std::lock_guard<std::mutex> lock(this->mutex);
  *size = this->image.size();
  return this->image;
}

void CameraImageProvider::SetImage(QImage image)
{
  std::lock_guard<std::mutex> lock(this->mutex);
  this->image = std::move(image);
}

IbvsCameraView::~IbvsCameraView()
{
  for (const auto &topic : this->node.SubscribedTopics())
    this->node.Unsubscribe(topic);
  if (!this->providerName.isEmpty())
    gz::gui::App()->Engine()->removeImageProvider(this->providerName);
}

void IbvsCameraView::LoadConfig(const tinyxml2::XMLElement *element)
{
  this->providerName = this->CardItem()->objectName() + "ibvscamera";
  this->provider = new CameraImageProvider();
  gz::gui::App()->Engine()->addImageProvider(this->providerName, this->provider);
  this->node.Subscribe(element->FirstChildElement("topic")->GetText(),
                       &IbvsCameraView::OnImage, this);
  this->node.Subscribe(element->FirstChildElement("detections_topic")->GetText(),
                       &IbvsCameraView::OnDetection, this);
}

QVariantMap IbvsCameraView::Detection() const
{
  return this->detection;
}

void IbvsCameraView::OnImage(const gz::msgs::Image &message)
{
  if (message.pixel_format_type() != gz::msgs::PixelFormatType::RGB_INT8)
  {
    gzerr << "IBVS camera requires RGB_INT8, received "
          << message.pixel_format_type() << std::endl;
    return;
  }
  this->provider->SetImage(QImage(
      reinterpret_cast<const uchar *>(message.data().data()),
      message.width(), message.height(), message.step(), QImage::Format_RGB888).copy());
  QMetaObject::invokeMethod(this, [this]() { emit this->newImage(); },
                            Qt::QueuedConnection);
}

void IbvsCameraView::OnDetection(const gz::msgs::StringMsg &message)
{
  const auto document = QJsonDocument::fromJson(
      QByteArray::fromStdString(message.data()));
  if (!document.isObject())
    return;
  const auto observation = document.object().toVariantMap();
  QMetaObject::invokeMethod(this, [this, observation]() {
      this->detection = observation;
      emit this->detectionChanged();
    }, Qt::QueuedConnection);
}

GZ_ADD_PLUGIN(IbvsCameraView, gz::gui::Plugin)
