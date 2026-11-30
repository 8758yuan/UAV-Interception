#ifndef IBVS_SIM_GUI_CAMERA_VIEW_HH_
#define IBVS_SIM_GUI_CAMERA_VIEW_HH_

#include <gz/gui/Plugin.hh>
#include <gz/msgs/image.pb.h>
#include <gz/msgs/stringmsg.pb.h>
#include <gz/transport/Node.hh>
#include <QQuickImageProvider>
#include <QVariantMap>
#include <mutex>

class CameraImageProvider : public QQuickImageProvider
{
  public: CameraImageProvider();
  public: QImage requestImage(const QString &, QSize *, const QSize &) override;
  public: void SetImage(QImage image);
  private: std::mutex mutex;
  private: QImage image;
};

class IbvsCameraView : public gz::gui::Plugin
{
  Q_OBJECT
  Q_PROPERTY(QVariantMap detection READ Detection NOTIFY detectionChanged)

  public: ~IbvsCameraView() override;
  public: QVariantMap Detection() const;
  signals: void newImage();
  signals: void detectionChanged();
  protected: void LoadConfig(const tinyxml2::XMLElement *element) override;
  private: void OnImage(const gz::msgs::Image &message);
  private: void OnDetection(const gz::msgs::StringMsg &message);
  private: gz::transport::Node node;
  private: CameraImageProvider *provider = nullptr;
  private: QString providerName;
  private: QVariantMap detection;
};

#endif
