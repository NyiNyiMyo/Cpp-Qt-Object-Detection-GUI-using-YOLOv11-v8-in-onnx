// ============================================================================
//  📟 Makers - YOLO Object Detection
//  YOLO Detection - Qt (ONNX)
//
//  Qt 6 (Widgets) + ONNX Runtime + OpenCV
//  Supports YOLOv8 / YOLO11 detection models exported to ONNX
//  (output [1, 4+nc, N] or the transposed [1, N, 4+nc]).
//
//  Modes : Image | Video | Webcam | Folder (random 4 -> 2x2 grid)
//  All application logic lives in this single file.
// ============================================================================
#ifdef _WIN32
#define NOMINMAX
#endif

// NOTE: ORT / OpenCV first, Qt after (avoids macro clashes).
#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <QtCore>
#include <QtGui>
#include <QtWidgets>

#if defined(_WIN32) && defined(NDEBUG)
#include <windows.h>          // only for FreeConsole() in Release builds
#endif

// ============================================================================
//  Theme (Qt style sheet)
// ============================================================================
static const char* kStyle = R"QSS(
QWidget { color:#e6e9f5; font-family:"Segoe UI","Inter","Noto Sans",sans-serif; font-size:13px; }
QMainWindow, QWidget#root { background:#0e1020; }
QLabel { background:transparent; }

QFrame#header {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #5b4bdb, stop:0.55 #3a7bd5, stop:1 #00b4a6);
    border-radius:18px;
}
QLabel#appTitle { font-size:24px; font-weight:800; color:white; }
QLabel#appSub   { font-size:12px; color:rgba(255,255,255,0.85); letter-spacing:1px; }
QLabel#chip     { background:rgba(0,0,0,0.28); border-radius:13px; padding:7px 16px; color:white; font-weight:600; }

QFrame#card, QFrame#toolbar { background:#161a2e; border:1px solid #262c4a; border-radius:14px; }
QLabel#cardTitle { font-size:11px; font-weight:800; color:#8f98c8; letter-spacing:2px; }
QLabel#muted     { color:#8b93b8; }
QLabel#valueBadge{ background:#232948; border-radius:8px; padding:2px 10px; color:#7cf5d4; font-weight:700; }
QLabel#statusChip{ background:#1a1f3c; border-radius:9px; padding:3px 10px; color:#cfd6ff; font-weight:600; }

QPushButton {
    background:#222845; border:1px solid #2f3659; border-radius:10px;
    padding:8px 16px; font-weight:600; color:#e6e9f5;
}
QPushButton:hover   { background:#2c3358; }
QPushButton:pressed { background:#1b2038; }
QPushButton[role="primary"] { background:qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #6c5ce7, stop:1 #4d7cfe); border:none; color:white; }
QPushButton[role="primary"]:hover { background:qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #7d6ff0, stop:1 #6290ff); }
QPushButton[role="success"] { background:#00b894; border:none; color:#04261f; }
QPushButton[role="success"]:hover { background:#10cfa8; }
QPushButton[role="warn"]    { background:#f5a623; border:none; color:#2b1a00; }
QPushButton[role="warn"]:hover { background:#ffb840; }
QPushButton[role="danger"]  { background:#e5565b; border:none; color:white; }
QPushButton[role="danger"]:hover { background:#f26b70; }
QPushButton[role="info"]    { background:#0fa3d8; border:none; color:white; }
QPushButton[role="info"]:hover { background:#2bb8ec; }
QPushButton[role="glass"]   { background:rgba(255,255,255,0.20); border:1px solid rgba(255,255,255,0.45); color:white; }
QPushButton[role="glass"]:hover { background:rgba(255,255,255,0.32); }
QPushButton:disabled, QPushButton[role]:disabled { background:#1a1e36; border:1px solid #232948; color:#5a6285; }

QTabWidget::pane { border:none; }
QTabBar::tab {
    background:#161a2e; color:#8b93b8; padding:11px 26px; margin-right:8px;
    border-radius:11px; font-weight:700; font-size:14px;
}
QTabBar::tab:hover:!selected { background:#20264a; color:#dfe3ff; }
QTabBar::tab:selected {
    background:qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #6c5ce7, stop:1 #3a7bd5); color:white;
}

QSlider::groove:horizontal { height:6px; background:#262c4a; border-radius:3px; }
QSlider::sub-page:horizontal { background:qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #6c5ce7, stop:1 #00cec9); border-radius:3px; }
QSlider::handle:horizontal { background:white; width:14px; height:14px; margin:-7px 0; border-radius:10px; border:3px solid #6c5ce7; }
QSlider::handle:horizontal:hover { border-color:#00cec9; }

QCheckBox { spacing:8px; color:#c3c9ea; }
QCheckBox::indicator { width:18px; height:18px; border-radius:5px; border:2px solid #3a4272; background:#12162c; }
QCheckBox::indicator:checked { background:#6c5ce7; border-color:#6c5ce7; }

QListWidget { background:transparent; border:none; outline:0; }
QListWidget::item { padding:7px 8px; border-radius:8px; margin:2px 0; }
QListWidget::item:hover { background:#1e2444; }
QListWidget::item:selected { background:#262d57; color:white; }

QScrollBar:vertical { background:transparent; width:10px; margin:2px; }
QScrollBar::handle:vertical { background:#2d3560; border-radius:4px; min-height:30px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; }

QStatusBar { background:#0b0d1b; color:#a9b1d6; border-top:1px solid #20254a; }
QStatusBar::item { border:none; }
QToolTip { background:#222845; color:white; border:1px solid #3a4272; padding:6px; }
QMessageBox, QDialog { background:#161a2e; }
)QSS";

// ============================================================================
//  Small helpers
// ============================================================================
static QColor classColor(int id)
{
    const double h = std::fmod(id * 0.61803398875, 1.0);          // golden-ratio hue walk
    const int s = (id % 3 == 0) ? 190 : 235;
    const int v = (id % 2) ? 235 : 255;
    return QColor::fromHsv(int(h * 359.0), s, v);
}

static cv::Mat loadMat(const QString& path)   // unicode-safe image loading
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) return {};
    QByteArray b = f.readAll();
    if (b.isEmpty()) return {};
    cv::Mat raw(1, b.size(), CV_8UC1, b.data());
    return cv::imdecode(raw, cv::IMREAD_COLOR);
}

static bool openCamera(cv::VideoCapture& c, int index)
{
#ifdef _WIN32
    return c.open(index, cv::CAP_DSHOW) && c.isOpened();
#else
    return c.open(index) && c.isOpened();
#endif
}

static QStringList collectImages(const QString& dir)
{
    static const QSet<QString> ok = { "jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff", "jfif" };
    QStringList out;
    QDirIterator it(dir, QDir::Files);
    while (it.hasNext()) {
        const QString p = it.next();
        if (ok.contains(QFileInfo(p).suffix().toLower())) out << p;
    }
    out.sort();
    return out;
}

// ============================================================================
//  YOLO detector (ONNX Runtime)
// ============================================================================
struct Det { cv::Rect2d box; int cls; float conf; };

struct Prediction {                 // raw network output, kept so sliders can re-decode instantly
    cv::Mat raw;                    // (4+nc) x N, float32
    float scale = 1.f, padX = 0.f, padY = 0.f;
    int imgW = 0, imgH = 0;
};

class Detector {
public:
    bool loaded() const { return session_ != nullptr; }
    const QString& modelName() const { return modelName_; }
    const QString& provider() const { return provider_; }
    int inW() const { return inW_; }
    int inH() const { return inH_; }
    int numClasses() const { return nc_; }
    QString name(int c) const {
        if (c >= 0 && c < (int)names_.size()) return QString::fromStdString(names_[c]);
        return QString("class %1").arg(c);
    }

    // Try the GPU (CUDA) first when requested; if the ORT build has no CUDA provider, the CUDA/cuDNN
    // DLLs are missing, or the first inference fails, silently fall back to the CPU provider.
    bool load(const QString& path, bool useGpu, QString& err)
    {
        bool cudaAvail = false;
        try {
            for (const std::string& pr : Ort::GetAvailableProviders())
                if (pr == "CUDAExecutionProvider") cudaAvail = true;
        }
        catch (...) {}

        std::vector<bool> plan;                       // true = CUDA attempt, false = CPU attempt
        if (useGpu && cudaAvail) plan.push_back(true);
        plan.push_back(false);

        QString lastErr;
        for (bool cuda : plan) {
            try {
                loadWith(path, cuda);
                if (cuda)         provider_ = "CUDA GPU";
                else if (useGpu)  provider_ = cudaAvail ? "CPU (GPU failed, fell back)" : "CPU (no CUDA in this ORT build)";
                else              provider_ = "CPU";
                return true;
            }
            catch (const std::exception& e) {
                lastErr = QString::fromUtf8(e.what());
                std::lock_guard<std::mutex> lk(mtx_);
                session_.reset();
            }
        }
        err = lastErr;
        return false;
    }

    Prediction forward(const cv::Mat& bgr)
    {
        std::lock_guard<std::mutex> lk(mtx_);
        Prediction p;
        p.imgW = bgr.cols; p.imgH = bgr.rows;

        // --- letterbox ---
        const float r = std::min(float(inW_) / bgr.cols, float(inH_) / bgr.rows);
        const int nw = std::max(1, int(std::round(bgr.cols * r)));
        const int nh = std::max(1, int(std::round(bgr.rows * r)));
        const int px = (inW_ - nw) / 2, py = (inH_ - nh) / 2;
        cv::Mat resized;
        cv::resize(bgr, resized, cv::Size(nw, nh), 0, 0, r < 1.f ? cv::INTER_AREA : cv::INTER_LINEAR);
        cv::Mat canvas(inH_, inW_, CV_8UC3, cv::Scalar(114, 114, 114));
        resized.copyTo(canvas(cv::Rect(px, py, nw, nh)));
        p.scale = r; p.padX = float(px); p.padY = float(py);

        // --- BGR->RGB, /255, HWC->CHW ---
        cv::Mat blob = cv::dnn::blobFromImage(canvas, 1.0 / 255.0, cv::Size(), cv::Scalar(), true, false, CV_32F);

        std::array<int64_t, 4> dims = { 1, 3, inH_, inW_ };
        Ort::MemoryInfo mi = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value in = Ort::Value::CreateTensor<float>(mi, reinterpret_cast<float*>(blob.data),
            blob.total(), dims.data(), dims.size());
        const char* inN[] = { inName_.c_str() };
        const char* outN[] = { outName_.c_str() };
        auto outs = session_->Run(Ort::RunOptions{ nullptr }, inN, &in, 1, outN, 1);

        auto shape = outs[0].GetTensorTypeAndShapeInfo().GetShape();
        if (shape.size() != 3) throw std::runtime_error("Unsupported output shape (expected 3 dims, e.g. [1,84,8400]).");
        float* data = outs[0].GetTensorMutableData<float>();
        const int a = int(shape[1]), b = int(shape[2]);
        if (a < b) p.raw = cv::Mat(a, b, CV_32F, data).clone();        // [4+nc, N]
        else       p.raw = cv::Mat(a, b, CV_32F, data).t();            // [N, 4+nc] -> transpose (copy)

        const int nc = p.raw.rows - 4;
        if (nc != nc_) { nc_ = nc; finalizeNames(); }
        return p;
    }

    std::vector<Det> decode(const Prediction& p, float confT, float iouT) const
    {
        std::vector<Det> out;
        if (p.raw.empty()) return out;
        const int ch = p.raw.rows, N = p.raw.cols, nc = ch - 4;
        if (nc <= 0) return out;

        std::vector<float> best(N, 0.f);
        std::vector<int> bid(N, 0);
        for (int c = 0; c < nc; ++c) {
            const float* row = p.raw.ptr<float>(4 + c);
            for (int i = 0; i < N; ++i)
                if (row[i] > best[i]) { best[i] = row[i]; bid[i] = c; }
        }
        const float* cx = p.raw.ptr<float>(0), * cy = p.raw.ptr<float>(1);
        const float* ww = p.raw.ptr<float>(2), * hh = p.raw.ptr<float>(3);

        std::vector<cv::Rect2d> boxes, nmsBoxes;
        std::vector<float> scores;
        std::vector<int> ids;
        const double off = std::max(p.imgW, p.imgH) + 10.0;           // class-aware NMS trick

        for (int i = 0; i < N; ++i) {
            if (best[i] < confT) continue;
            double x1 = (cx[i] - ww[i] / 2.0 - p.padX) / p.scale;
            double y1 = (cy[i] - hh[i] / 2.0 - p.padY) / p.scale;
            double x2 = (cx[i] + ww[i] / 2.0 - p.padX) / p.scale;
            double y2 = (cy[i] + hh[i] / 2.0 - p.padY) / p.scale;
            x1 = std::clamp(x1, 0.0, double(p.imgW)); x2 = std::clamp(x2, 0.0, double(p.imgW));
            y1 = std::clamp(y1, 0.0, double(p.imgH)); y2 = std::clamp(y2, 0.0, double(p.imgH));
            const double w = x2 - x1, h = y2 - y1;
            if (w <= 1.0 || h <= 1.0) continue;
            boxes.emplace_back(x1, y1, w, h);
            nmsBoxes.emplace_back(x1 + bid[i] * off, y1, w, h);
            scores.push_back(best[i]);
            ids.push_back(bid[i]);
        }
        std::vector<int> keep;
        cv::dnn::NMSBoxes(nmsBoxes, scores, confT, iouT, keep);
        out.reserve(keep.size());
        for (int k : keep) out.push_back({ boxes[k], ids[k], scores[k] });
        return out;
    }

private:
    void loadWith(const QString& path, bool cuda)     // throws on any failure
    {
        Ort::SessionOptions so;
        const int hw = int(std::thread::hardware_concurrency());
        so.SetIntraOpNumThreads(std::max(1, hw / 2));
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (cuda) {
            OrtCUDAProviderOptions opt{};
            opt.device_id = 0;
            so.AppendExecutionProvider_CUDA(opt);     // throws if CUDA provider cannot be loaded
        }
#ifdef _WIN32
        std::wstring mp = path.toStdWString();
#else
        std::string mp = path.toStdString();
#endif
        auto sess = std::make_unique<Ort::Session>(env_, mp.c_str(), so);
        Ort::AllocatorWithDefaultOptions alloc;

        std::string inName = sess->GetInputNameAllocated(0, alloc).get();
        std::string outName = sess->GetOutputNameAllocated(0, alloc).get();

        int iw = 640, ih = 640;
        auto ish = sess->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (ish.size() == 4) {
            if (ish[2] > 0) ih = int(ish[2]);
            if (ish[3] > 0) iw = int(ish[3]);
        }

        std::vector<std::string> meta;
        try {   // Ultralytics stores class names in the ONNX metadata
            Ort::ModelMetadata md = sess->GetModelMetadata();
            auto v = md.LookupCustomMetadataMapAllocated("names", alloc);
            if (v) meta = parseNames(QString::fromUtf8(v.get()));
        }
        catch (...) {}

        {
            std::lock_guard<std::mutex> lk(mtx_);
            session_ = std::move(sess);
            inName_ = inName; outName_ = outName;
            inW_ = iw; inH_ = ih;
            metaNames_ = meta;
            modelName_ = QFileInfo(path).fileName();
            nc_ = 0; names_.clear();
        }
        cv::Mat dummy(inH_, inW_, CV_8UC3, cv::Scalar(114, 114, 114));   // warm-up (also catches CUDA/cuDNN errors)
        forward(dummy);
    }

    static std::vector<std::string> parseNames(const QString& s)
    {
        QRegularExpression re("(\\d+)\\s*:\\s*(?:'([^']*)'|\\\"([^\\\"]*)\\\")");
        std::map<int, std::string> m;
        auto it = re.globalMatch(s);
        while (it.hasNext()) {
            auto mt = it.next();
            const QString n = mt.captured(2).isEmpty() ? mt.captured(3) : mt.captured(2);
            m[mt.captured(1).toInt()] = n.toStdString();
        }
        std::vector<std::string> v;
        if (!m.empty() && m.rbegin()->first == int(m.size()) - 1)
            for (auto& kv : m) v.push_back(kv.second);
        return v;
    }

    void finalizeNames()
    {
        if (int(metaNames_.size()) == nc_) { names_ = metaNames_; return; }
        static const char* coco[] = {
            "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
            "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
            "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
            "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
            "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
            "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch",
            "potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard",
            "cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase",
            "scissors","teddy bear","hair drier","toothbrush" };
        names_.clear();
        if (nc_ == 80) for (auto* c : coco) names_.push_back(c);
        else for (int i = 0; i < nc_; ++i) names_.push_back("class " + std::to_string(i));
    }

    Ort::Env env_{ ORT_LOGGING_LEVEL_WARNING, "MakersYOLO" };
    std::unique_ptr<Ort::Session> session_;
    std::string inName_, outName_;
    int inW_ = 640, inH_ = 640, nc_ = 0;
    std::vector<std::string> names_, metaNames_;
    QString modelName_, provider_ = "CPU";
    std::mutex mtx_;
};

// ============================================================================
//  Drawing: boxes + labels + FPS badge (QPainter -> anti-aliased, resolution-aware)
// ============================================================================
static QImage annotate(const cv::Mat& bgr, const std::vector<Det>& dets, const Detector& d, double fps = -1.0)
{
    QImage tmp(bgr.data, bgr.cols, bgr.rows, int(bgr.step), QImage::Format_BGR888);
    QImage img = tmp.convertToFormat(QImage::Format_RGB32);          // deep copy
    QPainter p(&img);
    p.setRenderHints(QPainter::Antialiasing | QPainter::TextAntialiasing);

    const double s = std::max(1.0, std::max(img.width(), img.height()) / 800.0);
    QFont font("Segoe UI");
    font.setPixelSize(int(15 * s));
    font.setBold(true);
    p.setFont(font);
    const QFontMetrics fm(font);

    for (const Det& dt : dets) {
        const QColor c = classColor(dt.cls);
        const QRectF r(dt.box.x, dt.box.y, dt.box.width, dt.box.height);

        QPen pen(c, 2.6 * s);
        pen.setJoinStyle(Qt::MiterJoin);
        p.setPen(pen);
        p.setBrush(QColor(c.red(), c.green(), c.blue(), 30));
        p.drawRect(r);

        const QString label = QString("%1 %2").arg(d.name(dt.cls)).arg(dt.conf, 0, 'f', 2);
        const double pad = 4.0 * s;
        const double lw = fm.horizontalAdvance(label) + 2 * pad;
        const double lh = fm.height() + pad;
        double lx = std::min(r.left(), img.width() - lw);
        double ly = r.top() - lh;
        if (ly < 0) ly = r.top();
        const QRectF lr(std::max(0.0, lx), ly, lw, lh);

        p.setPen(Qt::NoPen);
        p.setBrush(c);
        p.drawRoundedRect(lr, 4 * s, 4 * s);
        p.setPen(c.lightness() > 150 ? QColor("#101010") : QColor("#ffffff"));
        p.drawText(lr, Qt::AlignCenter, label);
    }

    if (fps >= 0.0) {
        QFont f2 = font;
        f2.setPixelSize(int(19 * s));
        p.setFont(f2);
        const QString t = fps > 0.0 ? QString("FPS  %1").arg(fps, 0, 'f', 1) : QString("FPS  --");
        const QFontMetrics fm2(f2);
        const QRectF br(12 * s, 12 * s, fm2.horizontalAdvance(t) + 24 * s, fm2.height() + 12 * s);
        p.setPen(QPen(QColor(124, 245, 212, 200), 1.5 * s));
        p.setBrush(QColor(10, 12, 28, 205));
        p.drawRoundedRect(br, 10 * s, 10 * s);
        p.setPen(QColor("#7cf5d4"));
        p.drawText(br, Qt::AlignCenter, t);
    }
    p.end();
    return img;
}

// ============================================================================
//  Image view widget (smooth, aspect-preserving, HiDPI-sharp)
// ============================================================================
class ImageView : public QWidget {
public:
    ImageView(QString icon, QString hint, QWidget* parent = nullptr)
        : QWidget(parent), icon_(std::move(icon)), hint_(std::move(hint))
    {
        setMinimumSize(160, 120);
        setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    }
    void setImage(const QImage& i) { img_ = i; cache_ = QPixmap(); update(); }
    void clearImage() { img_ = QImage(); cache_ = QPixmap(); caption_.clear(); update(); }
    bool hasImage() const { return !img_.isNull(); }
    void setCaption(const QString& c) { caption_ = c; update(); }

protected:
    void resizeEvent(QResizeEvent* e) override { cache_ = QPixmap(); QWidget::resizeEvent(e); }

    void paintEvent(QPaintEvent*) override
    {
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing);
        const QRectF r = QRectF(rect()).adjusted(1, 1, -1, -1);
        QPainterPath path;
        path.addRoundedRect(r, 14, 14);
        QLinearGradient bg(r.topLeft(), r.bottomRight());
        bg.setColorAt(0, QColor("#0c0f1f"));
        bg.setColorAt(1, QColor("#121733"));
        p.fillPath(path, bg);

        if (img_.isNull()) {
            p.setPen(QPen(QColor("#2d3560"), 1.6, Qt::DashLine));
            p.drawPath(path);
            QFont f = font();
            f.setPixelSize(std::max(28, std::min(width(), height()) / 6));
            p.setFont(f);
            p.setPen(QColor("#6c75a8"));
            p.drawText(QRectF(r.left(), r.top(), r.width(), r.height() / 2 + 8),
                Qt::AlignHCenter | Qt::AlignBottom, icon_);
            f.setPixelSize(14);
            p.setFont(f);
            p.setPen(QColor("#7d86b5"));
            p.drawText(QRectF(r.left() + 12, r.center().y() + 18, r.width() - 24, r.height() / 2 - 18),
                Qt::AlignHCenter | Qt::AlignTop | Qt::TextWordWrap, hint_);
            return;
        }

        p.setPen(QPen(QColor("#262c4a"), 1));
        p.drawPath(path);
        p.setClipPath(path);

        const qreal dpr = devicePixelRatioF();
        if (cache_.isNull()) {
            const QSize avail(std::max(1, int((width() - 12) * dpr)), std::max(1, int((height() - 12) * dpr)));
            cache_ = QPixmap::fromImage(img_.scaled(avail, Qt::KeepAspectRatio, Qt::SmoothTransformation));
            cache_.setDevicePixelRatio(dpr);
        }
        const QSizeF ls = QSizeF(cache_.size()) / dpr;
        p.drawPixmap(QPointF((width() - ls.width()) / 2, (height() - ls.height()) / 2), cache_);

        if (!caption_.isEmpty()) {
            QFont f = font();
            f.setPixelSize(12);
            f.setBold(true);
            p.setFont(f);
            const QFontMetrics fm(f);
            QRectF cr(12, height() - 36, fm.horizontalAdvance(caption_) + 20, 24);
            p.setPen(Qt::NoPen);
            p.setBrush(QColor(10, 12, 28, 200));
            p.drawRoundedRect(cr, 8, 8);
            p.setPen(QColor("#dfe3ff"));
            p.drawText(cr, Qt::AlignCenter, caption_);
        }
    }

private:
    QString icon_, hint_, caption_;
    QImage img_;
    QPixmap cache_;
};

// ============================================================================
//  Worker thread for video / webcam (capture + inference + drawing off the UI thread)
// ============================================================================
// NOTE: no Q_OBJECT / signals on purpose -> this single .cpp needs NO moc step.
// Results are posted to the GUI thread with QMetaObject::invokeMethod(functor, QueuedConnection).
class CaptureWorker : public QThread {
public:
    enum Source { Video, Camera };
    using FrameCb = std::function<void(const QImage&, double, double, const QList<int>&)>;
    using FailCb = std::function<void(const QString&)>;

    // guiContext = a QObject living in the GUI thread (the main window); callbacks run there.
    CaptureWorker(Detector* d, Source s, QString path, int cam,
        std::atomic<float>* conf, std::atomic<float>* iou,
        QObject* guiContext, FrameCb onFrame, FailCb onFail)
        : QThread(nullptr), det_(d), src_(s), path_(std::move(path)), cam_(cam),
        conf_(conf), iou_(iou), ctx_(guiContext), onFrame_(std::move(onFrame)), onFail_(std::move(onFail)) {
    }

    void requestStop() { stop_ = true; paused_ = false; }
    void setPaused(bool p) { paused_ = p; }
    void ack() { pending_ = false; }

private:
    void postFail(const QString& m)
    {
        FailCb cb = onFail_;
        QMetaObject::invokeMethod(ctx_, [cb, m] { cb(m); }, Qt::QueuedConnection);
    }
    void postFrame(const QImage& img, double fps, double ms, const QList<int>& ids)
    {
        FrameCb cb = onFrame_;
        QMetaObject::invokeMethod(ctx_, [cb, img, fps, ms, ids] { cb(img, fps, ms, ids); }, Qt::QueuedConnection);
    }

protected:
    void run() override
    {
        cv::VideoCapture cap;
        bool ok = false;
        if (src_ == Video) {
            ok = cap.open(path_.toStdString());
        }
        else {
            ok = openCamera(cap, cam_);
            if (ok) { cap.set(cv::CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720); }
        }
        if (!ok) {
            postFail(src_ == Video ? QString("Could not open the video file.") : QString("Could not open camera #%1.").arg(cam_));
            return;
        }
        double srcFps = (src_ == Video) ? cap.get(cv::CAP_PROP_FPS) : 0.0;
        if (!(srcFps > 1.0 && srcFps < 241.0)) srcFps = 30.0;

        QElapsedTimer clock;  clock.start();
        qint64 lastStart = -1;
        double fps = 0.0;
        int misses = 0;

        try {
            while (!stop_) {
                if (paused_) { msleep(40); lastStart = -1; continue; }

                const qint64 t0 = clock.nsecsElapsed();
                cv::Mat frame;
                if (!cap.read(frame) || frame.empty()) {
                    if (src_ == Video) break;                                   // end of file
                    if (++misses > 40) { postFail("The camera stopped delivering frames."); break; }
                    msleep(20);
                    continue;
                }
                misses = 0;

                Prediction pred = det_->forward(frame);
                std::vector<Det> dets = det_->decode(pred, conf_->load(), iou_->load());
                const double inferMs = (clock.nsecsElapsed() - t0) / 1e6;

                if (lastStart >= 0) {
                    const double dt = (t0 - lastStart) / 1e9;
                    if (dt > 0) { const double inst = 1.0 / dt; fps = (fps <= 0.0) ? inst : 0.85 * fps + 0.15 * inst; }
                }
                lastStart = t0;

                if (!pending_.exchange(true)) {                                 // drop frames if UI is behind
                    QImage img = annotate(frame, dets, *det_, fps);
                    QList<int> ids;
                    for (const Det& d : dets) ids << d.cls;
                    postFrame(img, fps, inferMs, ids);
                }

                if (src_ == Video) {                                            // keep real-time pace
                    const double spent = (clock.nsecsElapsed() - t0) / 1e6;
                    const double target = 1000.0 / srcFps;
                    if (spent < target) msleep(ulong(target - spent));
                }
            }
        }
        catch (const std::exception& e) {
            postFail(QString("Inference error: %1").arg(e.what()));
        }
    }

private:
    Detector* det_;
    Source src_;
    QString path_;
    int cam_;
    std::atomic<float>* conf_;
    std::atomic<float>* iou_;
    QObject* ctx_;
    FrameCb onFrame_;
    FailCb onFail_;
    std::atomic<bool> stop_{ false }, paused_{ false }, pending_{ false };
};

// ============================================================================
//  Loading screen
// ============================================================================
class Splash : public QWidget {
public:
    Splash()
    {
        setWindowFlags(Qt::SplashScreen | Qt::FramelessWindowHint | Qt::WindowStaysOnTopHint);
        setAttribute(Qt::WA_TranslucentBackground);
        resize(720, 440);
        if (QScreen* sc = QGuiApplication::primaryScreen())
            move(sc->availableGeometry().center() - rect().center());
        QObject::connect(&timer_, &QTimer::timeout, [this] {
            shown_ += (target_ - shown_) * 0.10 + 0.25;
            if (shown_ > target_) shown_ = target_;
            phase_ += 0.05;
            update();
            });
        timer_.start(16);
    }

    void step(int pct, const QString& msg)
    {
        target_ = pct;
        msg_ = msg;
        QElapsedTimer t;  t.start();
        while (shown_ < target_ - 0.4 && t.elapsed() < 2500) {
            QCoreApplication::processEvents();
            QThread::msleep(6);
        }
    }

protected:
    void paintEvent(QPaintEvent*) override
    {
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing);
        const QRectF r = QRectF(rect()).adjusted(26, 26, -26, -26);

        p.setPen(Qt::NoPen);
        for (int i = 8; i >= 1; --i) {                                   // soft shadow
            p.setBrush(QColor(0, 0, 0, 14));
            p.drawRoundedRect(r.adjusted(-i * 1.6, -i * 1.6, i * 1.6, i * 1.6), 28 + i, 28 + i);
        }
        QLinearGradient g(r.topLeft(), r.bottomRight());
        g.setColorAt(0.0, QColor("#141635"));
        g.setColorAt(0.55, QColor("#2a1b6e"));
        g.setColorAt(1.0, QColor("#0a6b86"));
        p.setBrush(g);
        p.drawRoundedRect(r, 28, 28);

        p.save();
        p.setClipRect(r);
        p.setBrush(QColor(255, 255, 255, 14));
        p.drawEllipse(QPointF(r.right() - 50 + 14 * std::sin(phase_), r.top() + 30), 170, 170);
        p.drawEllipse(QPointF(r.left() + 30, r.bottom() - 10 + 10 * std::cos(phase_)), 120, 120);
        p.restore();

        // logo badge
        const QRectF logo(r.left() + 44, r.top() + 50, 92, 92);
        QLinearGradient lg(logo.topLeft(), logo.bottomRight());
        lg.setColorAt(0, QColor("#6c5ce7"));
        lg.setColorAt(1, QColor("#00cec9"));
        p.setBrush(lg);
        p.drawRoundedRect(logo, 24, 24);
        QFont f("Segoe UI");
        f.setPixelSize(50);
        p.setFont(f);
        p.setPen(Qt::white);
        p.drawText(logo, Qt::AlignCenter, QStringLiteral("📟"));

        // titles
        f.setPixelSize(40);  f.setBold(true);
        p.setFont(f);
        p.drawText(QRectF(logo.right() + 24, logo.top() - 4, 460, 52), Qt::AlignLeft | Qt::AlignVCenter, "Makers");
        f.setPixelSize(20);  f.setBold(false);
        p.setFont(f);
        p.setPen(QColor(255, 255, 255, 225));
        p.drawText(QRectF(logo.right() + 24, logo.top() + 48, 460, 30), Qt::AlignLeft | Qt::AlignVCenter, "YOLO Object Detection");
        f.setPixelSize(13);
        p.setFont(f);
        p.setPen(QColor(255, 255, 255, 150));
        p.drawText(QRectF(r.left() + 46, logo.bottom() + 28, 560, 24), Qt::AlignLeft | Qt::AlignVCenter,
            "YOLO Detection - Qt (ONNX)   ·   Qt  ·  ONNX Runtime  ·  OpenCV");

        // progress
        const QRectF track(r.left() + 46, r.bottom() - 96, r.width() - 92, 10);
        p.setPen(Qt::NoPen);
        p.setBrush(QColor(255, 255, 255, 36));
        p.drawRoundedRect(track, 5, 5);
        QRectF fill = track;
        fill.setWidth(std::max(10.0, track.width() * shown_ / 100.0));
        QLinearGradient pg(fill.topLeft(), fill.topRight());
        pg.setColorAt(0, QColor("#7cf5d4"));
        pg.setColorAt(1, QColor("#7aa7ff"));
        p.setBrush(pg);
        p.drawRoundedRect(fill, 5, 5);

        f.setPixelSize(14);
        p.setFont(f);
        p.setPen(QColor(255, 255, 255, 220));
        p.drawText(QRectF(track.left(), track.bottom() + 12, track.width() - 70, 24), Qt::AlignLeft | Qt::AlignVCenter, msg_);
        p.drawText(QRectF(track.right() - 70, track.bottom() + 12, 70, 24), Qt::AlignRight | Qt::AlignVCenter,
            QString("%1%").arg(int(shown_)));
    }

private:
    QTimer timer_;
    double shown_ = 0, target_ = 0, phase_ = 0;
    QString msg_ = "Starting…";
};

// ============================================================================
//  Main window
// ============================================================================
static QPushButton* mkBtn(const QString& text, const QString& role, const QString& tip = QString())
{
    auto* b = new QPushButton(text);
    b->setProperty("role", role);
    b->setCursor(Qt::PointingHandCursor);
    b->setMinimumHeight(40);
    b->setToolTip(tip);
    return b;
}

static QFrame* makeToolbar(const QList<QWidget*>& items, QWidget* trailing = nullptr)
{
    auto* f = new QFrame;
    f->setObjectName("toolbar");
    auto* h = new QHBoxLayout(f);
    h->setContentsMargins(12, 10, 12, 10);
    h->setSpacing(10);
    for (auto* w : items) h->addWidget(w);
    h->addStretch(1);
    if (trailing) h->addWidget(trailing);
    return f;
}

static QWidget* makePage(QFrame* toolbar, QWidget* content)
{
    auto* w = new QWidget;
    auto* v = new QVBoxLayout(w);
    v->setContentsMargins(0, 0, 0, 0);
    v->setSpacing(12);
    v->addWidget(toolbar);
    v->addWidget(content, 1);
    return w;
}

class MainWindow : public QMainWindow {
public:
    MainWindow()
    {
        setWindowTitle("YOLO Detection - Qt (ONNX)");
        resize(1500, 900);
        setMinimumSize(1100, 700);
        buildUi();
        redecodeTimer_.setSingleShot(true);
        redecodeTimer_.setInterval(60);
        connect(&redecodeTimer_, &QTimer::timeout, this, [this] { redecode(); });
        updateButtons();
    }
    ~MainWindow() override { stopStream(vid_); stopStream(cam_); }

    void loadDefaultModel()
    {
        const QStringList dirs = { QCoreApplication::applicationDirPath(), QDir::currentPath(),
                                   QCoreApplication::applicationDirPath() + "/models" };
        const QStringList names = { "yolov8n.onnx", "yolo11n.onnx", "yolov8s.onnx", "yolo11s.onnx",
                                    "yolov8m.onnx", "yolo11m.onnx" };
        for (const QString& d : dirs)
            for (const QString& n : names) {
                const QString p = d + "/" + n;
                if (QFileInfo::exists(p) && loadModel(p, true)) return;
            }
        setStatus("No model loaded — click “Load model (ONNX)” to begin.");
    }

private:
    struct Stream { CaptureWorker* w = nullptr; quint64 gen = 0; bool paused = false; };
    struct Cell { QString path; cv::Mat img; Prediction pred; QImage result; };

    // ---------------------------------------------------------------- UI
    void buildUi()
    {
        auto* root = new QWidget;
        root->setObjectName("root");
        setCentralWidget(root);
        auto* v = new QVBoxLayout(root);
        v->setContentsMargins(16, 14, 16, 8);
        v->setSpacing(12);
        v->addWidget(buildHeader());

        auto* body = new QHBoxLayout;
        body->setSpacing(14);
        body->addWidget(buildSidebar());
        body->addWidget(buildTabs(), 1);
        v->addLayout(body, 1);

        stMode_ = new QLabel("Mode: Image");
        stModel_ = new QLabel("Model: —");
        stInfer_ = new QLabel("⏱ — ms");
        stFps_ = new QLabel("FPS —");
        for (auto* l : { stMode_, stModel_, stInfer_, stFps_ }) {
            l->setObjectName("statusChip");
            statusBar()->addPermanentWidget(l);
        }
        statusBar()->setSizeGripEnabled(false);
    }

    QWidget* buildHeader()
    {
        auto* f = new QFrame;
        f->setObjectName("header");
        auto* h = new QHBoxLayout(f);
        h->setContentsMargins(24, 14, 18, 14);

        auto* tv = new QVBoxLayout;
        tv->setSpacing(2);
        auto* title = new QLabel("📟 Makers - YOLO Object Detection");
        title->setObjectName("appTitle");
        auto* sub = new QLabel("YOLO Detection - Qt (ONNX)");
        sub->setObjectName("appSub");
        tv->addWidget(title);
        tv->addWidget(sub);
        h->addLayout(tv);
        h->addStretch(1);

        modelChip_ = new QLabel("🧠 No model loaded");
        modelChip_->setObjectName("chip");
        btnLoad_ = mkBtn("📂  Load model (ONNX)", "glass", "Load another YOLOv8 / YOLO11 .onnx model");
        h->addWidget(modelChip_);
        h->addSpacing(10);
        h->addWidget(btnLoad_);
        connect(btnLoad_, &QPushButton::clicked, this, [this] {
            const QString f = QFileDialog::getOpenFileName(this, "Load model (ONNX)", lastDir_,
                "ONNX models (*.onnx);;All files (*)");
            if (!f.isEmpty()) { lastDir_ = QFileInfo(f).absolutePath(); loadModel(f); }
            });
        return f;
    }

    QFrame* makeCard(const QString& title, QVBoxLayout*& lay)
    {
        auto* c = new QFrame;
        c->setObjectName("card");
        lay = new QVBoxLayout(c);
        lay->setContentsMargins(16, 14, 16, 16);
        lay->setSpacing(8);
        auto* t = new QLabel(title);
        t->setObjectName("cardTitle");
        lay->addWidget(t);
        return c;
    }

    QWidget* buildSidebar()
    {
        auto* side = new QWidget;
        side->setFixedWidth(330);
        auto* sv = new QVBoxLayout(side);
        sv->setContentsMargins(0, 0, 0, 0);
        sv->setSpacing(12);

        // --- model card
        QVBoxLayout* ml;
        sv->addWidget(makeCard("MODEL", ml));
        modelName_ = new QLabel("—");
        modelName_->setWordWrap(true);
        modelName_->setStyleSheet("font-size:15px; font-weight:700; color:white;");
        modelInfo_ = new QLabel("Load an ONNX model to start.");
        modelInfo_->setObjectName("muted");
        modelInfo_->setWordWrap(true);
        cudaChk_ = new QCheckBox("Use GPU (CUDA) - auto fallback to CPU");
        cudaChk_->setChecked(true);
        ml->addWidget(modelName_);
        ml->addWidget(modelInfo_);
        ml->addWidget(cudaChk_);
        connect(cudaChk_, &QCheckBox::toggled, this, [this] { if (!modelPath_.isEmpty()) loadModel(modelPath_); });

        // --- thresholds card
        QVBoxLayout* tl;
        sv->addWidget(makeCard("THRESHOLDS", tl));
        auto addSlider = [&](const QString& name, int val, QSlider*& s, QLabel*& badge) {
            auto* hb = new QHBoxLayout;
            hb->addWidget(new QLabel(name));
            hb->addStretch(1);
            badge = new QLabel;
            badge->setObjectName("valueBadge");
            hb->addWidget(badge);
            tl->addLayout(hb);
            s = new QSlider(Qt::Horizontal);
            s->setRange(1, 99);
            s->setValue(val);
            s->setCursor(Qt::PointingHandCursor);
            tl->addWidget(s);
            };
        addSlider("Confidence  (conf_thresh)", 25, confSlider_, confBadge_);
        addSlider("NMS IoU  (iou_thresh)", 55, iouSlider_, iouBadge_);
        confBadge_->setText("0.25");
        iouBadge_->setText("0.55");
        connect(confSlider_, &QSlider::valueChanged, this, [this](int v) {
            conf_ = v / 100.f; confBadge_->setText(QString::number(v / 100.0, 'f', 2)); redecodeTimer_.start();
            });
        connect(iouSlider_, &QSlider::valueChanged, this, [this](int v) {
            iou_ = v / 100.f; iouBadge_->setText(QString::number(v / 100.0, 'f', 2)); redecodeTimer_.start();
            });

        // --- detections card
        QVBoxLayout* dl;
        sv->addWidget(makeCard("DETECTIONS", dl), 1);
        detTotal_ = new QLabel("—");
        detTotal_->setObjectName("muted");
        detList_ = new QListWidget;
        detList_->setFocusPolicy(Qt::NoFocus);
        dl->addWidget(detTotal_);
        dl->addWidget(detList_, 1);
        return side;
    }

    void addTabPage(QWidget* page, const QString& label) { tabBar_->addTab(label); stack_->addWidget(page); }

    QWidget* buildTabs()
    {
        auto* box = new QWidget;
        auto* boxLay = new QVBoxLayout(box);
        boxLay->setContentsMargins(0, 0, 0, 0);
        boxLay->setSpacing(14);                       // clear gap between the tab row and the action-button row

        tabBar_ = new QTabBar;
        tabBar_->setDrawBase(false);
        tabBar_->setExpanding(false);
        tabBar_->setUsesScrollButtons(false);
        tabBar_->setCursor(Qt::PointingHandCursor);
        stack_ = new QStackedWidget;

        auto* tabRow = new QHBoxLayout;
        tabRow->setContentsMargins(0, 0, 0, 0);
        tabRow->addWidget(tabBar_);
        tabRow->addStretch(1);
        boxLay->addLayout(tabRow);
        boxLay->addWidget(stack_, 1);

        // ---------------- Image
        imgView_ = new ImageView("🖼", "Select an image to run detection\nJPG · PNG · BMP · WEBP · TIFF");
        btnImgSelect_ = mkBtn("🖼  Select Image", "primary");
        btnImgClear_ = mkBtn("🧹  Clear", "danger");
        btnImgSave_ = mkBtn("💾  Save Result", "success");
        addTabPage(makePage(makeToolbar({ btnImgSelect_, btnImgClear_, btnImgSave_ }), imgView_), "🖼  Image");

        // ---------------- Video
        vidView_ = new ImageView("🎞", "Select a video file to run detection\nMP4 · AVI · MOV · MKV · WEBM");
        btnVidSelect_ = mkBtn("🎞  Select Video", "primary");
        btnVidPlay_ = mkBtn("▶  Play", "success");
        btnVidStop_ = mkBtn("⏹  Stop", "danger");
        btnVidClear_ = mkBtn("🧹  Clear", "warn");
        addTabPage(makePage(makeToolbar({ btnVidSelect_, btnVidPlay_, btnVidStop_, btnVidClear_ }), vidView_), "🎞  Video");

        // ---------------- Webcam
        camView_ = new ImageView("📹", "Press “Start Webcam” for live detection");
        btnCamStart_ = mkBtn("📹  Start Webcam", "success");
        btnCamSwap_ = mkBtn("🔄  Swap Cam", "info", "Switch between built-in / USB cameras");
        btnCamStop_ = mkBtn("⏹  Stop", "danger");
        btnCamClear_ = mkBtn("🧹  Clear", "warn");
        btnCamCapture_ = mkBtn("📸  Capture", "primary", "Save the current annotated frame");
        btnCamRescan_ = mkBtn("🔍  Rescan", "neutral", "Look for available cameras");
        camLabel_ = new QLabel("📷 not scanned");
        camLabel_->setObjectName("muted");
        addTabPage(makePage(makeToolbar({ btnCamStart_, btnCamSwap_, btnCamStop_, btnCamClear_, btnCamCapture_, btnCamRescan_ },
            camLabel_), camView_), "📹  Webcam");

        // ---------------- Folder
        auto* grid = new QWidget;
        auto* gl = new QGridLayout(grid);
        gl->setContentsMargins(0, 0, 0, 0);
        gl->setSpacing(12);
        for (int i = 0; i < 4; ++i) {
            folderViews_[i] = new ImageView("🖼", QString("Slot %1").arg(i + 1));
            gl->addWidget(folderViews_[i], i / 2, i % 2);
        }
        gl->setRowStretch(0, 1); gl->setRowStretch(1, 1);
        gl->setColumnStretch(0, 1); gl->setColumnStretch(1, 1);
        btnFolderSelect_ = mkBtn("📁  Select Folder", "primary");
        btnFolderShuffle_ = mkBtn("🔀  Shuffle 4 Images", "info");
        btnFolderClear_ = mkBtn("🧹  Clear", "danger");
        btnFolderSave_ = mkBtn("💾  Save Result", "success");
        folderLabel_ = new QLabel("no folder selected");
        folderLabel_->setObjectName("muted");
        addTabPage(makePage(makeToolbar({ btnFolderSelect_, btnFolderShuffle_, btnFolderClear_, btnFolderSave_ },
            folderLabel_), grid), "📁  Folder");

        // ---------------- wiring
        connect(btnImgSelect_, &QPushButton::clicked, this, [this] { selectImage(); });
        connect(btnImgClear_, &QPushButton::clicked, this, [this] { clearImage(); });
        connect(btnImgSave_, &QPushButton::clicked, this, [this] { saveImage(); });

        connect(btnVidSelect_, &QPushButton::clicked, this, [this] { selectVideo(); });
        connect(btnVidPlay_, &QPushButton::clicked, this, [this] { togglePlay(); });
        connect(btnVidStop_, &QPushButton::clicked, this, [this] { stopStream(vid_); setStatus("Video stopped."); updateButtons(); });
        connect(btnVidClear_, &QPushButton::clicked, this, [this] { clearVideo(); });

        connect(btnCamStart_, &QPushButton::clicked, this, [this] { startCam(); });
        connect(btnCamSwap_, &QPushButton::clicked, this, [this] { swapCam(); });
        connect(btnCamStop_, &QPushButton::clicked, this, [this] { stopStream(cam_); setStatus("Webcam stopped."); updateButtons(); });
        connect(btnCamClear_, &QPushButton::clicked, this, [this] { clearCam(); });
        connect(btnCamCapture_, &QPushButton::clicked, this, [this] { captureCam(); });
        connect(btnCamRescan_, &QPushButton::clicked, this, [this] { scanCams(); updateButtons(); });

        connect(btnFolderSelect_, &QPushButton::clicked, this, [this] { selectFolder(); });
        connect(btnFolderShuffle_, &QPushButton::clicked, this, [this] { shuffle4(); });
        connect(btnFolderClear_, &QPushButton::clicked, this, [this] { clearFolder(); });
        connect(btnFolderSave_, &QPushButton::clicked, this, [this] { saveFolder(); });

        connect(tabBar_, &QTabBar::currentChanged, this, [this](int i) {
            stack_->setCurrentIndex(i);
            stopStream(vid_);
            stopStream(cam_);
            static const char* modes[] = { "Image", "Video", "Webcam", "Folder" };
            stMode_->setText(QString("Mode: %1").arg(modes[i]));
            stFps_->setText("FPS —");
            showIds({});
            if (i == 0 && !imgMat_.empty()) redisplayImage();
            if (i == 3) redisplayFolder();
            updateButtons();
            });
        return box;
    }

    // ---------------------------------------------------------------- common
    void setStatus(const QString& m) { statusBar()->showMessage(m, 9000); }

    bool ensureModel()
    {
        if (det_.loaded()) return true;
        QMessageBox::information(this, "No model", "Please load an ONNX model first (📂 Load model (ONNX)).");
        return false;
    }

    bool loadModel(const QString& path, bool silent = false)
    {
        stopStream(vid_);
        stopStream(cam_);
        QApplication::setOverrideCursor(Qt::WaitCursor);
        setStatus("Loading model…");
        QCoreApplication::processEvents();
        QString err;
        const bool ok = det_.load(path, cudaChk_->isChecked(), err);
        QApplication::restoreOverrideCursor();
        if (!ok) {
            modelPath_.clear();
            updateModelInfo();
            setStatus("❌ Failed to load model.");
            if (!silent) QMessageBox::critical(this, "Model error", "Could not load the model:\n\n" + err);
            return false;
        }
        modelPath_ = path;
        updateModelInfo();
        reinferAll();
        updateButtons();
        setStatus(QString("✅ Model loaded: %1").arg(det_.modelName()));
        return true;
    }

    void updateModelInfo()
    {
        if (!det_.loaded()) {
            modelChip_->setText("🧠 No model loaded");
            modelName_->setText("—");
            modelInfo_->setText("Load an ONNX model to start.");
            stModel_->setText("Model: —");
            return;
        }
        modelChip_->setText("🧠 " + det_.modelName());
        modelName_->setText(det_.modelName());
        modelInfo_->setText(QString("Input %1×%2  ·  %3 classes  ·  %4")
            .arg(det_.inW()).arg(det_.inH()).arg(det_.numClasses()).arg(det_.provider()));
        stModel_->setText(QString("Model: %1 (%2)").arg(det_.modelName(), det_.provider()));
    }

    void showError(const QString& m)
    {
        setStatus("⚠ " + m);
        QMessageBox::warning(this, "Inference error", m);
    }

    void showIds(const QList<int>& ids)
    {
        std::map<int, int> cnt;
        for (int id : ids) cnt[id]++;
        QString sig;
        for (auto& kv : cnt) sig += QString("%1:%2,").arg(kv.first).arg(kv.second);
        if (sig == detSig_) return;
        detSig_ = sig;

        detList_->clear();
        std::vector<std::pair<int, int>> v(cnt.begin(), cnt.end());
        std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second > b.second; });
        for (auto& kv : v) {
            QPixmap pm(14, 14);
            pm.fill(Qt::transparent);
            QPainter p(&pm);
            p.setRenderHint(QPainter::Antialiasing);
            p.setPen(Qt::NoPen);
            p.setBrush(classColor(kv.first));
            p.drawEllipse(QRectF(1, 1, 12, 12));
            p.end();
            detList_->addItem(new QListWidgetItem(QIcon(pm), QString("%1    ×%2").arg(det_.name(kv.first)).arg(kv.second)));
        }
        detTotal_->setText(ids.isEmpty() ? "No objects" : QString("%1 object(s) · %2 class(es)").arg(ids.size()).arg(cnt.size()));
    }

    void redecode()
    {
        const int i = tabBar_->currentIndex();
        if (i == 0 && !imgMat_.empty()) redisplayImage();
        else if (i == 3) redisplayFolder();
    }

    void reinferAll()
    {
        if (!imgMat_.empty()) runImageInference();
        bool any = false;
        for (auto& c : cells_) if (!c.img.empty()) {
            try { c.pred = det_.forward(c.img); any = true; }
            catch (const std::exception& e) { showError(e.what()); return; }
        }
        if (any) redisplayFolder();
    }

    void updateButtons()
    {
        btnImgClear_->setEnabled(!imgMat_.empty());
        btnImgSave_->setEnabled(!imgResult_.isNull());

        const bool vr = vid_.w != nullptr;
        btnVidPlay_->setEnabled(!vidPath_.isEmpty());
        btnVidPlay_->setText(!vr ? "▶  Play" : (vid_.paused ? "▶  Resume" : "⏸  Pause"));
        btnVidStop_->setEnabled(vr);
        btnVidClear_->setEnabled(!vidPath_.isEmpty() || vidView_->hasImage());

        const bool cr = cam_.w != nullptr;
        btnCamStart_->setEnabled(!cr);
        btnCamStop_->setEnabled(cr);
        btnCamClear_->setEnabled(cr || camView_->hasImage());
        btnCamCapture_->setEnabled(!camLast_.isNull());
        if (cams_.empty()) camLabel_->setText(camScanned_ ? "📷 no camera found" : "📷 not scanned yet");
        else camLabel_->setText(QString("📷 Camera #%1  (%2 of %3)").arg(cams_[camPos_]).arg(camPos_ + 1).arg(cams_.size()));

        bool anyCell = false, anyResult = false;
        for (auto& c : cells_) { anyCell |= !c.img.empty(); anyResult |= !c.result.isNull(); }
        btnFolderShuffle_->setEnabled(!folderImages_.isEmpty());
        btnFolderClear_->setEnabled(anyCell);
        btnFolderSave_->setEnabled(anyResult);
    }

    // ---------------------------------------------------------------- image mode
    void selectImage()
    {
        if (!ensureModel()) return;
        const QString f = QFileDialog::getOpenFileName(this, "Select image", lastDir_,
            "Images (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff *.jfif);;All files (*)");
        if (f.isEmpty()) return;
        lastDir_ = QFileInfo(f).absolutePath();
        cv::Mat m = loadMat(f);
        if (m.empty()) { showError("Could not read this image."); return; }
        imgMat_ = m;
        imgPath_ = f;
        runImageInference();
        updateButtons();
    }

    void runImageInference()
    {
        QElapsedTimer t;  t.start();
        try { imgPred_ = det_.forward(imgMat_); }
        catch (const std::exception& e) { showError(e.what()); return; }
        stInfer_->setText(QString("⏱ %1 ms").arg(t.nsecsElapsed() / 1e6, 0, 'f', 1));
        redisplayImage();
    }

    void redisplayImage()
    {
        if (imgMat_.empty() || imgPred_.raw.empty()) return;
        auto dets = det_.decode(imgPred_, conf_, iou_);
        imgResult_ = annotate(imgMat_, dets, det_);
        imgView_->setImage(imgResult_);
        QList<int> ids;
        for (auto& d : dets) ids << d.cls;
        showIds(ids);
        setStatus(QString("🖼 %1 — %2 object(s) detected (%3×%4)")
            .arg(QFileInfo(imgPath_).fileName()).arg(dets.size()).arg(imgMat_.cols).arg(imgMat_.rows));
        updateButtons();
    }

    void clearImage()
    {
        imgMat_.release(); imgPred_ = Prediction(); imgResult_ = QImage(); imgPath_.clear();
        imgView_->clearImage();
        showIds({});
        setStatus("Image cleared.");
        updateButtons();
    }

    void saveImage()
    {
        if (imgResult_.isNull()) return;
        const QString def = lastDir_ + "/" + QFileInfo(imgPath_).completeBaseName() + "_result.png";
        const QString f = QFileDialog::getSaveFileName(this, "Save result", def, "PNG (*.png);;JPEG (*.jpg *.jpeg);;BMP (*.bmp)");
        if (f.isEmpty()) return;
        setStatus(imgResult_.save(f, nullptr, 95) ? "💾 Saved: " + f : "⚠ Could not save the file.");
    }

    // ---------------------------------------------------------------- streams (video / webcam)
    void startStream(Stream& st, CaptureWorker::Source src, const QString& path, int camIdx,
        ImageView* view, QImage* last)
    {
        stopStream(st);
        const quint64 gen = ++st.gen;
        auto* w = new CaptureWorker(
            &det_, src, path, camIdx, &conf_, &iou_, this,
            [this, gen, &st, view, last](const QImage& img, double fps, double ms, const QList<int>& ids) {
                if (gen != st.gen || !st.w) return;          // stale frame from a stopped worker
                view->setImage(img);
                if (last) *last = img;
                st.w->ack();
                stInfer_->setText(QString("⏱ %1 ms").arg(ms, 0, 'f', 1));
                stFps_->setText(QString("FPS %1").arg(fps, 0, 'f', 1));
                showIds(ids);
                if (last && !btnCamCapture_->isEnabled()) btnCamCapture_->setEnabled(true);
                if (!btnVidClear_->isEnabled() || !btnCamClear_->isEnabled()) updateButtons();
            },
            [this, gen, &st](const QString& msg) {
                if (gen != st.gen) return;
                setStatus("⚠ " + msg);
                QMessageBox::warning(this, "Stream error", msg);
            });
        st.w = w;
        st.paused = false;

        connect(w, &QThread::finished, this, [this, w, gen, &st] {
            if (gen != st.gen) return;
            ++st.gen;
            st.w = nullptr;
            st.paused = false;
            w->wait();
            w->deleteLater();
            stFps_->setText("FPS —");
            setStatus("Stream finished.");
            updateButtons();
            });
        w->start();
        updateButtons();
    }

    void stopStream(Stream& st)
    {
        if (!st.w) return;
        ++st.gen;                       // invalidates any queued signals from this worker
        st.w->requestStop();
        st.w->wait();
        delete st.w;
        st.w = nullptr;
        st.paused = false;
        if (stFps_) stFps_->setText("FPS —");
    }

    // ---------------------------------------------------------------- video mode
    void selectVideo()
    {
        if (!ensureModel()) return;
        const QString f = QFileDialog::getOpenFileName(this, "Select video", lastDir_,
            "Videos (*.mp4 *.avi *.mov *.mkv *.wmv *.webm *.m4v *.flv);;All files (*)");
        if (f.isEmpty()) return;
        lastDir_ = QFileInfo(f).absolutePath();
        vidPath_ = f;
        startStream(vid_, CaptureWorker::Video, vidPath_, 0, vidView_, nullptr);
        setStatus("🎞 Playing: " + QFileInfo(f).fileName());
    }

    void togglePlay()
    {
        if (vidPath_.isEmpty() || !ensureModel()) return;
        if (!vid_.w) {
            startStream(vid_, CaptureWorker::Video, vidPath_, 0, vidView_, nullptr);
            setStatus("🎞 Playing: " + QFileInfo(vidPath_).fileName());
        }
        else {
            vid_.paused = !vid_.paused;
            vid_.w->setPaused(vid_.paused);
            setStatus(vid_.paused ? "⏸ Paused" : "▶ Resumed");
            updateButtons();
        }
    }

    void clearVideo()
    {
        stopStream(vid_);
        vidPath_.clear();
        vidView_->clearImage();
        showIds({});
        setStatus("Video cleared.");
        updateButtons();
    }

    // ---------------------------------------------------------------- webcam mode
    void scanCams()
    {
        stopStream(cam_);
        const int old = cams_.empty() ? -1 : cams_[camPos_];
        QApplication::setOverrideCursor(Qt::WaitCursor);
        setStatus("🔍 Scanning for cameras…");
        QCoreApplication::processEvents();
        cams_.clear();
        for (int i = 0; i < 6; ++i) {
            cv::VideoCapture c;
            if (openCamera(c, i)) cams_.push_back(i);
            c.release();
        }
        QApplication::restoreOverrideCursor();
        camScanned_ = true;
        camPos_ = 0;
        for (size_t k = 0; k < cams_.size(); ++k) if (cams_[k] == old) camPos_ = int(k);
        setStatus(cams_.empty() ? "⚠ No camera found." : QString("📷 %1 camera(s) found.").arg(cams_.size()));
    }

    void startCam()
    {
        if (!ensureModel()) return;
        if (cams_.empty()) scanCams();
        if (cams_.empty()) {
            updateButtons();
            QMessageBox::information(this, "Webcam", "No camera was found. Plug one in and press “Rescan”.");
            return;
        }
        startStream(cam_, CaptureWorker::Camera, QString(), cams_[camPos_], camView_, &camLast_);
        setStatus(QString("📹 Live on camera #%1").arg(cams_[camPos_]));
    }

    void swapCam()
    {
        if (cams_.empty()) scanCams();
        if (cams_.size() < 2) {
            setStatus(cams_.empty() ? "⚠ No camera found." : "Only one camera available.");
            updateButtons();
            return;
        }
        const bool wasRunning = cam_.w != nullptr;
        stopStream(cam_);
        camPos_ = (camPos_ + 1) % int(cams_.size());
        if (wasRunning) startCam();
        else setStatus(QString("📷 Selected camera #%1").arg(cams_[camPos_]));
        updateButtons();
    }

    void clearCam()
    {
        stopStream(cam_);
        camView_->clearImage();
        camLast_ = QImage();
        showIds({});
        setStatus("Webcam view cleared.");
        updateButtons();
    }

    void captureCam()
    {
        if (camLast_.isNull()) return;
        const QString dir = QStandardPaths::writableLocation(QStandardPaths::PicturesLocation) + "/MakersYOLO";
        QDir().mkpath(dir);
        const QString f = dir + "/capture_" + QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss_zzz") + ".png";
        setStatus(camLast_.save(f) ? "📸 Captured: " + f : "⚠ Could not save the capture.");
    }

    // ---------------------------------------------------------------- folder mode
    void selectFolder()
    {
        if (!ensureModel()) return;
        const QString d = QFileDialog::getExistingDirectory(this, "Select image folder", lastDir_);
        if (d.isEmpty()) return;
        lastDir_ = d;
        const QStringList imgs = collectImages(d);
        if (imgs.isEmpty()) {
            QMessageBox::information(this, "Folder", "No images were found in this folder.");
            return;
        }
        folderImages_ = imgs;
        folderLabel_->setText(QString("📁 %1  ·  %2 images").arg(QFileInfo(d).fileName()).arg(imgs.size()));
        shuffle4();
    }

    QList<int> redisplayCell(int i)
    {
        QList<int> ids;
        Cell& c = cells_[i];
        if (c.img.empty() || c.pred.raw.empty()) return ids;
        auto dets = det_.decode(c.pred, conf_, iou_);
        c.result = annotate(c.img, dets, det_);
        folderViews_[i]->setImage(c.result);
        folderViews_[i]->setCaption(QString("%1  ·  %2").arg(QFileInfo(c.path).fileName()).arg(dets.size()));
        for (auto& d : dets) ids << d.cls;
        return ids;
    }

    void redisplayFolder()
    {
        QList<int> all;
        for (int i = 0; i < 4; ++i) all << redisplayCell(i);
        showIds(all);
        updateButtons();
    }

    void shuffle4()
    {
        if (!ensureModel() || folderImages_.isEmpty()) return;
        QStringList l = folderImages_;
        std::shuffle(l.begin(), l.end(), *QRandomGenerator::global());
        const int n = std::min<int>(4, l.size());

        QApplication::setOverrideCursor(Qt::WaitCursor);
        for (int i = 0; i < 4; ++i) { cells_[i] = Cell(); folderViews_[i]->clearImage(); }
        QElapsedTimer t;  t.start();
        QList<int> all;
        int done = 0;
        for (int i = 0; i < n; ++i) {
            Cell& c = cells_[i];
            c.path = l[i];
            c.img = loadMat(l[i]);
            if (c.img.empty()) continue;
            try { c.pred = det_.forward(c.img); }
            catch (const std::exception& e) { QApplication::restoreOverrideCursor(); showError(e.what()); return; }
            all << redisplayCell(i);
            ++done;
            QCoreApplication::processEvents(QEventLoop::ExcludeUserInputEvents);
        }
        QApplication::restoreOverrideCursor();
        showIds(all);
        stInfer_->setText(QString("⏱ %1 ms / %2 img").arg(done ? t.elapsed() / done : 0).arg(done));
        setStatus(QString("📁 Ran %1 random image(s) — %2 object(s) in total").arg(done).arg(all.size()));
        updateButtons();
    }

    void clearFolder()
    {
        for (int i = 0; i < 4; ++i) { cells_[i] = Cell(); folderViews_[i]->clearImage(); }
        showIds({});
        setStatus("Folder results cleared.");
        updateButtons();
    }

    QImage composeGrid() const
    {
        const int cw = 1280, ch = 960, gap = 16;
        QImage out(2 * cw + 3 * gap, 2 * ch + 3 * gap, QImage::Format_RGB32);
        out.fill(QColor("#0e1020"));
        QPainter p(&out);
        p.setRenderHint(QPainter::SmoothPixmapTransform);
        for (int i = 0; i < 4; ++i) {
            if (cells_[i].result.isNull()) continue;
            const QImage s = cells_[i].result.scaled(cw, ch, Qt::KeepAspectRatio, Qt::SmoothTransformation);
            p.drawImage(gap + (i % 2) * (cw + gap) + (cw - s.width()) / 2,
                gap + (i / 2) * (ch + gap) + (ch - s.height()) / 2, s);
        }
        p.end();
        return out;
    }

    void saveFolder()
    {
        const QString f = QFileDialog::getSaveFileName(this, "Save grid result", lastDir_ + "/folder_grid_result.png",
            "PNG (*.png);;JPEG (*.jpg *.jpeg)");
        if (f.isEmpty()) return;
        setStatus(composeGrid().save(f, nullptr, 95) ? "💾 Saved: " + f : "⚠ Could not save the file.");
    }

    // ---------------------------------------------------------------- members
    Detector det_;
    std::atomic<float> conf_{ 0.25f }, iou_{ 0.55f };
    QString modelPath_, lastDir_ = QDir::homePath();
    QTimer redecodeTimer_;
    QString detSig_ = "init";

    QTabBar* tabBar_ = nullptr;
    QStackedWidget* stack_ = nullptr;
    QLabel* modelChip_ = nullptr, * modelName_ = nullptr, * modelInfo_ = nullptr;
    QLabel* confBadge_ = nullptr, * iouBadge_ = nullptr, * detTotal_ = nullptr;
    QLabel* stMode_ = nullptr, * stModel_ = nullptr, * stInfer_ = nullptr, * stFps_ = nullptr;
    QPushButton* btnLoad_ = nullptr;
    QCheckBox* cudaChk_ = nullptr;
    QSlider* confSlider_ = nullptr, * iouSlider_ = nullptr;
    QListWidget* detList_ = nullptr;

    // image
    ImageView* imgView_ = nullptr;
    QPushButton* btnImgSelect_ = nullptr, * btnImgClear_ = nullptr, * btnImgSave_ = nullptr;
    cv::Mat imgMat_;
    Prediction imgPred_;
    QImage imgResult_;
    QString imgPath_;

    // video
    ImageView* vidView_ = nullptr;
    QPushButton* btnVidSelect_ = nullptr, * btnVidPlay_ = nullptr, * btnVidStop_ = nullptr, * btnVidClear_ = nullptr;
    Stream vid_;
    QString vidPath_;

    // webcam
    ImageView* camView_ = nullptr;
    QPushButton* btnCamStart_ = nullptr, * btnCamSwap_ = nullptr, * btnCamStop_ = nullptr,
        * btnCamClear_ = nullptr, * btnCamCapture_ = nullptr, * btnCamRescan_ = nullptr;
    QLabel* camLabel_ = nullptr;
    Stream cam_;
    std::vector<int> cams_;
    int camPos_ = 0;
    bool camScanned_ = false;
    QImage camLast_;

    // folder
    std::array<ImageView*, 4> folderViews_{};
    QPushButton* btnFolderSelect_ = nullptr, * btnFolderShuffle_ = nullptr, * btnFolderClear_ = nullptr, * btnFolderSave_ = nullptr;
    QLabel* folderLabel_ = nullptr;
    QStringList folderImages_;
    std::array<Cell, 4> cells_;
};

// ============================================================================
//  main
// ============================================================================
int main(int argc, char** argv)
{
#if defined(_WIN32) && defined(NDEBUG)
    ::FreeConsole();             // Release: close the console window (Debug keeps it for logs)
#endif
    QApplication app(argc, argv);
    app.setApplicationName("YOLO Detection - Qt (ONNX)");
    app.setOrganizationName("Makers");
    app.setStyle("Fusion");
    app.setFont(QFont("Segoe UI", 10));

    Splash splash;
    splash.show();
    splash.step(8, "Starting up…");
    app.setStyleSheet(kStyle);
    splash.step(28, "Applying theme…");

    MainWindow w;
    splash.step(55, "Building interface…");
    splash.step(70, "Initializing ONNX Runtime…");
    w.loadDefaultModel();
    splash.step(92, "Warming up the model…");
    splash.step(100, "Ready!");
    QThread::msleep(250);

    w.showMaximized();
    splash.close();
    return app.exec();
}