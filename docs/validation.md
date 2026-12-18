# Verification record — 2026-12-18

## Scope and environment

Theo yêu cầu mới nhất của người dùng: **dừng tải model, hoàn thiện code trước**. Tất cả tiến trình curl, aria2, pip và Docker build của phiên làm việc đã dừng; các file tải dở được giữ trong `weights/`, không được sử dụng như checkpoint hoàn chỉnh. Không tải thêm dependencies/model để kiểm thử.

Host: Ubuntu 22.04.5, Ryzen 7 8845HS (8 physical / 16 logical), RAM 32,888,377,344 bytes (~30.6 GiB). Thread budget tự nhận diện là 8. Docker 29.10.1 và Compose v2.40.3 được phát hiện. API image dự kiến Python 3.10; host có Python 3.10 nhưng venv thiếu ensurepip, đã bootstrap pip trước khi người dùng yêu cầu dừng mạng.

## Đã xác minh offline

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q`: **33 passed** trên thư viện có sẵn của host. Test UI dùng Streamlit AppTest, HTTP mock; test API dùng model test doubles. Production không có model giả lập/fallback random.
- Thứ tự COCO 17, bbox xyxy/xywh/padding, EXIF rotation, flip tọa độ và mapping trái/phải, fusion primary fallback/mean-on-agreement, NaN/Inf/out-of-bounds, export visibility độc lập confidence, YOLO normalization và flip indices.
- API health/readiness/models/system/predict/batch/export/visualize; ảnh lỗi, zero detections, nhiều người, batch partial errors, file trùng tên, ZIP traversal/symlink/ratio, giới hạn file/count/aggregate/body.
- Adapter truyền ảnh full-resolution và bbox cho MMPose, không cộng offset lần hai; official flip flag chỉ dùng một lần. Đây là contract test, chưa xác minh affine decode bằng pretrained model thật.
- UI hiển thị review và tạo downloads ZIP không có exception trong AppTest.
- Downloader: tiếp tục HTTP Range, server bỏ qua Range, cache không gọi network, download chưa đủ không được promote. Tất cả dùng HTTP responses trong bộ nhớ, không truy cập internet.
- `python -m compileall -q backend frontend scripts tests`: pass.
- `docker compose config --quiet`: pass (chỉ kiểm tra cấu hình, không build/download).
- `git diff --check`: pass.

Host test stack: Python 3.13.5, FastAPI 0.116.1, Pydantic 2.12.5, NumPy 2.3.1, OpenCV 4.10.0; **khác bộ pin cho inference**. Có một RequestsDependencyWarning do requests/urllib3/charset-normalizer trên host; không có HTTP ngoài máy trong tests. Cần chạy lại suite trong image Python 3.10 khi tiếp tục cài đặt.

## Chưa xác minh / hoãn theo yêu cầu

- Docker API/UI build: đã bắt đầu nhưng chủ động hủy trước khi xong để dừng sử dụng mạng. Không khẳng định image đã build hoặc Compose services đã chạy.
- PyTorch 2.1.2+cpu và torchvision 0.16.2+cpu đã cài trong `.venv`, nhưng các dependency còn lại chưa hoàn tất. Virtualenv hiện **chưa sẵn sàng inference**.
- ViTPose-H, HRNet-W48, YOLOv8x: URL/config đã đối chiếu manifest chính thức; tải weights dừng giữa chừng. Chưa load checkpoint, chưa xác minh compatibility runtime.
- Chưa có inference ảnh thật, skeleton thật trên UI, benchmark CPU thật hoặc đo accuracy.
- Chưa có COCO ground truth/nhãn người duyệt; chưa có OKS AP, PCK hoặc Manual Correction Rate thực nghiệm.
- RTMPose-X/ONNX không tích hợp (tùy chọn).

Vì vậy đây là bản **code đã kiểm thử offline**, chưa đạt toàn bộ acceptance criteria triển khai/inference của đề bài ban đầu.

## Các bước kiểm chứng sau khi người dùng cho tải

1. Hoàn tất Docker build hoặc môi trường Python 3.10 theo README.
2. Chạy `docker compose up`: downloader tự tải/kiểm tra weights trong volume chung; API đợi downloader kết thúc thành công, UI đợi API healthy. Các file `.part` chuẩn được script tiếp tục; `vitpose-download.pth` cùng `.aria2` là một bản tải phân đoạn riêng còn dở, không phải checkpoint dùng được và không được đổi tên thành checkpoint hoàn chỉnh.
3. `python scripts/check_environment.py --load`, kiểm tra CPU/FP32, model meta COCO 17.
4. Chạy test trong môi trường pin; chạy `/predict` trên ảnh thật một/nhiều người và ảnh không người, ba chế độ.
5. Kiểm tra UI review/export, official TTA/coordinate mapping trên ảnh thật.
6. Chạy benchmark và chỉ báo cáo số đo thực tế. Nếu có ground truth, dùng script COCOeval/PCK; không dùng confidence để xếp hạng accuracy.

## Cập nhật downloader Docker

Đã tách `Dockerfile.models` và service `model-downloader` khỏi image inference. Theo yêu cầu mới nhất, service này chạy mặc định khi `docker compose up`, không cần profile hoặc lệnh tải riêng. API phụ thuộc `service_completed_successfully` và mặc định preload model; UI phụ thuộc API healthy. Downloader chỉ cần requests/PyYAML, chạy non-root UID 10001 và ghi vào volume dùng chung `model-weights`. Cập nhật hướng dẫn và thông báo thiếu checkpoint sang lệnh Docker. Chưa build image downloader hoặc chạy tải vì người dùng đã yêu cầu hoãn sử dụng mạng.

Cấu hình khởi động một lệnh đã được kiểm tra offline bằng `docker compose config`; chưa chạy `up`, build image hoặc tải model trong bước cập nhật này.
