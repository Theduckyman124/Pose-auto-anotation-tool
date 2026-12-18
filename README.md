# CPU Pose Auto-Annotation Tool

Công cụ tạo **nhãn sơ bộ COCO 17 keypoints** bằng YOLOv8x → ViTPose-H / HRNet-W48, FastAPI và Streamlit. Chạy FP32 trên CPU, không yêu cầu CUDA. Chất lượng phải được đánh giá bằng ground truth hoặc kiểm duyệt; confidence và ensemble không chứng minh accuracy.

## Kiến trúc

- `backend/core`: kiểm tra ảnh, detector, MMPose, model cache, TTA, fusion, kiểm tra tọa độ và visualization.
- `backend/api`: FastAPI; tác vụ CPU chạy trong threadpool, semaphore và lock giới hạn một inference tại một thời điểm.
- `backend/exporters`: COCO JSON và YOLO Pose ZIP, kèm raw predictions/metadata.
- `frontend`: Streamlit chỉ gọi HTTP API; không load model.
- `configs`: model manifests và ngưỡng/giới hạn.
- `scripts`: tải checkpoint, kiểm tra môi trường, benchmark ảnh thật.
- `tests`: unit và API tests với test doubles tách biệt production.
- `weights`, `datasets`, `outputs`: dữ liệu local, không commit.

## Model và dependency

| Model | Input pose | Checkpoint chính thức |
|---|---|---|
| YOLOv8x | detector mặc định 1280, giữ aspect ratio | `yolov8x.pt`, Ultralytics assets v8.3.0 |
| ViTPose-H | 256 × 192 (H × W) | `td-hm_ViTPose-huge_8xb64-210e_coco-256x192-e32adcd4_20230314.pth` |
| HRNet-W48 | 384 × 288 (H × W) | `td-hm_hrnet-w48_8xb32-210e_coco-384x288-c161b7de_20220915.pth` |

URL đầy đủ ở `configs/models.yaml`. Nguồn đối chiếu: [ViTPose v1.3.2](https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/body_2d_keypoint/topdown_heatmap/coco/vitpose_coco.yml), [HRNet v1.3.2](https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/body_2d_keypoint/topdown_heatmap/coco/hrnet_coco.yml), [Ultralytics assets](https://github.com/ultralytics/assets/releases/tag/v8.3.0). Manifest nguồn được lưu trong `docs/`.

Bộ phiên bản: Python 3.10, torch 2.1.2+cpu, torchvision 0.16.2+cpu, MMCV 2.1.0 **có CPU ops**, MMEngine 0.10.7, MMPose 1.3.2, MMDetection 3.3.0, MMPretrain 1.2.0. MMDetection được cài vì registry của MMPose import một số module liên quan; detector thực tế là YOLO. Không thay MMCV bằng `mmcv-lite`: import MMPose cần compiled ops. Docker biên dịch MMCV với `FORCE_CUDA=0`, tối đa hai build jobs.

Checkpoint tải từ nguồn chính thức qua HTTPS. SHA256 local được lưu cạnh checkpoint để phát hiện hỏng file sau tải; đây không phải checksum được upstream ký. Chỉ sử dụng checkpoint tin cậy vì PyTorch 2.1 dùng pickle. Model license và dữ liệu huấn luyện theo upstream; Ultralytics có điều khoản AGPL/commercial riêng.

## Khởi động Docker

Chỉ cần một lệnh, không cần tạo `.env`:

```bash
docker compose up
```

Compose tự build image nếu chưa có, chạy `model-downloader`, đợi tải/kiểm tra weights thành công rồi khởi động API. API mặc định load cả ba model trên CPU trước khi phục vụ; UI khởi động sau khi API healthy. Nếu tải lỗi, API/UI chưa khởi động; chạy lại cùng lệnh để tiếp tục file `.part`.

- UI: http://localhost:8501
- Swagger: http://localhost:8000/docs
- Health: http://localhost:8000/health
- Ready: http://localhost:8000/ready

Lần đầu cần internet để tải image/dependencies và khoảng 2.8 GiB weights. Build MMCV và load ViTPose-H CPU có thể mất nhiều thời gian. Khi muốn chạy nền, dùng `docker compose up -d`; khi cập nhật source hoặc Dockerfile, dùng `docker compose up --build` để rebuild image đã có.

Downloader là container riêng chỉ cài requests/PyYAML, chạy UID 10001 và dùng chung named volume `model-weights` với API. Weights được tải khi chạy container, không đưa vào image. Các lần khởi động sau kiểm tra checksum và bỏ qua checkpoint đã tải đầy đủ. Không cần gọi lệnh tải riêng.

Dừng bằng Ctrl+C; weights và file `.part` được giữ trong volume để lần sau tiếp tục. Không dùng `docker compose down -v` nếu muốn giữ weights. Những file tải dở trước đây trong thư mục host `weights/` chưa tự chuyển vào named volume. Volume `annotation-outputs` dành cho kết quả script; API không tự lưu ảnh người dùng.

`.env` là tùy chọn để chỉnh ports/threads. `PRELOAD_MODELS=1` mặc định trong Compose; nếu `.env` cũ đặt `PRELOAD_MODELS=0`, bỏ dòng đó hoặc đổi thành `1` để preload. `/health` là liveness; `/ready` chỉ trả 200 khi cả ba model đã load thành công. Local ngoài Compose vẫn mặc định lazy load. Inference thiếu checkpoint hoặc model load lỗi trả 503, không tạo nhãn thay thế.

`CPU_THREADS=0` tự chọn theo physical cores, CPU affinity và cgroup v2 quota; có thể đặt thấp hơn. Một Uvicorn worker để không nhân bản model. Theo phần cứng đã kiểm tra: Ryzen 7 8845HS, 8 physical cores, 16 logical cores, khoảng 30 GiB RAM. Máy khác cần chạy `scripts/check_environment.py`. Cần đủ RAM cho ViTPose-H và checkpoint trong khi load.

## Chạy local Python 3.10

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install setuptools==75.8.0 wheel==0.45.1 ninja==1.11.1.3 numpy==1.26.4
pip install torch==2.1.2+cpu torchvision==0.16.2+cpu --index-url https://download.pytorch.org/whl/cpu
MAX_JOBS=2 MMCV_WITH_OPS=1 FORCE_CUDA=0 pip install --no-build-isolation mmcv==2.1.0
pip install -r requirements-api.txt -r requirements-ui.txt -r requirements-test.txt
# Nếu chạy inference local, vẫn tải bằng Docker nhưng mount thư mục weights host:
docker compose run --rm --build --user "$(id -u):$(id -g)" \
  -v "$(pwd)/weights:/app/weights" model-downloader
python scripts/check_environment.py --load
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 1
# Terminal khác, cùng virtualenv:
API_URL=http://localhost:8000 streamlit run frontend/app.py
```

Ubuntu cần `python3.10-venv`, Python development headers, C++ compiler, `libgl1`, `libglib2.0-0`, `libgomp1`. Docker đã cài các dependency hệ thống này.

## Sử dụng

1. Mở UI, upload ảnh hoặc nhiều ảnh/ZIP.
2. Chọn chế độ. `standard`: HRNet không TTA; `high_quality`: ViTPose-H + TTA; `maximum_quality` mặc định: cả hai + TTA + disagreement. Có thể override primary model, TTA và ensemble.
3. Chọn detector resolution cao hơn khi người nhỏ; ảnh gốc không bị downscale trước pose affine crop.
4. Run Inference, chọn từng ảnh, kiểm tra điểm đỏ và bảng confidence/raw predictions.
5. Chọn export visibility policy, bấm Prepare annotation downloads. Tải COCO JSON, ZIP kèm metadata, YOLO labels hoặc ZIP toàn bộ kết quả có ảnh annotated.
6. Kiểm duyệt/chỉnh sửa trong công cụ annotation trước khi huấn luyện.

Bounding box API là **xyxy** trên ảnh EXIF-oriented. Padding 0.25 mở rộng tổng chiều rộng/cao 25%, giữ trong biên ảnh; MMPose tự mở rộng theo aspect ratio và affine transform. Bbox xuất là detector bbox, không phải padded crop. MMPose giải mã tọa độ về ảnh gốc. COCO export dùng xywh. Ảnh có EXIF rotation cần xuất/chuẩn hóa pixel tương ứng trước khi nhập downstream.

TTA sử dụng `test_cfg.flip_test` của model (heatmap flip, COCO left/right indices); không thêm vòng coordinate TTA ngoài. `core/tta.py` là phép biến đổi tham chiếu dùng cho unit tests.

Fusion chuẩn hóa khoảng cách bằng đường chéo detector bbox. Mặc định `primary` luôn giữ tọa độ/confidence primary, đánh dấu bất đồng vượt ngưỡng. `mean_on_agreement` chỉ trung bình tọa độ khi cả hai hữu hạn và đồng thuận; confidence vẫn từ primary, không trộn hai thang confidence. Chưa có calibration. Raw chứa dự đoán từng model **sau TTA nếu bật**, không phải heatmap hoặc từng nhánh flip.

Điểm low confidence luôn giữ trong cấu trúc 17 điểm. NaN/Inf chuyển thành JSON `null` và đánh dấu; điểm ngoài ảnh không bị tự dịch chuyển. Export điểm thiếu/ngoài ảnh dùng `[0,0,0]`, raw vẫn trong metadata.

## API

| Method | Endpoint | Nội dung |
|---|---|---|
| GET | `/health` | Liveness |
| GET | `/ready` | Model đã load |
| GET | `/models` | Config/checkpoint/cache |
| GET | `/system/info` | CPU/RAM/threads |
| POST | `/predict` | Multipart `file`, options |
| POST | `/predict/batch` | Multipart nhiều `files`, ảnh và ZIP |
| POST | `/visualize` | Multipart ảnh + JSON `prediction`, display options → PNG |
| POST | `/export/coco` | JSON `{predictions, visibility_policy}` → ZIP gồm annotations.json + metadata |
| POST | `/export/yolo` | Cùng schema → ZIP labels + dataset.yaml + manifest + metadata |

```bash
curl -F file=@datasets/bus.jpg -F mode=maximum_quality \
  -F detection_confidence=0.15 -F tta=true http://localhost:8000/predict > outputs/prediction.json
curl -F files=@datasets/bus.jpg -F files=@datasets/more.zip \
  -F mode=standard http://localhost:8000/predict/batch
```

Tham số multipart: `mode`, `detector_model`, `pose_model`, `detection_confidence`, `keypoint_confidence`, `bbox_padding`, `tta`, `fusion`, `fusion_threshold`, `fusion_strategy`, `nms_threshold`, `detector_resolution`. Xem Swagger để biết giới hạn.

Giới hạn ở `configs/settings.yaml`: ảnh 30 MiB, 40 triệu pixel, batch 100 members/300 MiB, ZIP ratio 100, max 100 người/ảnh (cảnh báo nếu chạm giới hạn). ZIP không giải nén ra filesystem; từ chối traversal, absolute paths, symlink, encryption và vượt giới hạn. Batch trả lỗi theo từng ảnh; giới hạn batch tổng có thể trả 413. API đồng bộ theo request, không có Redis/job queue; cần tăng timeout reverse proxy khi chạy ViTPose-H CPU. Không mở API upload trực tiếp ra internet nếu chưa có authentication/proxy phù hợp.

## Export visibility

- `provisional_visible` (mặc định): mọi tọa độ hợp lệ được xuất v=2 **theo giả định sơ bộ**, không phải model xác định visibility.
- `provisional_occluded`: xuất v=1 theo chính sách sơ bộ.
- `unlabeled`: v=0, x=y=0; raw vẫn có trong metadata.

Confidence không quyết định visibility. COCO categories có skeleton 1-based; YOLO có `kpt_shape: [17,3]`, COCO `flip_idx` và class 0 person. YOLO ZIP dùng prefix ID để tránh trùng tên; dùng `manifest.json` đổi tên ảnh tương ứng và chia ảnh/labels vào `images/train`, `images/val`, `labels/train`, `labels/val`. ZIP labels không chứa ảnh gốc. Chưa có trình sửa keypoint trong UI.

## Tests và benchmark

```bash
pytest -q
python scripts/benchmark.py datasets --output outputs/benchmark.json
# Chạy từng variant riêng để so RAM tốt hơn:
python scripts/benchmark.py datasets --variants hrnet_single
# file_name ground truth phải trùng relative paths trong thư mục ảnh:
python scripts/benchmark.py datasets --ground-truth datasets/instances_keypoints.json
```

Benchmark đo thời gian load riêng, thời gian inference, peak RSS sampled, số người, confidence và disagreement. Nếu có COCO ground truth: COCOeval OKS AP và PCK@0.05 bbox diagonal, matching one-to-one IoU≥0.5; missed person tính sai. Manual review: `--review-records records.json` với `{reviewed_keypoints, corrected_keypoints}` cho từng ảnh; chạy đúng một variant tương ứng. Không công bố accuracy từ confidence.

Xem `docs/validation.md` để biết chính xác những kiểm thử thực tế đã chạy và những acceptance criteria còn thiếu. RTMPose-X và ONNX là tùy chọn chưa tích hợp; không có fallback giả lập.
