# Báo cáo kết quả đã xác minh — 05/11/2026

Báo cáo cũ có bảng Precision/Recall/F1/FAR/FPS và các kết luận tăng hiệu năng, nhưng lần rà soát này chưa tìm được bộ manifest, log và quy trình đánh giá đủ để xác nhận các con số đó. **Không dùng số liệu cũ làm kết quả đo thực nghiệm.** Bản trước chỉnh sửa được giữ trong temp/before_kaggle_review_20261105/docs/results_report.md.

## Phát hiện đã xác minh tại máy

- SCAD: 890 file được liệt kê trong train và 232 trong test; cả 1.122 file là Git LFS pointer, chưa phải video đọc được.
- Checkpoint YOLO incident hiện có names={0: '0'}; chưa có mapping được xác minh sang accident/fallen_bike.
- Checkpoint LSTM ghi best_auc=1.0/epoch=1; X3D ghi best_val_auc=1.0/epoch=2. Đây là metadata cũ, không phải kết quả mới được xác nhận.
- Notebook 05/07 cũ có fallback dữ liệu/điểm số tổng hợp. Luồng được duy trì đã bỏ các fallback đó.
- Máy kiểm thử: Windows, PyTorch 2.14.0+cpu, Ultralytics 8.4.153, Gradio 6.27.0, PyTorchVideo 0.1.5. Không có CUDA.

## Kiểm tra phần mềm

Xem log kết quả kiểm tra cuối trong results/verification_20261105.txt. Đã chạy X3D forward 1×3×13×182×182, kiểm thử train/checkpoint/inference X3D, LSTM train/resume, kiểm tra notebook, và demo tạo MP4 H.264/JSON/CSV bằng video fixture ngắn.

Các video và tensor tổng hợp trong tests chỉ nhằm phát hiện lỗi phần mềm. Chưa có Precision/Recall/F1 mới từ dữ liệu tai nạn thật; chưa đo hiệu năng GPU Kaggle.

## Bảng cần điền sau khi chạy dữ liệu thật

| Cấu hình | Số vụ test / giờ normal | Recall xe máy | Precision sự kiện | Recall sự kiện | F1 | FAR/giờ normal | Latency p95 | FPS T4 |
|---|---|---|---|---|---|---|---|---|
| Rules baseline | Chưa đo | — | — | — | — | — | — | — |
| X3D-S + vehicle detector | Chưa đo | — | — | — | — | — | — | — |
| X3D + motion fusion | Chưa đo | — | — | — | — | — | — | — |
| Thêm incident detector | Chưa đo | — | — | — | — | — | — | — |

Mỗi hàng cần kèm version/hash dữ liệu, checkpoint, cấu hình, seed, thời gian chạy, phiên bản thư viện và phân bố loại phương tiện. Chọn tham số trên validation; test cuối giữ độc lập.

Hướng dẫn và checklist: [toi-uu-tai-nan-kaggle.md](toi-uu-tai-nan-kaggle.md).
