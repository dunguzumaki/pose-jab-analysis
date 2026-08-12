# Jab/Cross Pose Analysis — Phân tích tư thế đấm thẳng bằng Pose Estimation

Công cụ phân tích kỹ thuật đấm thẳng (Jab/Cross) trong Muay/Boxing bằng YOLOv8-pose, đánh giá 3 tiêu chí kỹ thuật cơ bản theo thời gian thực trên video.

## Tiêu chí đánh giá

1. **Duỗi tay thẳng** — góc khuỷu tay (vai–khuỷu–cổ tay) của tay đấm đạt ≥ 145° tại thời điểm vươn xa nhất.
2. **Tay thủ giữ cằm** — khoảng cách từ cổ tay tay không đấm đến mũi ≤ 75% độ rộng vai.
3. **Xoay hông/vai** — góc lệch của đường vai so với tư thế thủ ban đầu (baseline) đạt ≥ 15°.

Ngưỡng ban đầu (duỗi thẳng 160°, tay thủ 60%) được đặt theo lý thuyết, nhưng khi test với video thật, ngưỡng 160° cho kết quả quá khắt khe: ngay cả khi tay đã vươn khá thẳng theo quan sát bằng mắt (149.8°), hệ thống vẫn báo "chưa đủ". Sau khi hạ xuống 145° và nới ngưỡng tay thủ lên 75%, kết quả đánh giá bám sát thực tế hơn nhiều. Đây là minh chứng cho việc ngưỡng đánh giá pose 2D cần được hiệu chỉnh dựa trên dữ liệu thật, không chỉ dựa trên lý thuyết góc "chuẩn" 180°.

## Kiến trúc

```
Video
   │
   ▼
YOLOv8m-pose (pretrained COCO, 17 keypoint) — không cần train
   │
   ├──> Tính góc khuỷu tay (vai–khuỷu–cổ tay) mỗi frame
   ├──> Tính khoảng cách tay thủ – mũi (chuẩn hoá theo độ rộng vai)
   ├──> Tính góc xoay đường vai so với baseline (frame đầu tiên detect được)
   │
   ▼
Vẽ skeleton + hiển thị đánh giá 3 tiêu chí trên từng frame video output
```

## Vì sao dùng model `yolov8m-pose` thay vì `yolov8n-pose`

Thử nghiệm ban đầu với `yolov8n-pose` (bản nano, nhẹ nhất) trên video cho kết quả góc khuỷu tay bất thường (10-40° ngay cả khi tay ở tư thế co bình thường, đáng lẽ phải 70-110°) — nguyên nhân do độ chính xác detect keypoint thấp, đặc biệt với video quay dọc, khoảng cách xa. Chuyển sang `yolov8m-pose` (bản medium) giúp keypoint bám đúng vị trí thực tế hơn đáng kể, không cần train lại gì (vẫn là model pretrained có sẵn).

## Bài học về góc quay và chất lượng video

Pose estimation 2D rất nhạy với cách quay:

- **Quay ngang (landscape) tốt hơn quay dọc** — khớp với phân bố dữ liệu huấn luyện gốc (COCO) hơn.
- **Đứng gần camera** (người chiếm phần lớn khung hình) cho kết quả ổn định hơn quay xa.
- **Góc nghiêng ~45°** cân bằng tốt nhất giữa việc thấy rõ chiều dài cánh tay khi đấm (tránh bị rút ngắn theo phối cảnh nếu đấm thẳng vào ống kính) và vẫn đo được góc xoay vai.

Video test ban đầu (quay dọc, xa, không có động tác đấm duỗi tay thực sự — chỉ giữ thủ + di chuyển chân) cho kết quả không phản ánh đúng thực tế. Sau khi đổi sang video quay ngang, gần, đúng góc, có động tác đấm rõ ràng — kết quả đánh giá bám sát thực tế động tác quan sát được bằng mắt.

## Kết quả thử nghiệm

Video test: đoạn clip tự quay trong phòng gym (1280×720, quay ngang, góc nghiêng ~45°, 9.1 giây), thực hiện đòn Jab/Cross rõ ràng.

Tại thời điểm tay vươn xa nhất trong video:

| Tiêu chí | Giá trị đo được | Đánh giá |
|---|---|---|
| Duỗi tay thẳng | 149.8° | ĐẠT |
| Tay thủ giữ cằm | (dưới ngưỡng, tay hạ khá thấp) | CHƯA ĐỦ |
| Xoay hông/vai | 38.8° | ĐẠT |

**Nhận xét:** hệ thống phát hiện đúng một lỗi kỹ thuật thực tế của người tập trong video — tay thủ (tay không đấm) bị hạ khá thấp (gần thắt lưng) trong lúc tung đòn, thay vì giữ ở gần cằm để phòng thủ. Đây là lỗi phổ biến ở người mới tập, và việc công cụ phát hiện đúng cho thấy giá trị thực tế của hệ thống, không chỉ dừng ở việc vẽ khung xương.

## Cách chạy

```python
from ultralytics import YOLO
pose_model = YOLO('yolov8m-pose.pt')

# Xem chi tiết logic tính góc, đánh giá, và vẽ skeleton trong notebook
```

Toàn bộ code (hàm tính góc, logic đánh giá, vẽ skeleton, xử lý video) nằm trong notebook Colab của project.

## Hạn chế đã biết

- Đây là ước lượng 2D, không có chiều sâu thật — góc đo được chỉ là hình chiếu lên mặt phẳng ảnh, có thể sai lệch nếu người di chuyển theo trục camera (tới/lui) thay vì chỉ xoay tại chỗ.
- Ngưỡng đánh giá (160° duỗi thẳng, 60% khoảng cách tay thủ, 15° xoay vai) được đặt dựa trên quan sát thực tế ban đầu, chưa được kiểm chứng với huấn luyện viên chuyên môn — có thể cần điều chỉnh tùy mục đích sử dụng (đánh giá khắt khe cho vận động viên chuyên nghiệp vs. hướng dẫn cơ bản cho người mới).
- Baseline "tư thế thủ ban đầu" lấy từ frame đầu tiên detect được — nếu người trong video không đứng đúng tư thế thủ chuẩn ngay từ đầu, phép đo góc xoay vai sẽ bị lệch theo.
- Chỉ detect 1 người trong khung hình (không hỗ trợ multi-person, phù hợp cho video tập luyện cá nhân).
- Mới test với đòn Jab/Cross đơn giản, chưa mở rộng cho các đòn khác (đá vòng cầu, đá tống...).

## Hướng phát triển tiếp theo

- Mở rộng đánh giá cho các đòn đá (roundhouse kick, teep).
- Dùng nhiều frame liên tiếp quanh thời điểm "đỉnh đấm" (elbow angle đạt cực đại cục bộ) để đánh giá thay vì đánh giá từng frame riêng lẻ, giảm nhiễu.
- Thử nghiệm với video 3D/nhiều góc camera hoặc pose estimation 3D để giảm sai số phối cảnh.
- Tham vấn huấn luyện viên chuyên môn để hiệu chỉnh ngưỡng đánh giá chính xác hơn.
