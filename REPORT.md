# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603192
Link fork GitHub: https://github.com/basduy05/K5-L2-DAY18-NguyenBaDuy-2A202603192-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (GPU Tesla T4, 15 GB VRAM)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Sau khi rà nhãn bằng trình duyệt và chạy `python scripts/lab.py labels`, kết quả thu được như sau:
- Tập `test_real` (24 ảnh): 109 `car`, 22 `person` · so với nhãn gán sẵn của YOLO26x: **giữ nguyên 131, chỉnh 0, thêm 0, xóa 12**.
- Tập `real_train` (30 ảnh): 140 `car`, 11 `person` · so với nhãn gán sẵn của YOLO26x: **giữ nguyên 151, chỉnh 0, thêm 0, xóa 26**.

Nhãn pre-label mắc hai lỗi phổ biến: gán nhầm phần mũi xe gắn camera (ego-hood) ở cạnh dưới khung hình thành `car` (ví dụ ở `r047.jpg`, `r053.jpg`, `r058.jpg` trong tập train, mỗi ảnh có tới hai box chồng nhau ở dải `y = 269–300` cần xóa), và gán nhầm người đi xe đạp thành `person` hoặc gán nhầm bóng cây/biển báo bên đường thành `person`/`car` (ví dụ ở `r011.jpg` xóa hai box `person` gán nhầm trên vỉa hè/cột cây bên phải, ở `r018.jpg`, `r025.jpg` và `r033.jpg` xóa box `person` là người đang đạp xe).

Trường hợp khó quyết định gặp ở `r011.jpg` với chiếc xe tải trắng phía xa bên trái (`[114, 125, 152, 169]`): xe có kích thước nhỏ, góc nhìn chéo và dễ gây phân vân giữa xe tải nhỏ (được tính là `car`) với xe khách/xe buýt (phải bỏ); ngoài ra còn một số ô tô đỗ xa bị tán cây hoặc xe trước che khuất gần hết nên khó xác định phần nhìn thấy có đạt ngưỡng 12×12 pixel hay không. Việc kiểm tra lại hai ảnh tổng hợp `results/test_labels.jpg` và `results/train_labels.jpg` cho thấy số lượng `person` trên tập `real_train` rất ít (chỉ 11 box trên 30 ảnh), lý giải vì sao model chỉ train trên ảnh thật sẽ rất yếu ở lớp `person`.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 65.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 38.8 | 59.4 | 18.2 | 80.3 |
| synth_only | 30.4 | 38.0 | 22.9 | 95.5 |

Chạy hai baseline trên cùng bộ nhãn đã chốt cho thấy `real_only` đạt **38.8** AP50 thật (`car` 59.4, `person` 18.2 — rất thấp do `real_train` chỉ có 11 mẫu người) và 80.3 AP50 synth. Ngược lại, `synth_only` đạt **95.5** AP50 trên `test_synth` nhưng tụt xuống chỉ còn **30.4** trên `test_real` (Recall chỉ đạt 25.2%), tạo ra **domain gap 65.1 điểm AP50**.

Quan sát `results/synth_only_misses.jpg`, ở ảnh `r028.jpg` model bỏ sót gần toàn bộ hàng ô tô đỗ san sát nhau ở bãi đỗ xe phía xa và người đi bộ gần đó (chỉ đoán đúng một phần rất ít và lệch khung); ở `r019.jpg` model bỏ sót cả xe bán tải chạy ngay phía trước lẫn các xe đỗ sát nhau bên phải và người đi bộ nhỏ bên lề trái. Sự chênh lệch này bắt nguồn từ khác biệt rõ rệt giữa hai miền dữ liệu: ảnh mô phỏng CARLA có nền đường sạch, màu sắc và ánh sáng đồ họa đồng nhất, mật độ đối tượng rất thưa (thường chỉ 1 người đi bộ và 0–1 xe trên mặt đường rộng hoặc kèm xe buýt CARLA không gán nhãn), đồng thời chiếm một nửa là cảnh đêm/mưa; trong khi ảnh thật đường phố có xe đỗ nối đuôi chồng lấp nhau, bóng râm cây cối gắt, độ tương phản phức tạp và phản chiếu trên kính lái.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Không chỉnh sửa `scripts/augment.py`; toàn bộ biến đổi được cấu hình qua `experiments/*.json` theo nguyên tắc mỗi lượt đổi một yếu tố chính trước khi kết hợp:

1. **`thu1` (`real=1`, `synth.count=200`, không aug):** Giả thuyết thêm 200 ảnh synth sẽ bổ sung mẫu `person` đang thiếu ở tập thật. AP50 thật tăng từ 38.8 lên **49.5** (`car` 68.0, `person` 31.0). Tuy nhiên `results/thu1_batch.jpg` cho thấy 6/8 ảnh trong batch là cảnh đêm/mưa/sương mù hoặc xe buýt CARLA, còn `results/thu1_misses.jpg` vẫn sót nhiều xe nhỏ (`r028.jpg`, `r020.jpg`) và người đi bộ cạnh nhau. Quyết định: thử giảm tỷ lệ ảnh synth để tránh lấn át ảnh thật.
2. **`thu2` (`real=1`, `synth.count=100`, không aug):** Giả thuyết giảm lượng synth từ 200 xuống 100 giúp ảnh thật chiếm tỷ trọng cao hơn (23% thay vì 13%). Kết quả đạt **46.6** (`car` 64.8, `person` 28.4) — thấp hơn `thu1`, chứng tỏ với tập thật chỉ 30 ảnh, việc giảm lượng synth làm thiếu hụt mẫu `person`. Quyết định: giữ `count=100` ở lượt kế để thử cô lập riêng yếu tố lọc điều kiện thời tiết/ánh sáng.
3. **`thu3` (`real=1`, `synth.count=100`, lọc `night=0, rain=0, fog=0`):** Trong `data/synth.csv`, bộ lọc ban ngày trời quang giữ lại 112/448 ảnh hợp lệ và lấy 100 ảnh. Giả thuyết loại bỏ cảnh đêm/mưa/sương mù sẽ khớp với 24 ảnh ban ngày của `test_real`. Kết quả đạt **44.3**: `car` tăng từ 64.8 lên **66.6**, nhưng `person` tụt xuống **22.0** do mất sự đa dạng về độ tương phản/vùng tối. Quyết định: giữ nguyên tập trộn `thu3` để đo riêng tác động của augmentation đơn giản.
4. **`thu4` (từ `thu3`, chỉ bật augmentation đơn giản `fliplr=0.5`, `scale=0.4`, `translate=0.1`, `hsv_h=0.015`, `hsv_s=0.4`, `hsv_v=0.3`):** Giả thuyết biến đổi hình học nhẹ và HSV giúp tăng đa dạng góc nhìn, độ sáng mà không làm méo khung cảnh. Kết quả tăng từ 44.3 lên **47.9** (+3.6 điểm; `car` 67.4, `person` 28.4). Soi `results/thu4_batch.jpg` (`r059.jpg`, `r046.jpg`, `train-s-03-0046.jpg`): ảnh thu phóng/dịch nhẹ có viền xám đệm, box vẫn bám sát vật thể, không bị lệch nhãn. Quyết định: giữ nhóm aug đơn giản này làm nền để thử aug nâng cao.
5. **`thu5` (từ `thu4`, thêm aug nâng cao online `mosaic=0.8`, `mixup=0.1`):** Giả thuyết ghép 4 ảnh sẽ tăng mật độ vật thể, tạo vật nhỏ và trộn ảnh thật–synth chung khung hình. Kết quả nhảy lên **50.9** (`person` tăng mạnh từ 28.4 lên **38.6**, dù `car` giảm nhẹ về 63.2). Soi `results/thu5_batch.jpg`: `r046.jpg` và `train-s-03-0046.jpg` ghép 4 mảnh rõ ràng, `val-s-03-0002.jpg` chồng mờ hợp lý và box vẫn khớp đúng từng người/xe. Quyết định: đánh giá thêm hướng aug nâng cao offline.
6. **`thu6` (từ `thu4`, thêm aug nâng cao offline `copies=1`, `apply_to="synth"`, `style="fda"`, `paste_car=4`, `paste_person=2`):** Dùng thêm 100 bản sao biến đổi từ synth. Kết quả đạt **49.1** (`car` 64.8, `person` 33.5), cao hơn `thu4` (+1.2) nhưng thấp hơn `thu5`. Soi `results/thu6_augmented.jpg`: vật thể dán thêm nằm đúng phối cảnh đường, không che khuất quá mức, nhưng FDA đôi chỗ tạo quầng màu xanh–vàng loang trên nền trời/mặt đường do ảnh tham chiếu thật có vùng trời nắng gắt. Quyết định: kết hợp cả hai nhánh nâng cao với `imgsz=640` để bắt vật nhỏ.
7. **`thu7` (`real=3`, lọc 100 synth `night=0, rain=0, fog=0`, kết hợp aug online `thu5` + offline `thu6`, `iterations=800`, `imgsz=640`, `freeze=5`):** Giả thuyết tăng độ phân giải lên 640 và mở bớt tầng cổ/backbone giúp phát hiện vật nhỏ ở xa tốt hơn. Kết quả tăng vọt lên **54.9** (`car` 70.7, `person` 39.1). Quyết định: thử tăng `synth.count=200` và chỉ bỏ sương mù (`fog=0`).
8. **`thu8` (từ `thu7`, đổi `synth` thành `count=200, fog=0`, giữ 336 ảnh không sương mù để lấy 200 ảnh + 200 bản offline):** Kết quả đạt **53.2** (`car` 69.9, `person` 36.6) — Precision tăng lên 78.0% nhưng với `freeze=5` và 800 bước thì 490 ảnh chỉ chạy 13 epoch, chưa đủ hội tụ cho lớp `person`. Quyết định: mở khóa toàn bộ backbone và tăng số bước.
9. **`thu9` (từ `thu8`, `real=4`, `freeze=0`, `iterations=1200`, `imgsz=640`, tổng 120+200+200 = 520 lượt ảnh):** Giả thuyết cho phép toàn bộ backbone YOLO26n học thích nghi sâu hơn ở cỡ 640px cùng tỷ lệ ảnh thật tăng lên sẽ kéo mạnh Recall của `person`. Kết quả đạt đỉnh **60.4** AP50 thật (`car` 69.0, `person` **51.7**, Recall 60.3%, Precision 77.5%). Soi `results/thu9_augmented.jpg` thấy FDA làm các ảnh đêm sáng rõ hơn hẳn giúp tận dụng được người đi bộ ban đêm, `results/thu9_batch.jpg` (`m069.jpg`, `r067.jpg`, `train-s-03-0037_c1.jpg`) cho thấy box bám chuẩn kể cả các xe dán nhỏ, còn `results/thu9_misses.jpg` cải thiện rõ rệt trên `r020.jpg` và `r022.jpg` (bắt thêm nhiều xe nhỏ và người đứng xa), chỉ còn sót một số xe đỗ chồng lấp ở `r028.jpg` và người đi cạnh sát nhau ở `r024.jpg`. Quyết định: kiểm tra thêm xem lọc ban ngày quang hay đổi `style="hist"` ở `1400–1600` bước có vượt được 60.4 không.
10. **`thu10` (từ `thu9`, lọc đủ 112 ảnh ban ngày quang `night=0, rain=0, fog=0`, `iterations=1400`):** Kết quả đạt **53.7**: lớp `car` đạt cao nhất cả bảng (**72.8**, Recall 64.1%) nhưng `person` tụt xuống **34.6**, xác nhận lại nhận định ở `thu3` rằng bỏ toàn bộ ảnh tối/mưa làm giảm khả năng nhận diện người dưới bóng râm.
11. **`thu11` (từ `thu9`, tăng `real=5`, `iterations=1600`, đổi `style="hist"`, `paste_car=5`, `paste_person=3`):** Kết quả đạt **58.0** (`car` 69.7, `person` 46.3) — thấp hơn `thu9`. Soi `results/thu11_augmented.jpg` thấy histogram matching làm nền ảnh đêm nổi nhiễu hạt tím và dán tới 5 xe khiến nhiều xe tụ thành cụm dưới gầm xe buýt. Vì vậy chốt chọn **`thu9`**.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 38.8 | 59.4 | 18.2 | 51.1 | 67.7 | 80.3 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 30.4 | 38.0 | 22.9 | 25.2 | 78.6 | 95.5 |
| thu9 | 120+200+200 | 1200 | 640 | 0 | 60.4 | 69.0 | 51.7 | 60.3 | 77.5 | 97.7 |
| thu11 | 150+200+200 | 1600 | 640 | 0 | 58.0 | 69.7 | 46.3 | 59.5 | 75.7 | 97.9 |
| thu7 | 90+100+100 | 800 | 640 | 5 | 54.9 | 70.7 | 39.1 | 59.5 | 70.3 | 99.1 |
| thu10 | 120+112+112 | 1400 | 640 | 0 | 53.7 | 72.8 | 34.6 | 64.1 | 76.4 | 98.7 |
| thu8 | 90+200+200 | 800 | 640 | 5 | 53.2 | 69.9 | 36.6 | 54.2 | 78.0 | 99.2 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 50.9 | 63.2 | 38.6 | 53.4 | 72.9 | 99.7 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 49.5 | 68.0 | 31.0 | 50.4 | 78.6 | 99.7 |
| thu6 | 30+100+100 | 400 | 480 | 10 | 49.1 | 64.8 | 33.5 | 51.9 | 72.3 | 99.8 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 47.9 | 67.4 | 28.4 | 52.7 | 75.8 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 46.6 | 64.8 | 28.4 | 53.4 | 75.3 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 44.3 | 66.6 | 22.0 | 51.9 | 76.4 | 99.5 |

**Cấu hình được chọn:** **`thu9`** (`real: 4`, `synth: {"count": 200, "fog": 0}`, augmentation đơn giản + `mosaic=0.8`, `mixup=0.1` + `offline` `copies=1`, `style="fda"`, `paste_car=4`, `paste_person=2`, `iterations=1200`, `imgsz=640`, `freeze=0`). Trên tập 24 ảnh thật `test_real`, `thu9` đạt **60.4 AP50**, cải thiện **+21.6 điểm AP50** so với baseline `real_only` (38.8 → 60.4), trong đó `car` tăng +9.6 điểm (59.4 → 69.0) và `person` tăng +33.5 điểm (18.2 → 51.7).

**Giới hạn của bằng chứng:** Toàn bộ 11 lượt thử nghiệm đều được so sánh, tinh chỉnh và chọn lọc trên cùng một tập cố định chỉ gồm **24 ảnh `test_real`** (trong đó lớp `person` chỉ có vỏn vẹn 22 box chuẩn). Do cỡ mẫu nhỏ, việc model đoán đúng hoặc trượt thêm 1–2 người đi bộ đã có thể làm `person` AP50 và AP50 chung dao động vài điểm. Hơn nữa, tối ưu nhiều vòng dựa vào cùng một tập đánh giá công khai tạo nguy cơ **quá khớp (overfit) vào bộ 24 ảnh này** (tất cả đều là ảnh ban ngày từ cùng một bộ camera/góc nhìn); do đó mức tăng +21.6 điểm trên `test_real` chưa đảm bảo giữ nguyên biên độ khi chuyển sang tập ảnh chấm riêng có bối cảnh, điều kiện ánh sáng hoặc tỉ lệ vật thể khác biệt.
