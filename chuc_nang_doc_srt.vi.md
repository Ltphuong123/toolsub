# Chức năng đọc phụ đề SRT

Tài liệu mô tả chức năng tại tab **SRT** của ứng dụng desktop `v3turbo_desktop.py`, theo code được kiểm tra ngày 21/10/2026.

## 1. Mục đích

Chuyển lời thoại trong file SRT thành một file giọng đọc, dùng giọng được chọn và đặt từng đoạn audio vào mốc bắt đầu tương ứng trong phụ đề. Kết quả của mỗi file đầu vào gồm **audio và một file SRT được định dạng lại**, nằm chung trong thư mục mang tên file SRT gốc.

Chức năng này nhận phụ đề đã có lời thoại; không tự dịch, nhận diện tiếng nói, lấy chữ từ hình ảnh hay chỉnh tốc độ video. Quy trình tạo lại timeline để chỉnh video nằm ở tab **Tự động vietsub video**, là một chức năng khác.

Trong tài liệu, “mục SRT” là một khối gồm thời gian bắt đầu, thời gian kết thúc và lời thoại. Một mục có thể chứa nhiều câu ngữ pháp.

## 2. Cách sử dụng

1. Mở tool và chờ model tải xong. Model được tự động tải khi khởi động; nếu tải lỗi, kiểm tra tab **Cấu hình**.
2. Vào tab **SRT** và chọn **Giọng đọc**.
3. Chọn **Tốc độ**, mặc định `1.0×`, cho phép nhập từ `0.5×` đến `2.0×`.
4. Chọn **Thêm nhiều file SRT** để đưa một hoặc nhiều file vào hàng đợi.
5. Kiểm tra thư mục lưu và định dạng audio trong cấu hình của ứng dụng, sau đó chạy hàng đợi.
6. Theo dõi trạng thái từng file và tiến trình số mục SRT đã xử lý. Khi hoàn tất, dùng lịch sử kết quả để phát audio, mở SRT hoặc mở thư mục chứa kết quả.

Giọng đọc, tốc độ và cấu hình sinh âm thanh được lấy tại thời điểm **bắt đầu chạy hàng đợi**, dùng chung cho các file trong lượt chạy đó.

## 3. Đầu vào

File cần lưu bằng **UTF-8**, có hoặc không có BOM. Ví dụ:

```srt
1
00:00:00,066 --> 00:00:03,066
Lương thiện ư?

2
00:00:04,000 --> 00:00:06,000
Đa tạ sư phụ cứu mạng!
```

Bộ đọc phụ đề có các quy tắc sau:

- Nhận dấu phẩy hoặc dấu chấm ở phần mili giây của timestamp.
- Có thể đọc file không có dòng số thứ tự, miễn là có dòng timestamp hợp lệ.
- Nối các dòng lời thoại trong cùng một mục bằng dấu cách để đưa vào model.
- Loại thẻ HTML/ASS khỏi văn bản đưa vào model và bỏ mục không có lời thoại.
- Sắp xếp các mục hợp lệ theo thời gian bắt đầu trước khi tạo audio.
- Báo lỗi nếu thời gian kết thúc không sau thời gian bắt đầu, hoặc hai mục có cùng mốc bắt đầu.

Hai mục có cùng nội dung nhưng khác thời gian vẫn được đọc riêng. Chương trình không tự xóa lời thoại trùng, vì việc lặp lại có thể là chủ ý của kịch bản.

## 4. Quy trình xử lý

```text
File SRT
  → Đọc lời thoại và kiểm tra thời gian
  → Sinh giọng đọc theo nhóm bằng model đang tải
  → Cắt khoảng lặng rất nhỏ ở đầu/cuối từng đoạn
  → Điều chỉnh tốc độ để vừa khung phụ đề
  → Đặt từng đoạn vào timeline audio
  → Xuất audio và SRT xuống dòng 70 ký tự
  → Công bố thư mục kết quả và cập nhật lịch sử
```

Model mặc định là `pnnbao-ump/VieNeu-TTS-v3-Turbo`. Các mục được gửi qua luồng sinh âm thanh dùng chung của tool; SDK có thể chia tiếp lời thoại dài thành các đoạn nội bộ.

Audio được xử lý trên timeline mono ở **48.000 Hz**. Với chế độ desktop hiện tại, tổng độ dài timeline bằng mốc kết thúc lớn nhất trong các mục SRT có lời thoại hợp lệ, bao gồm cả khoảng lặng.

### Giữ mốc và khoảng trống

Mỗi đoạn giọng đọc bắt đầu tại mốc bắt đầu của mục SRT tương ứng. Khoảng trước câu đầu và khoảng trống giữa các câu được giữ bằng tín hiệu im lặng.

Nếu hai mục có khung thời gian chồng nhau, hạn kết thúc audio của mục trước được giới hạn tại mốc bắt đầu mục sau. Các đoạn giọng đọc không được trộn chồng lên nhau và câu sau không bị dời sang thời gian muộn hơn.

Nếu audio ngắn hơn khung, phần còn lại được để im lặng; chương trình không lặp audio để lấp đầy khung.

### Ý nghĩa của tốc độ

Giá trị trên giao diện là **tốc độ ban đầu / tối thiểu**, không phải giới hạn tốc độ tối đa. Sau khi bỏ khoảng lặng ở hai đầu, tốc độ áp dụng cho từng mục là:

```text
tốc độ thực tế = max(tốc độ đã chọn, thời lượng giọng đọc / thời lượng khung)
```

Ví dụ chọn `1.15×`:

| Giọng đọc trước chỉnh tốc độ | Khung cho phép | Tốc độ áp dụng | Kết quả xấp xỉ |
| --- | --- | --- | --- |
| 1,5 giây | 2 giây | 1,15× | Đọc 1,30 giây, phần còn lại im lặng |
| 3 giây | 2 giây | 1,50× | Đọc vừa khung 2 giây |

Bộ **Rubber Band** thay đổi thời lượng và giữ cao độ, áp dụng một lần cho mỗi đoạn cần chỉnh. Khung quá ngắn vẫn có thể khiến lời đọc nhanh, khó nghe; tốc độ thực tế có thể vượt `2.0×` để giữ đúng mốc.

## 5. Kết quả xuất

Ví dụ đầu vào là `phan1_viet.srt`, thư mục kết quả sẽ có dạng:

```text
<thư mục lưu đã chọn>/
└── phan1_viet/
    ├── srt_ab12cd34ef56.wav
    └── srt_ab12cd34ef56.srt
```

Tên file có hậu tố ngẫu nhiên; audio và SRT đi kèm có cùng tên gốc. Nếu thư mục `phan1_viet` đã tồn tại, lượt tiếp theo dùng `phan1_viet_2`, `phan1_viet_3`… để giữ kết quả cũ.

Định dạng audio có thể là WAV, FLAC hoặc MP3 theo cấu hình chung. WAV/FLAC được ghi ở 48 kHz, PCM 16 bit. MP3 phụ thuộc khả năng mã hóa của thư viện âm thanh đang cài trên máy.

### Quy tắc của file SRT mới

- Giữ số thứ tự và các dòng timestamp của SRT gốc.
- Gom các dòng lời thoại trong cùng một phần nội dung rồi xuống dòng lại, tối đa **70 ký tự mỗi dòng**.
- Ưu tiên ngắt theo từ; từ quá dài vẫn có thể bị chia để vừa giới hạn dòng.
- Không tách một mục thành nhiều mục mới và không tạo lại timeline theo thời lượng giọng đọc.
- Ghi file bằng UTF-8.

Việc bỏ thẻ HTML/ASS chỉ phục vụ văn bản đưa vào model; file SRT xuất được định dạng lại từ nội dung gốc. Audio có thể đọc xong trước mốc kết thúc hiển thị trong SRT.

Audio và SRT được tạo trong thư mục tạm trước. Khi cả hai hoàn tất, tool đổi tên thư mục để đưa toàn bộ cặp kết quả vào nơi lưu; lỗi hoặc hủy trước bước này sẽ dọn kết quả tạm của file đang xử lý.

## 6. Hàng đợi và tiến trình

Các file chạy lần lượt trong luồng nền, dùng lại model đã tải. Giao diện nhận cập nhật qua hàng đợi sự kiện nên vẫn có thể hiển thị trạng thái trong lúc xử lý.

Mỗi file có trạng thái chờ, đang chạy, hoàn tất, lỗi hoặc đã hủy. Khi chạy lại, các mục đang chờ, lỗi hoặc đã hủy có thể được xử lý tiếp; mục đã hoàn tất không tự chạy lại. Thao tác bỏ mục khỏi hàng đợi chỉ bỏ dòng công việc, không xóa file nguồn.

Nút **Dừng** gửi yêu cầu hủy hợp tác. Tool kiểm tra yêu cầu giữa các bước; một lệnh sinh giọng hoặc xử lý âm thanh đang chạy có thể cần kết thúc trước khi dừng. Kết quả đã hoàn tất được giữ lại, các mục chưa chạy vẫn chờ.

Log cho biết số mục đã xử lý, mốc bắt đầu/kết thúc audio, tốc độ từng mục và tổng số mục cần tăng tốc thêm. Cuối lượt xử lý một file có các số đo:

| Trường | Ý nghĩa |
| --- | --- |
| `Total` | Tổng thời gian xử lý file |
| `model` | Thời gian sinh giọng đọc |
| `tempo` | Thời gian xử lý/căn tốc độ audio |
| `export` | Thời gian ghi và công bố kết quả |

Khi dùng CUDA, một số công đoạn chạy chồng thời gian; không cộng các số thành phần để suy ra `Total`.

Khi nghe từ lịch sử, trình phát có thể bỏ qua khoảng lặng đầu để nghe nhanh. File audio đã xuất vẫn giữ khoảng lặng theo timeline SRT.

## 7. Tối ưu đang có

- Tái sử dụng model cho cả hàng đợi, không tải lại theo từng câu hoặc từng file.
- Sinh giọng theo nhóm và xử lý waveform trong bộ nhớ, tránh ghi file audio trung gian cho từng mục.
- Với PyTorch, nhóm điều phối có thể lớn hơn batch suy luận; hai thông số này không đồng nghĩa.
- Khi dùng CUDA và đủ số mục, có thể sinh nhóm kế tiếp trong lúc CPU chỉnh tốc độ nhóm trước, với số worker và số nhóm giữ trong bộ nhớ được giới hạn.
- Chỉ chỉnh thời lượng khi cần và gộp tốc độ đã chọn với tốc độ căn khung thành một lần xử lý.
- Công bố thư mục kết quả bằng đổi tên trong cùng nơi lưu, tránh sao chép lại toàn bộ cặp file.

Timeline audio hoàn chỉnh vẫn được giữ trong RAM. Vì vậy SRT dài nhiều giờ hoặc có khoảng trống thời gian rất lớn vẫn có thể dùng nhiều bộ nhớ.

## 8. Giới hạn và lỗi cần lưu ý

**Hiện chưa có cơ chế bảo đảm model đọc đúng từng từ.** Bộ kiểm tra đầu ra có thể nghi ngờ một số đoạn ngắn dựa trên thời lượng và các cụm năng lượng âm thanh, rồi thử sinh lại; đây không phải nhận dạng lời nói để đối chiếu với SRT.

Trường hợp câu ngắn như **“Lương thiện ư”** bị đọc hai lần trong cùng một mục vẫn có thể xảy ra. Cơ chế thử lại hiện tại không bảo đảm loại bỏ được lỗi này. Việc chọn tốc độ `1.15×` hoặc xuống dòng SRT không sửa được nội dung đã bị model đọc lặp.

Nếu nội dung nguồn đã có “Cứu mạng! Cứu mạng!”, chương trình giữ nguyên để đọc. Cần phân biệt lời lặp có sẵn trong nguồn với lời lặp phát sinh bên trong audio do model tạo.

Các trường hợp khác cần kiểm tra:

| Hiện tượng | Điều cần kiểm tra |
| --- | --- |
| Không đọc được file | File tồn tại, lưu bằng UTF-8 và có mục SRT hợp lệ |
| Lỗi mốc thời gian | Kết thúc phải sau bắt đầu; không có hai mục cùng mốc bắt đầu |
| Không chỉnh được tốc độ | Kiểm tra bộ Rubber Band và thông báo lỗi trong log |
| Giọng quá nhanh | Lời thoại quá dài so với khung SRT; tốc độ sẽ tự tăng để giữ mốc |
| Audio đầu ra im lặng | Tool từ chối xuất nếu không phát hiện tín hiệu nghe được; xem lỗi sinh giọng |
| Âm thanh rè hoặc vỡ | Cần kiểm tra waveform và giọng/model; luồng hiện tại không áp dụng EQ, compressor hay limiter tự động |

## 9. Các phần code liên quan

| File | Trách nhiệm |
| --- | --- |
| [apps/v3turbo_desktop.py](../apps/v3turbo_desktop.py) | Giao diện tab SRT, lấy tùy chọn, chạy hàng đợi, lịch sử và phát kết quả |
| [apps/v3turbo_tool.py](../apps/v3turbo_tool.py) | `TurboTool.srt()`: điều phối sinh giọng, căn timeline và xuất cặp kết quả |
| [apps/srt_speech.py](../apps/srt_speech.py) | Đọc mục SRT và định dạng lời thoại xuống dòng 70 ký tự |
| [apps/srt_timing.py](../apps/srt_timing.py) | Tính khung thời gian, cắt khoảng lặng và chuẩn bị từng đoạn audio |
| [apps/speech_speed.py](../apps/speech_speed.py) | Điều chỉnh thời lượng bằng Rubber Band |
| [apps/speech_pipeline.py](../apps/speech_pipeline.py) | Điều phối các nhóm audio và xử lý song song khi phù hợp |
| [apps/output_bundles.py](../apps/output_bundles.py) | Tạo tên thư mục và công bố kết quả không ghi đè |
| [src/vieneu_utils/core_utils.py](../src/vieneu_utils/core_utils.py) | Các kiểm tra hỗ trợ phát hiện đầu ra ngắn bất thường và chọn kết quả thử lại |

Phạm vi tài liệu là luồng desktop đang gọi `keep_timing=True` và `fit_to_timing=True`. Các chế độ API cũ như nối liên tục hoặc dời câu khi quá thời lượng có hành vi khác và không phải chế độ của tab SRT hiện tại.
