# Đọc phụ đề SRT trong Giọng Nhà

Chức năng dùng **VoxCPM2 qua Nano-vLLM và thư viện giọng của Giọng Nhà** để đọc lời thoại
đúng các mốc phụ đề. Mỗi file đầu vào tạo một cặp **audio + SRT được định dạng lại**.

## Cách dùng

1. Chạy `start-voice-studio.cmd`, mở [Giọng Nhà](http://localhost:8809/#srt) và vào tab **Đọc phụ đề SRT**.
2. Chọn **Giọng đọc** từ các giọng có sẵn hoặc giọng đã tạo; nghe mẫu để kiểm tra.
   Khi mở thư viện từ tab SRT rồi bấm dùng giọng, tool quay lại SRT và cập nhật cả
   giọng nghe mẫu lẫn giọng dùng để tạo. Lựa chọn được giữ sau khi tải lại trang.
3. SRT chỉ dùng **Nano-vLLM**; chọn **Số câu song song** là 2, 3 hoặc 4 (mặc định 2).
   SRT chỉ dùng **Ưu tiên giống mẫu**, với 10 bước và đầy đủ âm thanh cùng lời mẫu.
   Cấu hình Nhanh/Cân bằng cũ tự chuyển sang chế độ này. Chọn **Tốc độ tối thiểu** từ `0.5×` đến `2.0×` (mặc định `1.0×`).
4. Để tránh tăng tốc câu đã vừa khung, giữ **Tốc độ tối thiểu 1×**.
   Tool tự chọn cách căn tốc độ cho từng câu.
   Chọn WAV, FLAC hoặc MP3 và kiểm tra **Thư mục lưu trên máy**. Mặc định là `output/srt`
   trong thư mục dự án. Có thể nhập đường dẫn thư mục khác trên máy chạy tool.
   Mỗi câu chỉ sinh một bản rồi căn tốc độ; không sinh thử lại hoặc kiểm tra lời bằng ASR.
5. Bấm **Thêm nhiều file SRT**, hoặc kéo thả file vào hàng đợi, rồi **Chạy hàng đợi**.
6. Theo dõi từng file và số mục đã xử lý. Trong **Kết quả phụ đề đã tạo**, nghe audio,
   tải audio/SRT/cặp kết quả hoặc mở thư mục lưu trên máy.

Tool lưu một bản thiết lập dùng cho cả lượt khi bấm **Chạy hàng đợi**.
Khi mở tool, Nano tự nạp mô hình, giọng đã dùng gần nhất và CUDA Graph trong nền.
Giao diện mở ngay, hiển thị **Đang nạp mô hình**, **Đang chuẩn bị giọng và kernel**, rồi
**Sẵn sàng**. Tool chạy thử một batch ngắn để chuẩn bị kernel cho câu đầu; audio thử
được xóa, không thêm vào lịch sử. Nếu chưa có giọng, mô hình vẫn được nạp trước.
Bạn có thể chọn file trong lúc chuẩn bị; bấm chạy sớm sẽ chờ phần chuẩn bị còn lại.
SRT không khử nhiễu từng câu. Mỗi câu xử lý xong cập nhật
tiến trình ngay, kể cả GPU đang sinh câu kế tiếp.

## Sinh giọng bằng Nano-vLLM

SRT chỉ dùng Nano-vLLM trong `.venv-nano`; không còn lựa chọn PyTorch. Chạy
`install-nano-vllm.ps1` một lần nếu chưa cài. Thiết lập PyTorch đã lưu được bỏ qua
khi mở giao diện; các lượt mới mặc định dùng Nano, API từ chối yêu cầu PyTorch.
Lịch sử cũ vẫn giữ tên backend đã dùng để tạo bản đọc đó.

File tạo thành công tự rời hàng đợi ngay sau khi xuất đủ audio và SRT. File lỗi,
đã hủy hoặc chưa chạy vẫn nằm trong hàng đợi; tiến trình và kết quả được giữ trong lịch sử.
Muốn tạo lại một phụ đề, thêm lại file SRT vào hàng đợi. Các kết quả cũ vẫn nằm trong lịch sử.
Kết quả ghi tên backend, chế độ, thời gian sinh giọng, căn tốc độ và chuẩn bị mô hình.
Các lượt SRT thành công dùng lại cùng phiên Nano, không đóng mô hình hoặc khởi động
backend thường sau mỗi lượt. **Chuẩn bị mô hình cho lượt** chỉ tính phần chờ hoặc cập nhật
còn lại; không cộng thời gian nạp nền trước đó vào từng file.
So sánh **Toàn lượt** nếu muốn tính cả thời gian phải chờ từ lúc bấm chạy.
Với Nano, **Sinh giọng** đo thời gian chờ nhận audio; **Căn tốc độ** cộng thời gian
các tác vụ CPU chạy song song. Hai phần có thể chồng nhau, không phải tổng thời gian GPU.

Khi đổi giọng, nạp nền dùng seed của giọng mới thay vì mang seed từ giọng cũ sang.
Ghi WAV chạy trên luồng riêng để các câu đang sinh không phải chờ ổ đĩa.
Sau đó, câu còn quá khung chỉ bỏ đúng phần đuôi gần như im lặng cần thiết, giữ 20 ms
đệm và toàn bộ lời nói. Câu vốn vừa khung ở 1× không bị thay đổi.

Nano luôn dùng 10 bước, giữ toàn bộ lời và âm thanh mẫu ở chế độ ưu tiên giống mẫu.
Seed được giữ theo giọng đã lưu. Cần nghe để đánh giá độ giống giọng và phát âm.

Trên GPU 8 GB, Nano giữ GPU khi đọc SRT. Khi dùng **Đọc văn bản** hoặc **Tạo giọng mới**,
tool mới giải phóng Nano và nạp backend tương ứng; quay lại SRT sẽ chuẩn bị Nano lần nữa.
Đổi số câu 2/3/4, seed, CFG hoặc giọng không nạp lại mô hình; đặc trưng của tối đa bốn
giọng mẫu được giữ để dùng lại. Số bước cố định ở 10 khi tạo engine.
Hủy giữa chừng hoặc lỗi sẽ đóng phiên đang xử lý để tránh trộn câu;
lượt kế tiếp chuẩn bị phiên mới. Tắt tool giải phóng phiên Nano đang giữ.

Đặt `VOICE_STUDIO_NANO_PRELOAD=0` trước khi mở tool nếu muốn tắt nạp nền. Runtime upstream
vẫn dùng eager trên Windows; tab SRT có adapter CUDA Graph riêng cho phần CFM.
Phiên thường trực chuẩn bị batch 1–4 trước khi tính ngân sách KV; số câu thực chạy
vẫn theo lựa chọn 2/3/4, không tạo thêm bản mô hình.
Mỗi graph đối chiếu chính xác với eager khi chuẩn bị; nếu capture hoặc đối chiếu lỗi,
phần đó trở về eager. Noise theo seed, số bước và toàn bộ prompt/reference được giữ.
VAE nạp checkpoint FP32 trên CPU rồi chuyển sang GPU một lần, giữ phép gộp weight norm
và dtype decoder như upstream. Các adapter nằm trong `nano_trial`, không sửa checkout Nano.

Một câu hoàn tất sẽ nhường chỗ cho câu tiếp theo, tối đa 2/3/4 câu hoạt động theo lựa chọn.
Kết quả được trả về theo thứ tự SRT với cửa sổ tối đa gấp đôi số câu song song;
CPU vẫn căn thời lượng song song. Tăng số câu làm tăng bộ nhớ xử lý và thời gian
chuẩn bị; không bảo đảm nhanh hơn với mọi phụ đề. Lựa chọn được lưu theo mỗi lượt
và trong lịch sử; các kết quả Nano cũ không có thông tin này được hiển thị là 2 câu.
Lượt chạy có nhiều file tái sử dụng cùng mô hình và giọng mẫu. Đổi cách ghép batch
có thể làm waveform khác dù giữ seed; không giảm bước hoặc cắt bớt lời để tăng tốc.

Kiểm tra phiên thường trực trên RTX 5050 8 GB với 10 câu, cùng giọng, seed và 10 bước,
4 câu song song: giao diện phản hồi sau 1,03 giây, Nano hoàn tất nạp/chuẩn bị nền
sau khoảng 27,16 giây. Khi đã sẵn sàng, hai lượt SRT liên tiếp dùng cùng PID và mất
8,18 / 5,99 giây gồm căn tốc độ và xuất file; phần chuẩn bị còn lại dưới 0,002 giây,
không có bước khôi phục backend thường.
Thời gian nạp nền này vẫn cần mỗi khi mở tool, không nằm trong số đo các lượt đã sẵn sàng.
Đã kiểm tra đổi số câu giữ PID, hủy/tạo lại, nhường GPU cho đọc văn bản rồi tự quay về Nano,
audio 48 kHz hữu hạn và nội dung/mốc SRT gốc. Dữ liệu: `.runtime/nano-persistent-ui-result.json`.

Context Nano giới hạn 1024 và sinh tối đa 512 patch
cho mỗi đoạn; nếu mẫu quá dài hoặc không sinh hết, tool báo lỗi, không xuất câu bị cắt.
Các đoạn dài vẫn được tách theo cùng quy tắc giữ nguyên từ của backend thường.
Hiện Nano nhận văn bản gốc, chưa hỗ trợ `do_normalize=true` qua API.

## File đầu vào

Lưu bằng **UTF-8**, có hoặc không có BOM. Tool kiểm tra mã hóa nghiêm ngặt; hãy chuyển
file từ ANSI/Windows-1258 sang UTF-8 nếu có lỗi. Mỗi lần có thể thêm tối đa **200 file**,
mỗi file tối đa **10 MiB**. Ví dụ:

```srt
1
00:00:01,000 --> 00:00:03,000
<i>Xin chào.</i>

2
00:00:04.000 --> 00:00:06.000
Hẹn gặp lại!
```

- Timestamp nhận dấu phẩy hoặc dấu chấm trước ba chữ số mili giây. Có thể bỏ dòng số thứ tự.
- Các dòng lời thoại trong cùng mục được nối bằng dấu cách trước khi đọc. Thẻ HTML/ASS
  được bỏ khỏi lời gửi cho mô hình; mục không còn lời thoại được bỏ qua khi tạo audio.
- Tool sắp xếp các mục có lời thoại theo mốc bắt đầu. Thời gian kết thúc phải sau bắt đầu;
  hai mục có lời thoại cùng mốc bắt đầu bị báo lỗi.
- Hai mục có nội dung giống nhau nhưng khác thời gian vẫn được sinh giọng **riêng từng mục**.
  Lời lặp có sẵn trong nguồn được giữ nguyên.

## Căn audio theo phụ đề

Audio đầu ra là **mono 48.000 Hz**. Timeline dài đến mốc kết thúc lớn nhất của các mục
có lời thoại hợp lệ, giữ im lặng trước câu đầu và trong các khoảng trống. Mỗi đoạn bắt đầu
đúng mốc của mục đó. Nếu hai khung chồng nhau, khung của mục trước kết thúc tại mốc bắt đầu
mục sau: tool tăng tốc để vừa khung, không trộn đè hai giọng và không dời câu sau.

Tool giữ khoảng nghỉ bên trong câu, không dùng VAD để rút khoảng lặng khi vượt khung.
Phần dọn im lặng rất nhỏ ở đầu/cuối đoạn vẫn được áp dụng trước khi căn tốc độ:

```text
khung = min(kết thúc mục, bắt đầu mục kế tiếp) - bắt đầu mục
tốc độ thực tế = max(tốc độ đã chọn, thời lượng sau cắt / khung)
```

Mục cuối dùng chính mốc kết thúc của nó. Ví dụ chọn `1.15×`: đoạn 1,5 giây trong khung
2 giây được đọc khoảng 1,30 giây, phần còn lại im lặng; đoạn 3 giây trong khung 2 giây
cần `1.50×`. Tốc độ thực tế có thể **vượt 2×** nếu khung quá ngắn.
Tool gộp tốc độ tối thiểu và việc căn khung vào cùng một chế độ (giá trị API `speech`).
Với câu tăng trên 1× đến 1,25× dài từ 0,5 giây và có đuôi gần im lặng, tool ưu tiên
WSOLA của FFmpeg để giữ sắc giọng. Nếu FFmpeg không có, đầu ra sai thời lượng hoặc
còn tín hiệu nghe được ngoài khung, tool căn lại bằng R3 từ audio gốc. R3 cũng xử lý
các mức tốc độ còn lại. Giọng được sinh một lần, mốc và khoảng nghỉ trong câu được giữ.
Yêu cầu `r3` cũ vẫn tự chuyển sang `speech`.

Với câu thực sự đổi tốc độ, nếu mẫu đầu/cuối có bước nhảy rõ so với im lặng xung quanh,
tool làm êm tối đa 2 ms ở biên đó bằng đường cong nửa cosine. Chỉ giảm mẫu ở biên cần thiết,
không đổi số mẫu, phần giữa câu, cao độ hoặc âm lượng cả câu. Biên đã êm được giữ nguyên;
câu tốc độ đúng 1× bỏ qua bước này. Đây là chống tiếng bật tại biên, không phải EQ hay bộ
lọc để che tiếng rè trong lời nói. Lịch sử ghi số câu đã làm êm biên nếu có.

Đoạn ngắn hơn khung không được lặp để lấp đầy khoảng trống.

R3 phân tích đoạn nguồn trước khi chỉnh thời lượng, dùng chế độ chất lượng cao theo
[hướng dẫn của Rubber Band](https://breakfastquay.com/rubberband/integration.html).
Đoạn có tốc độ thực tế đúng `1×` bỏ qua bộ đổi tốc độ. Lịch sử và nhật ký ghi bộ căn
đã dùng và tốc độ lớn nhất. Cần tạo lại SRT để áp dụng cho audio đã xuất trước đây.

Ở chế độ an toàn, toàn file còn được đo đỉnh nội suy 4× và chỉ giảm một hệ số âm lượng
chung nếu cần để chừa khoảng -1 dBTP. Không dùng limiter, EQ, tăng âm lượng từng câu hoặc
khử nhiễu để che artefact. Đây là bảo vệ đỉnh khi phát/chuyển đổi, không phải cách chữa mọi
biến dạng do ép lời quá nhanh. Đoạn 1× không qua thuật toán đổi tốc độ; hệ số xuất chung
có thể làm cả file nhỏ hơn một chút, giữ nguyên tương quan âm lượng giữa các câu.

R3 có thể giảm méo do thuật toán đổi tốc độ, nhưng lời thoại dài bị ép vào khung ngắn
vẫn có thể nghe gấp hoặc thiếu tự nhiên. Chọn **Tốc độ tối thiểu 1×** sẽ tránh tăng tốc
thêm ở các câu đã vừa khung. Chế độ **Ưu tiên giống mẫu** giữ đầy đủ điều kiện giọng mẫu.
Với khung buộc phải nén quá mạnh, cần cân nhắc rút gọn lời hoặc kéo dài mốc trong SRT nguồn.
Tool giữ nguyên nội dung và mốc đã cung cấp.

## Kết quả và lịch sử

Với đầu vào `phan1_viet.srt`, kết quả có dạng:

```text
output/srt/
└── phan1_viet/
    ├── srt_ab12cd34ef56.wav
    └── srt_ab12cd34ef56.srt
```

WAV/FLAC ghi **PCM 16 bit, 48 kHz**; MP3 dùng bộ mã hóa FFmpeg. Hai file có cùng tên gốc
ngẫu nhiên. Nếu thư mục đã tồn tại, lượt tiếp theo dùng `phan1_viet_2`, `_3`… Kết quả cũ
không bị ghi đè. Cặp file được ghi trong thư mục tạm cùng nơi lưu; chỉ đổi tên công bố
thư mục khi cả hai đã hoàn tất. Lỗi hoặc hủy trước bước công bố sẽ dọn thư mục tạm.

Nếu xử lý tốc độ tạo ra đỉnh âm thanh vượt ngưỡng PCM16, tool giảm âm lượng đồng đều
của toàn bộ timeline trước khi ghi để tránh cắt ngọn. Các timeline không vượt ngưỡng
giữ nguyên mức tín hiệu; không thêm EQ, compressor hoặc limiter. MP3 có thể phát sinh
biến đổi do nén; dùng WAV/FLAC để tránh bước nén mất dữ liệu.

SRT xuất giữ thứ tự gốc, số thứ tự, dòng timestamp và nội dung gốc, kể cả thẻ định dạng;
chỉ gom rồi xuống dòng lại tối đa **70 ký tự/dòng**, ưu tiên ngắt theo từ. Tool không tách
một mục thành nhiều mục hoặc đổi timestamp theo độ dài giọng đọc. File được ghi UTF-8.

Hàng đợi và lịch sử vẫn còn khi mở lại ứng dụng. **Bỏ khỏi hàng đợi** chỉ bỏ dòng công việc,
không xóa file SRT gốc hay kết quả đã xuất. Bản tải lên riêng trong dữ liệu tool cũng được giữ.

## Dừng, lỗi và chạy tiếp

**Dừng** gửi yêu cầu hủy hợp tác. Lệnh sinh giọng hoặc Rubber Band hiện tại có thể cần
kết thúc trước khi dừng; các chunk của lời thoại dài được kiểm tra hủy giữa từng lượt sinh.
File đang làm chuyển sang **Đã hủy**, các file chưa bắt đầu vẫn **Đang chờ** và các cặp
kết quả đã hoàn tất được giữ lại.

Bấm **Chạy hàng đợi** lần nữa để chạy các file chờ, lỗi hoặc đã hủy từ đầu file đó.
Các file hoàn tất được bỏ qua. Nếu ứng dụng bị tắt giữa chừng, file đang chạy được đánh dấu
đã hủy khi mở lại. Giọng đang dùng bởi lượt SRT chờ/chạy được bảo vệ khỏi thao tác xóa.

**Nhật ký xử lý** ghi số mục đã xong, mốc audio, tốc độ thực tế và số mục cần tăng tốc thêm.
Cuối mỗi file có `Total`, `model`, `tempo`, `export`. Công việc CPU và GPU có thể chạy chồng
thời gian, vì vậy không cộng ba số thành phần để suy ra `Total`.

## Yêu cầu và giới hạn

Cần CLI **Rubber Band R3** để căn tốc độ; bộ này đã được cài trên máy hiện tại. Trên máy
Windows khác, chạy `powershell -ExecutionPolicy Bypass -File .\install-rubberband.ps1`.
Trên hệ điều hành khác, cài Rubber Band 3 trở lên vào `PATH` hoặc đặt biến
`VOICE_STUDIO_RUBBERBAND` trỏ tới executable. Nếu thiếu R3, tool báo lỗi trước khi sinh giọng.
Xuất MP3 cần FFmpeg có `libmp3lame`, được tìm trong `PATH` hoặc `tools/*/bin/ffmpeg.exe`.
WAV/FLAC dùng libsndfile có sẵn trong môi trường Python. Máy khác cần cài mô hình VoxCPM2.

Timeline được giữ trong RAM, giới hạn mặc định **2 GiB** cho mảng mono float32, tương đương
khoảng **186 phút** tính đến mốc kết thúc, kể cả khoảng im lặng. Các bộ đệm khác cũng dùng RAM;
máy ít bộ nhớ có thể cần chia file ngắn hơn. Khung cần tốc độ **vượt 100×** bị báo lỗi thay vì
cố xử lý; khung quá ngắn dù chưa đến giới hạn vẫn có thể khó nghe. Audio rỗng, không hữu hạn,
không có tín hiệu nghe được hoặc không căn vừa khung sẽ bị từ chối xuất.

VoxCPM2 có thể đọc sai, thiếu hoặc lặp từ. Chức năng này không dùng nhận dạng lời nói để
bảo đảm đúng từng từ và không cam kết loại được lỗi lặp của mô hình. Hãy nghe kiểm tra,
đặc biệt với câu ngắn và khung cần tăng tốc mạnh. Tool không tự dịch phụ đề, OCR, nhận dạng
lời nói hoặc chỉnh tốc độ video.

## Ghi chú triển khai

- [srt_audio.py](srt_audio.py): đọc SRT, cắt im lặng ở biên, căn tốc độ bằng WSOLA hoặc R3,
  dựng timeline và xuất WAV/FLAC/MP3.
- [audio_peak.py](audio_peak.py): đo đỉnh nội suy theo khối và giảm âm lượng chung khi cần, không limiter.
- [audio_edges.py](audio_edges.py): chống bước nhảy đầu/cuối câu tăng tốc bằng fade rất ngắn, giữ nguyên timeline.
- [srt_jobs.py](srt_jobs.py): hàng đợi bền vững, snapshot, hủy, retry, lịch sử và công bố cặp kết quả.
- [app.py](app.py): API, tải file, dùng thư viện giọng và chuẩn bị phiên Nano-vLLM.

Hàng đợi dùng chung executor một worker với đọc văn bản để tránh hai backend cùng chiếm GPU.
Phiên Nano chạy trong môi trường riêng, xử lý batch 2/3/4 câu trên một mô hình và được
giữ qua nhiều lượt. Nạp nền cũng chạy trên executor chung để tránh chồng GPU với công việc khác.
Mỗi mục có luồng sinh riêng; lời thoại dài chia theo cách hiện có của tool.
Tối đa hai worker CPU căn tốc độ và bốn mục chờ được giữ để xử lý CPU trong lúc GPU sinh mục tiếp theo.
Audio từng mục nằm trong bộ nhớ. R3 dùng WAV float tạm riêng khi căn tốc độ và dọn sau mỗi mục.

Dữ liệu hàng đợi, bản upload và chỉ mục lịch sử nằm ở `data/voice_studio/srt/`; thư mục này
độc lập với thư viện giọng và lịch sử đọc văn bản. Có thể kiểm tra phần parser/audio và hàng đợi
bằng `.venv\Scripts\python.exe -m unittest voice_studio.test_srt_audio voice_studio.test_srt_jobs`.
