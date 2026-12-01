# Thử Nano-vLLM trên Windows

Môi trường Nano của chức năng SRT và bộ thử độc lập. Dùng lại checkpoint tại
`pretrained_models/VoxCPM2` và đọc mẫu từ thư viện giọng; kết quả mới nằm trong
`output/nano-trial/<id>/`. Không sửa giọng, phụ đề nguồn hoặc lịch sử hiện tại.

Giọng Nhà chỉ dùng Nano trong tab **Đọc phụ đề SRT**, với lựa chọn **Số câu song song**
2/3/4. Hướng dẫn dùng trong giao diện nằm tại
[SRT.vi.md](../voice_studio/SRT.vi.md#sinh-giọng-bằng-nano-vllm).
Phần dưới dành cho benchmark độc lập bằng dòng lệnh.

## Tối ưu trong tab SRT

Nano được nạp nền ngay khi mở Giọng Nhà và giữ qua các lượt SRT. Khi đã sẵn sàng,
không lặp lại chuyển backend/nạp mô hình. Đổi giọng/seed/CFG/số câu chỉ gửi cấu hình;
đổi số bước 4/6/10 hoặc dùng đọc văn bản/tạo giọng mới sẽ cần chuẩn bị lại Nano.
Đặt `VOICE_STUDIO_NANO_PRELOAD=0` trước khi mở tool để tắt nạp nền.

Đo trên RTX 5050, 10 câu, ưu tiên giống mẫu 10 bước và 4 câu song song: UI phản hồi
sau 1,03 giây, chuẩn bị nền khoảng 27,16 giây; sau đó hai lượt SRT dùng cùng PID mất
8,18 / 5,99 giây gồm căn tốc độ và xuất file, so với khoảng 41,35 giây/lượt khi phải
nạp/khôi phục mỗi lần. Hai lượt thử trước dao động khoảng 9 giây. Phần nạp nền phải
chờ một lần khi mở tool; không coi nó là biến mất khỏi tổng thời gian khởi động.
Số đo: `.runtime/nano-persistent-ui-result.json`. Thời gian thay đổi theo lời thoại,
giọng, GPU và tải máy; không giảm 10 bước, lời mẫu hoặc âm thanh mẫu.

Tab SRT hiện bật các adapter cục bộ, giữ nguyên checkout Nano đã ghim:

- `voice_studio/nano_backend.py`: giữ một phiên Nano qua nhiều lượt, nạp nền khi mở tool,
  chạy thử batch ngắn để chuẩn bị câu đầu. Worker hỗ trợ đổi giọng/seed/CFG/số câu qua
  lệnh `configure`; `voice_context.py` giữ tối đa bốn đặc trưng giọng, không giữ audio kết quả.

- `fast_load.py`: nạp VAE FP32 trên CPU với `mmap`/`assign`, chuyển lên CUDA một lần;
  vẫn gộp weight norm trên GPU và dùng dtype decoder của upstream.
- `runtime.py`: CUDA Graph nhỏ cho CFM; phiên thường trực chuẩn bị batch 1–4, giữ noise theo seed ở ngoài graph,
  đối chiếu output graph/eager trước khi dùng. Chuẩn bị các shape trước khi tính KV
  để không vượt qua kiểm tra VRAM của upstream; lỗi sẽ dùng lại eager.
- `pipeline.py`: duy trì 2/3/4 câu hoạt động theo lựa chọn trong tab SRT, đưa câu mới vào khi có chỗ trống,
  bộ đệm có giới hạn và trả kết quả theo đúng thứ tự SRT.

Số đo trước khi giữ phiên thường trực, cùng 10 câu/giọng/seed, ưu tiên giống mẫu 10 bước trên RTX 5050:

| Phần đo | Trước | Sau |
| --- | ---: | ---: |
| Chuẩn bị Nano và giọng mẫu | 25,76 giây | 19,65 giây |
| Sinh 10 câu | 41,62 giây | 12,48 giây |
| Toàn lượt, gồm chuyển/khôi phục backend | 76,30 giây | 39,73 giây |

Chỉ bật CUDA Graph và bộ nạp mới, giữ nguyên ghép từng cặp, cho 10/10 WAV trùng từng byte
với Nano trước tối ưu. Cơ chế ghép batch liên tục vẫn dùng đủ lời, 10 bước, CFG 2 và
seed cũ, nhưng có thể đổi waveform do các câu được ghép batch khác nhau. Thời gian
thay đổi theo nội dung, VRAM và tải máy; đây không phải bảo đảm nhanh hơn trên mọi máy.
Log của adapter có tiền tố `NANO_LOAD`, `NANO_RUNTIME` trong `.runtime/srt-nano-*`.
Đặt biến môi trường `NANO_FAST_LOAD=0` hoặc `NANO_CFM_GRAPH=0` trước khi mở tool để
đo đối chứng một adapter. Script `nano_trial/run.py` bên dưới đo runtime upstream
độc lập, chưa áp dụng các adapter/luồng SRT của giao diện.

### Chọn 2, 3 hoặc 4 câu song song

Trong tab SRT, đổi **Số câu song song** để dùng 2, 3 hoặc 4 câu cùng lúc.
Mặc định vẫn là 2. Phiên thường trực nạp dung lượng 4 câu và CUDA Graph 1–4; bộ chia việc
chỉ gửi 2/3/4 câu hoạt động theo lựa chọn, nên đổi số câu không nạp lại mô hình.
Không tăng số tiến trình chứa mô hình. Giữ nguyên 4/6/10 bước theo chế độ đọc,
âm thanh và lời mẫu, CFG và seed. Lịch sử lưu số câu song song theo từng lượt.

Phép đo trước khi giữ phiên thường trực trên RTX 5050 8 GB, cùng 10 câu/giọng/seed, ưu tiên giống mẫu 10 bước:

| Số câu song song | Chuẩn bị | Sinh 10 câu | Toàn lượt gồm khôi phục |
| --- | ---: | ---: | ---: |
| 2 | 19,49 giây | 12,24 giây | 39,41 giây |
| 3 | 21,76 giây | 12,07 giây | 40,90 giây |
| 4 | 22,77 giây | 10,82 giây | 41,35 giây |

Cả ba mức hoàn tất 10 câu; CFM graph của từng batch khớp eager khi chuẩn bị.
Ở bài thử này, 4 câu giảm khoảng 12% thời gian sinh so với 2, nhưng tổng lượt ngắn
vẫn chậm hơn do chuẩn bị lâu hơn. Với file dài hoặc nhiều file trong một lượt,
chi phí chuẩn bị được chia cho nhiều câu hơn; nên so sánh trên phụ đề thực tế.
Không suy ra waveform phải trùng giữa các mức batch và không bảo đảm máy 8 GB khác
hoặc giọng mẫu dài hơn sẽ đủ VRAM. Dữ liệu đo: `.runtime/nano-batches/report.json`.

## Cài đặt

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\install-nano-vllm.ps1
```

Script tạo `.venv-nano`, giữ nguyên `.venv` của tool. Bộ thử dùng Python 3.11,
PyTorch/torchaudio 2.8.0 CUDA 12.8, Triton Windows 3.4.0.post21,
Transformers 4.57.6 và TorchCodec 0.7.0 theo [constraints.txt](constraints.txt).
Tải PyTorch CUDA lần đầu khoảng 3,2 GiB. Không cần tải thêm checkpoint VoxCPM2.

Nguồn Nano-vLLM được ghim tại commit
`5fa1d74d7ad6072661d3c3da02ac734a752a993b` của
[a710128/nanovllm-voxcpm](https://github.com/a710128/nanovllm-voxcpm).
FlashAttention 2.8.2 dùng wheel Windows cu128/torch2.8/cp311 từ
[mjun0812, release v0.4.10](https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/tag/v0.4.10),
kiểm tra SHA256 trước khi cài:
`fe9b1b901ea3b60c10dac362a86d490d6385bdce0714b1be7311df7708c5e16f`.

## Kiểm tra

```powershell
.\.venv-nano\Scripts\python.exe nano_trial\check.py --imports-only
.\.venv-nano\Scripts\python.exe nano_trial\check.py
```

Lệnh thứ hai chạy kernel Triton, FlashAttention varlen và paged KV trên GPU thật,
đối chiếu với phép tính tham chiếu. Kết quả nằm tại `.runtime/nano-kernels.json`.

## Đo trên giọng đã lưu

Đợi Giọng Nhà hoàn tất các công việc đang chạy, rồi dùng:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\test-nano-vllm.ps1 -Eager -Cues 4
```

Revision Nano đã ghim luôn dùng eager trên Windows và tắt Dynamo/CUDA Graph trong
`ModelRunnerBase.__init__`; bỏ `-Eager` cũng không bật được CUDA Graph tại đây.
Mặc định lấy giọng trong thiết lập SRT đã lưu;
có thể truyền `-VoiceId <id>` và `-Srt "duong-dan\phu-de.srt"`. `-Cues` giới hạn số câu
được thử, tối đa 50. File mặc định là [sample.srt](sample.srt).

RTX 5050 8 GB không đủ chỗ giữ cả hai backend lớn cùng lúc. Script kiểm tra tool đang
rảnh, dừng riêng các tiến trình Python của dự án, thử Nano, rồi khởi động lại Giọng Nhà
trong `finally`, kể cả khi Nano báo lỗi. Ngân sách GPU mặc định là 90% VRAM,
theo mặc định upstream. Cần đóng game và ứng dụng GPU nặng trước khi đo.
Giới hạn context mặc định 1024, độ dài sinh tối đa 512 patch (khoảng 82 giây);
các giới hạn này dành cho câu SRT ngắn. Script báo lỗi nếu chạm giới hạn sinh,
không nhận một câu bị cắt làm kết quả thành công. Với mẫu hoặc câu dài hơn, tăng
`-MaxModelLen` và `-MaxGenerateLength`; việc tăng context có thể vượt VRAM 8 GB.

Bản thử giữ 10 bước, CFG 2, seed và cả lời/âm thanh mẫu. Chuẩn bị kernel cho batch 1
và 2 trước khi đo; sau đó chạy cùng các câu ở mức đồng thời 1 và 2. Mỗi câu được sinh mới.
Đây là benchmark audio từng câu, chưa gồm bước căn timeline SRT của Giọng Nhà.

Log: `.runtime/nano-trial.log`, `.runtime/nano-trial-error.log`.
WAV và số đo: `output/nano-trial/<id>/report.json`; kết quả gần nhất:
`.runtime/nano-result.json`. Nghe kiểm tra từ ngữ và âm sắc trước khi chọn engine;
giữ số bước không có nghĩa hai engine phải tạo waveform trùng từng byte.

Lệnh khởi chạy thông thường `start-voice-studio.cmd` mở Giọng Nhà với backend thường.
Khi người dùng chọn Nano cho một lượt SRT, giao diện tự chuyển mô hình và khôi phục
backend thường sau lượt chạy. Script benchmark độc lập không đổi lựa chọn trên giao diện.

Đã kiểm tra Triton/FlashAttention trên RTX 5050 và sinh WAV thực tế với batch 2.
Có thể đối chiếu dữ liệu và phiên bản thư viện chính với snapshot đã tạo trước khi cài:

```powershell
.\.venv\Scripts\python.exe nano_trial\snapshot.py --verify
```

## Kết quả trước tối ưu giao diện

RTX 5050 8 GB, Windows, 10 câu đầu của phụ đề đã thử trước đó, giọng đã lưu
và seed 1564980846; 10 bước, CFG 2, toàn bộ prompt và reference. Loại thời gian
nạp mô hình và warmup khỏi phép đo:

| Cấu hình | Thời gian sinh 10 câu |
| --- | ---: |
| Nano eager, đồng thời 1 | 37,81 giây |
| Nano eager, đồng thời 2 | 27,30 giây |
| Backend hiện tại, lần đo trước | 18,57 giây |

Batch 2 trong phép thử cũ nhanh hơn Nano chạy lần lượt khoảng 1,39 lần, nhưng runtime
Windows upstream khi đó chưa nhanh hơn backend hiện tại đã tối ưu. Số đo backend hiện tại là kết quả
trước đó trên cùng câu/giọng/seed, không phải phép đo đồng thời có kiểm soát.
Các engine tạo audio khác nhau về thời lượng và waveform; chưa đánh giá chất
lượng bằng nghe hoặc nhận dạng lời nói. Giữ nguyên 10 bước không chứng minh
độ giống giọng tương đương.

Kết quả tại `output/nano-trial/3df8d2c58f5e/report.json`. File nghe ghép các câu
ở tốc độ tự nhiên, cách nhau 0,5 giây: `listen-batch-1.wav`, `listen-batch-2.wav`,
`listen-original-backend.wav` trong cùng thư mục; chưa nén để khớp mốc SRT.
